"""
Experiment 06 (Phase 4.2): GPU & CPU Hardware Speedup Crossover Benchmark
=========================================================================
Maps the exact real-world wall-clock latency & speedup crossover of `NeuralAMRNet`
across Batch Size `B`, Hidden Width `W`, Active Pocket Fraction `p_1`, and Execution Mode:

  1. Execution Modes (`forward_mode` + `cuda_graph_eval`):
     - `dynamic`: Eager data-dependent boolean gather/scatter (optimal on CPU; incurs
       host-device `.any()` stream syncs on CUDA).
     - `masked_dense` (+ CUDAGraph): Zero-sync static dense evaluation (optimal on GPU
       at small `B * W <= 65,536` where kernel launch latency dominates GEMM FLOPs).
     - `static_topk` (+ CUDAGraph): Zero-sync warp-aligned (multiple-of-32) `torch.topk`
       gather + `index_add` + CUDA Graph replay (optimal on GPU across medium/large `B * W`).
     - `auto` (+ CUDAGraph): Default `NeuralAMRNet` dispatch policy.

  2. Fair Dense & Ensemble Baselines:
     - Strict Iso-Width / Iso-Depth `ResNetMLP (width=W, num_blocks=4)`: Identical width `W`
       and identical total residual block count (`2 coarse + 2 refine = 4 blocks`), isolating
       pure conditional early-exit speedup without width inflation.
     - Iso-Capacity `ResNetMLP (Large, width=2W, num_blocks=3)`: Standard high-capacity
       global baseline used across Experiments 01-05.
     - `DeepEnsembleResNet (5x width=W, num_blocks=3)`: Epistemic active-learning baseline.

Generates `outputs/exp06_hardware_crossover.png` and optional JSON summary.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from manifold_amr import DeepEnsembleResNet, NeuralAMRNet, RefinementLevel, ResNetMLP

torch.set_flush_denormal(True)


def calibrate_gate_to_open_rate(
    lvl: RefinementLevel,
    x_cal: torch.Tensor,
    h_cal: torch.Tensor,
    target_rate: float,
) -> float:
    """Sets `lvl.gate.fc3` bias so exact fraction `target_rate` of `x_cal` has `g_d > 0` (`logit > 0`)."""
    assert lvl.gate is not None
    with torch.no_grad():
        last_linear = lvl.gate.fc3
        last_linear.bias.zero_()
        _, logits = lvl.gate(x_cal, h_cal)
        q = float(torch.quantile(logits.squeeze(-1).float(), max(0.0, min(1.0, 1.0 - target_rate))).item())
        last_linear.bias.fill_(-q)
        g_post, _ = lvl.gate(x_cal, h_cal)
        actual_rate = float((g_post.squeeze(-1) > 0.0).float().mean().item())
        # Set exact tight warp-aligned zoom_cap buffer (1.05x safety margin on calibrated stationary distribution)
        cap = min(max(1.05 * actual_rate, 0.03), 1.0)
        lvl._cached_zoom_cap = cap
        lvl._max_zoom_rate_buf.fill_(cap)
    return actual_rate


def build_calibrated_amr(
    in_dim: int,
    out_dim: int,
    width: int,
    p1: float,
    p2_cond: float,
    x_sample: torch.Tensor,
    num_patches: int = 1,
    forward_mode: str = "auto",
    cuda_graph_eval: bool = True,
) -> tuple[NeuralAMRNet, float, float]:
    """Builds a 2-level `NeuralAMRNet` with gates calibrated to open rates `p1` and `p1 * p2_cond`."""
    patch_w = max(16, int(round(width / math.sqrt(num_patches)))) if num_patches > 1 else width
    patch_blocks = 1 if num_patches > 1 else 2
    model = NeuralAMRNet(
        in_dim=in_dim,
        out_dim=out_dim,
        coarse_width=width,
        refine_width=patch_w,
        coarse_blocks=2,
        refine_blocks=patch_blocks,
        gate_hidden=max(16, min(32, width // 4)),
        max_levels=2,
        max_patches_per_level=num_patches,
        forward_mode=forward_mode,
        cuda_graph_eval=cuda_graph_eval,
    ).to(x_sample.device)
    model.subdivide()
    if num_patches > 1:
        model.branch_frontier_laterally(num_patches)
    model.subdivide()
    model.eval()

    with torch.no_grad():
        _, h0 = model.coarse(x_sample)
        lvl1 = model.levels[0]
        lvl2 = model.levels[1]
        assert isinstance(lvl1, RefinementLevel) and isinstance(lvl2, RefinementLevel)
        r1 = calibrate_gate_to_open_rate(lvl1, x_sample, h0, p1)
        _, h1, _ = lvl1.eval_core(x_sample, h0, sparse_dispatch=False)
        r2 = calibrate_gate_to_open_rate(lvl2, x_sample, h1, p2_cond)
    model.invalidate_cuda_graphs()
    return model, r1, r1 * r2


def measure_latency_ms(
    fn: nn.Module,
    x: torch.Tensor,
    warmup: int = 12,
    iters: int = 40,
) -> float:
    """Measures median forward-pass latency in milliseconds using CUDA Events on GPU or perf_counter on CPU."""
    fn.eval()
    if x.is_cuda:
        with torch.no_grad():
            for _ in range(warmup):
                _ = fn(x)
        torch.cuda.synchronize(x.device)
        times_ms: list[float] = []
        with torch.no_grad():
            for _ in range(iters):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                _ = fn(x)
                ev_end.record()
                torch.cuda.synchronize(x.device)
                times_ms.append(float(ev_start.elapsed_time(ev_end)))
        return float(np.median(times_ms))

    with torch.no_grad():
        for _ in range(max(4, warmup // 2)):
            _ = fn(x)
        cpu_times: list[float] = []
        for _ in range(max(10, iters // 2)):
            t0 = time.perf_counter()
            _ = fn(x)
            cpu_times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(cpu_times))


def run_hardware_crossover(
    out_png: Path,
    out_json: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    in_dim, out_dim = 16, 8
    has_cuda = torch.cuda.is_available()
    primary_dev = torch.device("cuda" if has_cuda else "cpu")
    hw_label = torch.cuda.get_device_name(0) if has_cuda else "CPU (1-Thread)"
    if not has_cuda:
        torch.set_num_threads(1)

    if has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    batch_sizes = [128, 512, 2048] if quick else [128, 512, 2048, 8192, 32768]
    widths = [32, 64, 128] if quick else [32, 64, 128, 256, 512]
    p1_grid = 0.10
    p2_cond = 0.25  # effective d2 open rate = 2.5%

    print("=" * 94)
    print(f"EXPERIMENT 06: HARDWARE SPEEDUP CROSSOVER ({hw_label}, torch {torch.__version__})")
    print(f"Grid: B in {batch_sizes} x W in {widths} @ p1={p1_grid*100:.0f}%, p2={p1_grid*p2_cond*100:.1f}%")
    print("=" * 94)

    n_b, n_w = len(batch_sizes), len(widths)
    lat_amr_auto = np.zeros((n_b, n_w), dtype=np.float64)
    lat_amr_dyn = np.zeros((n_b, n_w), dtype=np.float64)
    lat_amr_topk = np.zeros((n_b, n_w), dtype=np.float64)
    lat_amr_masked = np.zeros((n_b, n_w), dtype=np.float64)
    lat_res_isow = np.zeros((n_b, n_w), dtype=np.float64)
    lat_res_large = np.zeros((n_b, n_w), dtype=np.float64)
    lat_ens5 = np.zeros((n_b, n_w), dtype=np.float64)

    for bi, B in enumerate(batch_sizes):
        torch.manual_seed(100 + B)
        x_cal = torch.randn(max(B, 4096), in_dim, device=primary_dev)
        x_run = x_cal[:B].contiguous()
        iters = 50 if (has_cuda and B <= 8192) else (30 if has_cuda else (16 if B <= 2048 else 6))

        for wi, W in enumerate(widths):
            amr, _, _ = build_calibrated_amr(
                in_dim, out_dim, W, p1_grid, p2_cond, x_cal, forward_mode="auto", cuda_graph_eval=True
            )
            res_isow = ResNetMLP(in_dim, out_dim, width=W, num_blocks=4).to(primary_dev).eval()
            res_large = ResNetMLP(in_dim, out_dim, width=2 * W, num_blocks=3).to(primary_dev).eval()
            ens5 = DeepEnsembleResNet(in_dim, out_dim, num_members=5, width=W, num_blocks=3).to(primary_dev).eval()

            # 1. Auto (+ CUDAGraph on CUDA)
            amr.forward_mode = "auto"
            amr.cuda_graph_eval = True
            amr.invalidate_cuda_graphs()
            lat_amr_auto[bi, wi] = measure_latency_ms(amr, x_run, iters=iters)

            # 2. Static Top-K (+ CUDAGraph on CUDA)
            amr.forward_mode = "static_topk"
            amr.cuda_graph_eval = True
            amr.invalidate_cuda_graphs()
            lat_amr_topk[bi, wi] = measure_latency_ms(amr, x_run, iters=iters)

            # 3. Masked Dense (+ CUDAGraph on CUDA)
            amr.forward_mode = "masked_dense"
            amr.cuda_graph_eval = True
            amr.invalidate_cuda_graphs()
            lat_amr_masked[bi, wi] = measure_latency_ms(amr, x_run, iters=iters)

            # 4. Eager Dynamic Sparse (host-device sync on CUDA; optimal sparse skip on CPU)
            amr.forward_mode = "dynamic"
            amr.cuda_graph_eval = False
            amr.invalidate_cuda_graphs()
            lat_amr_dyn[bi, wi] = measure_latency_ms(amr, x_run, iters=max(10, iters // 2))

            # Baselines (wrap dense baselines in CUDAGraph on GPU too for strictly apples-to-apples kernel launch fairness!)
            if has_cuda and B >= 16:
                lat_res_isow[bi, wi] = _measure_cudagraph_baseline_ms(res_isow, x_run, iters=iters)
                lat_res_large[bi, wi] = _measure_cudagraph_baseline_ms(res_large, x_run, iters=iters)
                lat_ens5[bi, wi] = _measure_cudagraph_baseline_ms(ens5, x_run, iters=iters)
            else:
                lat_res_isow[bi, wi] = measure_latency_ms(res_isow, x_run, iters=iters)
                lat_res_large[bi, wi] = measure_latency_ms(res_large, x_run, iters=iters)
                lat_ens5[bi, wi] = measure_latency_ms(ens5, x_run, iters=max(8, iters // 2))

            sp_large = lat_res_large[bi, wi] / max(lat_amr_auto[bi, wi], 1e-9)
            sp_isow = lat_res_isow[bi, wi] / max(lat_amr_auto[bi, wi], 1e-9)
            sp_ens = lat_ens5[bi, wi] / max(lat_amr_auto[bi, wi], 1e-9)
            print(
                f"  B={B:5d}, W={W:3d} | AMR(auto): {lat_amr_auto[bi, wi]:6.3f} ms "
                f"[dyn:{lat_amr_dyn[bi, wi]:6.3f}, topk:{lat_amr_topk[bi, wi]:6.3f}, mask:{lat_amr_masked[bi, wi]:6.3f}] | "
                f"ResNet(W,4b): {lat_res_isow[bi, wi]:6.3f} ms ({sp_isow:4.2f}x) | "
                f"ResNet-L(2W): {lat_res_large[bi, wi]:6.3f} ms ({sp_large:4.2f}x) | "
                f"5xEns: {lat_ens5[bi, wi]:6.3f} ms ({sp_ens:4.2f}x)"
            )

    speedup_vs_large = lat_res_large / np.maximum(lat_amr_auto, 1e-9)
    speedup_vs_isow = lat_res_isow / np.maximum(lat_amr_auto, 1e-9)
    speedup_vs_ens5 = lat_ens5 / np.maximum(lat_amr_auto, 1e-9)

    # Duty-cycle sweep p1 in [0.02, 0.05, 0.10, 0.20, 0.35, 0.50] on primary device + 1-thread CPU
    duty_rates = [0.05, 0.15, 0.35] if quick else [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    B_duty = 2048 if quick else 8192
    W_duty = 128 if quick else 256
    print("-" * 94)
    print(f"Duty-Cycle Crossover Sweep @ B={B_duty}, W={W_duty}: p1 in {duty_rates}")

    gpu_duty_sp_large: list[float] = []
    gpu_duty_sp_isow: list[float] = []
    cpu_duty_sp_large: list[float] = []
    cpu_duty_sp_isow: list[float] = []

    x_duty_dev = torch.randn(B_duty, in_dim, device=primary_dev)
    res_l_duty = ResNetMLP(in_dim, out_dim, width=2 * W_duty, num_blocks=3).to(primary_dev).eval()
    res_w_duty = ResNetMLP(in_dim, out_dim, width=W_duty, num_blocks=4).to(primary_dev).eval()
    base_l_ms = (
        _measure_cudagraph_baseline_ms(res_l_duty, x_duty_dev, iters=35)
        if has_cuda
        else measure_latency_ms(res_l_duty, x_duty_dev, iters=12)
    )
    base_w_ms = (
        _measure_cudagraph_baseline_ms(res_w_duty, x_duty_dev, iters=35)
        if has_cuda
        else measure_latency_ms(res_w_duty, x_duty_dev, iters=12)
    )

    torch.set_num_threads(1)
    B_cpu_duty = 1024 if quick else 4096
    W_cpu_duty = 64 if quick else 128
    x_duty_cpu = torch.randn(B_cpu_duty, in_dim, device="cpu")
    res_l_cpu = ResNetMLP(in_dim, out_dim, width=2 * W_cpu_duty, num_blocks=3).eval()
    res_w_cpu = ResNetMLP(in_dim, out_dim, width=W_cpu_duty, num_blocks=4).eval()
    cpu_l_ms = measure_latency_ms(res_l_cpu, x_duty_cpu, warmup=3, iters=10)
    cpu_w_ms = measure_latency_ms(res_w_cpu, x_duty_cpu, warmup=3, iters=10)

    for p1_val in duty_rates:
        amr_d, _, _ = build_calibrated_amr(
            in_dim, out_dim, W_duty, p1_val, p2_cond, x_duty_dev, forward_mode="auto", cuda_graph_eval=True
        )
        ms_d = measure_latency_ms(amr_d, x_duty_dev, iters=35 if has_cuda else 10)
        gpu_duty_sp_large.append(base_l_ms / max(ms_d, 1e-9))
        gpu_duty_sp_isow.append(base_w_ms / max(ms_d, 1e-9))

        amr_c, _, _ = build_calibrated_amr(
            in_dim, out_dim, W_cpu_duty, p1_val, p2_cond, x_duty_cpu, forward_mode="dynamic", cuda_graph_eval=False
        )
        ms_c = measure_latency_ms(amr_c, x_duty_cpu, warmup=3, iters=10)
        cpu_duty_sp_large.append(cpu_l_ms / max(ms_c, 1e-9))
        cpu_duty_sp_isow.append(cpu_w_ms / max(ms_c, 1e-9))
        print(
            f"  p1={p1_val*100:4.1f}% | {hw_label}: {gpu_duty_sp_large[-1]:.2f}x vs ResNet-L ({gpu_duty_sp_isow[-1]:.2f}x vs Iso-W) | "
            f"1-Core CPU: {cpu_duty_sp_large[-1]:.2f}x vs ResNet-L ({cpu_duty_sp_isow[-1]:.2f}x vs Iso-W)"
        )

    _plot_crossover_figure(
        out_png=out_png,
        hw_label=hw_label,
        batch_sizes=batch_sizes,
        widths=widths,
        speedup_vs_large=speedup_vs_large,
        speedup_vs_isow=speedup_vs_isow,
        lat_amr_auto=lat_amr_auto,
        lat_amr_dyn=lat_amr_dyn,
        lat_amr_topk=lat_amr_topk,
        lat_amr_masked=lat_amr_masked,
        lat_res_large=lat_res_large,
        lat_ens5=lat_ens5,
        duty_rates=duty_rates,
        gpu_duty_sp_large=gpu_duty_sp_large,
        gpu_duty_sp_isow=gpu_duty_sp_isow,
        cpu_duty_sp_large=cpu_duty_sp_large,
        cpu_duty_sp_isow=cpu_duty_sp_isow,
    )

    summary: dict[str, Any] = {
        "hardware": hw_label,
        "torch_version": torch.__version__,
        "batch_sizes": batch_sizes,
        "widths": widths,
        "p1": p1_grid,
        "p2": p1_grid * p2_cond,
        "lat_amr_auto_ms": lat_amr_auto.tolist(),
        "lat_amr_dynamic_ms": lat_amr_dyn.tolist(),
        "lat_amr_static_topk_ms": lat_amr_topk.tolist(),
        "lat_amr_masked_dense_ms": lat_amr_masked.tolist(),
        "lat_resnet_isow_ms": lat_res_isow.tolist(),
        "lat_resnet_large_ms": lat_res_large.tolist(),
        "lat_deep_ensemble_5x_ms": lat_ens5.tolist(),
        "speedup_vs_resnet_large": speedup_vs_large.tolist(),
        "speedup_vs_resnet_isow": speedup_vs_isow.tolist(),
        "speedup_vs_ensemble_5x": speedup_vs_ens5.tolist(),
        "duty_rates": duty_rates,
        "gpu_duty_speedup_vs_large": gpu_duty_sp_large,
        "gpu_duty_speedup_vs_isow": gpu_duty_sp_isow,
        "cpu_duty_speedup_vs_large": cpu_duty_sp_large,
        "cpu_duty_speedup_vs_isow": cpu_duty_sp_isow,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved hardware crossover figure -> {out_png}")
    return summary


def _measure_cudagraph_baseline_ms(model: nn.Module, x: torch.Tensor, iters: int = 40) -> float:
    """Captures dense baseline inside an identical `torch.cuda.CUDAGraph` so launch-overhead comparisons are 100% fair."""
    static_x = x.clone()
    s = torch.cuda.Stream(device=x.device)
    cur = torch.cuda.current_stream(device=x.device)
    s.wait_stream(cur)
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            _ = model(static_x)
    cur.wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s), torch.no_grad():
        static_y = model(static_x)
    cur.wait_stream(s)

    for _ in range(8):
        static_x.copy_(x)
        g.replay()
        _ = static_y.clone()
    torch.cuda.synchronize(x.device)

    times: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        static_x.copy_(x)
        g.replay()
        _ = static_y.clone()
        ev1.record()
        torch.cuda.synchronize(x.device)
        times.append(float(ev0.elapsed_time(ev1)))
    return float(np.median(times))


def _plot_crossover_figure(
    out_png: Path,
    hw_label: str,
    batch_sizes: list[int],
    widths: list[int],
    speedup_vs_large: np.ndarray,
    speedup_vs_isow: np.ndarray,
    lat_amr_auto: np.ndarray,
    lat_amr_dyn: np.ndarray,
    lat_amr_topk: np.ndarray,
    lat_amr_masked: np.ndarray,
    lat_res_large: np.ndarray,
    lat_ens5: np.ndarray,
    duty_rates: list[float],
    gpu_duty_sp_large: list[float],
    gpu_duty_sp_isow: list[float],
    cpu_duty_sp_large: list[float],
    cpu_duty_sp_isow: list[float],
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.9))

    # Panel 1: Speedup Heatmap vs Iso-Capacity ResNetMLP (Large, 2W)
    ax0 = axes[0]
    im0 = ax0.imshow(speedup_vs_large, cmap="RdYlGn", vmin=0.6, vmax=max(2.8, float(speedup_vs_large.max()) * 0.95), aspect="auto")
    ax0.set_xticks(range(len(widths)), [str(w) for w in widths])
    ax0.set_yticks(range(len(batch_sizes)), [str(b) for b in batch_sizes])
    ax0.set_xlabel("AMR Hidden Width W (ResNet-L = 2W)")
    ax0.set_ylabel("Batch Size B")
    ax0.set_title(f"1. {hw_label} Speedup vs. ResNet-L (CUDAGraph)", fontsize=10.5, fontweight="bold")
    for bi in range(len(batch_sizes)):
        for wi in range(len(widths)):
            val = speedup_vs_large[bi, wi]
            color = "white" if (val > 2.6 or val < 0.75) else "black"
            ax0.text(wi, bi, f"{val:.2f}×", ha="center", va="center", fontsize=9, fontweight="bold", color=color)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    # Panel 2: Speedup Heatmap vs Strict Iso-Width/Iso-Depth ResNetMLP (W, 4 blocks)
    ax1 = axes[1]
    im1 = ax1.imshow(speedup_vs_isow, cmap="RdYlGn", vmin=0.6, vmax=max(2.0, float(speedup_vs_isow.max()) * 0.98), aspect="auto")
    ax1.set_xticks(range(len(widths)), [str(w) for w in widths])
    ax1.set_yticks(range(len(batch_sizes)), [str(b) for b in batch_sizes])
    ax1.set_xlabel("Identical Hidden Width W (4 Blocks Both)")
    ax1.set_ylabel("Batch Size B")
    ax1.set_title(f"2. {hw_label} Speedup vs. Iso-Width ResNet (W)", fontsize=10.5, fontweight="bold")
    for bi in range(len(batch_sizes)):
        for wi in range(len(widths)):
            val = speedup_vs_isow[bi, wi]
            color = "white" if (val > 1.85 or val < 0.72) else "black"
            ax1.text(wi, bi, f"{val:.2f}×", ha="center", va="center", fontsize=9, fontweight="bold", color=color)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Panel 3: Mode Ablation across Batch Sizes at W = widths[-2] (e.g. W=256)
    w_idx = max(0, len(widths) - 2)
    w_sel = widths[w_idx]
    ax2 = axes[2]
    ax2.plot(batch_sizes, lat_ens5[:, w_idx], "v--", color="#1f77b4", lw=1.8, label=f"5× DeepEnsemble (W={w_sel})")
    ax2.plot(batch_sizes, lat_res_large[:, w_idx], "o--", color="#222222", lw=1.8, label=f"ResNetMLP Large (2W={2*w_sel})")
    ax2.plot(batch_sizes, lat_amr_dyn[:, w_idx], "x:", color="#d95f02", lw=1.8, label="AMR dynamic (stream sync)")
    ax2.plot(batch_sizes, lat_amr_masked[:, w_idx], "s-.", color="#7570b3", lw=1.6, label="AMR masked_dense + Graph")
    ax2.plot(batch_sizes, lat_amr_topk[:, w_idx], "^-", color="#1b9e77", lw=2.0, label="AMR static_topk + Graph")
    ax2.plot(batch_sizes, lat_amr_auto[:, w_idx], "*-", color="#d62728", lw=2.2, ms=9, label="AMR auto + Graph")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Batch Size B (log scale)")
    ax2.set_ylabel("Forward Latency (ms, log scale — lower = faster)")
    ax2.set_title(f"3. Execution Mode Latency @ W={w_sel}, p1=10%", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper left")

    # Panel 4: Duty-Cycle Crossover Curve (GPU + CPU)
    ax3 = axes[3]
    pct = [r * 100.0 for r in duty_rates]
    ax3.axhline(1.0, color="#666666", ls="--", lw=1.2, label="1.0× Parity Line")
    ax3.plot(pct, gpu_duty_sp_large, "o-", color="#d62728", lw=2.2, label=f"{hw_label} vs. ResNet-L (2W)")
    ax3.plot(pct, gpu_duty_sp_isow, "s-", color="#1b9e77", lw=2.0, label=f"{hw_label} vs. Iso-Width ResNet (W)")
    ax3.plot(pct, cpu_duty_sp_large, "^--", color="#ff7f0e", lw=1.8, label="1-Core CPU (dynamic) vs. ResNet-L")
    ax3.plot(pct, cpu_duty_sp_isow, "d:", color="#7570b3", lw=1.7, label="1-Core CPU (dynamic) vs. Iso-Width")
    ax3.set_xlabel("Level-1 Active Pocket Fraction p1 (%)")
    ax3.set_ylabel("Wall-Clock Speedup Multiplier (higher = faster)")
    ax3.set_title("4. Speedup vs. Pocket Sparsity Duty Cycle", fontsize=10.5, fontweight="bold")
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 06: GPU & CPU Hardware Speedup Crossover")
    parser.add_argument("--out-png", type=Path, default=Path("outputs/exp06_hardware_crossover.png"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="Fast smoke grid for unit/CI checks")
    args = parser.parse_args()
    run_hardware_crossover(out_png=args.out_png, out_json=args.out_json, quick=args.quick)


if __name__ == "__main__":
    main()

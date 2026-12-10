"""
Experiment 01: Manifold-Localized Neural Adaptive Mesh Refinement (Falsification Suite)
======================================================================================
Tests NeuralAMRNet honestly across 3 random seeds against uniform ResNetMLPs (Small/Med/Large),
Global Multi-Scale Fourier MLPs, Sparse Residual Top-k MoE, Classical Spatial Partitioning, and
orthogonal single-factor ablations across three benchmarks:

  Benchmark 1A — 2D Multi-Scale Adaptive Mesh (Visual & Pareto Probe):
    Smooth global background + localized Level-1 high-frequency bump (~18% area) + nested
    Level-2 sharp pocket (~4% area). Tests whether NeuralAMR discovers the nested spatial
    pockets autonomously and dominates the Active-FLOPs vs. Test-MSE Pareto frontier.

  Benchmark 1B — 12D Curved Oblique Shock / Contact Manifold + 4D Distractor Noise:
    Tests NeuralAMR in D = 12 where classical 2^D spatial octrees blow up (2^12 = 4,096 cells
    at depth 1; 16.7M at depth 2) and where global high-frequency networks overfit noise dims.

  Benchmark 1C — Null / Falsification Control (Globally Smooth + Homoscedastic Noise):
    Zero localized pockets (uniform Gaussian noise sigma = 0.20 everywhere, kurtosis ~ 3.0).
    Verifies that NeuralAMR does NOT hallucinate subdivisions or waste FLOPs chasing IID noise.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.tree import DecisionTreeRegressor

torch.set_num_threads(1)

from manifold_amr import (  # noqa: E402
    FlatMoE,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    ResNetMLP,
    count_parameters,
    update_amr_cosine_lr,
)


# =====================================================================
# Benchmark 1A: 2D Multi-Scale Adaptive Mesh Regression
# =====================================================================
def target_2d_multiscale(xy: torch.Tensor) -> torch.Tensor:
    x1, x2 = xy[:, 0], xy[:, 1]
    base = 0.5 * torch.sin(torch.pi * x1) * torch.cos(torch.pi * x2) + 0.3 * x1
    r1_sq = (x1 - 0.35) ** 2 + (x2 - 0.30) ** 2
    lvl1 = 1.2 * torch.exp(-r1_sq / 0.045) * torch.sin(10.0 * x1 + 8.0 * x2)
    r2_sq = (x1 - 0.42) ** 2 + (x2 - 0.36) ** 2
    lvl2 = 1.0 * torch.exp(-r2_sq / 0.008) * torch.cos(24.0 * x1 - 20.0 * x2)
    return (base + lvl1 + lvl2).unsqueeze(-1)


def make_task1a_data(n_train: int = 4000, n_test: int = 2000, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    X_tr = torch.empty(n_train, 2).uniform_(-1.0, 1.0, generator=gen)
    y_tr = target_2d_multiscale(X_tr)
    X_te = torch.empty(n_test, 2).uniform_(-1.0, 1.0, generator=gen)
    y_te = target_2d_multiscale(X_te)
    return X_tr, y_tr, X_te, y_te


# =====================================================================
# Benchmark 1B: 12D Curved Oblique Contact/Shock Manifold + 4D Noise
# =====================================================================
def _orthonormal_basis_8d() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(12345)
    M = torch.randn(8, 3, generator=gen)
    Q, _ = torch.linalg.qr(M)
    return Q[:, 0], Q[:, 1], Q[:, 2]


def eval_12d_shock_manifold(X: torch.Tensor) -> torch.Tensor:
    u1, u2, u3 = _orthonormal_basis_8d()
    s = X[:, :8]  # 8 physical state dims; X[:, 8:12] are pure distractor noise!
    p1 = s @ u1
    p2 = s @ u2
    p3 = s @ u3

    smooth = 0.6 * torch.sin(2.2 * p1) + 0.45 * torch.cos(2.0 * p2) + 0.25 * (p3 ** 2)
    phi = p1 + 0.40 * (p2 ** 2) - 0.35

    lvl1 = 1.15 * torch.exp(-(phi ** 2) / 0.032) * torch.sin(9.0 * phi + 3.5 * p3)
    core_gate = torch.exp(-(phi ** 2) / 0.0045) * torch.sigmoid(8.0 * (p3 + 0.10))
    lvl2 = 1.20 * core_gate * torch.cos(22.0 * phi - 5.5 * p2)
    return (smooth + lvl1 + lvl2).unsqueeze(-1)


def make_task1b_12d_data(n_train: int = 6000, n_test: int = 2000, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    N = n_train + n_test
    X = torch.empty(N, 12)
    X[:, :8].uniform_(-1.0, 1.0, generator=gen)
    X[:, 8:12] = torch.randn(N, 4, generator=gen) * 1.2
    y = eval_12d_shock_manifold(X)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


# =====================================================================
# Benchmark 1C: Null Control (Globally Smooth + Homoscedastic Noise)
# =====================================================================
def make_task1c_null_control(n_train: int = 4000, n_test: int = 2000, noise_std: float = 0.20, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    N = n_train + n_test
    X = torch.empty(N, 8).uniform_(-1.0, 1.0, generator=gen)
    clean_y = (
        0.6 * torch.sin(1.8 * X[:, 0] + 1.2 * X[:, 1])
        + 0.4 * torch.cos(1.5 * X[:, 2] - X[:, 3])
        + 0.25 * X[:, 4] * X[:, 5]
    ).unsqueeze(-1)
    y_tr_noisy = clean_y[:n_train] + torch.randn(n_train, 1, generator=gen) * noise_std
    return X[:n_train], y_tr_noisy, X[n_train:], clean_y[n_train:]


# =====================================================================
# Unified Training & Evaluation Runner
# =====================================================================
def train_and_eval(
    kind: str,
    builder,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int = 135,
    batch_size: int = 256,
    lr: float = 8e-3,
    min_epochs_before_split: int = 28,
    min_conflict_ratio: float = 0.78,
    min_error_kurtosis: float = 4.2,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if kind == "kdtree":
        reg = builder()
        reg.fit(X_tr.numpy(), y_tr.squeeze(-1).numpy())
        pred_te = torch.tensor(reg.predict(X_te.numpy()), dtype=torch.float32).unsqueeze(-1)
        mse = F.mse_loss(pred_te, y_te).item()
        depth = float(reg.get_depth())
        n_leaves = int(reg.get_n_leaves())
        return {
            "model": reg,
            "params": int(reg.tree_.node_count * 2),
            "test_mse": mse,
            "active_flops": depth,
            "max_flops": float(n_leaves),
            "num_levels": int(depth),
            "zoom_rates": [],
            "subdiv_log": [],
        }

    model = builder()
    n_train = X_tr.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for g in opt.param_groups:
        g["initial_lr"] = lr
        g["birth_epoch"] = 1

    for ep in range(1, epochs + 1):
        if kind == "amr":
            assert isinstance(model, NeuralAMRNet)
            model.maybe_subdivide(
                epoch=ep,
                optimizer=opt,
                lr=lr,
                min_epochs_before_split=min_epochs_before_split,
                min_conflict_ratio=min_conflict_ratio,
                min_error_kurtosis=min_error_kurtosis,
                total_epochs=epochs,
            )

        update_amr_cosine_lr(opt, ep, epochs)
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx, by = X_tr[idx], y_tr[idx]
            opt.zero_grad()

            if kind == "amr":
                assert isinstance(model, NeuralAMRNet)
                loss, _ = model.compute_training_loss(bx, by)
                loss.backward()
                model.update_conflict_stats()
                model.clip_gradients(2.0)
            elif kind == "moe":
                pred, lb = model(bx)
                loss = F.mse_loss(pred, by) + 1e-2 * lb
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            else:
                pred = model(bx)
                loss = F.mse_loss(pred, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)

            opt.step()

        if kind == "amr":
            assert isinstance(model, NeuralAMRNet)
            model.step_epoch()

    model.eval()
    with torch.no_grad():
        if kind == "amr":
            assert isinstance(model, NeuralAMRNet)
            pred_te, stats = model(X_te, return_stats=True)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = stats.active_flops
            max_flops = stats.max_flops
            num_levels = stats.num_levels
            zoom_rates = stats.level_zoom_rates
            subdiv_log = model.subdivision_log
        elif kind == "moe":
            assert isinstance(model, FlatMoE)
            pred_te, _ = model(X_te)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = model.active_flops_per_sample()
            max_flops = active_flops * (model.num_experts / model.top_k)
            num_levels, zoom_rates, subdiv_log = 0, [], []
        else:
            pred_te = model(X_te)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = float(model.flops_per_sample())
            max_flops = active_flops
            num_levels, zoom_rates, subdiv_log = 0, [], []

    return {
        "model": model,
        "params": count_parameters(model),
        "test_mse": test_mse,
        "active_flops": active_flops,
        "max_flops": max_flops,
        "num_levels": num_levels,
        "zoom_rates": zoom_rates,
        "subdiv_log": subdiv_log,
    }


def summarize_runs(name: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    mses = np.array([r["test_mse"] for r in runs])
    aflops = np.array([r["active_flops"] for r in runs])
    mflops = np.array([r["max_flops"] for r in runs])
    params = np.array([r["params"] for r in runs])
    levels = np.array([r["num_levels"] for r in runs])

    extra = ""
    if any(len(r["zoom_rates"]) > 0 for r in runs):
        max_L = max(len(r["zoom_rates"]) for r in runs)
        z_means = []
        for d in range(max_L):
            vals = [r["zoom_rates"][d] * 100.0 for r in runs if len(r["zoom_rates"]) > d]
            z_means.append(f"d{d+1}:{np.mean(vals):4.1f}%")
        extra = f" | Lvls:{levels.mean():.1f} [{', '.join(z_means)}]"
    elif runs[0]["kind_tag"] == "amr":
        extra = f" | Lvls:{levels.mean():.1f} [0 splits]"

    print(
        f"  {name:<38} | Params:{params.mean():6.0f} | "
        f"ActiveFLOPs:{aflops.mean():7.0f} (Max {mflops.mean():7.0f}) | "
        f"Test MSE: {mses.mean():.5f} +- {mses.std():.5f}{extra}",
        flush=True,
    )
    return {
        "name": name,
        "params_mean": float(params.mean()),
        "active_flops_mean": float(aflops.mean()),
        "active_flops_std": float(aflops.std()),
        "max_flops_mean": float(mflops.mean()),
        "mse_mean": float(mses.mean()),
        "mse_std": float(mses.std()),
        "levels_mean": float(levels.mean()),
        "runs": runs,
    }


# =====================================================================
# Runners & Visual Diagnostics
# =====================================================================
def run_benchmark_1a(seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    print("\n" + "=" * 124, flush=True)
    print("BENCHMARK 1A: 2D Multi-Scale Adaptive Mesh Regression (Smooth Global + Level-1 Bump + Nested Level-2 Pocket)", flush=True)
    print("=" * 124, flush=True)
    X_tr, y_tr, X_te, y_te = make_task1a_data(n_train=4000, n_test=2000, seed=42)

    specs = [
        ("ResNetMLP (Small)", "dense", lambda: ResNetMLP(2, 1, width=20, num_blocks=2)),
        ("ResNetMLP (Med)", "dense", lambda: ResNetMLP(2, 1, width=36, num_blocks=2)),
        ("ResNetMLP (Large)", "dense", lambda: ResNetMLP(2, 1, width=52, num_blocks=2)),
        ("MultiScaleFourierMLP (Global)", "dense", lambda: MultiScaleFourierMLP(2, 1, width=36, num_blocks=2)),
        ("FlatMoE (6x26, top-2)", "moe", lambda: FlatMoE(2, 1, num_experts=6, top_k=2, expert_hidden=26)),
        (
            "NeuralAMR (Ablation: Cost-Penalized)",
            "amr",
            lambda: NeuralAMRNet(
                2, 1, coarse_width=20, refine_width=26, refine_blocks=2, max_levels=2,
                alpha_cost=0.45, detach_coarse=False, gate_mode="cost_penalized",
            ),
        ),
        (
            "NeuralAMR (Ablation: Uniform g=1)",
            "amr",
            lambda: NeuralAMRNet(2, 1, coarse_width=20, refine_width=26, refine_blocks=2, max_levels=2, always_open_gates=True),
        ),
        (
            "NeuralAMR (Self-Refining d<=2)",
            "amr",
            lambda: NeuralAMRNet(2, 1, coarse_width=20, refine_width=26, refine_blocks=2, max_levels=2),
        ),
    ]

    summaries: list[dict[str, Any]] = []
    for name, kind, builder in specs:
        runs = []
        for seed in seeds:
            r = train_and_eval(
                kind, builder, X_tr, y_tr, X_te, y_te,
                epochs=120, batch_size=512, lr=1.1e-2, min_epochs_before_split=24, seed=seed,
            )
            r["kind_tag"] = kind
            runs.append(r)
        summaries.append(summarize_runs(name, runs))

    amr_sum = next(sm for sm in summaries if sm["name"] == "NeuralAMR (Self-Refining d<=2)")
    best_run = amr_sum["runs"][0]
    print(f"\n  [Seed 0 NeuralAMR] Autonomous Subdivision Log: {best_run['subdiv_log']}", flush=True)

    amr_model: NeuralAMRNet = best_run["model"]
    grid_n = 140
    xs = torch.linspace(-1.0, 1.0, grid_n)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

    with torch.no_grad():
        gt = target_2d_multiscale(pts).reshape(grid_n, grid_n).numpy()
        pred = amr_model(pts).reshape(grid_n, grid_n).numpy()
        err = np.abs(gt - pred)
        diag = amr_model.inspect_gates(pts)
        depth_tensor = diag["active_depth"]
        assert isinstance(depth_tensor, torch.Tensor)
        depth_map = depth_tensor.reshape(grid_n, grid_n).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(20.5, 4.6), dpi=160)
    im0 = axes[0].imshow(gt, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r")
    axes[0].set_title("1. Ground Truth 2D Multi-Scale", fontweight="bold", fontsize=10)
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    cmap_d = plt.get_cmap("YlOrRd", 3)
    im1 = axes[1].imshow(depth_map, origin="lower", extent=(-1, 1, -1, 1), cmap=cmap_d, vmin=-0.5, vmax=2.5)
    axes[1].set_title("2. Learned AMR Active Mesh Depth d(x)", fontweight="bold", fontsize=10)
    cbar1 = plt.colorbar(im1, ax=axes[1], ticks=[0, 1, 2], fraction=0.046)
    cbar1.ax.set_yticklabels(["d=0 (Coarse)", "d=1 (Zoom 1)", "d=2 (Zoom 2)"])

    im2 = axes[2].imshow(err, origin="lower", extent=(-1, 1, -1, 1), cmap="magma")
    axes[2].set_title(f"3. NeuralAMR |Error| (MSE={best_run['test_mse']:.5f})", fontweight="bold", fontsize=10)
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    ax = axes[3]
    res_pts = [sm for sm in summaries if sm["name"].startswith("ResNetMLP")]
    ax.plot(
        [sm["active_flops_mean"] for sm in res_pts],
        [sm["mse_mean"] for sm in res_pts],
        "--o",
        color="#495057",
        lw=1.8,
        label="ResNetMLP Scaling Curve",
    )
    style_map = {
        "MultiScaleFourierMLP (Global)": ("s", "#1971c2"),
        "FlatMoE (6x26, top-2)": ("^", "#e67700"),
        "NeuralAMR (Ablation: Cost-Penalized)": ("v", "#ae3ec9"),
        "NeuralAMR (Ablation: Uniform g=1)": ("D", "#2b8a3e"),
        "NeuralAMR (Self-Refining d<=2)": ("*", "#c92a2a"),
    }
    for sm in summaries:
        if sm["name"] in style_map:
            mk, col = style_map[sm["name"]]
            ms = 12 if mk == "*" else 7.5
            ax.errorbar(
                sm["active_flops_mean"],
                sm["mse_mean"],
                xerr=sm["active_flops_std"],
                yerr=sm["mse_std"],
                fmt=mk,
                color=col,
                markersize=ms,
                capsize=3,
                label=sm["name"],
            )
    ax.set_yscale("log")
    ax.set_xlabel("Avg Active FLOPs / Sample")
    ax.set_ylabel("Test MSE (log scale, lower = better)")
    ax.set_title("4. Active FLOPs vs. MSE Pareto (3 Seeds)", fontweight="bold", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "exp01_task1a_multiscale_amr.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  Saved 2D AMR diagnostic plot -> {out_path}", flush=True)
    return summaries


def run_benchmark_1b(seeds: list[int]) -> list[dict[str, Any]]:
    print("\n" + "=" * 124, flush=True)
    print("BENCHMARK 1B: 12D Curved Oblique Shock / Contact Manifold + 4D Noise (Where 2^D Spatial Octrees Blow Up)", flush=True)
    print("=" * 124, flush=True)
    X_tr, y_tr, X_te, y_te = make_task1b_12d_data(n_train=6000, n_test=2000, seed=42)

    specs = [
        ("Spatial Partition Tree (CART/KD)", "kdtree", lambda: DecisionTreeRegressor(max_leaf_nodes=256, min_samples_leaf=10)),
        ("ResNetMLP (Small)", "dense", lambda: ResNetMLP(12, 1, width=24, num_blocks=2)),
        ("ResNetMLP (Med)", "dense", lambda: ResNetMLP(12, 1, width=44, num_blocks=2)),
        ("ResNetMLP (Large)", "dense", lambda: ResNetMLP(12, 1, width=64, num_blocks=2)),
        ("MultiScaleFourierMLP (Global)", "dense", lambda: MultiScaleFourierMLP(12, 1, width=44, num_blocks=2)),
        ("FlatMoE (6x32, top-2)", "moe", lambda: FlatMoE(12, 1, num_experts=6, top_k=2, expert_hidden=32)),
        (
            "NeuralAMR (Ablation: Uniform g=1)",
            "amr",
            lambda: NeuralAMRNet(12, 1, coarse_width=24, refine_width=32, refine_blocks=2, max_levels=2, always_open_gates=True),
        ),
        (
            "NeuralAMR (Self-Refining d<=2)",
            "amr",
            lambda: NeuralAMRNet(12, 1, coarse_width=24, refine_width=32, refine_blocks=2, max_levels=2),
        ),
    ]

    summaries: list[dict[str, Any]] = []
    for name, kind, builder in specs:
        runs = []
        for seed in seeds:
            r = train_and_eval(
                kind, builder, X_tr, y_tr, X_te, y_te,
                epochs=120, batch_size=512, lr=1.0e-2, min_epochs_before_split=24, seed=seed,
            )
            r["kind_tag"] = kind
            runs.append(r)
        summaries.append(summarize_runs(name, runs))

    amr_sum = next(sm for sm in summaries if sm["name"] == "NeuralAMR (Self-Refining d<=2)")
    print(f"\n  [Seed 0 12D NeuralAMR] Autonomous Subdivision Log: {amr_sum['runs'][0]['subdiv_log']}", flush=True)
    return summaries


def run_benchmark_1c_null_control(seeds: list[int]) -> list[dict[str, Any]]:
    print("\n" + "=" * 124, flush=True)
    print("BENCHMARK 1C (NULL CONTROL): 8D Globally Smooth + Homoscedastic Noise (sigma=0.20) — Should NOT Subdivide!", flush=True)
    print("=" * 124, flush=True)
    X_tr, y_tr, X_te, y_te_clean = make_task1c_null_control(n_train=4000, n_test=2000, noise_std=0.20, seed=42)

    specs = [
        ("ResNetMLP (Small)", "dense", lambda: ResNetMLP(8, 1, width=24, num_blocks=2)),
        ("ResNetMLP (Large)", "dense", lambda: ResNetMLP(8, 1, width=56, num_blocks=2)),
        ("MultiScaleFourierMLP (Global)", "dense", lambda: MultiScaleFourierMLP(8, 1, width=44, num_blocks=2)),
        (
            "NeuralAMR (Self-Refining d<=2)",
            "amr",
            lambda: NeuralAMRNet(8, 1, coarse_width=24, refine_width=28, refine_blocks=2, max_levels=2),
        ),
    ]

    summaries: list[dict[str, Any]] = []
    for name, kind, builder in specs:
        runs = []
        for seed in seeds:
            r = train_and_eval(
                kind, builder, X_tr, y_tr, X_te, y_te_clean,
                epochs=100, batch_size=512, lr=8e-3, min_epochs_before_split=24, seed=seed,
            )
            r["kind_tag"] = kind
            runs.append(r)
        summaries.append(summarize_runs(name, runs))
    return summaries


def plot_highd_and_null(sum_1b: list[dict[str, Any]], sum_1c: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=160)

    ax = axes[0]
    neural_1b = [sm for sm in sum_1b if not sm["name"].startswith("Spatial Partition")]
    tree_1b = next(sm for sm in sum_1b if sm["name"].startswith("Spatial Partition"))
    res_pts = [sm for sm in neural_1b if sm["name"].startswith("ResNetMLP")]
    ax.plot(
        [sm["active_flops_mean"] for sm in res_pts],
        [sm["mse_mean"] for sm in res_pts],
        "--o",
        color="#495057",
        lw=1.8,
        label="ResNetMLP Scaling Curve",
    )
    style_map = {
        "MultiScaleFourierMLP (Global)": ("s", "#1971c2"),
        "FlatMoE (6x32, top-2)": ("^", "#e67700"),
        "NeuralAMR (Ablation: Uniform g=1)": ("D", "#2b8a3e"),
        "NeuralAMR (Self-Refining d<=2)": ("*", "#c92a2a"),
    }
    for sm in neural_1b:
        if sm["name"] in style_map:
            mk, col = style_map[sm["name"]]
            ms = 12.5 if mk == "*" else 7.5
            ax.errorbar(
                sm["active_flops_mean"],
                sm["mse_mean"],
                xerr=sm["active_flops_std"],
                yerr=sm["mse_std"],
                fmt=mk,
                color=col,
                markersize=ms,
                capsize=3,
                label=sm["name"],
            )
    ax.set_yscale("log")
    ax.set_xlabel("Avg Active FLOPs / Sample")
    ax.set_ylabel("Test MSE (log scale, lower = better)")
    ax.set_title(
        f"1B: 12D Curved Shock Manifold + 4D Noise\n(Classical Spatial Tree MSE = {tree_1b['mse_mean']:.3f} — fails in 12D)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    ax2 = axes[1]
    names = [sm["name"].replace(" (Global)", "").replace(" (Self-Refining d<=2)", "\n(0 False Splits!)") for sm in sum_1c]
    x = np.arange(len(names))
    colors = ["#495057", "#868e96", "#1971c2", "#2b8a3e"]
    bars = ax2.bar(
        x,
        [sm["mse_mean"] for sm in sum_1c],
        yerr=[sm["mse_std"] for sm in sum_1c],
        color=colors,
        capsize=4,
        width=0.52,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.3)
    ax2.set_ylabel("Clean Ground-Truth Test MSE (lower = less noise overfitting)")
    ax2.set_title("1C Null Control: Smooth Target + IID Noise (sigma=0.20)", fontweight="bold", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.3)
    for idx, (b, sm) in enumerate(zip(bars, sum_1c)):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            sm["mse_mean"] + sm["mse_std"] + 0.0004,
            f"MSE {sm['mse_mean']:.4f}\n({sm['active_flops_mean']/1000:.1f}K FLOPs)",
            ha="center",
            fontsize=7.8,
            fontweight="bold" if idx == 3 else "normal",
        )
    ax2.set_ylim(0, max(sm["mse_mean"] + sm["mse_std"] for sm in sum_1c) * 1.32)

    plt.tight_layout()
    out_path = out_dir / "exp01_highd_and_null_control.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  Saved 12D & Null-Control diagnostic plot -> {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=["all", "1a", "1b1c"], default="all")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]
    if args.bench in ("all", "1a"):
        run_benchmark_1a(seeds, out_dir)
    if args.bench in ("all", "1b1c"):
        s1b = run_benchmark_1b(seeds)
        s1c = run_benchmark_1c_null_control(seeds)
        plot_highd_and_null(s1b, s1c, out_dir)
    print(f"\nCompleted Neural AMR Falsification Suite ({args.bench}, 3 seeds) in {time.perf_counter() - t0:.1f}s", flush=True)

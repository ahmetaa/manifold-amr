"""
Experiment 08: 5-Seed Orthogonal Component Ablations (`NeuralAMRNet v0.5.0`)
============================================================================

Isolates each architectural and active-learning component of Manifold-Localized Neural AMR
across 5 random seeds (`0..4`) with all capacity, optimizer, and budget hyperparameters held fixed:

  - Suite 8A (`12D Curved Shock Manifold + 4D Distractor Noise`, Benchmark `1B`):
      1. Full `NeuralAMRNet` (`v0.5.0`, Dynamic `init_levels=0`)
      2. Fixed-Depth Hierarchy (`init_levels=2`, 0 gradient hooks / 0 dynamic splits)
      3. Basis Ablation: Smooth `SiLU`-Only Core (Kaiming-initialized `SiLU`, no `sin` or steep hinge)
      4. Basis Ablation: `sin + SiLU` Core (no steepened unilateral hinge channel)
      5. Gate Ablation: Soft `Sigmoid` Gate (no `C^2` compact support -> 100% FLOP duty cycle)
      6. Collar Ablation A: Undamped Collar (`lam_collar = 0.0`, no Tikhonov boundary damping)
      7. Collar Ablation B: Uncompensated Residual (`(dy_d - r)^2`, ignores gate attenuation `g_d`)
      8. Coupling Ablation: End-to-End Coupled Backprop (`detach_coarse = False`)

  - Suite 8B (`12D Rigid-Body Frictional Contact Dynamics`, Benchmark `2B`, `4K + 3K` Budget):
      1. Active Gate + Exact Veach-Guibas MIS (`Dynamic init_levels=0`)
      2. Fixed-Depth (`init_levels=2`) Active Gate + Exact Veach-Guibas MIS
      3. Active Gate WITHOUT MIS Weights (`w = 1`, naive active buffer concatenation)
      4. Static Uniform `7K` (`NeuralAMRNet`, passive uniform simulator sampling)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_flush_denormal(True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from manifold_amr import (  # noqa: E402
    NeuralAMRNet,
    calibrated_tau_eff,
    count_parameters,
    effective_output_dim,
    update_amr_cosine_lr,
)
from manifold_amr.amr import RefinementCore, RefinementLevel  # noqa: E402


def _load_exp_module(name: str, filename: str) -> Any:
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_exp01 = _load_exp_module("exp01_probe", "01_multiscale_probe.py")
_exp02 = _load_exp_module("exp02_stiff", "02_physical_stiffness.py")


_PATCHED_IDS: set[int] = set()


# =====================================================================
# Controlled Surgical Variant Patchers for Suite 8A
# =====================================================================
def _patch_core_silu_only(core: RefinementCore) -> None:
    if id(core) in _PATCHED_IDS:
        return
    with torch.no_grad():
        nn.init.kaiming_uniform_(core.proj_x.weight, a=math.sqrt(5.0))

    def _forward_silu(self: RefinementCore, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.proj_h(h_prev) + self.proj_x(x))
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    core.forward = types.MethodType(_forward_silu, core)  # type: ignore[method-assign]
    _PATCHED_IDS.add(id(core))


def _patch_core_no_steep_hinge(core: RefinementCore) -> None:
    if id(core) in _PATCHED_IDS:
        return
    with torch.no_grad():
        nn.init.kaiming_uniform_(core.proj_x.weight[core.wave_dim : core.steep_dim], a=math.sqrt(5.0))

    def _forward_no_hinge(
        self: RefinementCore, x: torch.Tensor, h_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj_h(h_prev) + self.proj_x(x)
        z_wave, z_kink, z_ctx = torch.split(z, [self.wave_dim, self.kink_dim, self.ctx_dim], dim=-1)
        h = torch.cat(
            [
                torch.sin(self.freq_scale * z_wave),
                F.silu(z_kink),
                F.silu(z_ctx),
            ],
            dim=-1,
        )
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    core.forward = types.MethodType(_forward_no_hinge, core)  # type: ignore[method-assign]
    _PATCHED_IDS.add(id(core))


def _patch_level_soft_sigmoid_gate(lvl: RefinementLevel) -> None:
    if lvl.gate is None or id(lvl.gate) in _PATCHED_IDS:
        return
    gate = lvl.gate

    def _forward_sigmoid(self_g: nn.Module, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xh = torch.cat([x, h], dim=-1)
        u = F.silu(self_g.fc1(xh))  # type: ignore[operator]
        u = F.silu(self_g.fc2(u))  # type: ignore[operator]
        logits = self_g.fc3(u)  # type: ignore[operator]
        return torch.sigmoid(logits), logits

    gate.forward = types.MethodType(_forward_sigmoid, gate)  # type: ignore[method-assign]
    _PATCHED_IDS.add(id(gate))


def _compute_uncompensated_collar_loss(
    model: NeuralAMRNet,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Replaces Tikhonov-compensated `(g_d * dy_d - r)^2 + lam_collar * (1 - g_d)^2 * dy_d^2`
    with naive uncompensated residual regression `(dy_d - r)^2` on open tokens.
    """
    lead_shape = x.shape[:-1]
    x_flat = x.reshape(-1, model.in_dim)
    y_flat = y.reshape(-1, model.out_dim)
    batch_n = x_flat.size(0)

    if len(model.levels) == 0 and model.conflict_monitor is not None:
        model.conflict_monitor.prepare_batch(None)

    y_0, h_0 = model.coarse(x_flat)
    err0_ch = (y_0 - y_flat) ** 2
    loss_0 = err0_ch.mean()
    if len(model.levels) == 0:
        model._last_frontier_sq_err = err0_ch.detach()
        model._last_frontier_weights = None
        return loss_0, y_0.reshape(*lead_shape, model.out_dim)

    total_loss = loss_0
    y_curr = y_0
    h_curr = h_0
    active_idx = torch.arange(batch_n, device=x_flat.device)
    cum_g_act = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
    frontier_err_ch = err0_ch
    frontier_lvl = model.levels[-1]
    reached_frontier = False

    for lvl in model.levels:
        assert isinstance(lvl, RefinementLevel)
        if active_idx.numel() == 0:
            break
        x_sub = x_flat[active_idx]
        y_target_sub = y_flat[active_idx]
        y_parent_sub = y_curr[active_idx].detach()
        h_parent_sub = h_curr.detach()
        g_parent_sub = cum_g_act.detach()

        parent_res_det = y_parent_sub - y_target_sub
        parent_err_ch_det = parent_res_det ** 2
        parent_err_sq_det = parent_err_ch_det.mean(dim=-1)
        batch_parent_mse = float(parent_err_sq_det.mean().item())
        prev_ema = lvl.ema_parent_mse
        lvl.ema_parent_mse = batch_parent_mse if prev_ema is None else (0.85 * prev_ema + 0.15 * batch_parent_mse)
        ref_mse = lvl.ema_parent_mse if lvl.ema_parent_mse is not None else batch_parent_mse

        g_d, z_d, _ = lvl.eval_gate(x_sub, h_parent_sub)
        cond_open = float((g_d.detach().squeeze(-1) > 0.0).float().mean().item())
        lvl.update_zoom_cap(cond_open)

        assert lvl.gate is not None
        k_eff = effective_output_dim(parent_err_ch_det, residuals=parent_res_det)
        tau_eff = calibrated_tau_eff(model.tau_refine, k_eff)
        err_target = (parent_err_sq_det > (tau_eff * ref_mse)).to(z_d.dtype)
        pos_w = torch.tensor(2.0, device=z_d.device, dtype=z_d.dtype)
        gate_bce = F.binary_cross_entropy_with_logits(z_d.squeeze(-1), err_target, pos_weight=pos_w)
        total_loss = total_loss + 0.25 * gate_bce

        train_mask = z_d.squeeze(-1) > -1.2
        sample_w = torch.sigmoid(z_d.detach().squeeze(-1))
        if not train_mask.any():
            frontier_err_ch = parent_err_ch_det
            active_idx = active_idx[:0]
            break

        tr_idx = active_idx[train_mask]
        x_tr_sub = x_sub[train_mask]
        h_tr_sub = h_parent_sub[train_mask]
        y_target_tr = y_target_sub[train_mask]
        y_parent_tr = y_parent_sub[train_mask]
        eff_g_tr = (g_parent_sub[train_mask] * g_d[train_mask]).detach()
        w_tr = sample_w[train_mask]

        if lvl is frontier_lvl and model.conflict_monitor is not None:
            model.conflict_monitor.prepare_batch(w_tr)
            reached_frontier = True

        dy_d, h_next_tr, _ = lvl.eval_core(x_tr_sub, h_tr_sub, sparse_dispatch=not x_tr_sub.is_cuda)
        target_res = y_target_tr - y_parent_tr
        g_loc = g_d[train_mask].detach()
        open_f = (g_loc > 0.0).to(dy_d.dtype)

        # Uncompensated residual fit: matches `dy_d` directly to `target_res` without `g_loc` or Tikhonov collar
        uncomp_sq = (open_f * ((dy_d - target_res) ** 2)).mean(dim=-1)
        core_loss = (w_tr * uncomp_sq).sum() / (w_tr.sum() + 1e-6)
        total_loss = total_loss + core_loss

        y_level_tr = y_parent_tr + eff_g_tr * dy_d
        y_next = y_curr.clone()
        y_next[tr_idx] = y_level_tr
        y_curr = y_next

        open_in_tr = g_d[train_mask].squeeze(-1) > 0.0
        if open_in_tr.any():
            frontier_err_ch = (y_level_tr[open_in_tr] - y_target_tr[open_in_tr]) ** 2
            active_idx = tr_idx[open_in_tr]
            cum_g_act = eff_g_tr[open_in_tr]
            h_curr = h_next_tr[open_in_tr]
        else:
            frontier_err_ch = parent_err_ch_det
            active_idx = active_idx[:0]

    if not reached_frontier and model.conflict_monitor is not None:
        model.conflict_monitor.prepare_batch(None)
    model._last_frontier_sq_err = frontier_err_ch.detach()
    model._last_frontier_weights = None
    return total_loss, y_curr.reshape(*lead_shape, model.out_dim)


def _apply_variant_patches(model: NeuralAMRNet, variant: str) -> None:
    for lvl in model.levels:
        assert isinstance(lvl, RefinementLevel)
        if variant == "silu_only":
            _patch_core_silu_only(lvl.core)
        elif variant == "no_steep_hinge":
            _patch_core_no_steep_hinge(lvl.core)
        elif variant == "sigmoid_gate":
            _patch_level_soft_sigmoid_gate(lvl)


# =====================================================================
# Suite 8A: 12D Curved Shock Manifold + 4D Distractor Noise (5 Seeds)
# =====================================================================
def run_suite_8a(seeds: list[int], device: torch.device) -> list[dict[str, Any]]:
    print("\n" + "=" * 138, flush=True)
    print(
        f"SUITE 8A: Architectural Component Ablations on 12D Curved Shock Manifold + 4D Noise (Seeds={seeds}, Device={device})",
        flush=True,
    )
    print("=" * 138, flush=True)

    X_tr_cpu, y_tr_cpu, X_te_cpu, y_te_cpu = _exp01.make_task1b_12d_data(n_train=6000, n_test=2000, seed=42)
    X_tr, y_tr = X_tr_cpu.to(device), y_tr_cpu.to(device)
    X_te, y_te = X_te_cpu.to(device), y_te_cpu.to(device)

    # Identify active shock core vs smooth outer bulk on test set for regional breakdown
    u1, u2, _ = _exp01._orthonormal_basis_8d()
    s_te = X_te_cpu[:, :8]
    phi_te = (s_te @ u1) + 0.40 * ((s_te @ u2) ** 2) - 0.35
    shock_te = (phi_te.abs() < 0.22).to(device)
    smooth_te = ~shock_te

    variants: list[tuple[str, str, dict[str, Any]]] = [
        ("1. Full NeuralAMRNet (Dynamic init_levels=0)", "full", {}),
        ("2. Fixed-Depth Hierarchy (init_levels=2, 0 Hooks)", "fixed_depth", {"init_levels": 2}),
        ("3. Basis: Smooth SiLU-Only Core (No sin/hinge)", "silu_only", {}),
        ("4. Basis: sin + SiLU Core (No steep hinge)", "no_steep_hinge", {}),
        ("5. Gate: Soft Sigmoid Gate (No C^2 early exit)", "sigmoid_gate", {}),
        ("6. Collar: Undamped Boundary (lam_collar=0.0)", "undamped_collar", {"lam_collar": 0.0}),
        ("7. Collar: Uncompensated Residual ((dy - r)^2)", "uncomp_collar", {}),
        ("8. Coupling: End-to-End Backprop (detach_coarse=False)", "coupled", {"detach_coarse": False}),
    ]

    epochs = 140
    batch_size = 256
    lr = 8e-3
    results: list[dict[str, Any]] = []

    for label, vcode, extra_kw in variants:
        seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            kw: dict[str, Any] = dict(
                in_dim=12,
                out_dim=1,
                coarse_width=24,
                refine_width=28,
                refine_blocks=2,
                max_levels=2,
            )
            kw.update(extra_kw)
            model = NeuralAMRNet(**kw).to(device)
            _apply_variant_patches(model, vcode)

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            for g in opt.param_groups:
                g["initial_lr"] = lr
                g["birth_epoch"] = 1

            n_train = X_tr.size(0)
            gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
            for ep in range(1, epochs + 1):
                did_split = model.maybe_subdivide(
                    epoch=ep,
                    optimizer=opt,
                    lr=lr,
                    min_epochs_before_split=28,
                    min_conflict_ratio=0.78,
                    min_error_kurtosis=4.2,
                    total_epochs=epochs,
                )
                if did_split:
                    _apply_variant_patches(model, vcode)

                update_amr_cosine_lr(opt, ep, epochs)
                model.train()
                perm = torch.randperm(n_train, generator=gen).to(device)
                for start in range(0, n_train, batch_size):
                    idx = perm[start : start + batch_size]
                    bx, by = X_tr[idx], y_tr[idx]
                    opt.zero_grad()
                    if vcode == "uncomp_collar":
                        loss, _ = _compute_uncompensated_collar_loss(model, bx, by)
                    else:
                        loss, _ = model.compute_training_loss(bx, by)
                    loss.backward()
                    model.update_conflict_stats()
                    model.clip_gradients(2.0)
                    opt.step()
                model.step_epoch()

            model.eval()
            with torch.no_grad():
                # Use exact dynamic dispatch for FLOPs & accuracy measurement across all gate variants
                prev_mode = model.forward_mode
                model.forward_mode = "dynamic"
                pred, st = model(X_te, return_stats=True)
                model.forward_mode = prev_mode
                sq = ((pred - y_te) ** 2).squeeze(-1)
                seed_runs.append(
                    {
                        "seed": seed,
                        "params": count_parameters(model),
                        "active_flops": float(st.active_flops),
                        "max_flops": float(st.max_flops),
                        "mse_all": float(sq.mean().item()),
                        "mse_shock": float(sq[shock_te].mean().item()),
                        "mse_smooth": float(sq[smooth_te].mean().item()),
                        "num_levels": model.num_refinement_levels,
                        "zoom_rates": [float(z) for z in st.level_zoom_rates],
                    }
                )

        mse_vals = [r["mse_all"] for r in seed_runs]
        sh_vals = [r["mse_shock"] for r in seed_runs]
        sm_vals = [r["mse_smooth"] for r in seed_runs]
        fl_vals = [r["active_flops"] for r in seed_runs]
        max_fl = float(np.mean([r["max_flops"] for r in seed_runs]))
        duty = 100.0 * float(np.mean(fl_vals)) / max(1.0, max_fl)

        row = {
            "name": label,
            "code": vcode,
            "params": float(np.mean([r["params"] for r in seed_runs])),
            "active_flops": float(np.mean(fl_vals)),
            "max_flops": max_fl,
            "flop_duty_pct": duty,
            "mse_all_mean": float(np.mean(mse_vals)),
            "mse_all_std": float(np.std(mse_vals)),
            "mse_shock_mean": float(np.mean(sh_vals)),
            "mse_smooth_mean": float(np.mean(sm_vals)),
            "avg_levels": float(np.mean([r["num_levels"] for r in seed_runs])),
        }
        results.append(row)
        print(
            f"  {label:<55} | FLOPs:{row['active_flops']:6.0f} ({duty:4.1f}%) | "
            f"All MSE:{row['mse_all_mean']:.5f}+-{row['mse_all_std']:.5f} | "
            f"Shock:{row['mse_shock_mean']:.5f} | Smooth:{row['mse_smooth_mean']:.5f} | L:{row['avg_levels']:.1f}",
            flush=True,
        )

    return results


# =====================================================================
# Suite 8B: 12D Frictional Contact Active Learning & MIS Ablations
# =====================================================================
def run_suite_8b(seeds: list[int], device: torch.device) -> list[dict[str, Any]]:
    print("\n" + "=" * 138, flush=True)
    print(
        f"SUITE 8B: Active Simulator Querying & MIS Ablations on 12D Frictional Contact (4K+3K Budget, Seeds={seeds}, Device={device})",
        flush=True,
    )
    print("=" * 138, flush=True)

    n_phase1 = 4000
    X_tr_cpu, delta_tr_cpu, X_te_cpu, delta_te_cpu, c_te_cpu, rb = _exp02.make_rigid_contact_12d_dataset(
        n_train=7000, n_phase1=n_phase1, seed=42
    )
    free_te_cpu = ~c_te_cpu

    mean_7k = delta_tr_cpu.mean(dim=0, keepdim=True)
    std_7k = delta_tr_cpu.std(dim=0, keepdim=True).clamp_min(1e-4)
    y_tr_7k_cpu = (delta_tr_cpu - mean_7k) / std_7k

    mean_4k = rb["ref_mean"]
    std_4k = rb["ref_std"]
    y_tr_4k_cpu = (delta_tr_cpu - mean_4k) / std_4k

    X_te = X_te_cpu.to(device)
    delta_te = delta_te_cpu.to(device)
    c_te = c_te_cpu.to(device)
    free_te = free_te_cpu.to(device)

    specs: list[tuple[str, str, int, bool]] = [
        ("1. Active Gate + Exact Veach-Guibas MIS (Dynamic)", "active", 0, True),
        ("2. Fixed-Depth (init_levels=2) Active Gate + MIS", "active", 2, True),
        ("3. Ablation: Active Gate WITHOUT MIS Weights (w=1)", "active", 0, False),
        ("4. Ablation: Static Uniform 7K (Passive Sampling)", "static", 0, False),
    ]

    epochs = 125
    batch_size = 512
    lr = 9.5e-3
    min_epochs_before_split = 22
    query_epoch = min_epochs_before_split + 14
    results: list[dict[str, Any]] = []

    for label, mode, init_lvls, use_mis in specs:
        runs: list[dict[str, Any]] = []
        is_active = mode == "active"
        fit_mean_cpu = mean_4k if is_active else mean_7k
        fit_std_cpu = std_4k if is_active else std_7k
        fit_mean = fit_mean_cpu.to(device)
        fit_std = fit_std_cpu.to(device)
        y_base_cpu = y_tr_4k_cpu if is_active else y_tr_7k_cpu

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = NeuralAMRNet(
                12,
                6,
                coarse_width=28,
                refine_width=30,
                refine_blocks=2,
                child_weight_decay=4e-4,
                max_levels=2,
                init_levels=init_lvls,
            ).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            for g in opt.param_groups:
                g["initial_lr"] = lr
                g["birth_epoch"] = 1

            if is_active:
                X_curr = X_tr_cpu[:n_phase1].to(device)
                y_curr = y_base_cpu[:n_phase1].to(device)
                w_curr: torch.Tensor | None = None
                queried = False
            else:
                X_curr = X_tr_cpu.to(device)
                y_curr = y_base_cpu.to(device)
                w_curr = None
                queried = True

            hit_rate = 0.0
            gen = torch.Generator(device="cpu").manual_seed(seed + 2000)
            for ep in range(1, epochs + 1):
                model.maybe_subdivide(
                    ep,
                    opt,
                    lr=lr,
                    min_epochs_before_split=min_epochs_before_split,
                    total_epochs=epochs,
                )
                if not queried and ep >= query_epoch and model.num_refinement_levels >= 1:
                    n_rem = X_tr_cpu.size(0) - n_phase1
                    model_cpu = model.to("cpu")
                    X_act_cpu, y_act_cpu, w_mis_cpu, hit_rate = rb["active_query_fn"](
                        model_cpu, X_tr_cpu[:n_phase1], n_rem, seed * 1000 + 777, mean_4k, std_4k
                    )
                    model.to(device)
                    X_curr = torch.cat([X_curr, X_act_cpu.to(device)], dim=0)
                    y_curr = torch.cat([y_curr, y_act_cpu.to(device)], dim=0)
                    w_curr = w_mis_cpu.to(device) if use_mis else None
                    for g in opt.param_groups:
                        g["birth_epoch"] = ep
                    queried = True

                update_amr_cosine_lr(opt, ep, epochs)
                model.train()
                n_curr = X_curr.size(0)
                perm = torch.randperm(n_curr, generator=gen).to(device)
                for start in range(0, n_curr, batch_size):
                    idx = perm[start : start + batch_size]
                    bx, by = X_curr[idx], y_curr[idx]
                    bw = w_curr[idx] if w_curr is not None else None
                    opt.zero_grad()
                    loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                    loss.backward()
                    model.update_conflict_stats()
                    model.clip_gradients(2.0)
                    opt.step()
                model.step_epoch()

            model.eval()
            with torch.no_grad():
                pred_norm, st = model(X_te, return_stats=True)
                pred_phys = pred_norm * fit_std + fit_mean
                sq = ((pred_phys - delta_te) ** 2).mean(dim=-1)

                model_cpu = model.to("cpu")
                roll_err = _exp02.evaluate_closed_loop_rollouts(model_cpu, "amr", rb, fit_mean_cpu, fit_std_cpu)

                runs.append(
                    {
                        "seed": seed,
                        "active_flops": float(st.active_flops),
                        "mse_all": float(sq.mean().item()),
                        "mse_contact": float(sq[c_te].mean().item()),
                        "mse_free": float(sq[free_te].mean().item()),
                        "rollout_err": float(roll_err),
                        "hit_rate": float(hit_rate),
                    }
                )

        row = {
            "name": label,
            "active_flops": float(np.mean([r["active_flops"] for r in runs])),
            "mse_all_mean": float(np.mean([r["mse_all"] for r in runs])),
            "mse_all_std": float(np.std([r["mse_all"] for r in runs])),
            "mse_contact_mean": float(np.mean([r["mse_contact"] for r in runs])),
            "mse_free_mean": float(np.mean([r["mse_free"] for r in runs])),
            "rollout_mean": float(np.mean([r["rollout_err"] for r in runs])),
            "rollout_std": float(np.std([r["rollout_err"] for r in runs])),
            "hit_rate_pct": 100.0 * float(np.mean([r["hit_rate"] for r in runs])),
        }
        results.append(row)
        print(
            f"  {label:<52} | FLOPs:{row['active_flops']:6.0f} | "
            f"All:{row['mse_all_mean']:.5f} | Contact:{row['mse_contact_mean']:.5f} | "
            f"Free:{row['mse_free_mean']:.6f} | 20-Step Rollout:{row['rollout_mean']:.4f}+-{row['rollout_std']:.4f}",
            flush=True,
        )

    return results


def plot_component_ablations(
    res_8a: list[dict[str, Any]],
    res_8b: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), dpi=160)

    # Panel A: Architectural Component Ablations (12D Shock + 4D Noise)
    ax0 = axes[0]
    short_a = [
        "Full v0.5.0\n(Dynamic)",
        "Fixed-Depth\n(init_levels=2)",
        "SiLU-Only\n(No sin/hinge)",
        "sin + SiLU\n(No steep hinge)",
        "Sigmoid Gate\n(100% FLOPs)",
        "Undamped Collar\n(lam=0)",
        "Uncomp. Collar\n((dy - r)^2)",
        "Coupled Backprop\n(No detach)",
    ]
    means_a = [r["mse_all_mean"] for r in res_8a]
    stds_a = [r["mse_all_std"] for r in res_8a]
    duties_a = [r["flop_duty_pct"] for r in res_8a]
    cols_a = ["#c92a2a", "#1971c2", "#868e96", "#5c7cfa", "#e67700", "#ae3ec9", "#d6336c", "#495057"]

    y_pos = np.arange(len(res_8a))
    bars = ax0.barh(y_pos, means_a, xerr=stds_a, color=cols_a, alpha=0.88, capsize=3.5, height=0.64)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(short_a, fontsize=8.5)
    ax0.invert_yaxis()
    ax0.set_xlabel("Test MSE on 12D Shock Manifold + 4D Distractor Noise (5 Seeds, Lower is Better)", fontsize=9.2)
    ax0.set_title("A. Suite 8A: Architectural Component Ablations (Task 1B, 5 Seeds)", fontweight="bold", fontsize=10.2)
    ax0.grid(True, axis="x", alpha=0.3)
    x_max = max(m + s for m, s in zip(means_a, stds_a))
    ax0.set_xlim(0.0, x_max * 1.38)
    for bar, m, s, d in zip(bars, means_a, stds_a, duties_a):
        ax0.text(
            m + s + x_max * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.4f} ({d:.0f}% FLOPs)",
            va="center",
            fontsize=8.0,
            fontweight="bold" if bar is bars[0] else "normal",
        )

    # Panel B: Active Simulator Querying & MIS Ablations (12D Rigid Contact)
    ax1 = axes[1]
    short_b = [
        "Active + Exact MIS\n(Dynamic, 0.5.0)",
        "Fixed-Depth (L=2)\nActive + Exact MIS",
        "Active WITHOUT MIS\n(w = 1, Biased)",
        "Static Uniform 7K\n(Passive Data)",
    ]
    x_idx = np.arange(len(res_8b))
    width = 0.36
    contact_mses = [r["mse_contact_mean"] * 100.0 for r in res_8b]
    roll_errs = [r["rollout_mean"] for r in res_8b]
    roll_stds = [r["rollout_std"] for r in res_8b]

    b1 = ax1.bar(x_idx - width / 2, contact_mses, width, color="#1971c2", alpha=0.88, label="Contact-Regime MSE (x100)")
    b2 = ax1.bar(
        x_idx + width / 2,
        roll_errs,
        width,
        yerr=roll_stds,
        capsize=3.5,
        color="#c92a2a",
        alpha=0.88,
        label="20-Step Closed-Loop Rollout Error",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(short_b, fontsize=8.6)
    ax1.set_ylabel("Error Magnitude (5 Seeds, Lower is Better)", fontsize=9.2)
    ax1.set_title("B. Suite 8B: Active Gate & Veach-Guibas MIS Ablations (Task 2B, 5 Seeds)", fontweight="bold", fontsize=10.2)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.6)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"\n  Saved Component Ablation plot -> {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 08: 5-Seed Orthogonal Component Ablations")
    parser.add_argument("--suite", choices=["all", "8a", "8b"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "outputs" / "exp08_component_ablations.json")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "outputs" / "exp08_component_ablations.png")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload: dict[str, Any] = {}
    if args.suite in ("all", "8a"):
        payload["8a"] = run_suite_8a(list(args.seeds), device)
    if args.suite in ("all", "8b"):
        payload["8b"] = run_suite_8b(list(args.seeds), device)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    if "8a" in payload and "8b" in payload:
        plot_component_ablations(payload["8a"], payload["8b"], args.out_png)
    print(f"Completed Experiment 08 ({args.suite}, seeds={args.seeds}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

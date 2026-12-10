"""
Experiment 04 (Phase 2): Public Real-World Robotics & MuJoCo MPPI Control Benchmarks
====================================================================================
Evaluates Manifold-Localized Neural AMR (`NeuralAMRNet`) on real hardware contact motion-capture
data and downstream model-based reinforcement learning / MPPI trajectory optimization:

  Benchmark 4A — Real Hardware ContactNets Cube-Tossing Dataset (Pfrommer et al., CoRL 2020):
    Public UPenn DAIR Lab 148 Hz AprilTag/Vicon dataset of 570 physical 10.48 cm cube tosses
    onto a rigid wooden surface (59,383 real transitions; trajectory-level train/val/test split
    with zero toss leakage). Evaluates SE(3) semi-implicit impulse world models under:
      1. 25%-Budget Pool-Based Active Frame Selection (10% Phase-1 uniform + 15% Phase-2 active
         selection with zero impact labels, Phase-1-only normalization, and exact Horvitz-Thompson /
         Veach-Guibas MIS balance-heuristic weights).
      2. 100% Offline Full-Dataset Reference (all 420 training tosses = 43,433 transitions).
    Reports Active FLOPs, unsupervised stiff-impact enrichment, 1-step All / Stiff-Impact / Bulk MSE,
    and full-toss (~105-step) closed-loop rollout metrics from ContactNets (Position Integral % of
    cube width, Rotational Integral Error in degrees, and Ground Penetration Integral %).

  Benchmark 4B — MuJoCo World-Model Learning + MPPI Control (`Hopper-v5` & `HalfCheetah-v5`):
    Strict 15,000 environment-step physics budget (`8,000` uniform/babbling exploration steps +
    `7,000` active gate- or uncertainty-triggered transitions from penetration-free kinematic
    candidates with exact MIS weights). Evaluates all learned world models on:
      1. Held-out locomotion transitions split by physical `mj_contactForce` ground reaction force
         into Stiff Contact Impacts vs. Aerial/Swing frames.
      2. Downstream closed-loop MPPI planning (`B = 512` candidates x `H = 25` horizon steps)
         measuring Episodic Return, plus isolated Real-Time Control Frequency (Hz) on both
         onboard CPU and CUDA GPU.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import torch.nn as nn

from manifold_amr import (
    DeepEnsembleResNet,
    FlatMoE,
    MCDropoutResNetMLP,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    RefinementLevel,
    ResNetMLP,
    count_parameters,
    update_amr_cosine_lr,
)


# =====================================================================
# Shared Exact Veach-Guibas / Horvitz-Thompson MIS Balance Weights
# =====================================================================
def compute_mis_balance_weights(
    unif_in_omega: torch.Tensor,
    act_in_omega: torch.Tensor,
    p_base: float,
    n_open_act: int,
) -> torch.Tensor:
    """
    Exact Multiple Importance Sampling (MIS) / finite-pool Horvitz-Thompson inverse inclusion
    probability weights `w*(x) = p(x) / q_mix(x)` across Phase-1 uniform + Phase-2 active samples.
    """
    n_unif = unif_in_omega.numel()
    n_act = act_in_omega.numel()
    n_tot = float(n_unif + n_act)
    n_short = max(0, n_act - n_open_act)

    p_clamped = min(max(p_base, 1e-3), 1.0 - 1e-3)
    in_om = torch.cat([unif_in_omega.bool(), act_in_omega.bool()], dim=0)

    q_over_p = torch.full((int(n_tot),), n_unif / n_tot, dtype=torch.float32, device=in_om.device)
    if n_open_act > 0:
        q_over_p = q_over_p + (n_open_act / n_tot) * in_om.float() / p_clamped
    if n_short > 0:
        q_over_p = q_over_p + (n_short / n_tot) * (~in_om).float() / (1.0 - p_clamped)

    w = 1.0 / q_over_p.clamp_min(1e-6)
    return w / w.mean().clamp_min(1e-8)


def _predict_with_flops(
    model: nn.Module, X: torch.Tensor
) -> tuple[torch.Tensor, float, float, list[float]]:
    if isinstance(model, NeuralAMRNet):
        pred, st = model(X, return_stats=True)
        return pred, st.active_flops, st.max_flops, st.level_zoom_rates
    if isinstance(model, FlatMoE):
        pred, _ = model(X)
        af = model.active_flops_per_sample()
        return pred, af, af * (model.num_experts / model.top_k), []
    pred = model(X)
    af = float(model.flops_per_sample())  # type: ignore[operator]
    return pred, af, af, []


# =====================================================================
# Benchmark 4A: Real Hardware ContactNets Cube-Tossing Dataset (SE(3))
# =====================================================================
def ensure_contactnets_dataset(repo_root: Path) -> Path:
    """Ensures the public UPenn DAIR Lab ContactNets 570-toss hardware dataset is cached locally."""
    cn_dir = repo_root / "data" / "contact-nets"
    toss_dir = cn_dir / "data" / "tosses_processed"
    param_file = cn_dir / "data" / "params_processed" / "experiment.json"
    if toss_dir.is_dir() and param_file.is_file() and len(list(toss_dir.glob("*.pt"))) >= 570:
        return cn_dir

    print("  [4A] Downloading public UPenn DAIR Lab ContactNets hardware dataset...", flush=True)
    cn_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/DAIRLab/contact-nets.git",
            str(cn_dir),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(cn_dir),
            "sparse-checkout",
            "set",
            "data/tosses_processed",
            "data/params_processed",
        ],
        check=True,
    )
    return cn_dir


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """Maps unit quaternion `(w, x, y, z)` to antipodal-invariant 6D continuous SO(3) representation."""
    qr, qi, qj, qk = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    col1 = torch.cat(
        [1.0 - 2.0 * (qj * qj + qk * qk), 2.0 * (qi * qj + qk * qr), 2.0 * (qi * qk - qj * qr)],
        dim=-1,
    )
    col2 = torch.cat(
        [2.0 * (qi * qj - qk * qr), 1.0 - 2.0 * (qi * qi + qk * qk), 2.0 * (qj * qk + qi * qr)],
        dim=-1,
    )
    return torch.cat([col1, col2], dim=-1)


def encode_cube_state_15d(s13: torch.Tensor) -> torch.Tensor:
    """Encodes 13D `[pos(3), quat_wxyz(4), vel_lin(3), omega_body(3)]` -> 15D smooth representation."""
    return torch.cat([s13[..., 0:3], quat_to_rot6d(s13[..., 3:7]), s13[..., 7:13]], dim=-1)


def step_cube_se3_kinematics(
    s13: torch.Tensor,
    pred_impulse: torch.Tensor,
    dt: float,
    g_val: float,
) -> torch.Tensor:
    """
    Exact ContactNets `DirectResolver` semi-implicit SE(3) step:
      1. `v_{t+1} = v_t + [0, 0, -g * dt, 0, 0, 0] + pred_impulse`
      2. `p_{t+1} = p_t + dt * v_{lin, t+1}`
      3. `q_{t+1} = normalize(q_t + 0.5 * dt * Q(q_t)[:, 1:4] @ omega_{body, t+1})`
    """
    pos = s13[:, 0:3]
    q = s13[:, 3:7]
    vel = s13[:, 7:13]

    v_next = vel.clone()
    v_next[:, 2] = v_next[:, 2] - g_val * dt
    v_next = v_next + pred_impulse

    pos_next = pos + dt * v_next[:, 0:3]

    qr, qi, qj, qk = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    r1 = torch.cat([-qi, -qj, -qk], dim=-1)
    r2 = torch.cat([qr, -qk, qj], dim=-1)
    r3 = torch.cat([qk, qr, -qi], dim=-1)
    r4 = torch.cat([-qj, qi, qr], dim=-1)
    gamma_r = 0.5 * torch.stack([r1, r2, r3, r4], dim=1)  # (N, 4, 3)

    dq = torch.bmm(gamma_r, v_next[:, 3:6].unsqueeze(-1)).squeeze(-1)
    q_next = q + dt * dq
    q_next = q_next / q_next.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([pos_next, q_next, v_next], dim=-1)


def quat_geodesic_angle_rad(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Exact geodesic SO(3) angle in radians matching ContactNets `quaternion.qdiff`."""
    q2_inv = torch.cat([q2[:, 0:1], -q2[:, 1:4]], dim=-1)
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2_inv[:, 0], q2_inv[:, 1], q2_inv[:, 2], q2_inv[:, 3]
    rx = x1 * w2 + w1 * x2 - z1 * y2 + y1 * z2
    ry = y1 * w2 + z1 * x2 + w1 * y2 - x1 * z2
    rz = z1 * w2 - y1 * x2 + x1 * y2 + w1 * z2
    axis_norm = torch.sqrt((rx * rx + ry * ry + rz * rz).clamp(0.0, 1.0 - 1e-7))
    return 2.0 * torch.asin(axis_norm)


def min_cube_vertex_z(s13: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
    """Computes minimum world-frame z coordinate across all 8 cube vertices (`phi(q)` in ContactNets)."""
    pos = s13[:, 0:3]
    q = s13[:, 3:7]
    qw = q[:, 0:1].unsqueeze(1).expand(-1, 8, -1)
    qv = q[:, 1:4].unsqueeze(1).expand(-1, 8, -1)
    v = vertices.unsqueeze(0).expand(s13.size(0), -1, -1)
    uv = torch.linalg.cross(qv, v, dim=-1)
    uuv = torch.linalg.cross(qv, uv, dim=-1)
    v_world = pos.unsqueeze(1) + v + 2.0 * (qw * uv + uuv)
    return v_world[:, :, 2].min(dim=-1).values


def load_contactnets_splits(repo_root: Path, split_seed: int = 42) -> dict[str, Any]:
    """
    Loads all 570 ContactNets hardware tosses and splits strictly by trajectory:
      - 420 Train tosses (43,433 pool transitions)
      -  36 Val tosses
      - 114 Held-out Test tosses (12,049 unseen transitions across full ~105-step rollouts)
    """
    cn_dir = ensure_contactnets_dataset(repo_root)
    with open(cn_dir / "data" / "params_processed" / "experiment.json") as f:
        params = json.load(f)
    dt = float(params["dt"])
    g_val = float(params["g"])
    vertices = torch.tensor(params["vertices"], dtype=torch.float32)

    toss_dir = cn_dir / "data" / "tosses_processed"
    gen = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(570, generator=gen).tolist()
    train_ids = perm[:420]
    test_ids = perm[456:]

    def _extract(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        xs, ys, trajs = [], [], []
        for idx in ids:
            raw = torch.load(toss_dir / f"{idx}.pt", weights_only=False).float()[0, :, :13]
            trajs.append(raw)
            sc, sn = raw[:-1], raw[1:]
            v_free = sc[:, 7:13].clone()
            v_free[:, 2] = v_free[:, 2] - g_val * dt
            imp = sn[:, 7:13] - v_free
            xs.append(encode_cube_state_15d(sc))
            ys.append(imp)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), trajs

    X_pool, Y_pool, _ = _extract(train_ids)
    X_te, Y_te, test_trajs = _extract(test_ids)
    stiff_pool = Y_pool.norm(dim=-1) >= 2.5
    stiff_te = Y_te.norm(dim=-1) >= 2.5

    return {
        "dt": dt,
        "g_val": g_val,
        "vertices": vertices,
        "X_pool": X_pool,
        "Y_pool": Y_pool,
        "stiff_pool": stiff_pool,
        "X_te": X_te,
        "Y_te": Y_te,
        "stiff_te": stiff_te,
        "test_trajs": test_trajs,
    }


@torch.no_grad()
def evaluate_contactnets_model(
    model: nn.Module,
    data: dict[str, Any],
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    ref_y_std: torch.Tensor,
) -> dict[str, Any]:
    """Evaluates 1-step impact/bulk MSE + batched closed-loop rollouts across all 114 test tosses."""
    model.eval()
    X_te: torch.Tensor = data["X_te"]
    Y_te: torch.Tensor = data["Y_te"]
    stiff_te: torch.Tensor = data["stiff_te"]
    dt: float = data["dt"]
    g_val: float = data["g_val"]
    vertices: torch.Tensor = data["vertices"]
    test_trajs: list[torch.Tensor] = data["test_trajs"]

    Xn_te = (X_te - x_mean) / x_std
    pred_n, aflops, mflops, zrates = _predict_with_flops(model, Xn_te)
    pred_imp = pred_n * y_std + y_mean
    sq_err = (((pred_imp - Y_te) / ref_y_std) ** 2).mean(dim=-1)

    gate_recall_stiff = 0.0
    gate_fpr_bulk = 0.0
    if isinstance(model, NeuralAMRNet) and model.num_refinement_levels >= 1:
        d_te = model.inspect_gates(Xn_te)["active_depth"]
        assert isinstance(d_te, torch.Tensor)
        gate_recall_stiff = float((d_te[stiff_te] >= 1).float().mean().item()) * 100.0
        gate_fpr_bulk = float((d_te[~stiff_te] >= 1).float().mean().item()) * 100.0

    # Closed-loop autoregressive rollouts across all 114 held-out hardware tosses
    pos_ints: list[float] = []
    ang_ints: list[float] = []
    pen_ints: list[float] = []

    for traj in test_trajs:
        T = traj.size(0)
        s_sim = traj[0:1].clone()
        sim_states = [s_sim[0]]
        for _ in range(T - 1):
            feat = (encode_cube_state_15d(s_sim) - x_mean) / x_std
            if isinstance(model, FlatMoE):
                p_n, _ = model(feat)
            else:
                p_n = model(feat)
            imp_step = p_n * y_std + y_mean
            s_sim = step_cube_se3_kinematics(s_sim, imp_step, dt, g_val)
            sim_states.append(s_sim[0])

        sim_traj = torch.stack(sim_states, dim=0)
        pos_err = (sim_traj[:, 0:3] - traj[:, 0:3]).norm(dim=-1).mean().item() * (100.0 / 2.0)
        ang_err = quat_geodesic_angle_rad(traj[:, 3:7], sim_traj[:, 3:7]).mean().item() * (180.0 / math.pi)
        min_z = min_cube_vertex_z(sim_traj, vertices)
        pen_err = (-min_z).clamp_min(0.0).mean().item() * (100.0 / 2.0)
        pos_ints.append(float(pos_err))
        ang_ints.append(float(ang_err))
        pen_ints.append(float(pen_err))

    return {
        "params": count_parameters(model),
        "active_flops": aflops,
        "max_flops": mflops,
        "zoom_rates": zrates,
        "mse_all": float(sq_err.mean().item()),
        "mse_impact": float(sq_err[stiff_te].mean().item()),
        "mse_bulk": float(sq_err[~stiff_te].mean().item()),
        "pos_int_pct": float(np.mean(pos_ints)),
        "ang_int_deg": float(np.mean(ang_ints)),
        "pen_int_pct": float(np.mean(pen_ints)),
        "gate_recall_stiff": gate_recall_stiff,
        "gate_fpr_bulk": gate_fpr_bulk,
    }


def _build_4a_model(arch: str) -> nn.Module:
    if arch == "resnet_small":
        return ResNetMLP(15, 6, width=32, num_blocks=2)
    if arch == "resnet_med":
        return ResNetMLP(15, 6, width=54, num_blocks=2)
    if arch == "resnet_large":
        return ResNetMLP(15, 6, width=78, num_blocks=2)
    if arch == "fourier":
        return MultiScaleFourierMLP(15, 6, width=54, num_blocks=2)
    if arch == "moe":
        return FlatMoE(15, 6, num_experts=6, top_k=2, expert_hidden=38)
    if arch == "mcdropout":
        return MCDropoutResNetMLP(15, 6, width=54, num_blocks=2, dropout_p=0.10)
    if arch == "ensemble":
        return DeepEnsembleResNet(15, 6, num_members=5, width=54, num_blocks=2)
    if arch == "amr":
        return NeuralAMRNet(
            15, 6, coarse_width=32, refine_width=40, refine_blocks=2, child_weight_decay=4e-4, max_levels=2
        )
    raise ValueError(f"Unknown 4A arch={arch!r}")


def _train_single_4a_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker function executing a single `(method, seed)` run on 1 CPU core (zero thread contention)."""
    torch.set_num_threads(1)
    mode: str = job["mode"]
    arch: str = job["arch"]
    seed: int = job["seed"]
    data: dict[str, Any] = job["data"]
    pre_sel: dict[str, Any] | None = job.get("pre_sel")

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    X_pool: torch.Tensor = data["X_pool"]
    Y_pool: torch.Tensor = data["Y_pool"]
    stiff_pool: torch.Tensor = data["stiff_pool"]
    N_pool = X_pool.size(0)

    n_p1 = int(round(0.10 * N_pool))      # 10% Phase-1 uniform = 4,343 frames
    n_p2 = int(round(0.15 * N_pool))      # 15% Phase-2 active  = 6,515 frames (Total = exact 25.0% = 10,858)
    n_25 = n_p1 + n_p2

    p_gen = torch.Generator().manual_seed(seed * 100 + 31)
    pool_perm = torch.randperm(N_pool, generator=p_gen)
    idx_p1 = pool_perm[:n_p1]
    idx_rem = pool_perm[n_p1:]

    # Canonical reference scale for MSE reporting: Phase-1 10% std (strictly leakage-free across all 25% & 100% models)
    ref_y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-3)

    if mode == "full_100":
        x_mean = X_pool.mean(dim=0, keepdim=True)
        x_std = X_pool.std(dim=0, keepdim=True).clamp_min(1e-4)
        y_mean = Y_pool.mean(dim=0, keepdim=True)
        y_std = Y_pool.std(dim=0, keepdim=True).clamp_min(1e-3)
        X_curr = (X_pool - x_mean) / x_std
        Y_curr = (Y_pool - y_mean) / y_std
        w_curr: torch.Tensor | None = None
        queried = True
        hit_rate = float(stiff_pool.float().mean().item())
        epochs = 75
        batch_size = 1024
        min_split_ep = 16
        query_epoch = epochs + 1
    elif mode == "unif_25":
        idx_25 = pool_perm[:n_25]
        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-4)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = ref_y_std
        X_curr = (X_pool[idx_25] - x_mean) / x_std
        Y_curr = (Y_pool[idx_25] - y_mean) / y_std
        w_curr = None
        queried = True
        hit_rate = float(stiff_pool[idx_25].float().mean().item())
        epochs = 105
        batch_size = 512
        min_split_ep = 20
        query_epoch = epochs + 1
    else:
        # Active 25% (`amr_active_25`, `mc_active_25`, `ens_active_25`, `prebuf_25`)
        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-4)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = ref_y_std
        X_curr = (X_pool[idx_p1] - x_mean) / x_std
        Y_curr = (Y_pool[idx_p1] - y_mean) / y_std
        w_curr = None
        queried = False
        hit_rate = 0.0
        epochs = 105
        batch_size = 512
        min_split_ep = 20
        query_epoch = 34

    model = _build_4a_model(arch)
    lr = 8.5e-3
    if isinstance(model, DeepEnsembleResNet):
        opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4) for m in model.members]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)]
    for opt in opts:
        for g in opt.param_groups:
            g["initial_lr"] = lr
            g["birth_epoch"] = 1

    saved_selection: dict[str, Any] | None = None

    for ep in range(1, epochs + 1):
        if isinstance(model, NeuralAMRNet):
            model.maybe_subdivide(ep, opts[0], lr=lr, min_epochs_before_split=min_split_ep)

        if not queried and ep >= query_epoch:
            q_gen = torch.Generator().manual_seed(seed * 1000 + 505)
            X_rem_n = (X_pool[idx_rem] - x_mean) / x_std

            if mode == "prebuf_25":
                assert pre_sel is not None
                sel_pool_idx = pre_sel["sel_pool_idx"]
                w_curr = pre_sel["w_mis"]
                hit_rate = pre_sel["hit_rate"]
                all_idx = torch.cat([idx_p1, sel_pool_idx], dim=0)
                X_curr = (X_pool[all_idx] - x_mean) / x_std
                Y_curr = (Y_pool[all_idx] - y_mean) / y_std
                queried = True
            elif mode == "amr_active_25":
                assert isinstance(model, NeuralAMRNet)
                if model.num_refinement_levels == 0:
                    model.subdivide(optimizer=opts[0], lr=lr, birth_epoch=ep)
                model.eval()
                with torch.no_grad():
                    d_rem = model.inspect_gates(X_rem_n)["active_depth"]
                    d_p1 = model.inspect_gates(X_curr)["active_depth"]
                    assert isinstance(d_rem, torch.Tensor) and isinstance(d_p1, torch.Tensor)
                    open_m = d_rem >= 1
                    unif_om = d_p1 >= 1
                    p_base = float(open_m.float().mean().item())
                    open_pos = torch.where(open_m)[0]
                    open_pos = open_pos[torch.randperm(open_pos.numel(), generator=q_gen)]
                    if open_pos.numel() >= n_p2:
                        loc_sel = open_pos[:n_p2]
                        n_open_act = n_p2
                        act_om = torch.ones(n_p2, dtype=torch.bool)
                    else:
                        n_open_act = int(open_pos.numel())
                        n_sh = n_p2 - n_open_act
                        closed_pos = torch.where(~open_m)[0]
                        closed_pos = closed_pos[torch.randperm(closed_pos.numel(), generator=q_gen)[:n_sh]]
                        loc_sel = torch.cat([open_pos, closed_pos], dim=0)
                        act_om = torch.cat(
                            [torch.ones(n_open_act, dtype=torch.bool), torch.zeros(closed_pos.numel(), dtype=torch.bool)],
                            dim=0,
                        )
                    sel_pool_idx = idx_rem[loc_sel]
                    w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_open_act)
                    hit_rate = float(stiff_pool[sel_pool_idx].float().mean().item())
                    all_idx = torch.cat([idx_p1, sel_pool_idx], dim=0)
                    X_curr = (X_pool[all_idx] - x_mean) / x_std
                    Y_curr = (Y_pool[all_idx] - y_mean) / y_std
                    saved_selection = {
                        "sel_pool_idx": sel_pool_idx.clone(),
                        "w_mis": w_curr.clone(),
                        "hit_rate": hit_rate,
                    }
                    queried = True
            elif mode in ("mc_active_25", "ens_active_25"):
                model.eval()
                with torch.no_grad():
                    if isinstance(model, MCDropoutResNetMLP):
                        _, rem_var = model.predict_with_uncertainty(X_rem_n, n_samples=10)
                        _, p1_var = model.predict_with_uncertainty(X_curr, n_samples=10)
                    else:
                        assert isinstance(model, DeepEnsembleResNet)
                        _, rem_var = model.predict_with_uncertainty(X_rem_n)
                        _, p1_var = model.predict_with_uncertainty(X_curr)
                    top_v, loc_sel = torch.topk(rem_var, k=n_p2, largest=True)
                    tau_v = float(top_v[-1].item())
                    p_base = float((rem_var >= tau_v).float().mean().item())
                    unif_om = p1_var >= tau_v
                    act_om = torch.ones(n_p2, dtype=torch.bool)
                    sel_pool_idx = idx_rem[loc_sel]
                    w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_p2)
                    hit_rate = float(stiff_pool[sel_pool_idx].float().mean().item())
                    all_idx = torch.cat([idx_p1, sel_pool_idx], dim=0)
                    X_curr = (X_pool[all_idx] - x_mean) / x_std
                    Y_curr = (Y_pool[all_idx] - y_mean) / y_std
                    saved_selection = {
                        "sel_pool_idx": sel_pool_idx.clone(),
                        "w_mis": w_curr.clone(),
                        "hit_rate": hit_rate,
                    }
                    queried = True

            if queried:
                for opt in opts:
                    for g in opt.param_groups:
                        g["birth_epoch"] = ep

        for opt in opts:
            update_amr_cosine_lr(opt, ep, epochs)

        model.train()
        n_curr = X_curr.size(0)
        if isinstance(model, DeepEnsembleResNet):
            for member, opt in zip(model.members, opts):
                perm = torch.randperm(n_curr)
                for s in range(0, n_curr, batch_size):
                    idx = perm[s : s + batch_size]
                    bx, by = X_curr[idx], Y_curr[idx]
                    bw = w_curr[idx] if w_curr is not None else None
                    opt.zero_grad()
                    err = ((member(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                    opt.step()
        else:
            perm = torch.randperm(n_curr)
            opt = opts[0]
            for s in range(0, n_curr, batch_size):
                idx = perm[s : s + batch_size]
                bx, by = X_curr[idx], Y_curr[idx]
                bw = w_curr[idx] if w_curr is not None else None
                opt.zero_grad()
                if isinstance(model, NeuralAMRNet):
                    loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                    loss.backward()
                    model.update_conflict_stats()
                    model.clip_gradients(2.0)
                elif isinstance(model, FlatMoE):
                    pred, lb = model(bx)
                    err = ((pred - by) ** 2).mean(dim=-1)
                    mse_t = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss = mse_t + 1e-2 * lb
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                else:
                    err = ((model(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        if isinstance(model, NeuralAMRNet):
            model.step_epoch()

    wall_s = time.perf_counter() - t0
    ev = evaluate_contactnets_model(model, data, x_mean, x_std, y_mean, y_std, ref_y_std)
    ev["wall_s"] = wall_s
    ev["hit_rate"] = hit_rate
    ev["seed"] = seed
    ev["name"] = job["name"]
    ev["saved_selection"] = saved_selection
    if seed == 0 and job["name"] in ("NeuralAMR (Active Gate, 25%)", "ResNetMLP (Large, 25% Unif)"):
        ev["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
        ev["norm_stats"] = (x_mean.cpu(), x_std.cpu(), y_mean.cpu(), y_std.cpu())
    return ev


def run_benchmark_4a(seeds: list[int], out_dir: Path, max_workers: int) -> list[dict[str, Any]]:
    print("\n" + "=" * 150, flush=True)
    print(
        "BENCHMARK 4A: Real Hardware ContactNets Cube-Tossing Dataset (UPenn DAIR Lab Vicon/AprilTag, 570 Tosses = 59,383 Transitions)",
        flush=True,
    )
    print("=" * 150, flush=True)
    repo_root = Path(__file__).resolve().parent.parent
    data = load_contactnets_splits(repo_root, split_seed=42)
    print(
        f"  Split: 420 train tosses ({data['X_pool'].size(0):,} transitions) | 114 unseen test tosses "
        f"({data['X_te'].size(0):,} transitions; Stiff Corner/Edge Impacts ||dv_imp||>=2.5: "
        f"{data['stiff_te'].float().mean().item()*100:.1f}%) | Workers: {max_workers}",
        flush=True,
    )

    stage1_specs = [
        ("ResNetMLP (Small, 25% Unif)", "unif_25", "resnet_small"),
        ("ResNetMLP (Large, 25% Unif)", "unif_25", "resnet_large"),
        ("MultiScaleFourierMLP (25% Unif)", "unif_25", "fourier"),
        ("FlatMoE (6x38 top-2, 25% Unif)", "unif_25", "moe"),
        ("MCDropout (10-pass Active, 25%)", "mc_active_25", "mcdropout"),
        ("DeepEnsemble (5x Med Active, 25%)", "ens_active_25", "ensemble"),
        ("NeuralAMR (Static 25% Unif)", "unif_25", "amr"),
        ("NeuralAMR (Active Gate, 25%)", "amr_active_25", "amr"),
        ("ResNetMLP (Large, 100% Full)", "full_100", "resnet_large"),
        ("DeepEnsemble (5x Med, 100% Full)", "full_100", "ensemble"),
        ("NeuralAMR (Offline 100% Full)", "full_100", "amr"),
    ]

    jobs1 = [
        {"name": name, "mode": mode, "arch": arch, "seed": s, "data": data}
        for name, mode, arch in stage1_specs
        for s in seeds
    ]

    ctx = mp.get_context("spawn")
    results_by_name: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in stage1_specs}
    with cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        for res in pool.map(_train_single_4a_job, jobs1):
            results_by_name[res["name"]].append(res)

    # Stage 2: Cross-ablation training ResNetMLP (Large) on the exact 25% active buffers acquired above
    cross_specs = [
        ("ResNet-L + MCDropout 25% Data", "MCDropout (10-pass Active, 25%)"),
        ("ResNet-L + Ensemble 25% Data", "DeepEnsemble (5x Med Active, 25%)"),
        ("ResNet-L + ActiveAMR 25% Data", "NeuralAMR (Active Gate, 25%)"),
    ]
    jobs2 = []
    for cname, src_name in cross_specs:
        results_by_name[cname] = []
        src_runs = {r["seed"]: r for r in results_by_name[src_name]}
        for s in seeds:
            jobs2.append(
                {
                    "name": cname,
                    "mode": "prebuf_25",
                    "arch": "resnet_large",
                    "seed": s,
                    "data": data,
                    "pre_sel": src_runs[s]["saved_selection"],
                }
            )

    with cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        for res in pool.map(_train_single_4a_job, jobs2):
            results_by_name[res["name"]].append(res)

    display_order = [
        "ResNetMLP (Small, 25% Unif)",
        "FlatMoE (6x38 top-2, 25% Unif)",
        "MultiScaleFourierMLP (25% Unif)",
        "ResNetMLP (Large, 25% Unif)",
        "NeuralAMR (Static 25% Unif)",
        "MCDropout (10-pass Active, 25%)",
        "ResNet-L + MCDropout 25% Data",
        "DeepEnsemble (5x Med Active, 25%)",
        "ResNet-L + Ensemble 25% Data",
        "NeuralAMR (Active Gate, 25%)",
        "ResNet-L + ActiveAMR 25% Data",
        "ResNetMLP (Large, 100% Full)",
        "DeepEnsemble (5x Med, 100% Full)",
        "NeuralAMR (Offline 100% Full)",
    ]

    summaries: list[dict[str, Any]] = []
    for name in display_order:
        runs = sorted(results_by_name[name], key=lambda r: r["seed"])
        par = float(np.mean([r["params"] for r in runs]))
        af = float(np.mean([r["active_flops"] for r in runs]))
        hit = float(np.mean([r["hit_rate"] * 100.0 for r in runs]))
        m_all = float(np.mean([r["mse_all"] for r in runs]))
        m_all_std = float(np.std([r["mse_all"] for r in runs]))
        m_imp = float(np.mean([r["mse_impact"] for r in runs]))
        m_blk = float(np.mean([r["mse_bulk"] for r in runs]))
        p_int = float(np.mean([r["pos_int_pct"] for r in runs]))
        p_std = float(np.std([r["pos_int_pct"] for r in runs]))
        a_int = float(np.mean([r["ang_int_deg"] for r in runs]))
        a_std = float(np.std([r["ang_int_deg"] for r in runs]))
        pen = float(np.mean([r["pen_int_pct"] for r in runs]))

        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = [
                f"d{d+1}:{np.mean([r['zoom_rates'][d]*100 for r in runs if len(r['zoom_rates'])>d]):4.1f}%"
                for d in range(max_L)
            ]
            z_str = f" [{', '.join(zm)}]"

        print(
            f"  {name:<33} | FLOPs:{af:7.0f} | Enrich:{hit:4.1f}% | "
            f"1-Step:{m_all:.4f}+-{m_all_std:.4f} (Impact:{m_imp:.3f}, Bulk:{m_blk:.4f}) | "
            f"Rollout Pos:{p_int:5.2f}+-{p_std:4.2f}% | Ang:{a_int:5.2f}+-{a_std:4.2f}deg | Pen:{pen:4.2f}%{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "params": par,
                "active_flops": af,
                "enrich_pct": hit,
                "mse_all": m_all,
                "mse_all_std": m_all_std,
                "mse_impact": m_imp,
                "mse_bulk": m_blk,
                "pos_int_pct": p_int,
                "pos_int_std": p_std,
                "ang_int_deg": a_int,
                "ang_int_std": a_std,
                "pen_int_pct": pen,
                "runs": runs,
            }
        )

    amr_full = next(s for s in summaries if s["name"] == "NeuralAMR (Offline 100% Full)")
    rec_100 = float(np.mean([r["gate_recall_stiff"] for r in amr_full["runs"]]))
    fpr_100 = float(np.mean([r["gate_fpr_bulk"] for r in amr_full["runs"]]))
    amr_25 = next(s for s in summaries if s["name"] == "NeuralAMR (Active Gate, 25%)")
    print(
        f"  [Real Vicon Impact Discovery] NeuralAMR gate recalls {rec_100:.1f}% of stiff corner/edge impacts "
        f"(vs {fpr_100:.1f}% bulk) and enriches 25%-pool queries from 7.7% -> {amr_25['enrich_pct']:.1f}% (0 labels!)",
        flush=True,
    )

    _plot_benchmark_4a(summaries, data, out_dir)
    return summaries


def _plot_benchmark_4a(summaries: list[dict[str, Any]], data: dict[str, Any], out_dir: Path) -> None:
    amr_r0 = next(s for s in summaries if s["name"] == "NeuralAMR (Active Gate, 25%)")["runs"][0]
    res_r0 = next(s for s in summaries if s["name"] == "ResNetMLP (Large, 25% Unif)")["runs"][0]

    amr_m = NeuralAMRNet(15, 6, coarse_width=32, refine_width=40, refine_blocks=2, max_levels=2)
    amr_m.load_state_dict(amr_r0["state_dict"], strict=True)
    amr_m.eval()

    res_m = ResNetMLP(15, 6, width=78, num_blocks=2)
    res_m.load_state_dict(res_r0["state_dict"], strict=True)
    res_m.eval()

    dt: float = data["dt"]
    g_val: float = data["g_val"]
    test_trajs: list[torch.Tensor] = data["test_trajs"]

    # Pick a multi-impact test toss with high initial height and distinct bounces
    best_idx = 0
    best_sc = -1.0
    for idx, tr in enumerate(test_trajs[:30]):
        v_f = tr[:-1, 7:13].clone()
        v_f[:, 2] -= g_val * dt
        imp_n = (tr[1:, 7:13] - v_f).norm(dim=-1)
        sc = float(tr[0, 2].item()) + 2.0 * float((imp_n >= 2.5).sum().item())
        if sc > best_sc and tr.size(0) <= 140:
            best_sc = sc
            best_idx = idx

    traj = test_trajs[best_idx]
    xm_a, xs_a, ym_a, ys_a = amr_r0["norm_stats"]
    xm_r, xs_r, ym_r, ys_r = res_r0["norm_stats"]

    s_a, s_r = traj[0:1].clone(), traj[0:1].clone()
    z_a, z_r, depths = [float(s_a[0, 2].item())], [float(s_r[0, 2].item())], []
    with torch.no_grad():
        for _ in range(traj.size(0) - 1):
            fa = (encode_cube_state_15d(s_a) - xm_a) / xs_a
            d_t = amr_m.inspect_gates(fa)["active_depth"]
            assert isinstance(d_t, torch.Tensor)
            depths.append(int(d_t.item()))
            pa = amr_m(fa) * ys_a + ym_a
            s_a = step_cube_se3_kinematics(s_a, pa, dt, g_val)
            z_a.append(float(s_a[0, 2].item()))

            fr = (encode_cube_state_15d(s_r) - xm_r) / xs_r
            pr = res_m(fr) * ys_r + ym_r
            s_r = step_cube_se3_kinematics(s_r, pr, dt, g_val)
            z_r.append(float(s_r[0, 2].item()))

    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.8), dpi=160)

    # Panel 1: Real hardware cube toss closed-loop SE(3) rollout + AMR depth shading
    ts = np.arange(traj.size(0)) * dt
    z_true = traj[:, 2].numpy() * 5.24  # convert half-widths -> cm
    axes[0].plot(ts, z_true, "k-", lw=2.2, label="Real Vicon Cube z(t)")
    axes[0].plot(ts, np.array(z_r) * 5.24, "--", color="#495057", lw=1.7, label="ResNet-L (25% Unif)")
    axes[0].plot(ts, np.array(z_a) * 5.24, "-", color="#c92a2a", lw=2.0, label="NeuralAMR (Active 25%)")
    for ti, dv in enumerate(depths):
        if dv >= 1:
            axes[0].axvspan(ti * dt, (ti + 1) * dt, color="#ffa94d" if dv == 1 else "#ff6b6b", alpha=0.30)
    axes[0].axhline(5.24, color="#868e96", ls=":", lw=1.0, label="Resting CoM (5.24 cm)")
    axes[0].set_title("1. Real Vicon Cube Toss Rollout (Shaded = AMR Zoom)", fontweight="bold", fontsize=9.6)
    axes[0].set_xlabel("Time (s, 148 Hz AprilTag/Vicon)")
    axes[0].set_ylabel("Cube CoM Height z (cm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3)

    # Panel 2: Inference Active FLOPs vs Stiff Corner/Edge Impact MSE
    ax1 = axes[1]
    style_map = {
        "ResNetMLP (Small, 25% Unif)": ("o", "#868e96"),
        "ResNetMLP (Large, 25% Unif)": ("o", "#495057"),
        "MultiScaleFourierMLP (25% Unif)": ("s", "#1971c2"),
        "FlatMoE (6x38 top-2, 25% Unif)": ("^", "#e67700"),
        "MCDropout (10-pass Active, 25%)": ("P", "#f08c00"),
        "DeepEnsemble (5x Med Active, 25%)": ("D", "#1864ab"),
        "NeuralAMR (Active Gate, 25%)": ("*", "#c92a2a"),
        "ResNet-L + ActiveAMR 25% Data": ("X", "#0b7285"),
        "ResNetMLP (Large, 100% Full)": ("v", "#2b8a3e"),
        "NeuralAMR (Offline 100% Full)": ("*", "#5f3dc4"),
    }
    for sm in summaries:
        if sm["name"] in style_map:
            mk, col = style_map[sm["name"]]
            ax1.plot(
                sm["active_flops"],
                sm["mse_impact"],
                marker=mk,
                color=col,
                markersize=12.5 if mk == "*" else 8.0,
                linestyle="None",
                label=sm["name"],
            )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Inference Active FLOPs / Step (log scale)")
    ax1.set_ylabel("Stiff Corner/Edge Impact MSE (log scale)")
    ax1.set_title("2. Compute vs. Real Hardware Impact MSE", fontweight="bold", fontsize=9.6)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=6.5, loc="upper right")

    # Panel 3: Full-Toss Closed-Loop Rotational Error (deg) across 114 Held-Out Tosses
    ax2 = axes[2]
    sel_bar = [
        ("ResNet-L\n(25% Unif)", "ResNetMLP (Large, 25% Unif)", "#868e96"),
        ("Fourier\n(25% Unif)", "MultiScaleFourierMLP (25% Unif)", "#495057"),
        ("MCDrop\n(25% Act)", "MCDropout (10-pass Active, 25%)", "#e67700"),
        ("5x Ens\n(25% Act)", "DeepEnsemble (5x Med Active, 25%)", "#1971c2"),
        ("NeuralAMR\n(25% Act)", "NeuralAMR (Active Gate, 25%)", "#c92a2a"),
        ("ResNet-L\n(+AMR 25%)", "ResNet-L + ActiveAMR 25% Data", "#0b7285"),
        ("NeuralAMR\n(100% Full)", "NeuralAMR (Offline 100% Full)", "#5f3dc4"),
    ]
    xb = np.arange(len(sel_bar))
    vals = [next(s["ang_int_deg"] for s in summaries if s["name"] == full) for _, full, _ in sel_bar]
    stds = [next(s["ang_int_std"] for s in summaries if s["name"] == full) for _, full, _ in sel_bar]
    ax2.bar(xb, vals, yerr=stds, color=[c for _, _, c in sel_bar], capsize=3, width=0.58)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, _, _ in sel_bar], fontsize=7.3)
    ax2.set_ylabel("Full-Toss Rotational Integral Error (deg, lower = better)")
    ax2.set_title("3. 114-Toss Closed-Loop SO(3) Angle Error", fontweight="bold", fontsize=9.6)
    ax2.grid(axis="y", alpha=0.3)

    # Panel 4: Unsupervised Stiff-Impact Enrichment in 25% Pool Selection
    ax3 = axes[3]
    enr_rows = [
        ("Uniform\nPool", 7.7, "#868e96"),
        ("MC-Dropout\n(10-Pass)", next(s["enrich_pct"] for s in summaries if s["name"] == "MCDropout (10-pass Active, 25%)"), "#e67700"),
        ("5x Deep\nEnsemble", next(s["enrich_pct"] for s in summaries if s["name"] == "DeepEnsemble (5x Med Active, 25%)"), "#1971c2"),
        ("NeuralAMR\nGate (1-Pass)", next(s["enrich_pct"] for s in summaries if s["name"] == "NeuralAMR (Active Gate, 25%)"), "#c92a2a"),
    ]
    xe = np.arange(len(enr_rows))
    bars = ax3.bar(xe, [r[1] for r in enr_rows], color=[r[2] for r in enr_rows], width=0.55)
    ax3.set_xticks(xe)
    ax3.set_xticklabels([r[0] for r in enr_rows], fontsize=8.2)
    ax3.set_ylabel("True Corner/Edge Impact Hit Rate (%)")
    ax3.set_title("4. Real Vicon Impact Enrichment (0 Labels)", fontweight="bold", fontsize=9.6)
    ax3.set_ylim(0, max(r[1] for r in enr_rows) * 1.22)
    ax3.grid(axis="y", alpha=0.3)
    for b, r in zip(bars, enr_rows):
        ax3.text(b.get_x() + b.get_width() / 2, r[1] + 1.0, f"{r[1]:.1f}%", ha="center", fontweight="bold", fontsize=8.4)

    plt.tight_layout()
    out_p = out_dir / "exp04a_contactnets_real_tosses.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"  Saved ContactNets real hardware diagnostic plot -> {out_p}", flush=True)


# =====================================================================
# Benchmark 4B: MuJoCo World-Model Learning + MPPI Control (Hopper & HalfCheetah)
# =====================================================================
def _floor_contact_force_norm(unwrapped_env: Any) -> float:
    f_tot = 0.0
    f_buf = np.zeros(6, dtype=np.float64)
    for ci in range(unwrapped_env.data.ncon):
        c = unwrapped_env.data.contact[ci]
        if c.geom1 == 0 or c.geom2 == 0:
            mujoco.mj_contactForce(unwrapped_env.model, unwrapped_env.data, ci, f_buf)
            f_tot += float(np.linalg.norm(f_buf[:3]))
    return f_tot


def build_mujoco_phase1_and_candidates(
    env_id: str,
    n_phase1: int = 8000,
    n_candidates: int = 45000,
    n_test: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    1. Collects `n_phase1 = 8,000` shared open-loop exploration transitions (50% uniform random +
       50% correlated motor babbling, 0 learned models or labels).
    2. Constructs `n_candidates = 45,000` penetration-free kinematic `(qpos, qvel, action)` candidates
       around Phase-1 postures (`0` MuJoCo `mj_step` physics calls!).
    3. Collects `n_test = 3,000` independent held-out transitions (with physical `mj_contactForce`
       measurements) strictly for world-model test MSE evaluation.
    """
    env = gym.make(env_id)
    u: Any = env.unwrapped
    obs0, _ = env.reset(seed=seed)
    obs_dim = int(obs0.shape[0])
    act_dim = int(env.action_space.shape[0])  # type: ignore[index]
    stiff_force_thr = 350.0 if env_id == "Hopper-v5" else 260.0

    rng = np.random.default_rng(seed)
    qpos_l, qvel_l, obs_l, act_l, y_l, f_l = [], [], [], [], [], []
    obs, _ = env.reset(seed=seed)
    ep_id, t_ep = 0, 0
    a_prev = np.zeros(act_dim, dtype=np.float32)

    for _ in range(n_phase1):
        qpos_l.append(u.data.qpos.copy())
        qvel_l.append(u.data.qvel.copy())
        if ep_id % 2 == 0:
            a = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            a = np.clip(0.65 * a_prev + 0.55 * rng.normal(size=act_dim), -1.0, 1.0).astype(np.float32)
        a_prev = a
        nobs, _, term, trunc, info = env.step(a)
        fc = _floor_contact_force_norm(u)
        obs_l.append(obs.astype(np.float32))
        act_l.append(a)
        y_l.append(np.concatenate([nobs - obs, [float(info["x_velocity"])]]).astype(np.float32))
        f_l.append(fc)
        obs = nobs
        t_ep += 1
        if term or trunc or t_ep >= 250:
            ep_id += 1
            t_ep = 0
            a_prev[:] = 0.0
            obs, _ = env.reset(seed=seed + 1000 + ep_id)

    qpos_arr = np.stack(qpos_l)
    qvel_arr = np.stack(qvel_l)

    # Penetration-free kinematic candidate pool (0 mj_step calls!)
    c_rng = np.random.default_rng(seed + 7777)
    idx_c = c_rng.integers(0, n_phase1, size=n_candidates)
    qp_c = qpos_arr[idx_c].copy()
    qv_c = qvel_arr[idx_c].copy()
    lift_m = c_rng.random(n_candidates) < 0.40
    if env_id == "Hopper-v5":
        qp_c[lift_m, 1] += c_rng.uniform(0.0, 0.09, size=int(lift_m.sum()))
        qp_c[:, 2] = np.clip(qp_c[:, 2] + c_rng.normal(0.0, 0.035, size=n_candidates), -0.185, 0.185)
        qv_c[:, 0] = np.clip(qv_c[:, 0] + c_rng.uniform(-0.3, 2.0, size=n_candidates), -2.0, 4.0)
        qv_c[:, 1] = np.clip(qv_c[:, 1] + c_rng.normal(-0.25, 1.0, size=n_candidates), -3.5, 2.5)
        qv_c[:, 2:] = np.clip(qv_c[:, 2:] + c_rng.normal(0.0, 0.7, size=(n_candidates, qv_c.shape[1] - 2)), -8.0, 8.0)
        obs_c = np.concatenate([qp_c[:, 1:], np.clip(qv_c, -10.0, 10.0)], axis=-1).astype(np.float32)
    else:
        qp_c[lift_m, 1] += c_rng.uniform(0.0, 0.06, size=int(lift_m.sum()))
        qv_c[:, 0] = np.clip(qv_c[:, 0] + c_rng.uniform(-0.4, 2.6, size=n_candidates), -2.5, 6.0)
        qv_c[:, 1] = np.clip(qv_c[:, 1] + c_rng.normal(-0.2, 0.9, size=n_candidates), -3.5, 3.0)
        qv_c[:, 2:] = np.clip(qv_c[:, 2:] + c_rng.normal(0.0, 1.2, size=(n_candidates, qv_c.shape[1] - 2)), -14.0, 14.0)
        obs_c = np.concatenate([qp_c[:, 1:], qv_c], axis=-1).astype(np.float32)

    act_c = c_rng.uniform(-1.0, 1.0, size=(n_candidates, act_dim)).astype(np.float32)
    X_cand = torch.tensor(np.concatenate([obs_c, act_c], axis=-1), dtype=torch.float32)

    # Independent held-out test set (50% trajectory rollouts + 50% kinematic test queries)
    te_rng = np.random.default_rng(seed + 99999)
    obs_te, act_te, y_te, f_te = [], [], [], []
    obs, _ = env.reset(seed=seed + 50000)
    a_prev[:] = 0.0
    t_ep = 0
    for i in range(n_test // 2):
        a = np.clip(0.55 * a_prev + 0.65 * te_rng.normal(size=act_dim), -1.0, 1.0).astype(np.float32)
        a_prev = a
        nobs, _, term, trunc, info = env.step(a)
        obs_te.append(obs.astype(np.float32))
        act_te.append(a)
        y_te.append(np.concatenate([nobs - obs, [float(info["x_velocity"])]]).astype(np.float32))
        f_te.append(_floor_contact_force_norm(u))
        obs = nobs
        t_ep += 1
        if term or trunc or t_ep >= 200:
            t_ep = 0
            a_prev[:] = 0.0
            obs, _ = env.reset(seed=seed + 51000 + i)

    for ii in range(n_candidates - (n_test - len(obs_te)), n_candidates):
        u.set_state(qp_c[ii], qv_c[ii])
        ob = u._get_obs().astype(np.float32)
        nobs, _, _, _, info = env.step(act_c[ii])
        obs_te.append(ob)
        act_te.append(act_c[ii])
        y_te.append(np.concatenate([nobs - ob, [float(info["x_velocity"])]]).astype(np.float32))
        f_te.append(_floor_contact_force_norm(u))

    env.close()
    n_usable_cand = n_candidates - (n_test // 2 + 10)

    X1 = torch.tensor(np.concatenate([np.stack(obs_l), np.stack(act_l)], axis=-1), dtype=torch.float32)
    Y1 = torch.tensor(np.stack(y_l), dtype=torch.float32)
    X_test = torch.tensor(np.concatenate([np.stack(obs_te), np.stack(act_te)], axis=-1), dtype=torch.float32)
    Y_test = torch.tensor(np.stack(y_te), dtype=torch.float32)
    F_test = torch.tensor(f_te, dtype=torch.float32)

    return {
        "env_id": env_id,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "stiff_force_thr": stiff_force_thr,
        "X1": X1,
        "Y1": Y1,
        "F1": torch.tensor(f_l, dtype=torch.float32),
        "X_cand": X_cand[:n_usable_cand],
        "qp_cand": qp_c[:n_usable_cand],
        "qv_cand": qv_c[:n_usable_cand],
        "act_cand": act_c[:n_usable_cand],
        "X_te": X_test,
        "Y_te": Y_test,
        "stiff_te": F_test >= stiff_force_thr,
    }


def _simulate_mujoco_queries(
    env_id: str,
    qp_sel: np.ndarray,
    qv_sel: np.ndarray,
    act_sel: np.ndarray,
    stiff_thr: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Invokes MuJoCo `env.step()` strictly on the `len(act_sel)` actively selected transitions."""
    env = gym.make(env_id)
    u: Any = env.unwrapped
    env.reset(seed=0)
    xs, ys, stiff_hits = [], [], 0
    for i in range(act_sel.shape[0]):
        u.set_state(qp_sel[i], qv_sel[i])
        ob = u._get_obs().astype(np.float32)
        a = act_sel[i]
        nobs, _, _, _, info = env.step(a)
        fc = _floor_contact_force_norm(u)
        if fc >= stiff_thr:
            stiff_hits += 1
        xs.append(np.concatenate([ob, a], axis=-1))
        ys.append(np.concatenate([nobs - ob, [float(info["x_velocity"])]]).astype(np.float32))
    env.close()
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        stiff_hits / float(max(1, act_sel.shape[0])),
    )


def _build_4b_model(arch: str, in_dim: int, out_dim: int) -> nn.Module:
    if arch == "resnet_med":
        return ResNetMLP(in_dim, out_dim, width=64, num_blocks=2)
    if arch == "resnet_large":
        return ResNetMLP(in_dim, out_dim, width=96, num_blocks=2)
    if arch == "fourier":
        return MultiScaleFourierMLP(in_dim, out_dim, width=64, num_blocks=2)
    if arch == "moe":
        return FlatMoE(in_dim, out_dim, num_experts=6, top_k=2, expert_hidden=44)
    if arch == "mcdropout":
        return MCDropoutResNetMLP(in_dim, out_dim, width=64, num_blocks=2, dropout_p=0.10)
    if arch == "ensemble":
        return DeepEnsembleResNet(in_dim, out_dim, num_members=5, width=64, num_blocks=2)
    if arch == "amr":
        return NeuralAMRNet(
            in_dim,
            out_dim,
            coarse_width=72,
            refine_width=64,
            refine_blocks=2,
            tau_refine=1.80,
            child_weight_decay=8e-4,
            max_levels=2,
            max_patches_per_level=1,
            forward_mode="auto",
        )
    if arch == "tree_amr":
        return NeuralAMRNet(
            in_dim,
            out_dim,
            coarse_width=72,
            refine_width=36,
            refine_blocks=1,
            tau_refine=1.80,
            child_weight_decay=8e-4,
            max_levels=2,
            max_patches_per_level=4,
            forward_mode="auto",
        )
    raise ValueError(f"Unknown 4B arch={arch!r}")


@torch.no_grad()
def mppi_plan_action(
    model: nn.Module,
    obs_np: np.ndarray,
    mean_seq: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    env_id: str,
    gen: torch.Generator,
    num_samples: int = 512,
    horizon: int = 25,
) -> tuple[np.ndarray, torch.Tensor]:
    """
    Model-Predictive Path Integral (MPPI) planner (`B = 512` candidates x `H = 25` horizon steps)
    using exact Gymnasium v5 reward & Hopper healthy-termination semantics.
    """
    act_dim = mean_seq.size(1)
    dev = x_mean.device
    noise = torch.randn(num_samples, horizon, act_dim, generator=gen, device=dev) * 0.45
    for h in range(1, horizon):
        noise[:, h] = 0.35 * noise[:, h - 1] + 0.936 * noise[:, h]
    acts = (mean_seq.unsqueeze(0) + noise).clamp(-1.0, 1.0)

    s_cur = torch.tensor(obs_np, dtype=torch.float32, device=dev).unsqueeze(0).expand(num_samples, -1)
    returns = torch.zeros(num_samples, device=dev)
    alive = torch.ones(num_samples, device=dev)
    disc = 1.0
    is_hopper = env_id == "Hopper-v5"

    for h in range(horizon):
        ah = acts[:, h]
        inp = (torch.cat([s_cur, ah], dim=-1) - x_mean) / x_std
        if isinstance(model, FlatMoE):
            out_n, _ = model(inp)
        else:
            out_n = model(inp)
        out = out_n * y_std + y_mean
        d_obs, vx_pred = out[:, :-1], out[:, -1]
        s_cur = s_cur + d_obs

        if is_hopper:
            healthy = (
                (s_cur[:, 0] > 0.72)
                & (s_cur[:, 1].abs() < 0.192)
                & (s_cur[:, 1:].abs().max(dim=-1).values < 50.0)
            ).float()
            alive = alive * healthy
            step_r = alive * (vx_pred + 1.0 - 0.001 * (ah * ah).sum(dim=-1)) - (1.0 - alive) * 2.0
        else:
            flip_pen = (s_cur[:, 1].abs() > 1.25).float() * 1.5
            step_r = vx_pred - 0.1 * (ah * ah).sum(dim=-1) - flip_pen

        returns = returns + disc * step_r
        disc *= 0.98

    adv = (returns - returns.max()) / returns.std().clamp_min(1e-4)
    weights = torch.softmax(5.5 * adv, dim=0)
    opt_seq = (weights.view(num_samples, 1, 1) * acts).sum(dim=0)
    action_exec = opt_seq[0].detach().cpu().numpy()
    next_mean = torch.cat([opt_seq[1:], opt_seq[-1:]], dim=0)
    return action_exec, next_mean


def _evaluate_mppi_episodes(
    model: nn.Module,
    env_id: str,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    seed: int,
    n_episodes: int = 4,
    max_steps: int = 300,
) -> tuple[float, list[dict[str, Any]]]:
    """Runs closed-loop MPPI (`B=512, H=25`) in the real MuJoCo environment across `n_episodes`."""
    env = gym.make(env_id)
    u = env.unwrapped
    act_dim = int(env.action_space.shape[0])  # type: ignore[index]
    ep_returns: list[float] = []
    traces: list[dict[str, Any]] = []

    for ep_i in range(n_episodes):
        obs, _ = env.reset(seed=7000 + seed * 100 + ep_i)
        mean_seq = torch.zeros(25, act_dim, dtype=torch.float32)
        gen = torch.Generator().manual_seed(9000 + seed * 100 + ep_i)
        tot_r = 0.0
        zs, forces, depths, vxs = [], [], [], []
        record_trace = seed == 0 and ep_i == 0

        for _ in range(max_steps):
            a_exec, mean_seq = mppi_plan_action(
                model, obs, mean_seq, x_mean, x_std, y_mean, y_std, env_id, gen, num_samples=512, horizon=25
            )
            if record_trace:
                zs.append(float(obs[0]))
                if isinstance(model, NeuralAMRNet) and model.num_refinement_levels >= 1:
                    inp_1 = (
                        torch.tensor(np.concatenate([obs, a_exec]), dtype=torch.float32).unsqueeze(0) - x_mean
                    ) / x_std
                    dt_1 = model.inspect_gates(inp_1)["active_depth"]
                    assert isinstance(dt_1, torch.Tensor)
                    depths.append(int(dt_1.item()))
                else:
                    depths.append(0)

            obs, rew, term, trunc, info = env.step(a_exec)
            tot_r += float(rew)
            if record_trace:
                forces.append(_floor_contact_force_norm(u))
                vxs.append(float(info["x_velocity"]))
            if term or trunc:
                break

        ep_returns.append(tot_r)
        if record_trace:
            traces.append({"z": zs, "force": forces, "depth": depths, "vx": vxs, "return": tot_r})

    env.close()
    return float(np.mean(ep_returns)), traces


def _train_and_eval_4b_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker running 15,000-step (`8K + 7K`) training + 1-step test + closed-loop MPPI evaluation."""
    torch.set_num_threads(1)
    mode: str = job["mode"]
    arch: str = job["arch"]
    seed: int = job["seed"]
    bundle: dict[str, Any] = job["bundle"]
    pre_buf: dict[str, Any] | None = job.get("pre_buf")

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    env_id: str = bundle["env_id"]
    in_dim = int(bundle["obs_dim"] + bundle["act_dim"])
    out_dim = int(bundle["obs_dim"] + 1)
    stiff_thr: float = bundle["stiff_force_thr"]

    X1: torch.Tensor = bundle["X1"]
    Y1: torch.Tensor = bundle["Y1"]
    X_cand: torch.Tensor = bundle["X_cand"]
    qp_cand: np.ndarray = bundle["qp_cand"]
    qv_cand: np.ndarray = bundle["qv_cand"]
    act_cand: np.ndarray = bundle["act_cand"]
    n_act = 7000  # Exact 8,000 + 7,000 = 15,000 total MuJoCo env steps!

    # Strictly leakage-free Phase-1 normalizers
    x_mean = X1.mean(dim=0, keepdim=True)
    x_std = X1.std(dim=0, keepdim=True).clamp_min(1e-4)
    y_mean = Y1.mean(dim=0, keepdim=True)
    y_std = Y1.std(dim=0, keepdim=True).clamp_min(1e-3)

    X_curr = (X1 - x_mean) / x_std
    Y_curr = (Y1 - y_mean) / y_std
    w_curr: torch.Tensor | None = None

    if mode == "unif_15k":
        u_gen = torch.Generator().manual_seed(seed * 1000 + 111)
        u_sel = torch.randperm(X_cand.size(0), generator=u_gen)[:n_act].numpy()
        X_u2, Y_u2, hit_rate = _simulate_mujoco_queries(env_id, qp_cand[u_sel], qv_cand[u_sel], act_cand[u_sel], stiff_thr)
        X_curr = torch.cat([X_curr, (X_u2 - x_mean) / x_std], dim=0)
        Y_curr = torch.cat([Y_curr, (Y_u2 - y_mean) / y_std], dim=0)
        queried = True
    else:
        hit_rate = 0.0
        queried = False

    epochs = 95
    min_split_ep = 20
    query_epoch = 32
    batch_size = 512
    lr = 5.5e-3

    model = _build_4b_model(arch, in_dim, out_dim)
    if isinstance(model, DeepEnsembleResNet):
        opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-4) for m in model.members]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)]
    for opt in opts:
        for g in opt.param_groups:
            g["initial_lr"] = lr
            g["birth_epoch"] = 1

    saved_buf: dict[str, Any] | None = None

    for ep in range(1, epochs + 1):
        if isinstance(model, NeuralAMRNet):
            model.maybe_subdivide(ep, opts[0], lr=lr * 0.6, min_epochs_before_split=min_split_ep)

        if not queried and ep >= query_epoch:
            q_gen = torch.Generator().manual_seed(seed * 1000 + 707)
            Xn_cand = (X_cand - x_mean) / x_std

            if mode == "prebuf_15k":
                assert pre_buf is not None
                X_curr = pre_buf["X_all_n"]
                Y_curr = pre_buf["Y_all_n"]
                w_curr = pre_buf["w_mis"]
                hit_rate = pre_buf["hit_rate"]
                queried = True
            elif mode == "amr_active":
                assert isinstance(model, NeuralAMRNet)
                if model.num_refinement_levels == 0:
                    model.subdivide(optimizer=opts[0], lr=lr * 0.6, birth_epoch=ep)
                model.eval()
                with torch.no_grad():
                    d_cand = model.inspect_gates(Xn_cand)["active_depth"]
                    d_p1 = model.inspect_gates(X_curr)["active_depth"]
                    assert isinstance(d_cand, torch.Tensor) and isinstance(d_p1, torch.Tensor)
                    open_m = d_cand >= 1
                    unif_om = d_p1 >= 1
                    p_base = float(open_m.float().mean().item())
                    open_idx = torch.where(open_m)[0]
                    open_idx = open_idx[torch.randperm(open_idx.numel(), generator=q_gen)]
                    if open_idx.numel() >= n_act:
                        sel = open_idx[:n_act]
                        n_open_act = n_act
                        act_om = torch.ones(n_act, dtype=torch.bool)
                    else:
                        n_open_act = int(open_idx.numel())
                        n_sh = n_act - n_open_act
                        c_idx = torch.where(~open_m)[0]
                        c_idx = c_idx[torch.randperm(c_idx.numel(), generator=q_gen)[:n_sh]]
                        sel = torch.cat([open_idx, c_idx], dim=0)
                        act_om = torch.cat(
                            [torch.ones(n_open_act, dtype=torch.bool), torch.zeros(c_idx.numel(), dtype=torch.bool)],
                            dim=0,
                        )
                    sel_np = sel.numpy()
                    X_a, Y_a, hit_rate = _simulate_mujoco_queries(
                        env_id, qp_cand[sel_np], qv_cand[sel_np], act_cand[sel_np], stiff_thr
                    )
                    w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_open_act)
                    X_curr = torch.cat([X_curr, (X_a - x_mean) / x_std], dim=0)
                    Y_curr = torch.cat([Y_curr, (Y_a - y_mean) / y_std], dim=0)
                    saved_buf = {
                        "X_all_n": X_curr.clone(),
                        "Y_all_n": Y_curr.clone(),
                        "w_mis": w_curr.clone(),
                        "hit_rate": hit_rate,
                    }
                    queried = True
            elif mode in ("mc_active", "ens_active"):
                model.eval()
                with torch.no_grad():
                    if isinstance(model, MCDropoutResNetMLP):
                        _, c_var = model.predict_with_uncertainty(Xn_cand, n_samples=10)
                        _, p1_var = model.predict_with_uncertainty(X_curr, n_samples=10)
                    else:
                        assert isinstance(model, DeepEnsembleResNet)
                        _, c_var = model.predict_with_uncertainty(Xn_cand)
                        _, p1_var = model.predict_with_uncertainty(X_curr)
                    top_v, sel = torch.topk(c_var, k=n_act, largest=True)
                    tau_v = float(top_v[-1].item())
                    p_base = float((c_var >= tau_v).float().mean().item())
                    unif_om = p1_var >= tau_v
                    act_om = torch.ones(n_act, dtype=torch.bool)
                    sel_np = sel.numpy()
                    X_a, Y_a, hit_rate = _simulate_mujoco_queries(
                        env_id, qp_cand[sel_np], qv_cand[sel_np], act_cand[sel_np], stiff_thr
                    )
                    w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_act)
                    X_curr = torch.cat([X_curr, (X_a - x_mean) / x_std], dim=0)
                    Y_curr = torch.cat([Y_curr, (Y_a - y_mean) / y_std], dim=0)
                    saved_buf = {
                        "X_all_n": X_curr.clone(),
                        "Y_all_n": Y_curr.clone(),
                        "w_mis": w_curr.clone(),
                        "hit_rate": hit_rate,
                    }
                    queried = True

            if queried:
                for opt in opts:
                    for g in opt.param_groups:
                        g["birth_epoch"] = ep

        for opt in opts:
            update_amr_cosine_lr(opt, ep, epochs)

        model.train()
        n_curr = X_curr.size(0)
        if isinstance(model, DeepEnsembleResNet):
            for member, opt in zip(model.members, opts):
                perm = torch.randperm(n_curr)
                for s in range(0, n_curr, batch_size):
                    idx = perm[s : s + batch_size]
                    bx, by = X_curr[idx], Y_curr[idx]
                    bw = w_curr[idx] if w_curr is not None else None
                    opt.zero_grad()
                    err = ((member(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                    opt.step()
        else:
            perm = torch.randperm(n_curr)
            opt = opts[0]
            for s in range(0, n_curr, batch_size):
                idx = perm[s : s + batch_size]
                bx, by = X_curr[idx], Y_curr[idx]
                bw = w_curr[idx] if w_curr is not None else None
                opt.zero_grad()
                if isinstance(model, NeuralAMRNet):
                    loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                    loss.backward()
                    model.update_conflict_stats()
                    model.clip_gradients(2.0)
                elif isinstance(model, FlatMoE):
                    pred, lb = model(bx)
                    err = ((pred - by) ** 2).mean(dim=-1)
                    mse_t = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss = mse_t + 1e-2 * lb
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                else:
                    err = ((model(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        if isinstance(model, NeuralAMRNet):
            model.step_epoch()

    train_wall_s = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        Xn_te = (bundle["X_te"] - x_mean) / x_std
        pred_n, aflops, _, zrates = _predict_with_flops(model, Xn_te)
        pred = pred_n * y_std + y_mean
        sq_err = (((pred - bundle["Y_te"]) / y_std) ** 2).mean(dim=-1)
        stiff_te: torch.Tensor = bundle["stiff_te"]

    mppi_ret, traces = _evaluate_mppi_episodes(
        model, env_id, x_mean, x_std, y_mean, y_std, seed=seed, n_episodes=4, max_steps=300
    )

    patch_counts = (
        [lvl.num_patches for lvl in model.levels if isinstance(lvl, RefinementLevel)]
        if isinstance(model, NeuralAMRNet)
        else []
    )

    return {
        "name": job["name"],
        "arch": arch,
        "seed": seed,
        "params": count_parameters(model),
        "active_flops": aflops,
        "zoom_rates": zrates,
        "patch_counts": patch_counts,
        "hit_rate": hit_rate,
        "train_wall_s": train_wall_s,
        "mse_all": float(sq_err.mean().item()),
        "mse_contact": float(sq_err[stiff_te].mean().item()),
        "mse_swing": float(sq_err[~stiff_te].mean().item()),
        "mppi_return": mppi_ret,
        "traces": traces,
        "saved_buf": saved_buf,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "norm_stats": (x_mean.cpu(), x_std.cpu(), y_mean.cpu(), y_std.cpu()),
    }


@torch.no_grad()
def _measure_mppi_control_hz(
    arch: str,
    state_dict: dict[str, torch.Tensor],
    norm_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    env_id: str,
    obs_sample: np.ndarray,
    in_dim: int,
    out_dim: int,
    act_dim: int,
    device_str: str,
    n_repeats: int = 15,
) -> float:
    """Measures isolated, contention-free real-time MPPI (`B=512 x H=25`) control frequency (Hz)."""
    dev = torch.device(device_str)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    model = _build_4b_model(arch, in_dim, out_dim)
    model.load_state_dict(state_dict, strict=True)
    model.to(dev).eval()
    xm, xs, ym, ys = [t.to(dev) for t in norm_stats]
    mean_seq = torch.zeros(25, act_dim, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(123)

    for _ in range(3):
        _, mean_seq = mppi_plan_action(model, obs_sample, mean_seq, xm, xs, ym, ys, env_id, gen)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    times_s: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _, mean_seq = mppi_plan_action(model, obs_sample, mean_seq, xm, xs, ym, ys, env_id, gen)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_s.append(time.perf_counter() - t0)

    median_s = float(np.median(times_s))
    return 1.0 / max(median_s, 1e-6)


def _run_single_mujoco_env(env_id: str, seeds: list[int], max_workers: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n" + "-" * 155, flush=True)
    print(
        f"BENCHMARK 4B ({env_id}): 15,000 Env Steps (8K Uniform + 7K Active) -> MPPI Planner (B=512 x H=25, 300-Step Episodes)",
        flush=True,
    )
    print("-" * 155, flush=True)
    bundle = build_mujoco_phase1_and_candidates(env_id, n_phase1=8000, n_candidates=45000, n_test=3000, seed=42)
    in_dim = int(bundle["obs_dim"] + bundle["act_dim"])
    out_dim = int(bundle["obs_dim"] + 1)
    act_dim = int(bundle["act_dim"])
    obs_sample = bundle["X_te"][0, : bundle["obs_dim"]].numpy()

    print(
        f"  {env_id} ({in_dim}D -> {out_dim}D) | Stiff Floor Impact (F>={bundle['stiff_force_thr']:.0f}N) on test: "
        f"{bundle['stiff_te'].float().mean().item()*100:.1f}% | Workers: {max_workers} | CUDA GPU: {torch.cuda.is_available()}",
        flush=True,
    )

    stage1 = [
        ("ResNetMLP (Med, 15K Unif)", "unif_15k", "resnet_med"),
        ("ResNetMLP (Large, 15K Unif)", "unif_15k", "resnet_large"),
        ("MultiScaleFourierMLP (15K Unif)", "unif_15k", "fourier"),
        ("FlatMoE (6x44 top-2, 15K Unif)", "unif_15k", "moe"),
        ("MCDropout (10-pass Active, 8K+7K)", "mc_active", "mcdropout"),
        ("DeepEnsemble (5x Med Active, 8K+7K)", "ens_active", "ensemble"),
        ("NeuralAMR (Static 15K Unif)", "unif_15k", "amr"),
        ("NeuralAMR (Active Gate, 8K+7K)", "amr_active", "amr"),
        ("NeuralAMR (Tree-AMR k=4, 8K+7K)", "amr_active", "tree_amr"),
    ]

    jobs1 = [
        {"name": name, "mode": mode, "arch": arch, "seed": s, "bundle": bundle}
        for name, mode, arch in stage1
        for s in seeds
    ]

    ctx = mp.get_context("spawn")
    by_name: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in stage1}
    with cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        for res in pool.map(_train_and_eval_4b_job, jobs1):
            by_name[res["name"]].append(res)

    cross = [
        ("ResNet-L + Ensemble Data (8K+7K)", "DeepEnsemble (5x Med Active, 8K+7K)"),
        ("ResNet-L + ActiveAMR Data (8K+7K)", "NeuralAMR (Active Gate, 8K+7K)"),
    ]
    jobs2 = []
    for cname, sname in cross:
        by_name[cname] = []
        sruns = {r["seed"]: r for r in by_name[sname]}
        for s in seeds:
            jobs2.append(
                {
                    "name": cname,
                    "mode": "prebuf_15k",
                    "arch": "resnet_large",
                    "seed": s,
                    "bundle": bundle,
                    "pre_buf": sruns[s]["saved_buf"],
                }
            )

    with cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        for res in pool.map(_train_and_eval_4b_job, jobs2):
            by_name[res["name"]].append(res)

    order = [
        "ResNetMLP (Med, 15K Unif)",
        "FlatMoE (6x44 top-2, 15K Unif)",
        "MultiScaleFourierMLP (15K Unif)",
        "ResNetMLP (Large, 15K Unif)",
        "NeuralAMR (Static 15K Unif)",
        "MCDropout (10-pass Active, 8K+7K)",
        "DeepEnsemble (5x Med Active, 8K+7K)",
        "ResNet-L + Ensemble Data (8K+7K)",
        "NeuralAMR (Active Gate, 8K+7K)",
        "NeuralAMR (Tree-AMR k=4, 8K+7K)",
        "ResNet-L + ActiveAMR Data (8K+7K)",
    ]

    has_cuda = torch.cuda.is_available()
    summaries: list[dict[str, Any]] = []
    for name in order:
        runs = sorted(by_name[name], key=lambda r: r["seed"])
        r0 = runs[0]
        hz_cpu = _measure_mppi_control_hz(
            r0["arch"], r0["state_dict"], r0["norm_stats"], env_id, obs_sample, in_dim, out_dim, act_dim, "cpu"
        )
        hz_gpu = (
            _measure_mppi_control_hz(
                r0["arch"], r0["state_dict"], r0["norm_stats"], env_id, obs_sample, in_dim, out_dim, act_dim, "cuda"
            )
            if has_cuda
            else 0.0
        )

        af = float(np.mean([r["active_flops"] for r in runs]))
        hit = float(np.mean([r["hit_rate"] * 100.0 for r in runs]))
        m_all = float(np.mean([r["mse_all"] for r in runs]))
        m_con = float(np.mean([r["mse_contact"] for r in runs]))
        m_swg = float(np.mean([r["mse_swing"] for r in runs]))
        ret_m = float(np.mean([r["mppi_return"] for r in runs]))
        ret_s = float(np.std([r["mppi_return"] for r in runs]))

        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = []
            for d in range(max_L):
                zr_d = np.mean([r["zoom_rates"][d] * 100 for r in runs if len(r["zoom_rates"]) > d])
                pc_d = int(round(float(np.mean([r["patch_counts"][d] for r in runs if len(r["patch_counts"]) > d]))))
                p_tag = f"({pc_d}p)" if pc_d > 1 else ""
                zm.append(f"d{d+1}{p_tag}:{zr_d:4.1f}%")
            z_str = f" [{', '.join(zm)}]"

        gpu_str = f"/{hz_gpu:4.1f}Hz(GPU)" if has_cuda else ""
        print(
            f"  {name:<35} | FLOPs:{af:7.0f} | Enrich:{hit:4.1f}% | "
            f"1-Step:{m_all:.4f} (Impact:{m_con:.4f}, Swing:{m_swg:.4f}) | "
            f"MPPI Return:{ret_m:6.1f}+-{ret_s:5.1f} | Ctrl:{hz_cpu:4.1f}Hz(CPU){gpu_str}{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "env_id": env_id,
                "active_flops": af,
                "enrich_pct": hit,
                "mse_all": m_all,
                "mse_contact": m_con,
                "mse_swing": m_swg,
                "mppi_return": ret_m,
                "mppi_std": ret_s,
                "hz_cpu": hz_cpu,
                "hz_gpu": hz_gpu,
                "runs": runs,
            }
        )

    return summaries, bundle


def run_benchmark_4b(
    seeds: list[int], out_dir: Path, max_workers: int, env_filter: str = "all"
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    hop_sum: list[dict[str, Any]] = []
    hop_b: dict[str, Any] = {}
    che_sum: list[dict[str, Any]] = []
    che_b: dict[str, Any] = {}
    if env_filter in ("all", "Hopper-v5"):
        hop_sum, hop_b = _run_single_mujoco_env("Hopper-v5", seeds, max_workers)
        out["Hopper-v5"] = hop_sum
    if env_filter in ("all", "HalfCheetah-v5"):
        che_sum, che_b = _run_single_mujoco_env("HalfCheetah-v5", seeds, max_workers)
        out["HalfCheetah-v5"] = che_sum
    if env_filter == "all":
        _plot_benchmark_4b(hop_sum, hop_b, che_sum, che_b, out_dir)
    return out


def _plot_benchmark_4b(
    hop_sum: list[dict[str, Any]],
    hop_b: dict[str, Any],
    che_sum: list[dict[str, Any]],
    che_b: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.2), dpi=160)
    use_gpu_hz = torch.cuda.is_available() and any(s["hz_gpu"] > 0 for s in hop_sum)

    styles = {
        "ResNetMLP (Med, 15K Unif)": ("o", "#868e96"),
        "ResNetMLP (Large, 15K Unif)": ("o", "#495057"),
        "MultiScaleFourierMLP (15K Unif)": ("s", "#1971c2"),
        "FlatMoE (6x44 top-2, 15K Unif)": ("^", "#e67700"),
        "MCDropout (10-pass Active, 8K+7K)": ("P", "#f08c00"),
        "DeepEnsemble (5x Med Active, 8K+7K)": ("D", "#1864ab"),
        "NeuralAMR (Static 15K Unif)": ("v", "#ae3ec9"),
        "NeuralAMR (Active Gate, 8K+7K)": ("d", "#e03131"),
        "NeuralAMR (Tree-AMR k=4, 8K+7K)": ("*", "#2b8a3e"),
        "ResNet-L + ActiveAMR Data (8K+7K)": ("X", "#0b7285"),
    }

    for row, (env_id, sums, bundle) in enumerate([("Hopper-v5", hop_sum, hop_b), ("HalfCheetah-v5", che_sum, che_b)]):
        # Col 1: Real-Time MPPI Control Frequency (Hz) vs Episodic Return
        ax0 = axes[row, 0]
        for sm in sums:
            if sm["name"] in styles:
                mk, col = styles[sm["name"]]
                hz_val = sm["hz_gpu"] if use_gpu_hz else sm["hz_cpu"]
                ax0.errorbar(
                    hz_val,
                    sm["mppi_return"],
                    yerr=sm["mppi_std"],
                    fmt=mk,
                    color=col,
                    markersize=13.5 if mk == "*" else 8.0,
                    capsize=3,
                    label=sm["name"],
                )
        hz_lbl = "CUDA GPU" if use_gpu_hz else "Onboard CPU"
        ax0.set_xlabel(f"{hz_lbl} MPPI Control Freq (Hz, B=512×H=25)")
        ax0.set_ylabel("Closed-Loop Episodic Return (higher = better)")
        ax0.set_title(f"{env_id}: Control Frequency (Hz) vs. MPPI Return", fontweight="bold", fontsize=9.8)
        ax0.grid(True, alpha=0.3)
        if row == 0:
            ax0.legend(fontsize=6.4, loc="lower left")

        # Col 2: Inference Active FLOPs vs Stiff Contact-Impact MSE
        ax1 = axes[row, 1]
        for sm in sums:
            if sm["name"] in styles:
                mk, col = styles[sm["name"]]
                ax1.plot(
                    sm["active_flops"],
                    sm["mse_contact"],
                    marker=mk,
                    color=col,
                    markersize=13.5 if mk == "*" else 8.0,
                    linestyle="None",
                    label=sm["name"],
                )
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Inference Active FLOPs / Step (log scale)")
        ax1.set_ylabel(f"Stiff Ground-Impact MSE (F >= {bundle['stiff_force_thr']:.0f}N)")
        ax1.set_title(f"{env_id}: Compute vs. Stiff Contact-Frame Error", fontweight="bold", fontsize=9.8)
        ax1.grid(True, alpha=0.3)

        # Col 3: Closed-Loop MPPI Telemetry + Autonomous Tree-AMR Contact Zoom
        ax2 = axes[row, 2]
        amr_sm = next(s for s in sums if s["name"] == "NeuralAMR (Tree-AMR k=4, 8K+7K)")
        tr = amr_sm["runs"][0]["traces"][0]
        forces = np.array(tr["force"])
        depths = tr["depth"]
        t_steps = np.arange(len(forces))
        ax2.plot(t_steps, forces, color="#343a40", lw=1.5, label="MuJoCo Floor |F_contact| (N)")
        ax2.axhline(bundle["stiff_force_thr"], color="#1971c2", ls="--", lw=1.1, label="Stiff Impact Threshold")
        for ti, dv in enumerate(depths):
            if dv >= 1:
                ax2.axvspan(ti, ti + 1, color="#ffa94d" if dv == 1 else "#ff6b6b", alpha=0.32)
        ax2.set_xlabel("Closed-Loop MPPI Step t")
        ax2.set_ylabel("Ground Reaction Force (N)")
        ax2.set_title(
            f"{env_id}: Tree-AMR MPPI Gait Impacts & Zoom (Return={tr['return']:.0f})",
            fontweight="bold",
            fontsize=9.6,
        )
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    out_p = out_dir / "exp04b_mujoco_mppi_control.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"\n  Saved MuJoCo MPPI World-Model control diagnostic plot -> {out_p}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=["all", "4a", "4b"], default="all")
    parser.add_argument("--env", choices=["all", "Hopper-v5", "HalfCheetah-v5"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--workers",
        type=int,
        default=min(10, max(1, (os.cpu_count() or 4) - 2)),
        help="Parallel CPU worker processes across (model, seed) runs.",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    if args.bench in ("all", "4a"):
        run_benchmark_4a(args.seeds, out_dir, max_workers=args.workers)
    if args.bench in ("all", "4b"):
        run_benchmark_4b(args.seeds, out_dir, max_workers=args.workers, env_filter=args.env)

    print(
        f"\nCompleted Experiment 04 Phase 2 Robotics Suite ({args.bench}, seeds={args.seeds}) "
        f"in {time.perf_counter() - t_all:.1f}s",
        flush=True,
    )

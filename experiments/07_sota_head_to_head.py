"""
Experiment 07: Head-to-Head & Plug-In Comparisons Against Domain-Specific SOTA
===============================================================================
Directly stress-tests Manifold-Localized Neural AMR (`NeuralAMRNet` & `Tree-AMR`)
against published domain-specific state-of-the-art architectures across five
suites (`7A`–`7E`) — candidly mapping both where specialized spatial, physics,
convolutional, and full-mesh operators win and where `NeuralAMR` excels
standalone or as a plug-in module:

  Suite 7A — Dimensionality Crossover vs. Multi-Resolution Hash Grids:
    Compares `Instant-NGP` (`2^d` hypercube multilinear hash encoding; Muller et al.,
    SIGGRAPH 2022) and `Simplicial-NGP` (`d + 1` Kuhn-simplex lattice hash encoding;
    PermutoSDF-style high-D lattice; Rosu & Behnke, CVPR 2023) against `ResNetMLP`,
    `MultiScaleFourierMLP`, and `NeuralAMRNet` on a non-axis-aligned curved shock +
    wavepacket manifold across dimensions `d in {2, 3, 5, 8, 16, 24}`.

  Suite 7B — Real Hardware Contact vs. Physics-Structured LCP ContactNets:
    Compares black-box `NeuralAMRNet` against Pfrommer et al. (CoRL 2020) physics-
    structured `LCPContactNet` (differentiable SE(3) polytope signed-distance +
    Coulomb-cone Linear/Nonlinear Complementarity solver, both learned-polytope
    from non-CAD initialization and oracle-CAD upper bound) and a plug-in
    `Hybrid LCP + NeuralAMR` residual contact model on the public UPenn DAIR Lab
    570-toss hardware cube dataset (`25%` active budget and `100%` full dataset).

  Suite 7C — PDEBench Compressible Shocks vs. Localized & Anti-Aliased Operators:
    Compares `NeuralAMR` against `ModernResUNet1d` (Gupta & Brandstetter, TMLR 2023)
    and anti-aliased `CNO1d` (Convolutional Neural Operator; Raonic et al.,
    NeurIPS 2023) alongside `SpacetimeFNO1d` under both identical `32,000` scattered
    spacetime sensor labels (across all 176 trajectories) and `100%` (`1.80M`-point)
    full-grid supervision, plus sparse `256`-point shock-ROI query latency.

  Suite 7D — AirfRANS Unstructured CFD vs. Transolver (ICML 2024) & PointNet:
    Compares standalone coordinate `NeuralAMR` against full-mesh geometric neural
    operators — official AirfRANS `PointNet` (Bonnet et al., NeurIPS 2022) and
    `Transolver` Physics-Attention (Wu et al., ICML 2024) — under both `40K` sparse
    vertex supervision (including `Transolver + ActiveAMR Labels`) and `100%` (`980K`
    vertex) full-mesh supervision (including `Transolver + NeuralAMR Local Head`).

  Suite 7E — AirfRANS Unstructured CFD vs. Transolver-3 (ICML 2026):
    Evaluates official `Transolver-3` (Zhou, Wu et al., ICML 2026, `arXiv:2602.04940`:
    Faster Slice & Deslice via matrix associativity, Geometry Slice Tiling, Two-Stage
    Physical State Caching, and `n = 256` Geometry Amortized Training) paired with
    `NeuralAMR` MIS-unbiased slice quadrature (`node_mass`), `40K` `ActiveAMR` labels,
    and a `2.85%`-duty-cycle `Transolver-3 + NeuralAMR Head`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_amr import (
    MultiScaleFourierMLP,
    NeuralAMRNet,
    RefinementCore,
    ResNetMLP,
    count_parameters,
    update_amr_cosine_lr,
)
from manifold_amr.conflict import calibrated_tau_eff
from manifold_amr.gates import LocalizedZoomGate

torch.set_flush_denormal(True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exp05_module() -> Any:
    spec = importlib.util.spec_from_file_location("exp05", REPO_ROOT / "experiments" / "05_public_pde_shocks.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =====================================================================
# Shared Timing, MIS Weighting, and Training Utilities
# =====================================================================
def compute_mis_weights(
    unif_in_omega: torch.Tensor,
    act_in_omega: torch.Tensor,
    p_base: float,
    n_open_act: int,
) -> torch.Tensor:
    """Exact Veach-Guibas MIS balance-heuristic weights normalized to mean 1."""
    n_u = int(unif_in_omega.numel())
    n_a = int(act_in_omega.numel())
    n_tot = n_u + n_a
    if n_a == 0 or n_open_act <= 0 or p_base <= 1e-6 or p_base >= 0.999:
        return torch.ones(n_tot, dtype=torch.float32, device=unif_in_omega.device)

    alpha_eff = (n_u + max(0, n_a - n_open_act)) / float(n_tot)
    beta_eff = n_open_act / float(n_tot)
    in_om = torch.cat([unif_in_omega.bool(), act_in_omega.bool()], dim=0)
    q_over_p = torch.where(
        in_om,
        torch.full_like(in_om, alpha_eff + beta_eff / p_base, dtype=torch.float32),
        torch.full_like(in_om, alpha_eff, dtype=torch.float32),
    )
    w = 1.0 / q_over_p.clamp_min(1e-6)
    return w / w.mean().clamp_min(1e-8)


def time_forward_ms(fn: Any, x: torch.Tensor, warmup: int = 8, iters: int = 30) -> float:
    """Measures median forward wall-clock latency in milliseconds (CUDA events on GPU)."""
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
            times: list[float] = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                _ = fn(x)
                ev1.record()
                torch.cuda.synchronize(x.device)
                times.append(float(ev0.elapsed_time(ev1)))
            return float(np.median(times))
        t_cpu: list[float] = []
        for _ in range(max(5, iters // 3)):
            t0 = time.perf_counter()
            _ = fn(x)
            t_cpu.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(t_cpu))


def train_point_dense(
    model: nn.Module,
    X_n: torch.Tensor,
    Y_n: torch.Tensor,
    weights: torch.Tensor | None,
    epochs: int,
    batch_size: int = 1024,
    lr: float = 2.5e-3,
    wd: float = 1e-4,
    seed: int = 0,
) -> None:
    dev = next(model.parameters()).device
    N = X_n.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    model.train()
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(7000 + seed * 97 + ep)
        perm = torch.randperm(N, generator=g).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            pred = model(X_n[idx])
            sq = ((pred - Y_n[idx]) ** 2).mean(dim=-1)
            loss = (sq * weights[idx]).mean() if weights is not None else sq.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


def train_point_amr(
    model: NeuralAMRNet,
    opt: torch.optim.Optimizer,
    X_n: torch.Tensor,
    Y_n: torch.Tensor,
    weights: torch.Tensor | None,
    ep_start: int,
    ep_end: int,
    total_epochs: int,
    base_lr: float,
    batch_size: int = 1024,
    min_epochs_split: int = 8,
    seed: int = 0,
    reset_birth: bool = False,
) -> None:
    dev = next(model.parameters()).device
    N = X_n.size(0)
    if reset_birth:
        for pg in opt.param_groups:
            pg["birth_epoch"] = ep_start
            pg["initial_lr"] = base_lr
    model.train()
    tail_guard = max(2, total_epochs // 10)
    for ep in range(ep_start, ep_end + 1):
        update_amr_cosine_lr(opt, ep, total_epochs)
        g = torch.Generator(device="cpu").manual_seed(9000 + seed * 131 + ep)
        perm = torch.randperm(N, generator=g).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_n[idx]
            yb = Y_n[idx]
            wb = weights[idx] if weights is not None else None
            opt.zero_grad()
            loss, _ = model.compute_training_loss(xb, yb, sample_weights=wb)
            loss.backward()
            model.update_conflict_stats()
            model.clip_gradients(2.0)
            opt.step()
        model.step_epoch()
        if ep <= total_epochs - tail_guard:
            model.maybe_subdivide(epoch=ep, optimizer=opt, lr=base_lr, min_epochs_before_split=min_epochs_split)


# =====================================================================
# SUITE 7A: Multi-Resolution Hash Grids (Instant-NGP & Simplicial-NGP)
# =====================================================================
_HASH_PRIMES = (
    1,
    2654435761,
    805459861,
    3674653429,
    2097192037,
    1434869437,
    2165219737,
    122420729,
    1640531513,
    2654435789,
    975313579,
    3141592653,
    2718281829,
    1618033989,
    2236067977,
    1732050807,
    1414213561,
    2449489743,
    2645751311,
    3316624793,
    3464101615,
    3605551275,
    3741657387,
    3872983347,
)


class InstantNGPHashGrid(nn.Module):
    """
    Exact Multi-Resolution Spatial Hash Encoding (Muller et al., SIGGRAPH 2022).
    Uses `L` geometric resolution levels `N_l` with `2^d`-corner hypercube multilinear
    interpolation (`O(L * 2^d)` lookups per sample; intractable for `d >= 14`).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_levels: int = 8,
        features_per_level: int = 2,
        log2_hashmap_size: int = 14,
        n_min: int = 6,
        n_max: int = 96,
        mlp_width: int = 64,
        mlp_layers: int = 2,
    ):
        super().__init__()
        if in_dim > 12:
            raise ValueError(f"Instant-NGP 2^d hypercube interpolation exceeds memory for d={in_dim} (2^d={2**in_dim})")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_levels = num_levels
        self.features_per_level = features_per_level
        self.table_size = 1 << log2_hashmap_size
        self.mlp_width = mlp_width
        self.mlp_layers = mlp_layers

        b = math.exp((math.log(n_max) - math.log(n_min)) / max(1, num_levels - 1))
        res = [int(math.floor(n_min * (b**lvl))) for lvl in range(num_levels)]
        self.register_buffer("resolutions", torch.tensor(res, dtype=torch.float32))

        primes = torch.tensor(_HASH_PRIMES[:in_dim], dtype=torch.int64)
        self.register_buffer("primes", primes)

        # Precompute `(2^d, d)` binary corner offsets in {0, 1}^d
        n_corners = 1 << in_dim
        bits = ((torch.arange(n_corners, dtype=torch.int64).unsqueeze(1) >> torch.arange(in_dim)) & 1)
        self.register_buffer("corner_offsets", bits)

        self.embeddings = nn.ParameterList(
            [
                nn.Parameter(torch.empty(self.table_size, features_per_level).uniform_(-1e-4, 1e-4))
                for _ in range(num_levels)
            ]
        )

        enc_dim = num_levels * features_per_level + in_dim
        layers: list[nn.Module] = [nn.Linear(enc_dim, mlp_width), nn.SiLU()]
        for _ in range(mlp_layers - 1):
            layers.extend([nn.Linear(mlp_width, mlp_width), nn.SiLU()])
        layers.append(nn.Linear(mlp_width, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        # Map normalized coordinates into `[0, 1]^d` via smooth scaled bounding box
        u01 = torch.clamp(x_norm * 0.25 + 0.5, 0.0, 0.99999)  # (B, d)
        B, d = u01.shape
        primes: torch.Tensor = self.primes  # type: ignore[assignment]
        offsets: torch.Tensor = self.corner_offsets  # type: ignore[assignment]
        resolutions: torch.Tensor = self.resolutions  # type: ignore[assignment]

        feat_list = [x_norm]
        for lvl, emb in enumerate(self.embeddings):
            n_res = float(resolutions[lvl].item())
            scaled = u01 * n_res  # (B, d)
            i0 = torch.floor(scaled).to(torch.int64)  # (B, d)
            frac = scaled - i0.to(scaled.dtype)  # (B, d)

            # Corners: (B, 2^d, d)
            c_idx = i0.unsqueeze(1) + offsets.unsqueeze(0)
            # Spatial XOR hash: xor_j (c_j * prime_j) mod table_size
            hashed = torch.zeros((B, offsets.size(0)), dtype=torch.int64, device=x_norm.device)
            for j in range(d):
                hashed = torch.bitwise_xor(hashed, c_idx[:, :, j] * primes[j])
            hashed = torch.remainder(hashed, self.table_size)

            # Multilinear weights: prod_j (frac_j if offset_j == 1 else (1 - frac_j))
            off_f = offsets.to(frac.dtype).unsqueeze(0)  # (1, 2^d, d)
            f_exp = frac.unsqueeze(1)  # (B, 1, d)
            w = torch.prod(off_f * f_exp + (1.0 - off_f) * (1.0 - f_exp), dim=-1, keepdim=True)  # (B, 2^d, 1)

            vals = emb[hashed]  # (B, 2^d, F)
            interp = (vals * w).sum(dim=1)  # (B, F)
            feat_list.append(interp)

        return self.mlp(torch.cat(feat_list, dim=-1))

    def flops_per_sample(self) -> float:
        n_corners = 1 << self.in_dim
        hash_fl = self.num_levels * n_corners * (2 * self.in_dim + 3 * self.features_per_level)
        enc_dim = self.num_levels * self.features_per_level + self.in_dim
        mlp_fl = 2 * enc_dim * self.mlp_width + (self.mlp_layers - 1) * 2 * self.mlp_width * self.mlp_width + 2 * self.mlp_width * self.out_dim
        return float(hash_fl + mlp_fl)


class SimplicialNGPHashGrid(nn.Module):
    """
    High-Dimensional Kuhn-Simplex Lattice Multi-Resolution Hash Encoding
    (`d + 1` simplex vertices per level instead of `2^d`; PermutoSDF-style high-D extension,
    Rosu & Behnke, CVPR 2023). Runs in `O(L * d)` across arbitrary dimensions `d <= 24+`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_levels: int = 8,
        features_per_level: int = 2,
        log2_hashmap_size: int = 14,
        n_min: int = 6,
        n_max: int = 96,
        mlp_width: int = 64,
        mlp_layers: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_levels = num_levels
        self.features_per_level = features_per_level
        self.table_size = 1 << log2_hashmap_size
        self.mlp_width = mlp_width
        self.mlp_layers = mlp_layers

        b = math.exp((math.log(n_max) - math.log(n_min)) / max(1, num_levels - 1))
        res = [int(math.floor(n_min * (b**lvl))) for lvl in range(num_levels)]
        self.register_buffer("resolutions", torch.tensor(res, dtype=torch.float32))
        self.register_buffer("primes", torch.tensor(_HASH_PRIMES[:in_dim], dtype=torch.int64))

        self.embeddings = nn.ParameterList(
            [
                nn.Parameter(torch.empty(self.table_size, features_per_level).uniform_(-1e-4, 1e-4))
                for _ in range(num_levels)
            ]
        )
        enc_dim = num_levels * features_per_level + in_dim
        layers: list[nn.Module] = [nn.Linear(enc_dim, mlp_width), nn.SiLU()]
        for _ in range(mlp_layers - 1):
            layers.extend([nn.Linear(mlp_width, mlp_width), nn.SiLU()])
        layers.append(nn.Linear(mlp_width, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        u01 = torch.clamp(x_norm * 0.25 + 0.5, 0.0, 0.99999)
        B, d = u01.shape
        primes: torch.Tensor = self.primes  # type: ignore[assignment]
        resolutions: torch.Tensor = self.resolutions  # type: ignore[assignment]

        feat_list = [x_norm]
        for lvl, emb in enumerate(self.embeddings):
            n_res = float(resolutions[lvl].item())
            scaled = u01 * n_res
            i0 = torch.floor(scaled).to(torch.int64)  # (B, d)
            frac = scaled - i0.to(scaled.dtype)  # (B, d)

            # Freudenthal-Kuhn simplex decomposition: sort fractional coords descending
            f_sorted, order = torch.sort(frac, dim=-1, descending=True)  # (B, d)
            # Barycentric weights w_0 = 1 - f_(0), w_k = f_(k-1) - f_(k), w_d = f_(d-1)
            ones = torch.ones((B, 1), dtype=frac.dtype, device=frac.device)
            zeros = torch.zeros((B, 1), dtype=frac.dtype, device=frac.device)
            w = torch.cat([ones, f_sorted], dim=-1) - torch.cat([f_sorted, zeros], dim=-1)  # (B, d + 1)

            # Construct d + 1 simplex vertices via cumulative unit steps along sorted axes
            # step_mat[b, k, order[b, j]] = 1 for j < k
            eye_steps = F.one_hot(order, num_classes=d).to(torch.int64)  # (B, d, d)
            zero_row = torch.zeros((B, 1, d), dtype=torch.int64, device=x_norm.device)
            cum_steps = torch.cat([zero_row, torch.cumsum(eye_steps, dim=1)], dim=1)  # (B, d + 1, d)
            verts = i0.unsqueeze(1) + cum_steps  # (B, d + 1, d)

            hashed = torch.zeros((B, d + 1), dtype=torch.int64, device=x_norm.device)
            for j in range(d):
                hashed = torch.bitwise_xor(hashed, verts[:, :, j] * primes[j])
            hashed = torch.remainder(hashed, self.table_size)

            vals = emb[hashed]  # (B, d + 1, F)
            interp = (vals * w.unsqueeze(-1)).sum(dim=1)
            feat_list.append(interp)

        return self.mlp(torch.cat(feat_list, dim=-1))

    def flops_per_sample(self) -> float:
        hash_fl = self.num_levels * (self.in_dim + 1) * (2 * self.in_dim + 3 * self.features_per_level)
        enc_dim = self.num_levels * self.features_per_level + self.in_dim
        mlp_fl = 2 * enc_dim * self.mlp_width + (self.mlp_layers - 1) * 2 * self.mlp_width * self.mlp_width + 2 * self.mlp_width * self.out_dim
        return float(hash_fl + mlp_fl)


def _sample_curved_shock_manifold(n_pts: int, dim: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates `n_pts` in `[-1, 1]^dim` with a non-axis-aligned curved shock + localized
    high-frequency wavepacket spanning all `dim` coordinates (`~13%` shock measure across any `dim`).
    """
    g_dir = torch.Generator(device="cpu").manual_seed(2026 + dim * 17)
    v1 = torch.randn(dim, generator=g_dir)
    u1 = v1 / v1.norm()
    v2 = torch.randn(dim, generator=g_dir)
    v2 = v2 - (v2 @ u1) * u1
    u2 = v2 / v2.norm().clamp_min(1e-6)
    u1 = u1.to(device)
    u2 = u2.to(device)

    g_pts = torch.Generator(device="cpu").manual_seed(seed)
    X = (torch.rand((n_pts, dim), generator=g_pts) * 2.0 - 1.0).to(device)
    s = X @ u1
    t = X @ u2
    # Zero-mean isotropic quadratic curvature `sum(x_j^2 - 1/3) / sqrt(d)` keeps variance independent of d!
    quad = ((X * X - (1.0 / 3.0)).sum(dim=-1)) * (0.22 / math.sqrt(float(dim)))
    gamma = s + 0.35 * torch.sin(math.pi * t) + quad - 0.10

    # Measure-invariant localized 2D-subspace vortex pocket (`~11%` active measure across ALL dimensions d = 2..24!)
    rad = torch.sqrt((s - 0.25) ** 2 + (t + 0.20) ** 2)
    vortex = 0.85 * torch.exp(-0.5 * (rad / 0.14) ** 2) * torch.cos(40.0 * rad)

    y = (
        0.30 * torch.sin(1.5 * s) * torch.cos(1.2 * t)
        + 0.85 * torch.tanh(gamma / 0.022)
        + 0.65 * torch.exp(-0.5 * (gamma / 0.065) ** 2) * torch.sin(28.0 * gamma)
        + vortex
    )
    shock_mask = (gamma.abs() <= 0.10) | (rad <= 0.24)
    return X, y.unsqueeze(-1), shock_mask


def run_suite_7a_dimension_crossover(device: torch.device, seeds: list[int], quick: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SUITE 7A: MULTI-RESOLUTION HASH GRIDS (INSTANT-NGP & SIMPLICIAL-NGP) vs. NEURAL-AMR ACROSS d")
    print("=" * 96)
    dims = [2, 5, 16] if quick else [2, 3, 5, 8, 16, 24]
    n_tr = 2048 if quick else 20480
    n_te = 2048 if quick else 16384
    epochs = 12 if quick else 80
    bs = 512 if quick else 2048

    results_by_dim: dict[str, dict[str, Any]] = {}
    for d in dims:
        # Calibrate HashGrid finest resolution N_max to sample density `N_tr^(1/d)` so 3D NGP isn't voxel-starved!
        n_max_ngp = 96 if d == 2 else (28 if d == 3 else 14)
        per_model: dict[str, list[dict[str, float]]] = {}
        for seed in seeds:
            X_tr, Y_tr, _ = _sample_curved_shock_manifold(n_tr, d, seed=1000 + seed * 37 + d, device=device)
            X_te, Y_te, shock_te = _sample_curved_shock_manifold(n_te, d, seed=8000 + seed * 37 + d, device=device)

            x_mean = X_tr.mean(dim=0, keepdim=True)
            x_std = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
            y_mean = Y_tr.mean(dim=0, keepdim=True)
            y_std = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)

            Xn_tr = (X_tr - x_mean) / x_std
            Yn_tr = (Y_tr - y_mean) / y_std
            Xn_te = (X_te - x_mean) / x_std

            candidates: list[tuple[str, nn.Module | None]] = [
                (
                    "Instant-NGP (2^d HashGrid)",
                    InstantNGPHashGrid(d, 1, n_max=n_max_ngp).to(device) if d <= 8 else None,
                ),
                ("Simplicial-NGP (d+1 HashGrid)", SimplicialNGPHashGrid(d, 1, n_max=n_max_ngp).to(device)),
                ("ResNetMLP (Large)", ResNetMLP(d, 1, width=96, num_blocks=3).to(device)),
                ("MultiScaleFourierMLP", MultiScaleFourierMLP(d, 1, width=72, num_blocks=3).to(device)),
            ]

            for m_name, m_obj in candidates:
                if m_obj is None:
                    continue
                lr = 8e-3 if "NGP" in m_name else 4e-3
                wd = 1e-6 if "NGP" in m_name else 1e-4
                train_point_dense(m_obj, Xn_tr, Yn_tr, None, epochs=epochs, batch_size=bs, lr=lr, wd=wd, seed=seed)
                m_obj.eval()
                with torch.no_grad():
                    pred = m_obj(Xn_te) * y_std + y_mean
                    sq = ((pred - Y_te) / y_std).squeeze(-1) ** 2
                lat = time_forward_ms(m_obj, Xn_te[: min(8192, n_te)])
                per_model.setdefault(m_name, []).append(
                    {
                        "all_mse": float(sq.mean().item()),
                        "shock_mse": float(sq[shock_te].mean().item()),
                        "flops": float(m_obj.flops_per_sample()),  # type: ignore[operator]
                        "lat_ms": lat,
                        "params": float(count_parameters(m_obj)),
                    }
                )

            # NeuralAMRNet
            amr = NeuralAMRNet(
                d, 1, coarse_width=40, refine_width=64, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=5e-4
            ).to(device)
            opt_a = torch.optim.AdamW(amr.parameters(), lr=4.5e-3, weight_decay=1e-4)
            for pg in opt_a.param_groups:
                pg["initial_lr"] = 4.5e-3
                pg["birth_epoch"] = 1
            train_point_amr(
                amr, opt_a, Xn_tr, Yn_tr, None, 1, epochs, epochs, 4.5e-3,
                batch_size=bs, min_epochs_split=max(3, epochs // 8), seed=seed,
            )
            amr.eval()
            with torch.no_grad():
                pred_a, st_a = amr(Xn_te, return_stats=True)
                pred_phys = pred_a * y_std + y_mean
                sq_a = ((pred_phys - Y_te) / y_std).squeeze(-1) ** 2
            lat_a = time_forward_ms(amr, Xn_te[: min(8192, n_te)])
            per_model.setdefault("NeuralAMRNet", []).append(
                {
                    "all_mse": float(sq_a.mean().item()),
                    "shock_mse": float(sq_a[shock_te].mean().item()),
                    "flops": float(st_a.active_flops),
                    "lat_ms": lat_a,
                    "params": float(count_parameters(amr)),
                }
            )

        dim_summary: dict[str, Any] = {}
        print(f"\n--- Dimension d = {d} ({n_tr:,} train pts) ---")
        for m_name in [
            "Instant-NGP (2^d HashGrid)",
            "Simplicial-NGP (d+1 HashGrid)",
            "ResNetMLP (Large)",
            "MultiScaleFourierMLP",
            "NeuralAMRNet",
        ]:
            if m_name not in per_model:
                dim_summary[m_name] = {"oom": True}
                print(f"  {m_name:<30s} | OOM / Intractable (2^{d} = {2**d:,} corners/level)")
                continue
            recs = per_model[m_name]
            am = float(np.mean([r["all_mse"] for r in recs]))
            astd = float(np.std([r["all_mse"] for r in recs]))
            sm = float(np.mean([r["shock_mse"] for r in recs]))
            fl = float(np.mean([r["flops"] for r in recs]))
            lt = float(np.mean([r["lat_ms"] for r in recs]))
            pr = int(round(float(np.mean([r["params"] for r in recs]))))
            dim_summary[m_name] = {
                "oom": False,
                "all_mse_mean": am,
                "all_mse_std": astd,
                "shock_mse_mean": sm,
                "flops": fl,
                "lat_ms": lt,
                "params": pr,
            }
            print(
                f"  {m_name:<30s} | Params: {pr:>7,d} | FLOPs: {fl:>8,.0f} | Lat: {lt:>5.2f} ms | "
                f"All MSE: {am:.5f} ± {astd:.5f} | Shock MSE: {sm:.5f}",
                flush=True,
            )
        results_by_dim[str(d)] = dim_summary

    return {"dims": dims, "results_by_dim": results_by_dim}


# =====================================================================
# SUITE 7B: Physics-Structured LCP ContactNet (Pfrommer et al., CoRL'20)
# =====================================================================
def _ensure_contactnets_data() -> dict[str, Any]:
    cn_dir = REPO_ROOT / "data" / "contact-nets"
    toss_dir = cn_dir / "data" / "tosses_processed"
    param_file = cn_dir / "data" / "params_processed" / "experiment.json"
    if not (toss_dir.is_dir() and param_file.is_file() and len(list(toss_dir.glob("*.pt"))) >= 570):
        cn_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                "https://github.com/DAIRLab/contact-nets.git", str(cn_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(cn_dir), "sparse-checkout", "set", "data/tosses_processed", "data/params_processed"],
            check=True,
        )

    with open(param_file) as f:
        params = json.load(f)
    dt = float(params["dt"])
    g_val = float(params["g"])
    vertices = torch.tensor(params["vertices"], dtype=torch.float32)

    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(570, generator=gen).tolist()
    train_ids = perm[:420]
    test_ids = perm[456:]

    def _extract(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        s13_list, x15_list, y_list, trajs = [], [], [], []
        for idx in ids:
            raw = torch.load(toss_dir / f"{idx}.pt", weights_only=False).float()[0, :, :13]
            trajs.append(raw)
            sc, sn = raw[:-1], raw[1:]
            v_free = sc[:, 7:13].clone()
            v_free[:, 2] = v_free[:, 2] - g_val * dt
            imp = sn[:, 7:13] - v_free
            s13_list.append(sc)
            x15_list.append(_encode_cube_15d(sc))
            y_list.append(imp)
        return torch.cat(s13_list, dim=0), torch.cat(x15_list, dim=0), torch.cat(y_list, dim=0), trajs

    S_pool, X_pool, Y_pool, _ = _extract(train_ids)
    S_te, X_te, Y_te, test_trajs = _extract(test_ids)
    stiff_pool = Y_pool.norm(dim=-1) >= 2.5
    stiff_te = Y_te.norm(dim=-1) >= 2.5
    return {
        "dt": dt,
        "g_val": g_val,
        "params_raw": params,
        "vertices": vertices,
        "S_pool": S_pool,
        "X_pool": X_pool,
        "Y_pool": Y_pool,
        "stiff_pool": stiff_pool,
        "S_te": S_te,
        "X_te": X_te,
        "Y_te": Y_te,
        "stiff_te": stiff_te,
        "test_trajs": test_trajs,
    }


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion `(w, x, y, z)` `(B, 4)` -> rotation matrix `R` `(B, 3, 3)`."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=1,
    )


def _encode_cube_15d(s13: torch.Tensor) -> torch.Tensor:
    R = _quat_to_rotmat(s13[:, 3:7])
    rot6d = torch.cat([R[:, :, 0], R[:, :, 1]], dim=-1)
    return torch.cat([s13[:, 0:3], rot6d, s13[:, 7:13]], dim=-1)


def _step_cube_se3(s13: torch.Tensor, pred_impulse: torch.Tensor, dt: float, g_val: float) -> torch.Tensor:
    pos = s13[:, 0:3]
    q = s13[:, 3:7]
    vel = s13[:, 7:13]

    v_next = vel.clone()
    v_next[:, 2] = v_next[:, 2] - g_val * dt
    v_next = v_next + pred_impulse
    pos_next = pos + dt * v_next[:, 0:3]

    qr, qi, qj, qk = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    gamma_r = 0.5 * torch.stack(
        [
            torch.cat([-qi, -qj, -qk], dim=-1),
            torch.cat([qr, -qk, qj], dim=-1),
            torch.cat([qk, qr, -qi], dim=-1),
            torch.cat([-qj, qi, qr], dim=-1),
        ],
        dim=1,
    )
    dq = torch.bmm(gamma_r, v_next[:, 3:6].unsqueeze(-1)).squeeze(-1)
    q_next = q + dt * dq
    q_next = q_next / q_next.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([pos_next, q_next, v_next], dim=-1)


class LCPContactNet(nn.Module):
    """
    Physics-Structured Polytope SE(3) ContactNet (Pfrommer et al., CoRL 2020).
    Learns 8 body-frame contact vertices `p_k`, ground plane `(n_hat, h_0)`, mass-normalized
    inverse body inertia `I_body^{-1}`, Coulomb friction `mu`, restitution `e`, and Baumgarte
    compliance, solving the 24-variable Coulomb-cone Nonlinear Complementarity Problem (NCP)
    via unrolled batched proximal block-Jacobi iterations (`exact 0.0` mid-air impulse at eval!).
    """

    def __init__(
        self,
        dt: float,
        g_val: float,
        oracle_cad: bool = False,
        num_iters: int = 14,
        seed: int = 0,
    ):
        super().__init__()
        self.dt = dt
        self.g_val = g_val
        self.num_iters = num_iters

        signs = torch.tensor(
            [
                [-1.0, -1.0, 1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        if oracle_cad:
            self.body_vertices = nn.Parameter(signs.clone(), requires_grad=False)
            # True mass-normalized inverse inertia: m / I = 0.37 / 0.295 = 1.2542
            self.log_inv_inertia = nn.Parameter(torch.full((3,), math.log(0.37 / 0.295)), requires_grad=True)
            self.raw_mu = nn.Parameter(torch.tensor(math.log(math.exp(0.18) - 1.0)))
            self.raw_rest = nn.Parameter(torch.tensor(math.log(0.125 / (0.6 - 0.125))))
        else:
            # Zero-CAD initialization: generic perturbed `0.78` box + unknown inertia/friction/restitution
            g = torch.Generator().manual_seed(777 + seed)
            init_v = signs * 0.78 + 0.08 * torch.randn((8, 3), generator=g)
            self.body_vertices = nn.Parameter(init_v)
            self.log_inv_inertia = nn.Parameter(torch.zeros(3))
            self.raw_mu = nn.Parameter(torch.tensor(math.log(math.exp(0.30) - 1.0)))
            self.raw_rest = nn.Parameter(torch.tensor(0.0))

        self.plane_tilt = nn.Parameter(torch.zeros(2))
        self.plane_offset = nn.Parameter(torch.tensor(0.0))
        self.log_baumgarte = nn.Parameter(torch.tensor(math.log(0.65)))
        self.soft_beta: float = 10.0  # Annealed during training; hard exact complementarity in eval()!

    def _contact_frame(self) -> torch.Tensor:
        # Orthonormal frame `[n_hat, t1_hat, t2_hat]^T` in `(3, 3)`
        nx, ny = 0.15 * torch.tanh(self.plane_tilt[0]), 0.15 * torch.tanh(self.plane_tilt[1])
        n_raw = torch.stack([nx, ny, torch.ones_like(nx)])
        n_hat = n_raw / n_raw.norm().clamp_min(1e-8)
        e_x = torch.tensor([1.0, 0.0, 0.0], device=n_hat.device, dtype=n_hat.dtype)
        t1 = e_x - (e_x @ n_hat) * n_hat
        t1 = t1 / t1.norm().clamp_min(1e-8)
        t2 = torch.linalg.cross(n_hat, t1)
        return torch.stack([n_hat, t1, t2], dim=0)  # (3, 3)

    def forward_s13(self, s13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(pred_impulse (B, 6), phi_next_est (B, 8))` in physical velocity units."""
        B = s13.size(0)
        pos = s13[:, 0:3]  # (B, 3)
        R = _quat_to_rotmat(s13[:, 3:7])  # (B, 3, 3)
        vel = s13[:, 7:13]  # (B, 6)

        v_free = vel.clone()
        v_free[:, 2] = v_free[:, 2] - self.g_val * self.dt

        F_c = self._contact_frame()  # (3, 3): rows [n, t1, t2]
        n_hat = F_c[0]

        # World vertex offsets r_k = R @ p_k -> (B, 8, 3)
        p_body = self.body_vertices  # (8, 3)
        r_world = torch.einsum("bij,kj->bki", R, p_body)
        v_world = pos.unsqueeze(1) + r_world  # (B, 8, 3)
        phi = torch.einsum("bki,i->bk", v_world, n_hat) - self.plane_offset  # (B, 8)

        # Build SE(3) Jacobian J in `(B, 24, 6)` mapping `[v_lin_world(3), omega_body(3)]` -> `[v_n, v_t1, v_t2]` per vertex
        # Linear block: I_3 projected onto F_c -> F_c broadcast to (B, 8, 3, 3)
        J_lin = F_c.view(1, 1, 3, 3).expand(B, 8, 3, 3)
        # Angular block: `-F_c @ R @ [p_k]_x`. Notice `-[p_k]_x @ omega = omega x p_k`.
        px, py, pz = p_body[:, 0], p_body[:, 1], p_body[:, 2]
        ze = torch.zeros_like(px)
        neg_skew = torch.stack(
            [
                torch.stack([ze, pz, -py], dim=-1),
                torch.stack([-pz, ze, px], dim=-1),
                torch.stack([py, -px, ze], dim=-1),
            ],
            dim=1,
        )  # (8, 3, 3) = `-[p_k]_x`
        FR = torch.einsum("ci,bij->bcj", F_c, R)  # (B, 3, 3)
        J_ang = torch.einsum("bci,kij->bkcj", FR, neg_skew)  # (B, 8, 3, 3)
        J = torch.cat([J_lin, J_ang], dim=-1).reshape(B, 24, 6)  # (B, 24, 6)

        inv_I = torch.exp(self.log_inv_inertia.clamp(-2.0, 2.5))
        m_inv_diag = torch.cat([torch.ones(3, device=s13.device, dtype=s13.dtype), inv_I], dim=0)  # (6,)
        JM_inv = J * m_inv_diag.view(1, 1, 6)  # (B, 24, 6)
        G = torch.bmm(JM_inv, J.transpose(1, 2))  # (B, 24, 24) Delassus matrix

        # Contact-frame free velocity `J @ v_free` -> (B, 8, 3)
        vc_free = torch.bmm(J, v_free.unsqueeze(-1)).squeeze(-1).view(B, 8, 3)
        vc_pre = torch.bmm(J, vel.unsqueeze(-1)).squeeze(-1).view(B, 8, 3)

        rest = 0.60 * torch.sigmoid(self.raw_rest)
        mu = F.softplus(self.raw_mu).clamp(0.01, 1.5)
        baum = torch.exp(self.log_baumgarte.clamp(-2.5, 0.5))

        # Moreau time-stepping gap-velocity bias `b`: contact closes at end of step if `phi + dt * v_n,free <= 0`
        # When `phi > 0` (above table), `phi / dt` prevents impulse unless `v_n,free < -phi / dt`.
        # When `phi < 0` (slightly penetrating), Baumgarte stabilization `baum * phi / dt` pushes out gently.
        gap_bias = torch.where(phi >= 0.0, phi / self.dt, baum * phi / self.dt)
        b_n = vc_free[:, :, 0] + gap_bias + rest * torch.clamp(vc_pre[:, :, 0], max=0.0)
        b_vec = torch.stack([b_n, vc_free[:, :, 1], vc_free[:, :, 2]], dim=-1).view(B, 24)

        # Diagonal preconditioner for damped block-Jacobi proximal Coulomb-cone LCP solver
        diag_G = torch.diagonal(G, dim1=1, dim2=2).view(B, 8, 3).clamp_min(1e-3)
        step_n = 0.45 / diag_G[:, :, 0]
        step_t = 0.45 / (0.5 * (diag_G[:, :, 1] + diag_G[:, :, 2]))

        lam = torch.zeros((B, 8, 3), device=s13.device, dtype=s13.dtype)
        for _ in range(self.num_iters):
            res = (torch.bmm(G, lam.view(B, 24, 1)).squeeze(-1) + b_vec).view(B, 8, 3)
            cand_n = lam[:, :, 0] - step_n * res[:, :, 0]
            if self.training:
                lam_n = F.softplus(cand_n, beta=self.soft_beta)
            else:
                lam_n = torch.clamp(cand_n, min=0.0)

            cand_t = lam[:, :, 1:3] - step_t.unsqueeze(-1) * res[:, :, 1:3]
            t_norm = torch.sqrt((cand_t * cand_t).sum(dim=-1, keepdim=True) + 1e-10)
            cone_rad = (mu * lam_n).unsqueeze(-1)
            scale = torch.clamp(cone_rad / t_norm, max=1.0)
            lam_t = cand_t * scale
            lam = torch.cat([lam_n.unsqueeze(-1), lam_t], dim=-1)

        pred_imp = torch.bmm(JM_inv.transpose(1, 2), lam.view(B, 24, 1)).squeeze(-1)  # (B, 6)
        vn_post = vc_free[:, :, 0] + (torch.bmm(G, lam.view(B, 24, 1)).squeeze(-1).view(B, 8, 3))[:, :, 0]
        phi_next = phi + self.dt * vn_post
        return pred_imp, phi_next

    def flops_per_sample(self) -> float:
        # R + J construction (~1,200) + Delassus G (2 * 24 * 6 * 24 = 6,912) + K * (2 * 24 * 24 + cone ~1,250)
        return float(1200 + 6912 + self.num_iters * (2 * 24 * 24 + 120))


class HybridLCPNeuralAMR(nn.Module):
    """
    Plug-in Gray-Box Hybrid: Pfrommer et al. `LCPContactNet` SE(3) rigid-body backbone
    plus a gated `NeuralAMR` localized contact residual `g_1(x) * Delta_f_1(x)` that
    activates strictly near impact (`g_1 == 0` in mid-air preserves exact ballistic flight!)
    to capture unmodeled hardware compliance, spin-slip friction, and Vicon filter dynamics.
    """

    ema_err: torch.Tensor

    def __init__(self, lcp: LCPContactNet, x_mean: torch.Tensor, x_std: torch.Tensor, y_std: torch.Tensor):
        super().__init__()
        self.lcp = lcp
        self.register_buffer("x_mean", x_mean.clone())
        self.register_buffer("x_std", x_std.clone())
        self.register_buffer("y_std", y_std.clone())
        self.in_proj = nn.Linear(21, 32)
        self.gate = LocalizedZoomGate(in_dim=21, feat_dim=32, hidden_dim=24)
        self.core = RefinementCore(in_dim=21, prev_width=32, out_dim=6, width=40, num_blocks=2, freq_scale=2.2)
        self.register_buffer("ema_err", torch.tensor(1.0))

    def _feat(self, s13: torch.Tensor, imp_lcp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_mean: torch.Tensor = self.x_mean  # type: ignore[assignment]
        x_std: torch.Tensor = self.x_std  # type: ignore[assignment]
        y_std: torch.Tensor = self.y_std  # type: ignore[assignment]
        x15_n = (_encode_cube_15d(s13) - x_mean) / x_std
        xf = torch.cat([x15_n, imp_lcp / y_std], dim=-1)  # (B, 21)
        h0 = F.silu(self.in_proj(xf))
        return xf, h0

    def forward_s13(self, s13: torch.Tensor) -> tuple[torch.Tensor, float]:
        y_std: torch.Tensor = self.y_std  # type: ignore[assignment]
        imp_lcp, _ = self.lcp.forward_s13(s13)
        xf, h0 = self._feat(s13, imp_lcp.detach())
        g1, _ = self.gate(xf, h0)
        active = g1.squeeze(-1) > 0.0
        zoom_rate = float(active.float().mean().item())
        if not self.training and not bool(active.any()):
            return imp_lcp, 0.0
        if not self.training:
            corr = torch.zeros_like(imp_lcp)
            corr[active] = g1[active] * (self.core(xf[active], h0[active])[0] * y_std)
            return imp_lcp + corr, zoom_rate
        corr = g1 * (self.core(xf, h0)[0] * y_std)
        return imp_lcp + corr, zoom_rate

    def active_flops(self, zoom_rate: float) -> float:
        base = self.lcp.flops_per_sample() + 2 * 21 * 32 + self.gate.flops_per_sample()
        return float(base + zoom_rate * self.core.flops_per_sample())


@torch.no_grad()
def _eval_contactnets_all(
    predict_imp_fn: Any,
    active_flops: float,
    params_cnt: int,
    data: dict[str, Any],
    ref_y_std: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    S_te = data["S_te"].to(device)
    Y_te = data["Y_te"].to(device)
    stiff_te = data["stiff_te"].to(device)
    dt: float = data["dt"]
    g_val: float = data["g_val"]
    vertices = data["vertices"].to(device)
    test_trajs: list[torch.Tensor] = data["test_trajs"]

    pred_imp = predict_imp_fn(S_te)
    sq_err = (((pred_imp - Y_te) / ref_y_std) ** 2).mean(dim=-1)

    # Vectorized parallel closed-loop rollout across all 114 unseen hardware tosses!
    n_tr = len(test_trajs)
    max_T = max(t.size(0) for t in test_trajs)
    padded = torch.zeros((n_tr, max_T, 13), device=device)
    lengths = torch.zeros(n_tr, dtype=torch.int64, device=device)
    for i, tr in enumerate(test_trajs):
        L = tr.size(0)
        padded[i, :L] = tr.to(device)
        lengths[i] = L

    s_curr = padded[:, 0, :].clone()
    sim_all = torch.zeros_like(padded)
    sim_all[:, 0, :] = s_curr
    for t_i in range(1, max_T):
        imp_t = predict_imp_fn(s_curr)
        s_curr = _step_cube_se3(s_curr, imp_t, dt, g_val)
        sim_all[:, t_i, :] = s_curr

    pos_ints, ang_ints, pen_ints = [], [], []
    for i in range(n_tr):
        L = int(lengths[i].item())
        sim_tr = sim_all[i, :L]
        gt_tr = padded[i, :L]
        pos_err = (sim_tr[:, 0:3] - gt_tr[:, 0:3]).norm(dim=-1).mean().item() * 50.0
        # Geodesic SO(3) angle
        q1, q2 = gt_tr[:, 3:7], sim_tr[:, 3:7]
        q2_inv = torch.cat([q2[:, 0:1], -q2[:, 1:4]], dim=-1)
        w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        w2, x2, y2, z2 = q2_inv[:, 0], q2_inv[:, 1], q2_inv[:, 2], q2_inv[:, 3]
        rx = x1 * w2 + w1 * x2 - z1 * y2 + y1 * z2
        ry = y1 * w2 + z1 * x2 + w1 * y2 - x1 * z2
        rz = z1 * w2 - y1 * x2 + x1 * y2 + w1 * z2
        ang_err = (2.0 * torch.asin(torch.sqrt((rx * rx + ry * ry + rz * rz).clamp(0.0, 1.0 - 1e-7)))).mean().item() * (180.0 / math.pi)
        # Vertex z penetration
        R_s = _quat_to_rotmat(sim_tr[:, 3:7])
        vw = sim_tr[:, 0:3].unsqueeze(1) + torch.einsum("bij,kj->bki", R_s, vertices)
        min_z = vw[:, :, 2].min(dim=-1).values
        pen_err = (-min_z).clamp_min(0.0).mean().item() * 50.0
        pos_ints.append(pos_err)
        ang_ints.append(ang_err)
        pen_ints.append(pen_err)

    lat_ms = time_forward_ms(predict_imp_fn, S_te[: min(4096, S_te.size(0))])
    return {
        "params": float(params_cnt),
        "flops": float(active_flops),
        "lat_ms": lat_ms,
        "mse_all": float(sq_err.mean().item()),
        "mse_impact": float(sq_err[stiff_te].mean().item()),
        "mse_bulk": float(sq_err[~stiff_te].mean().item()),
        "pos_pct": float(np.mean(pos_ints)),
        "ang_deg": float(np.mean(ang_ints)),
        "pen_pct": float(np.mean(pen_ints)),
    }


def _train_lcp_model(
    lcp: LCPContactNet,
    S_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    weights: torch.Tensor | None,
    ref_y_std: torch.Tensor,
    epochs: int,
    batch_size: int = 512,
    lr: float = 1.5e-2,
    seed: int = 0,
) -> None:
    dev = S_tr.device
    N = S_tr.size(0)
    opt = torch.optim.AdamW([p for p in lcp.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    lcp.train()
    for ep in range(epochs):
        # Anneal soft-complementarity temperature `8 -> 75` so distant vertices get gradients early & sharp kinks late
        prog = ep / max(1.0, float(epochs - 1))
        lcp.soft_beta = 8.0 + 67.0 * (prog**1.5)
        g = torch.Generator(device="cpu").manual_seed(3100 + seed * 71 + ep)
        perm = torch.randperm(N, generator=g).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            pred_imp, phi_next = lcp.forward_s13(S_tr[idx])
            sq = (((pred_imp - Y_tr[idx]) / ref_y_std) ** 2).mean(dim=-1)
            # Pfrommer-style implicit non-penetration regularizer on post-step predicted gap
            pen_reg = 0.05 * (torch.clamp(-phi_next, min=0.0) ** 2).mean(dim=-1)
            row_loss = sq + pen_reg
            loss = (row_loss * weights[idx]).mean() if weights is not None else row_loss.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(lcp.parameters(), 3.0)
            opt.step()
        sched.step()


def _train_hybrid_lcp_amr(
    hyb: HybridLCPNeuralAMR,
    S_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    weights: torch.Tensor | None,
    ref_y_std: torch.Tensor,
    epochs: int,
    batch_size: int = 512,
    lr: float = 3e-3,
    seed: int = 0,
) -> None:
    dev = S_tr.device
    N = S_tr.size(0)
    # Decoupled AMR supervision: keep converged Level-0 SE(3) LCP physics trunk frozen (`sg(y_0)`)
    params = [
        {"params": list(hyb.in_proj.parameters()) + list(hyb.gate.parameters()), "lr": lr, "weight_decay": 1e-4},
        {"params": list(hyb.core.parameters()), "lr": lr, "weight_decay": 5e-4},
    ]
    opt = torch.optim.AdamW(params)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    tau_eff = calibrated_tau_eff(1.65, 6)
    pos_w = torch.tensor(2.0, device=dev)

    hyb.train()
    hyb.lcp.eval()
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(4200 + seed * 83 + ep)
        perm = torch.randperm(N, generator=g).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            sb = S_tr[idx]
            yb = Y_tr[idx]
            wb = weights[idx] if weights is not None else None
            opt.zero_grad()

            with torch.no_grad():
                imp_lcp, _ = hyb.lcp.forward_s13(sb)
                res_n = (yb - imp_lcp) / ref_y_std
                err_lcp = (res_n * res_n).mean(dim=-1)
                ema_curr = float(hyb.ema_err.item())
                hyb.ema_err.fill_(0.95 * ema_curr + 0.05 * float(err_lcp.mean().item()))

            xf, h0 = hyb._feat(sb, imp_lcp)
            g1, logits = hyb.gate(xf, h0)
            target_gate = (err_lcp > tau_eff * float(hyb.ema_err.item())).float().unsqueeze(-1)
            gate_bce = F.binary_cross_entropy_with_logits(logits, target_gate, pos_weight=pos_w, reduction="none").squeeze(-1)

            collar = ((logits.detach().squeeze(-1) > -1.2) | (target_gate.squeeze(-1) > 0.5)).float()
            core_pred, _ = hyb.core(xf, h0)
            core_mse = ((core_pred - res_n) ** 2).mean(dim=-1) * collar
            pred_tot = imp_lcp + g1 * (core_pred * ref_y_std)
            tot_mse = (((pred_tot - yb) / ref_y_std) ** 2).mean(dim=-1)

            row = tot_mse + 0.35 * core_mse + 0.08 * gate_bce
            loss = (row * wb).mean() if wb is not None else row.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(hyb.parameters(), 2.0)
            opt.step()
        sched.step()


def run_suite_7b_lcp_contactnets(device: torch.device, seeds: list[int], quick: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SUITE 7B: REAL HARDWARE CONTACTNETS — PHYSICS-STRUCTURED LCP (CoRL'20) vs. NEURAL-AMR")
    print("=" * 96)
    data = _ensure_contactnets_data()
    S_pool = data["S_pool"].to(device)
    X_pool = data["X_pool"].to(device)
    Y_pool = data["Y_pool"].to(device)
    S_te = data["S_te"].to(device)
    X_te = data["X_te"].to(device)
    dt: float = data["dt"]
    g_val: float = data["g_val"]

    N_pool = X_pool.size(0)
    n_p1 = 1200 if quick else int(round(0.10 * N_pool))
    n_p2 = 1800 if quick else int(round(0.15 * N_pool))
    ep_lcp = 10 if quick else 55
    ep_mlp_25 = 14 if quick else 95
    ep_mlp_100 = 10 if quick else 65

    records: dict[str, list[dict[str, float]]] = {}

    for seed in seeds:
        p_gen = torch.Generator(device="cpu").manual_seed(seed * 100 + 31)
        pool_perm = torch.randperm(N_pool, generator=p_gen).to(device)
        idx_p1 = pool_perm[:n_p1]
        idx_rem = pool_perm[n_p1 : (n_p1 + 6000 if quick else N_pool)]
        idx_unif25 = pool_perm[: (n_p1 + n_p2)]
        idx_100 = pool_perm[: (4000 if quick else N_pool)]

        ref_y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-3)
        x_mean_25 = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std_25 = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-4)
        y_mean_25 = Y_pool[idx_p1].mean(dim=0, keepdim=True)

        # ---- A. 25% Budget Regime (`10,858` transitions) ----
        # 1. NeuralAMR (Black-Box Active 25%)
        amr_25 = NeuralAMRNet(15, 6, coarse_width=32, refine_width=40, refine_blocks=2, child_weight_decay=4e-4, max_levels=2).to(device)
        opt_a25 = torch.optim.AdamW(amr_25.parameters(), lr=8e-3, weight_decay=1e-4)
        for pg in opt_a25.param_groups:
            pg["initial_lr"] = 8e-3
            pg["birth_epoch"] = 1
        ep_q = max(4, ep_mlp_25 // 3)
        Xn_p1 = (X_pool[idx_p1] - x_mean_25) / x_std_25
        Yn_p1 = (Y_pool[idx_p1] - y_mean_25) / ref_y_std
        train_point_amr(amr_25, opt_a25, Xn_p1, Yn_p1, None, 1, ep_q, ep_mlp_25, 8e-3, batch_size=512, min_epochs_split=max(2, ep_q // 2), seed=seed)
        if amr_25.num_refinement_levels == 0:
            amr_25.subdivide(optimizer=opt_a25, lr=8e-3, birth_epoch=ep_q)
            train_point_amr(amr_25, opt_a25, Xn_p1, Yn_p1, None, ep_q + 1, ep_q + 4, ep_mlp_25 + 4, 8e-3, batch_size=512, seed=seed)

        amr_25.eval()
        with torch.no_grad():
            Xn_rem = (X_pool[idx_rem] - x_mean_25) / x_std_25
            d_p1 = amr_25.inspect_gates(Xn_p1)["active_depth"] >= 1  # type: ignore[operator]
            g_info = amr_25.inspect_gates(Xn_rem)
            d_rem: torch.Tensor = g_info["active_depth"] >= 1  # type: ignore[assignment, operator]
            p_base = float(d_rem.float().mean().item())
            open_pos = torch.nonzero(d_rem, as_tuple=False).squeeze(-1)
            closed_pos = torch.nonzero(~d_rem, as_tuple=False).squeeze(-1)
            qg = torch.Generator(device="cpu").manual_seed(500 + seed)
            if open_pos.numel() >= n_p2:
                sel_rel = open_pos[torch.randperm(open_pos.numel(), generator=qg).to(device)[:n_p2]]
                n_open_act = n_p2
            else:
                n_open_act = int(open_pos.numel())
                need = n_p2 - n_open_act
                fill = closed_pos[torch.randperm(closed_pos.numel(), generator=qg).to(device)[:need]]
                sel_rel = torch.cat([open_pos, fill], dim=0)
            idx_act25 = torch.cat([idx_p1, idx_rem[sel_rel]], dim=0)
            w_mis25 = compute_mis_weights(d_p1, d_rem[sel_rel], p_base, n_open_act)

        Xn_act25 = (X_pool[idx_act25] - x_mean_25) / x_std_25
        Yn_act25 = (Y_pool[idx_act25] - y_mean_25) / ref_y_std
        train_point_amr(
            amr_25, opt_a25, Xn_act25, Yn_act25, w_mis25, ep_q + 1, ep_mlp_25, ep_mlp_25, 8e-3,
            batch_size=512, min_epochs_split=max(3, ep_q // 2), seed=seed + 10, reset_birth=True,
        )
        amr_25.eval()
        with torch.no_grad():
            _, st_a25 = amr_25((X_te - x_mean_25) / x_std_25, return_stats=True)
        ev_amr25 = _eval_contactnets_all(
            lambda s: amr_25((_encode_cube_15d(s) - x_mean_25) / x_std_25) * ref_y_std + y_mean_25,
            st_a25.active_flops, count_parameters(amr_25), data, ref_y_std, device,
        )
        records.setdefault("25% | NeuralAMR (Black-Box Active)", []).append(ev_amr25)

        # 2. ResNet-L + ActiveAMR Data (25% Black-Box)
        res_25 = ResNetMLP(15, 6, width=78, num_blocks=2).to(device)
        train_point_dense(res_25, Xn_act25, Yn_act25, w_mis25, epochs=ep_mlp_25, batch_size=512, lr=6e-3, seed=seed)
        res_25.eval()
        records.setdefault("25% | ResNet-L + ActiveAMR (Black-Box)", []).append(
            _eval_contactnets_all(
                lambda s: res_25((_encode_cube_15d(s) - x_mean_25) / x_std_25) * ref_y_std + y_mean_25,
                res_25.flops_per_sample(), count_parameters(res_25), data, ref_y_std, device,
            )
        )

        # 3. LCPContactNet (Learned Polytope, 0-CAD, 25% Unif)
        lcp_25 = LCPContactNet(dt, g_val, oracle_cad=False, num_iters=12, seed=seed).to(device)
        _train_lcp_model(lcp_25, S_pool[idx_unif25], Y_pool[idx_unif25], None, ref_y_std, epochs=ep_lcp, batch_size=1024, lr=2.0e-2, seed=seed)
        lcp_25.eval()
        records.setdefault("25% | LCPContactNet (CoRL'20, 0-CAD)", []).append(
            _eval_contactnets_all(
                lambda s: lcp_25.forward_s13(s)[0],
                lcp_25.flops_per_sample(), count_parameters(lcp_25), data, ref_y_std, device,
            )
        )

        # 4. Plug-In Hybrid LCP + NeuralAMR Residual (25% ActiveAMR)
        hyb_25 = HybridLCPNeuralAMR(
            LCPContactNet(dt, g_val, oracle_cad=False, num_iters=12, seed=seed).to(device), x_mean_25, x_std_25, ref_y_std
        ).to(device)
        _train_lcp_model(hyb_25.lcp, S_pool[idx_act25], Y_pool[idx_act25], w_mis25, ref_y_std, epochs=ep_lcp, batch_size=1024, lr=2.0e-2, seed=seed)
        _train_hybrid_lcp_amr(hyb_25, S_pool[idx_act25], Y_pool[idx_act25], w_mis25, ref_y_std, epochs=max(8, ep_lcp), batch_size=1024, lr=3.5e-3, seed=seed)
        hyb_25.eval()
        with torch.no_grad():
            _, zr_25 = hyb_25.forward_s13(S_te)
        records.setdefault("25% | Hybrid LCP + NeuralAMR (Plug-In)", []).append(
            _eval_contactnets_all(
                lambda s: hyb_25.forward_s13(s)[0],
                hyb_25.active_flops(zr_25), count_parameters(hyb_25), data, ref_y_std, device,
            )
        )

        # ---- B. 100% Full Dataset Regime (`43,433` transitions) ----
        x_mean_100 = X_pool[idx_100].mean(dim=0, keepdim=True)
        x_std_100 = X_pool[idx_100].std(dim=0, keepdim=True).clamp_min(1e-4)
        y_mean_100 = Y_pool[idx_100].mean(dim=0, keepdim=True)
        y_std_100 = Y_pool[idx_100].std(dim=0, keepdim=True).clamp_min(1e-3)
        Xn_100 = (X_pool[idx_100] - x_mean_100) / x_std_100
        Yn_100 = (Y_pool[idx_100] - y_mean_100) / y_std_100

        # 5. LCPContactNet (Learned Polytope 0-CAD, 100%)
        lcp_100 = LCPContactNet(dt, g_val, oracle_cad=False, num_iters=12, seed=seed).to(device)
        _train_lcp_model(lcp_100, S_pool[idx_100], Y_pool[idx_100], None, ref_y_std, epochs=ep_lcp, batch_size=2048, lr=2.2e-2, seed=seed)
        lcp_100.eval()
        records.setdefault("100% | LCPContactNet (CoRL'20, 0-CAD)", []).append(
            _eval_contactnets_all(
                lambda s: lcp_100.forward_s13(s)[0],
                lcp_100.flops_per_sample(), count_parameters(lcp_100), data, ref_y_std, device,
            )
        )

        # 6. LCPContactNet (Oracle CAD Vertices, 100%)
        lcp_cad = LCPContactNet(dt, g_val, oracle_cad=True, num_iters=12, seed=seed).to(device)
        _train_lcp_model(lcp_cad, S_pool[idx_100], Y_pool[idx_100], None, ref_y_std, epochs=max(6, ep_lcp // 2), batch_size=2048, lr=1.4e-2, seed=seed)
        lcp_cad.eval()
        records.setdefault("100% | LCPContactNet (Oracle CAD)", []).append(
            _eval_contactnets_all(
                lambda s: lcp_cad.forward_s13(s)[0],
                lcp_cad.flops_per_sample(), count_parameters(lcp_cad), data, ref_y_std, device,
            )
        )

        # 7. NeuralAMR (Black-Box, 100%)
        amr_100 = NeuralAMRNet(15, 6, coarse_width=32, refine_width=40, refine_blocks=2, child_weight_decay=4e-4, max_levels=2).to(device)
        opt_a100 = torch.optim.AdamW(amr_100.parameters(), lr=6e-3, weight_decay=1e-4)
        for pg in opt_a100.param_groups:
            pg["initial_lr"] = 6e-3
            pg["birth_epoch"] = 1
        train_point_amr(
            amr_100, opt_a100, Xn_100, Yn_100, None, 1, ep_mlp_100, ep_mlp_100, 6e-3,
            batch_size=2048, min_epochs_split=max(3, ep_mlp_100 // 5), seed=seed,
        )
        amr_100.eval()
        with torch.no_grad():
            _, st_a100 = amr_100((X_te - x_mean_100) / x_std_100, return_stats=True)
        records.setdefault("100% | NeuralAMR (Black-Box)", []).append(
            _eval_contactnets_all(
                lambda s: amr_100((_encode_cube_15d(s) - x_mean_100) / x_std_100) * y_std_100 + y_mean_100,
                st_a100.active_flops, count_parameters(amr_100), data, ref_y_std, device,
            )
        )

        # 8. Hybrid LCP + NeuralAMR Residual (100%)
        hyb_100 = HybridLCPNeuralAMR(lcp_100, x_mean_100, x_std_100, y_std_100).to(device)
        _train_hybrid_lcp_amr(hyb_100, S_pool[idx_100], Y_pool[idx_100], None, y_std_100, epochs=max(8, ep_lcp), batch_size=2048, lr=3.5e-3, seed=seed)
        hyb_100.eval()
        with torch.no_grad():
            _, zr_100 = hyb_100.forward_s13(S_te)
        ev_hyb100 = _eval_contactnets_all(
            lambda s: hyb_100.forward_s13(s)[0],
            hyb_100.active_flops(zr_100), count_parameters(hyb_100), data, ref_y_std, device,
        )
        records.setdefault("100% | Hybrid LCP + NeuralAMR (Plug-In)", []).append(ev_hyb100)
        print(f"  [7B Seed {seed} done] Hybrid-100% All MSE: {ev_hyb100['mse_all']:.4f}, Pen: {ev_hyb100['pen_pct']:.2f}%", flush=True)

    summary: dict[str, Any] = {}
    print(
        f"\n{'Model':<41s} | {'FLOPs':>7s} | {'All MSE':>8s} | {'Impact MSE':>10s} | "
        f"{'Pos %':>6s} | {'Rot deg':>7s} | {'Pen %':>6s}"
    )
    print("-" * 102)
    for name, recs in records.items():
        agg = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
        agg["mse_all_std"] = float(np.std([r["mse_all"] for r in recs]))
        agg["pen_pct_std"] = float(np.std([r["pen_pct"] for r in recs]))
        summary[name] = agg
        print(
            f"{name:<41s} | {agg['flops']:>7,.0f} | {agg['mse_all']:>8.4f} | {agg['mse_impact']:>10.4f} | "
            f"{agg['pos_pct']:>5.1f}% | {agg['ang_deg']:>6.1f}° | {agg['pen_pct']:>5.2f}%",
            flush=True,
        )
    return summary


# =====================================================================
# SUITE 7C: ModernResUNet1d (TMLR'23) & Anti-Aliased CNO1d (NeurIPS'23)
# =====================================================================
def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class _ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.norm1 = nn.GroupNorm(_gn_groups(c_in), c_in)
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size, padding=pad)
        self.norm2 = nn.GroupNorm(_gn_groups(c_out), c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size, padding=pad)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class ModernResUNet1d(nn.Module):
    """
    Modern Multi-Scale Residual 1D U-Net with GroupNorm, SiLU, and Bottleneck Self-Attention
    (Gupta & Brandstetter, TMLR 2023) — standard localized shock-capturing PDEBench baseline.
    """

    def __init__(self, in_ch: int = 6, out_ch: int = 3, base: int = 32):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base = base

        self.lift = nn.Conv1d(in_ch, base, kernel_size=3, padding=1)
        self.enc1 = _ResBlock1d(base, base)
        self.down1 = nn.Conv1d(base, base * 2, kernel_size=4, stride=2, padding=1)
        self.enc2 = _ResBlock1d(base * 2, base * 2)
        self.down2 = nn.Conv1d(base * 2, base * 4, kernel_size=4, stride=2, padding=1)
        self.mid1 = _ResBlock1d(base * 4, base * 4)
        self.mid_attn = nn.MultiheadAttention(base * 4, num_heads=4, batch_first=True)
        self.mid_ln = nn.LayerNorm(base * 4)
        self.up2 = nn.ConvTranspose1d(base * 4, base * 2, kernel_size=4, stride=2, padding=1)
        self.dec2 = _ResBlock1d(base * 4, base * 2)
        self.up1 = nn.ConvTranspose1d(base * 2, base, kernel_size=4, stride=2, padding=1)
        self.dec1 = _ResBlock1d(base * 2, base)
        self.head = nn.Sequential(nn.GroupNorm(_gn_groups(base), base), nn.SiLU(), nn.Conv1d(base, out_ch, kernel_size=1))

    def forward(self, grid_in: torch.Tensor) -> torch.Tensor:
        # grid_in: (B, NX, C_in)
        x = self.lift(grid_in.transpose(1, 2))
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        m = self.mid1(self.down2(e2))
        mt = self.mid_ln(m.transpose(1, 2))
        ma, _ = self.mid_attn(mt, mt, mt, need_weights=False)
        m = m + ma.transpose(1, 2)
        d2 = self.dec2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1).transpose(1, 2)

    def flops_per_point(self, nx: int = 256) -> float:
        b = self.base
        # Sum MACs * 2 across spatial scales 1, 1/2, 1/4 normalized per grid point
        fl: float = float(2 * self.in_ch * b * 3 + 2 * (2 * b * b * 5))  # lift + enc1
        fl += 0.5 * (2 * b * (2 * b) * 4 + 2 * (2 * (2 * b) * (2 * b) * 5))  # down1 + enc2
        fl += 0.25 * (2 * (2 * b) * (4 * b) * 4 + 2 * (2 * (4 * b) * (4 * b) * 5))  # down2 + mid1
        n_bot = max(1, nx // 4)
        fl += 0.25 * (8 * (4 * b) * (4 * b) + 4 * n_bot * (4 * b))  # bottleneck attention
        fl += 0.5 * (2 * (4 * b) * (2 * b) * 4 + 2 * (4 * b) * (2 * b) * 5 + 2 * (2 * b) * (2 * b) * 5 + 2 * (4 * b) * (2 * b))
        fl += 1.0 * (2 * (2 * b) * b * 4 + 2 * (2 * b) * b * 5 + 2 * b * b * 5 + 2 * (2 * b) * b)
        fl += 2 * b * self.out_ch
        return float(fl)


class _CNOAntiAliasedAct1d(nn.Module):
    """
    Bandlimited Anti-Aliased Activation Block from Convolutional Neural Operators
    (Raonic et al., NeurIPS 2023): Upsamples `2x` via bandlimited linear/Fourier-tapered
    filter, applies LeakyReLU nonlinearity above Nyquist, then applies an explicit 5-tap
    binomial/sinc low-pass filter before `2x` decimation to suppress shock aliasing.
    """

    def __init__(self) -> None:
        super().__init__()
        # Normalized 5-tap low-pass anti-aliasing filter `[1, 4, 6, 4, 1] / 16`
        lp = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        self.register_buffer("lp_kernel", lp.view(1, 1, 5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.size(1)
        x_up = F.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False)
        x_act = F.leaky_relu(x_up, negative_slope=0.1)
        kern: torch.Tensor = self.lp_kernel  # type: ignore[assignment]
        w = kern.to(x_act.dtype).expand(C, 1, 5)
        x_pad = F.pad(x_act, (2, 2), mode="replicate")
        return F.conv1d(x_pad, w, stride=2, groups=C)


class _CNOResBlock1d(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(ch, ch, kernel_size, padding=pad)
        self.bn1 = nn.GroupNorm(_gn_groups(ch), ch)
        self.act1 = _CNOAntiAliasedAct1d()
        self.conv2 = nn.Conv1d(ch, ch, kernel_size, padding=pad)
        self.bn2 = nn.GroupNorm(_gn_groups(ch), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return x + h


class CNO1d(nn.Module):
    """
    1D Convolutional Neural Operator (Raonic et al., NeurIPS 2023) with bandlimited
    anti-aliased upsample-activate-filter-downsample transitions across multi-scale levels.
    """

    def __init__(self, in_ch: int = 6, out_ch: int = 3, base: int = 32):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base = base

        self.lift = nn.Sequential(nn.Conv1d(in_ch, base, kernel_size=3, padding=1), _CNOAntiAliasedAct1d())
        self.enc1 = _CNOResBlock1d(base)
        self.down1 = nn.Conv1d(base, base * 2, kernel_size=4, stride=2, padding=1)
        self.act_d1 = _CNOAntiAliasedAct1d()
        self.enc2 = _CNOResBlock1d(base * 2)
        self.down2 = nn.Conv1d(base * 2, base * 4, kernel_size=4, stride=2, padding=1)
        self.act_d2 = _CNOAntiAliasedAct1d()
        self.mid = nn.Sequential(_CNOResBlock1d(base * 4), _CNOResBlock1d(base * 4))
        self.up2 = nn.Conv1d(base * 4, base * 2, kernel_size=3, padding=1)
        self.fuse2 = nn.Conv1d(base * 4, base * 2, kernel_size=1)
        self.dec2 = _CNOResBlock1d(base * 2)
        self.up1 = nn.Conv1d(base * 2, base, kernel_size=3, padding=1)
        self.fuse1 = nn.Conv1d(base * 2, base, kernel_size=1)
        self.dec1 = _CNOResBlock1d(base)
        self.head = nn.Sequential(_CNOAntiAliasedAct1d(), nn.Conv1d(base, out_ch, kernel_size=1))

    def forward(self, grid_in: torch.Tensor) -> torch.Tensor:
        x = self.lift(grid_in.transpose(1, 2))
        e1 = self.enc1(x)
        e2 = self.enc2(self.act_d1(self.down1(e1)))
        m = self.mid(self.act_d2(self.down2(e2)))
        u2 = F.interpolate(m, size=e2.size(-1), mode="linear", align_corners=False)
        d2 = self.dec2(self.fuse2(torch.cat([self.up2(u2), e2], dim=1)))
        u1 = F.interpolate(d2, size=e1.size(-1), mode="linear", align_corners=False)
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(u1), e1], dim=1)))
        return self.head(d1).transpose(1, 2)

    def flops_per_point(self) -> float:
        b = self.base
        fl: float = float(2 * self.in_ch * b * 3 + 2 * (2 * b * b * 5 + 20 * b))  # lift + enc1 + AA
        fl += 0.5 * (2 * b * (2 * b) * 4 + 2 * (2 * (2 * b) * (2 * b) * 5 + 20 * (2 * b)))
        fl += 0.25 * (2 * (2 * b) * (4 * b) * 4 + 2 * (2 * (2 * (4 * b) * (4 * b) * 5 + 20 * (4 * b))))
        fl += 0.5 * (2 * (4 * b) * (2 * b) * 3 + 2 * (4 * b) * (2 * b) + 2 * (2 * (2 * b) * (2 * b) * 5 + 20 * (2 * b)))
        fl += 1.0 * (2 * (2 * b) * b * 3 + 2 * (2 * b) * b + 2 * (2 * b * b * 5 + 20 * b))
        fl += 20 * b + 2 * b * self.out_ch
        return float(fl)


def _make_cns_grid_tensors(
    u_arr: np.ndarray,
    eta_arr: np.ndarray,
    x_coord: np.ndarray,
    t_coord: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    N_a, T, NX, _ = u_arr.shape
    Tm1 = T - 1
    u0 = u_arr[:, 0:1, :, :]
    u0_b = np.broadcast_to(u0, (N_a, Tm1, NX, 3))
    xg = np.broadcast_to(x_coord[None, None, :, None], (N_a, Tm1, NX, 1))
    tg = np.broadcast_to((t_coord[1:][None, :, None, None] / max(float(t_coord[-1]), 1e-6)), (N_a, Tm1, NX, 1))
    eg = np.broadcast_to((eta_arr[:, None, None, None] / 8.0), (N_a, Tm1, NX, 1))
    gin = np.concatenate([u0_b, xg, tg, eg], axis=-1).reshape(N_a * Tm1, NX, 6).astype(np.float32)
    gdy = (u_arr[:, 1:, :, :] - u0).reshape(N_a * Tm1, NX, 3).astype(np.float32)
    return torch.from_numpy(gin), torch.from_numpy(gdy)


def _train_and_eval_grid_operator(
    op_model: nn.Module,
    op_flops: float,
    gin_tr_n: torch.Tensor,
    gdy_tr_n: torch.Tensor,
    point_weights_grid: torch.Tensor | None,
    gin_te_n: torch.Tensor,
    Y_te_flat: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    shock_te: torch.Tensor,
    epochs: int,
    batch_slices: int,
    seed: int,
) -> dict[str, float]:
    dev = gin_tr_n.device
    if point_weights_grid is not None:
        # Train only on slices that contain >= 1 supervised point!
        has_pt = point_weights_grid.sum(dim=1) > 0
        tr_x = gin_tr_n[has_pt]
        tr_y = gdy_tr_n[has_pt]
        tr_w: torch.Tensor | None = point_weights_grid[has_pt]
    else:
        tr_x = gin_tr_n
        tr_y = gdy_tr_n
        tr_w = None

    opt = torch.optim.AdamW(op_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    N_sl = tr_x.size(0)
    op_model.train()
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(6100 + seed * 59 + ep)
        perm = torch.randperm(N_sl, generator=g).to(dev)
        for s in range(0, N_sl, batch_slices):
            idx = perm[s : s + batch_slices]
            opt.zero_grad()
            pred = op_model(tr_x[idx])
            sq = ((pred - tr_y[idx]) ** 2).mean(dim=-1)  # (B_sl, NX)
            if tr_w is not None:
                wb = tr_w[idx]
                loss = (sq * wb).sum() / wb.sum().clamp_min(1e-6)
            else:
                loss = sq.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(op_model.parameters(), 2.0)
            opt.step()
        sched.step()

    op_model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, gin_te_n.size(0), 128):
            preds.append(op_model(gin_te_n[s : s + 128]))
    pred_n = torch.cat(preds, dim=0).reshape(-1, 3)
    pred_phys = pred_n * y_std + y_mean
    sq_err = (((pred_phys - Y_te_flat) / y_std) ** 2).mean(dim=-1)

    NX = gin_te_n.size(1)
    n_20k_sl = max(1, 20480 // NX)
    lat_20k = time_forward_ms(op_model, gin_te_n[: min(gin_te_n.size(0), n_20k_sl)].contiguous())
    # Sparse 256-point scattered shock-front ROI query across 256 distinct (traj, t) slices:
    # A spatial grid operator MUST evaluate all 256 full spatial grids (256 * 256 = 65,536 pts)!
    n_roi_sl = min(256, gin_te_n.size(0))
    lat_roi256 = time_forward_ms(op_model, gin_te_n[:n_roi_sl].contiguous())

    return {
        "params": float(count_parameters(op_model)),
        "flops": float(op_flops),
        "lat_20k_ms": lat_20k,
        "lat_roi256_ms": lat_roi256,
        "all_mse": float(sq_err.mean().item()),
        "shock_mse": float(sq_err[shock_te].mean().item()),
        "smooth_mse": float(sq_err[~shock_te].mean().item()),
    }


def run_suite_7c_pdebench_shock_operators(
    cache_dir: Path,
    device: torch.device,
    seeds: list[int],
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SUITE 7C: PDEBENCH COMPRESSIBLE SHOCKS — MODERN RES-UNET & CNO (NeurIPS'23) vs. NEURAL-AMR")
    print("=" * 96)
    exp05 = _load_exp05_module()
    raw = exp05.load_pdebench_cns_dataset(cache_dir, n_shock=24 if quick else 160, n_visc=8 if quick else 60)
    u_tr, eta_tr = raw["u_tr"], raw["eta_tr"]
    u_te, eta_te = raw["u_te"], raw["eta_te"]
    x_coord, t_coord = raw["x_coord"], raw["t_coord"]

    X_pool, Y_pool, shock_pool = exp05.build_cns_point_features(u_tr, eta_tr, x_coord, t_coord)
    X_te, Y_te, shock_te = exp05.build_cns_point_features(u_te, eta_te, x_coord, t_coord)
    X_pool, Y_pool, shock_pool = X_pool.to(device), Y_pool.to(device), shock_pool.to(device)
    X_te, Y_te, shock_te = X_te.to(device), Y_te.to(device), shock_te.to(device)

    gin_tr, gdy_tr = _make_cns_grid_tensors(u_tr, eta_tr, x_coord, t_coord)
    gin_te, _ = _make_cns_grid_tensors(u_te, eta_te, x_coord, t_coord)
    gin_tr, gdy_tr, gin_te = gin_tr.to(device), gdy_tr.to(device), gin_te.to(device)
    N_slices, NX, _ = gin_tr.shape

    n_p1 = 1500 if quick else 14_000
    n_p2 = 1500 if quick else 18_000
    n_budget = n_p1 + n_p2
    ep_32k = 10 if quick else 55
    ep_p1 = max(4, ep_32k // 3)
    ep_full = 4 if quick else 20
    base_ch = 16 if quick else 32

    records: dict[str, list[dict[str, float]]] = {}

    for seed in seeds:
        gen = torch.Generator(device="cpu").manual_seed(100 + seed)
        perm = torch.randperm(X_pool.size(0), generator=gen).to(device)
        idx_p1 = perm[:n_p1]
        idx_unif = perm[:n_budget]
        rem_idx = perm[n_p1 : min(X_pool.size(0), n_p1 + (4000 if quick else 180_000))]

        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)

        in_mean_g = gin_tr.mean(dim=(0, 1), keepdim=True)
        in_std_g = gin_tr.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
        gin_tr_n = (gin_tr - in_mean_g) / in_std_g
        gin_te_n = (gin_te - in_mean_g) / in_std_g
        gdy_tr_n = (gdy_tr - y_mean.view(1, 1, 3)) / y_std.view(1, 1, 3)

        # Exact 32K scattered supervision mask over `(N_slices, NX)` — 100% identical labels across all 176 trajectories!
        mask_unif_flat = torch.zeros(X_pool.size(0), dtype=torch.float32, device=device)
        mask_unif_flat[idx_unif] = 1.0
        mask_unif_grid = mask_unif_flat.view(N_slices, NX)

        # 1. NeuralAMR (Active Gate, 32K) + ActiveAMR 32K Mask discovery
        Xn_p1 = (X_pool[idx_p1] - x_mean) / x_std
        Yn_p1 = (Y_pool[idx_p1] - y_mean) / y_std
        Xn_rem = (X_pool[rem_idx] - x_mean) / x_std
        Xn_te = (X_te - x_mean) / x_std

        amr_32k = NeuralAMRNet(
            48, 3, coarse_width=48, refine_width=56, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=2e-3
        ).to(device)
        opt_a = torch.optim.AdamW(amr_32k.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_a.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        train_point_amr(amr_32k, opt_a, Xn_p1, Yn_p1, None, 1, ep_p1, ep_32k, 2.5e-3, batch_size=2048, min_epochs_split=max(3, ep_p1 // 3), seed=seed)
        if amr_32k.num_refinement_levels == 0:
            amr_32k.subdivide(optimizer=opt_a, lr=2.5e-3, birth_epoch=ep_p1)
            train_point_amr(amr_32k, opt_a, Xn_p1, Yn_p1, None, ep_p1 + 1, ep_p1 + 4, ep_32k + 4, 2.5e-3, batch_size=2048, seed=seed)

        amr_32k.eval()
        with torch.no_grad():
            g_p1: torch.Tensor = amr_32k.inspect_gates(Xn_p1)["active_depth"] >= 1  # type: ignore[assignment, operator]
            g_rem: torch.Tensor = amr_32k.inspect_gates(Xn_rem)["active_depth"] >= 1  # type: ignore[assignment, operator]
        idx_act, fl_act, p_amr, n_open = exp05._select_active_pool_indices(rem_idx, Xn_rem, g_rem, n_p2, seed)
        w_amr = compute_mis_weights(g_p1, fl_act, p_amr, n_open)
        idx_tot_amr = torch.cat([idx_p1, idx_act], dim=0)
        Xn_amr = (X_pool[idx_tot_amr] - x_mean) / x_std
        Yn_amr = (Y_pool[idx_tot_amr] - y_mean) / y_std

        train_point_amr(
            amr_32k, opt_a, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_32k, ep_32k, 2.5e-3,
            batch_size=2048, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 20, reset_birth=True,
        )

        def _eval_coord_cns(m: nn.Module) -> dict[str, float]:
            m.eval()
            with torch.no_grad():
                if isinstance(m, NeuralAMRNet):
                    pr, st = m(Xn_te, return_stats=True)
                    fl = st.active_flops
                else:
                    pr = m(Xn_te)
                    fl = float(m.flops_per_sample())  # type: ignore[operator]
                pr_phys = pr * y_std + y_mean
                sq = (((pr_phys - Y_te) / y_std) ** 2).mean(dim=-1)
            lat_20k = time_forward_ms(m, Xn_te[: min(20480, Xn_te.size(0))].contiguous())
            lat_roi256 = time_forward_ms(m, Xn_te[: min(256, Xn_te.size(0))].contiguous())
            return {
                "params": float(count_parameters(m)),
                "flops": float(fl),
                "lat_20k_ms": lat_20k,
                "lat_roi256_ms": lat_roi256,
                "all_mse": float(sq.mean().item()),
                "shock_mse": float(sq[shock_te].mean().item()),
                "smooth_mse": float(sq[~shock_te].mean().item()),
            }

        records.setdefault("32K Scattered | NeuralAMR (Active Gate)", []).append(_eval_coord_cns(amr_32k))

        res_amr = ResNetMLP(48, 3, width=96, num_blocks=3).to(device)
        train_point_dense(res_amr, Xn_amr, Yn_amr, w_amr, epochs=ep_32k, batch_size=2048, lr=2.5e-3, seed=seed)
        records.setdefault("32K Scattered | ResNet-L + ActiveAMR", []).append(_eval_coord_cns(res_amr))

        # 2. Grid Operators under IDENTICAL 32K Scattered Sensor Supervision across all 176 trajectories
        fno_32 = exp05.SpacetimeFNO1d(in_ch=6, out_ch=3, width=24 if quick else 40, modes=12 if quick else 20, num_layers=3 if quick else 4).to(device)
        records.setdefault("32K Scattered | SpacetimeFNO1d (ICLR'21)", []).append(
            _train_and_eval_grid_operator(
                fno_32, fno_32.flops_per_point(NX), gin_tr_n, gdy_tr_n, mask_unif_grid,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_32k, batch_slices=128, seed=seed,
            )
        )

        unet_32 = ModernResUNet1d(in_ch=6, out_ch=3, base=base_ch).to(device)
        records.setdefault("32K Scattered | ModernResUNet1d (TMLR'23)", []).append(
            _train_and_eval_grid_operator(
                unet_32, unet_32.flops_per_point(NX), gin_tr_n, gdy_tr_n, mask_unif_grid,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_32k, batch_slices=128, seed=seed,
            )
        )

        cno_32 = CNO1d(in_ch=6, out_ch=3, base=base_ch).to(device)
        records.setdefault("32K Scattered | CNO1d (NeurIPS'23 Unif)", []).append(
            _train_and_eval_grid_operator(
                cno_32, cno_32.flops_per_point(), gin_tr_n, gdy_tr_n, mask_unif_grid,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_32k, batch_slices=128, seed=seed,
            )
        )

        # Plug-in: CNO1d supervised on NeuralAMR's 32K Active Shock Mask + MIS balance weights!
        mask_amr_flat = torch.zeros(X_pool.size(0), dtype=torch.float32, device=device)
        mask_amr_flat[idx_tot_amr] = w_amr
        cno_amr32 = CNO1d(in_ch=6, out_ch=3, base=base_ch).to(device)
        records.setdefault("32K Scattered | CNO1d + ActiveAMR Sensors", []).append(
            _train_and_eval_grid_operator(
                cno_amr32, cno_amr32.flops_per_point(), gin_tr_n, gdy_tr_n, mask_amr_flat.view(N_slices, NX),
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_32k, batch_slices=128, seed=seed + 10,
            )
        )

        # ---- B. Full-Grid 100% Supervision Regime (`1,802,240` pts = all 7,040 slices) ----
        fno_full = exp05.SpacetimeFNO1d(in_ch=6, out_ch=3, width=24 if quick else 40, modes=12 if quick else 20, num_layers=3 if quick else 4).to(device)
        records.setdefault("100% Full Grid | SpacetimeFNO1d (ICLR'21)", []).append(
            _train_and_eval_grid_operator(
                fno_full, fno_full.flops_per_point(NX), gin_tr_n, gdy_tr_n, None,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_full * 2, batch_slices=128, seed=seed,
            )
        )

        unet_full = ModernResUNet1d(in_ch=6, out_ch=3, base=base_ch).to(device)
        records.setdefault("100% Full Grid | ModernResUNet1d (TMLR'23)", []).append(
            _train_and_eval_grid_operator(
                unet_full, unet_full.flops_per_point(NX), gin_tr_n, gdy_tr_n, None,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_full * 2, batch_slices=128, seed=seed,
            )
        )

        cno_full = CNO1d(in_ch=6, out_ch=3, base=base_ch).to(device)
        records.setdefault("100% Full Grid | CNO1d (NeurIPS'23)", []).append(
            _train_and_eval_grid_operator(
                cno_full, cno_full.flops_per_point(), gin_tr_n, gdy_tr_n, None,
                gin_te_n, Y_te, y_mean, y_std, shock_te, epochs=ep_full * 2, batch_slices=128, seed=seed,
            )
        )

        n_coord_full = min(X_pool.size(0), 12_000 if quick else X_pool.size(0))
        Xn_full = (X_pool[:n_coord_full] - x_mean) / x_std
        Yn_full = (Y_pool[:n_coord_full] - y_mean) / y_std
        amr_full = NeuralAMRNet(
            48, 3, coarse_width=48, refine_width=56, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=1e-3
        ).to(device)
        opt_af = torch.optim.AdamW(amr_full.parameters(), lr=3e-3, weight_decay=1e-4)
        for pg in opt_af.param_groups:
            pg["initial_lr"] = 3e-3
            pg["birth_epoch"] = 1
        train_point_amr(
            amr_full, opt_af, Xn_full, Yn_full, None, 1, ep_full, ep_full, 3e-3,
            batch_size=8192, min_epochs_split=max(2, ep_full // 4), seed=seed,
        )
        ev_af = _eval_coord_cns(amr_full)
        records.setdefault("100% Full Grid | NeuralAMR (Coordinate)", []).append(ev_af)
        print(f"  [7C Seed {seed} done] Full-Grid NeuralAMR Shock MSE: {ev_af['shock_mse']:.4f}", flush=True)

    summary: dict[str, Any] = {}
    print(
        f"\n{'Model':<43s} | {'FLOPs/pt':>8s} | {'20K Lat':>7s} | {'256-ROI':>7s} | "
        f"{'All MSE':>8s} | {'Shock MSE':>9s} | {'Smooth':>8s}"
    )
    print("-" * 108)
    for name, recs in records.items():
        agg = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
        agg["all_mse_std"] = float(np.std([r["all_mse"] for r in recs]))
        agg["shock_mse_std"] = float(np.std([r["shock_mse"] for r in recs]))
        summary[name] = agg
        print(
            f"{name:<43s} | {agg['flops']:>8,.0f} | {agg['lat_20k_ms']:>5.2f}ms | {agg['lat_roi256_ms']:>5.2f}ms | "
            f"{agg['all_mse']:>8.4f} | {agg['shock_mse']:>9.4f} | {agg['smooth_mse']:>8.5f}",
            flush=True,
        )
    return summary


# =====================================================================
# SUITE 7D: AirfRANS Unstructured CFD — PointNet & Transolver (ICML'24)
# =====================================================================
class PointNetAirfRANS(nn.Module):
    """
    Official AirfRANS Benchmark PointNet Segmentation Architecture (Bonnet et al., NeurIPS 2022):
    Per-vertex local MLP encoder + symmetric global max & mean mesh pooling + local-global decoder.
    """

    def __init__(self, in_dim: int = 16, out_dim: int = 4, width: int = 96):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.enc1 = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU())
        self.enc2 = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.glob = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.dec1 = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.GELU())
        self.dec2 = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.head = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, N, in_dim), mask: (B, N) bool
        h_loc = self.enc2(self.enc1(x))
        h_g = self.glob(h_loc)
        if mask is not None:
            m_f = mask.unsqueeze(-1).to(h_g.dtype)
            g_mean = (h_g * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            g_max = h_g.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        else:
            g_mean = h_g.mean(dim=1, keepdim=True)
            g_max = h_g.max(dim=1, keepdim=True).values
        cat = torch.cat([h_loc, g_mean.expand_as(h_loc), g_max.expand_as(h_loc)], dim=-1)
        d = self.dec1(cat)
        d = d + self.dec2(d)
        return self.head(d)

    def flops_per_vertex(self) -> float:
        w = self.width
        return float(2 * self.in_dim * w + 2 * w * w + 2 * w * w + 2 * (3 * w) * w + 2 * w * w + 2 * w * self.out_dim)


class _PhysicsAttentionIrregularMesh(nn.Module):
    """
    Exact Physics-Attention block on irregular unstructured meshes from
    Transolver (Wu et al., ICML 2024):
      1. Soft-assigns `N` irregular mesh vertices into `M` global physics slices via `Softmax(W_s h / tau)`.
      2. Runs Multi-Head Self-Attention among the `M` physics tokens (`O(M^2)`).
      3. Deslices global flow states back to every unstructured vertex (`O(N * M)`).
    """

    def __init__(self, dim: int, heads: int = 6, dim_head: int = 16, slice_num: int = 32):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.slice_num = slice_num
        self.scale = dim_head**-0.5

        self.temperature = nn.Parameter(torch.full((1, 1, heads, 1), 0.5))
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        for m in self.in_project_slice.parameters():
            nn.init.orthogonal_(m) if m.ndim >= 2 else nn.init.zeros_(m)

        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = x.shape
        H, D = self.heads, self.dim_head

        x_mid = self.in_project_x(x).view(B, N, H, D)
        fx_mid = self.in_project_fx(x).view(B, N, H, D)

        tau = torch.clamp(self.temperature, min=0.1, max=5.0)
        slice_weights = F.softmax(self.in_project_slice(x_mid) / tau, dim=-1)  # (B, N, H, M)
        if mask is not None:
            slice_weights = slice_weights * mask[:, :, None, None].to(slice_weights.dtype)

        # 1. Pool irregular vertices -> M physics slice tokens: (B, H, M, D)
        slice_norm = slice_weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-5)  # (B, H, M, 1)
        sw_hmn = slice_weights.permute(0, 2, 3, 1).contiguous()  # (B, H, M, N)
        fx_hnd = fx_mid.transpose(1, 2).contiguous()  # (B, H, N, D)
        slice_token = torch.matmul(sw_hmn, fx_hnd) / slice_norm

        # 2. Multi-head self-attention among the M physics tokens
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        out_slice = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)  # (B, H, M, D)

        # 3. Deslice back to irregular mesh vertices
        out_x = torch.matmul(sw_hmn.transpose(-1, -2), out_slice).transpose(1, 2).reshape(B, N, H * D)
        return self.to_out(out_x)


class _TransolverBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 6, slice_num: int = 32, mlp_ratio: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = _PhysicsAttentionIrregularMesh(dim, heads=heads, dim_head=dim // heads, slice_num=slice_num)
        self.ln2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ffn(self.ln2(x))
        return x


class TransolverAirfRANS(nn.Module):
    """
    Transolver: A Fast Transformer Solver for PDEs on General Geometries (Wu et al., ICML 2024).
    Optionally attaches a localized `NeuralAMR` boundary-layer multi-scale refinement head
    (`use_amr_head=True`) that fires strictly on high-residual near-wall & suction-cliff vertices!
    """

    ema_err: torch.Tensor

    def __init__(
        self,
        in_dim: int = 16,
        out_dim: int = 4,
        width: int = 96,
        num_layers: int = 4,
        heads: int = 6,
        slice_num: int = 32,
        use_amr_head: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_layers = num_layers
        self.heads = heads
        self.slice_num = slice_num
        self.use_amr_head = use_amr_head

        self.lift = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([_TransolverBlock(width, heads=heads, slice_num=slice_num) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

        if use_amr_head:
            self.amr_gate = LocalizedZoomGate(in_dim=in_dim, feat_dim=width, hidden_dim=32)
            self.amr_core = RefinementCore(
                in_dim=in_dim, prev_width=width, out_dim=out_dim, width=64, num_blocks=2, freq_scale=2.4
            )
            self.register_buffer("ema_err", torch.tensor(1.0))

    def forward_backbone(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.lift(x)
        for blk in self.blocks:
            h = blk(h, mask=mask)
        h_norm = self.ln_out(h)
        return self.head(h_norm), h_norm

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        y0, h_norm = self.forward_backbone(x, mask=mask)
        if not self.use_amr_head:
            return y0
        B, N, C = x.shape
        xf = x.reshape(B * N, C)
        hf = h_norm.reshape(B * N, self.width)
        g1, _ = self.amr_gate(xf, hf.detach())
        if not self.training:
            valid = mask.reshape(-1) if mask is not None else torch.ones(B * N, dtype=torch.bool, device=x.device)
            active = (g1.squeeze(-1) > 0.0) & valid
            if not bool(active.any()):
                return y0
            corr = torch.zeros((B * N, self.out_dim), dtype=y0.dtype, device=y0.device)
            corr[active] = g1[active].to(y0.dtype) * self.amr_core(xf[active], hf[active])[0].to(y0.dtype)
            return y0 + corr.view(B, N, self.out_dim)
        corr_all = (g1 * self.amr_core(xf, hf.detach())[0]).view(B, N, self.out_dim)
        return y0 + corr_all

    def flops_per_vertex(self, n_avg: int = 4900, zoom_rate: float = 0.0) -> float:
        w, h, m = self.width, self.heads, self.slice_num
        d = w // h
        fl = 2 * self.in_dim * w + 2 * w * w + 2 * w * self.out_dim
        # Per block: in_x + in_fx + slice_proj + pool/deslice + amortized M^2 attn + to_out + FFN(2w)
        blk = 2 * w * w + 2 * w * w + h * (2 * d * m) + 4 * w * m + 2 * w * w + 2 * (2 * w * (2 * w))
        blk += int((6 * m * w * d + 4 * h * m * m * d) / max(1, n_avg))
        fl += self.num_layers * blk
        if self.use_amr_head:
            fl += int(self.amr_gate.flops_per_sample() + zoom_rate * self.amr_core.flops_per_sample())
        return float(fl)


def _pack_padded_airfoils(
    X_flat: np.ndarray,
    Y_flat: np.ndarray,
    counts: np.ndarray,
    max_meshes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    splits = np.cumsum(counts[:-1])
    xs = np.split(X_flat, splits)
    ys = np.split(Y_flat, splits)
    if max_meshes is not None:
        xs = xs[:max_meshes]
        ys = ys[:max_meshes]
    n_m = len(xs)
    max_v = max(a.shape[0] for a in xs)
    xp = np.zeros((n_m, max_v, X_flat.shape[1]), dtype=np.float32)
    yp = np.zeros((n_m, max_v, Y_flat.shape[1]), dtype=np.float32)
    mp = np.zeros((n_m, max_v), dtype=bool)
    for i, (xa, ya) in enumerate(zip(xs, ys)):
        L = xa.shape[0]
        xp[i, :L] = xa
        yp[i, :L] = ya
        mp[i, :L] = True
    return torch.from_numpy(xp), torch.from_numpy(yp), torch.from_numpy(mp)


def _train_mesh_operator(
    model: nn.Module,
    Xp_tr_n: torch.Tensor,
    Yp_tr_n: torch.Tensor,
    Mp_tr: torch.Tensor,
    W_sup: torch.Tensor | None,
    epochs: int,
    batch_meshes: int = 16,
    lr: float = 2.2e-3,
    seed: int = 0,
) -> None:
    dev = Xp_tr_n.device
    n_m = Xp_tr_n.size(0)
    use_amp = dev.type == "cuda"
    tau_eff = calibrated_tau_eff(1.65, 4)
    pos_w = torch.tensor(2.0, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=use_amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    model.train()

    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(8200 + seed * 67 + ep)
        perm = torch.randperm(n_m, generator=g).to(dev)
        for s in range(0, n_m, batch_meshes):
            idx = perm[s : s + batch_meshes]
            xb = Xp_tr_n[idx]
            yb = Yp_tr_n[idx]
            mb = Mp_tr[idx]
            wb = W_sup[idx] if W_sup is not None else mb.float()
            opt.zero_grad()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if isinstance(model, TransolverAirfRANS) and model.use_amr_head:
                    y0, h_norm = model.forward_backbone(xb, mask=mb)
                    sq0 = ((y0 - yb) ** 2).mean(dim=-1)
                    wb_f = wb.reshape(-1)
                    if ep < max(1, int(0.55 * epochs)):
                        loss = (sq0.reshape(-1) * wb_f).sum() / wb_f.sum().clamp_min(1e-6)
                    else:
                        res_n = (yb - y0.detach()).reshape(-1, 4)
                        xf = xb.reshape(-1, xb.size(-1))
                        hf = h_norm.detach().reshape(-1, h_norm.size(-1))
                        err0 = sq0.detach().reshape(-1)
                        sup_mask = wb_f > 0
                        if bool(sup_mask.any()):
                            mean_e = float((err0[sup_mask] * wb_f[sup_mask]).sum().item() / wb_f[sup_mask].sum().item())
                            ema_c = float(model.ema_err.item())
                            model.ema_err.fill_(0.95 * ema_c + 0.05 * mean_e)
                        g1, logits = model.amr_gate(xf, hf)
                        t_gate = (err0 > tau_eff * float(model.ema_err.item())).float().unsqueeze(-1)
                        bce = F.binary_cross_entropy_with_logits(logits.float(), t_gate, pos_weight=pos_w, reduction="none").squeeze(-1)
                        collar = ((logits.detach().squeeze(-1) > -1.2) | (t_gate.squeeze(-1) > 0.5)).float()
                        c_pred, _ = model.amr_core(xf, hf)
                        c_mse = ((c_pred - res_n) ** 2).mean(dim=-1) * collar
                        tot_pred = y0.detach() + (g1 * c_pred).view_as(y0)
                        tot_sq = ((tot_pred - yb) ** 2).mean(dim=-1).reshape(-1)
                        row = 0.5 * sq0.reshape(-1) + tot_sq + 0.35 * c_mse + 0.08 * bce
                        loss = (row * wb_f).sum() / wb_f.sum().clamp_min(1e-6)
                else:
                    pred = model(xb, mask=mb)
                    sq = ((pred - yb) ** 2).mean(dim=-1)
                    loss = (sq * wb).sum() / wb.sum().clamp_min(1e-6)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


@torch.no_grad()
def _eval_airfrans_mesh_model(
    model: nn.Module,
    Xp_te_n: torch.Tensor,
    Mp_te: torch.Tensor,
    Y_te_flat: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    W_te: torch.Tensor,
    C_te: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    preds_flat = []
    zoom_num = 0.0
    zoom_den = 0.0
    for s in range(0, Xp_te_n.size(0), 16):
        xb = Xp_te_n[s : s + 16]
        mb = Mp_te[s : s + 16]
        pr = model(xb, mask=mb)
        preds_flat.append(pr[mb])
        if isinstance(model, TransolverAirfRANS) and model.use_amr_head:
            _, hn = model.forward_backbone(xb, mask=mb)
            g1, _ = model.amr_gate(xb[mb], hn[mb])
            zoom_num += float((g1.squeeze(-1) > 0.0).float().sum().item())
            zoom_den += float(mb.sum().item())

    pred_n = torch.cat(preds_flat, dim=0)
    pred_phys = pred_n * y_std + y_mean
    sq_err = (((pred_phys - Y_te_flat) / y_std) ** 2).mean(dim=-1)
    p_wall_pred = pred_phys[W_te, 2]
    p_wall_true = Y_te_flat[W_te, 2]
    p_rel_l2 = float((torch.linalg.norm(p_wall_pred - p_wall_true) / torch.linalg.norm(p_wall_true).clamp_min(1e-8)).item())

    # Time single full ~4,900-vertex airfoil inference latency on device
    one_mesh = Xp_te_n[0:1].contiguous()
    one_mask = Mp_te[0:1].contiguous()
    lat_1mesh = time_forward_ms(lambda z: model(z, mask=one_mask), one_mesh)

    zr = zoom_num / max(1.0, zoom_den)
    if isinstance(model, TransolverAirfRANS):
        fl = model.flops_per_vertex(zoom_rate=zr)
    else:
        fl = float(model.flops_per_vertex())  # type: ignore[operator]

    return {
        "params": float(count_parameters(model)),
        "flops": fl,
        "zoom_pct": zr * 100.0,
        "lat_mesh_ms": lat_1mesh,
        "all_mse": float(sq_err.mean().item()),
        "wall_mse": float(sq_err[W_te].mean().item()),
        "cliff_mse": float(sq_err[C_te].mean().item()),
        "p_wall_rel_l2": p_rel_l2,
    }


def run_suite_7d_airfrans_transolver(
    cache_dir: Path,
    device: torch.device,
    seeds: list[int],
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SUITE 7D: AIRFRANS UNSTRUCTURED CFD — POINTNET & TRANSOLVER (ICML'24) vs. NEURAL-AMR")
    print("=" * 96)
    exp05 = _load_exp05_module()
    af = exp05.load_airfrans_dataset(cache_dir)

    max_m = 16 if quick else None
    Xp_tr, Yp_tr, Mp_tr = _pack_padded_airfoils(af["X_tr"], af["Y_tr"], af["cnt_tr"], max_meshes=max_m)
    Xp_te, Yp_te, Mp_te = _pack_padded_airfoils(af["X_te"], af["Y_te"], af["cnt_te"], max_meshes=max_m)

    Xp_tr, Yp_tr, Mp_tr = Xp_tr.to(device), Yp_tr.to(device), Mp_tr.to(device)
    Xp_te, Yp_te, Mp_te = Xp_te.to(device), Yp_te.to(device), Mp_te.to(device)

    X_pool = Xp_tr[Mp_tr]
    Y_pool = Yp_tr[Mp_tr]
    X_te = Xp_te[Mp_te]
    Y_te = Yp_te[Mp_te]
    n_te_v = int(Y_te.size(0))
    W_te = torch.from_numpy(af["W_te"][:n_te_v]).to(device)
    C_te = torch.from_numpy(af["C_te"][:n_te_v]).to(device)

    # Map flat pool index -> `(mesh_id, local_vertex_id)` so exact 40K vertex budgets map onto padded meshes!
    valid_coords = torch.nonzero(Mp_tr, as_tuple=False)  # (N_pool, 2)

    n_p1 = 1500 if quick else 16_000
    n_p2 = 2500 if quick else 24_000
    n_40k = n_p1 + n_p2
    ep_coord = 12 if quick else 65
    ep_p1 = max(4, ep_coord // 3)
    ep_mesh_40k = 12 if quick else 110
    ep_mesh_full = 12 if quick else 110
    w_trans = 48 if quick else 96
    h_trans = 4 if quick else 6

    records: dict[str, list[dict[str, float]]] = {}

    for seed in seeds:
        gen = torch.Generator(device="cpu").manual_seed(200 + seed)
        perm = torch.randperm(X_pool.size(0), generator=gen).to(device)
        idx_p1 = perm[:n_p1]
        idx_unif40 = perm[:n_40k]
        rem_idx = perm[n_p1 : min(X_pool.size(0), n_p1 + (5000 if quick else 240_000))]

        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)

        Xp_tr_n = torch.where(Mp_tr.unsqueeze(-1), (Xp_tr - x_mean.view(1, 1, -1)) / x_std.view(1, 1, -1), torch.zeros_like(Xp_tr))
        Yp_tr_n = torch.where(Mp_tr.unsqueeze(-1), (Yp_tr - y_mean.view(1, 1, -1)) / y_std.view(1, 1, -1), torch.zeros_like(Yp_tr))
        Xp_te_n = torch.where(Mp_te.unsqueeze(-1), (Xp_te - x_mean.view(1, 1, -1)) / x_std.view(1, 1, -1), torch.zeros_like(Xp_te))
        Xn_te = (X_te - x_mean) / x_std

        def _eval_coord_af(m: nn.Module) -> dict[str, float]:
            m.eval()
            with torch.no_grad():
                if isinstance(m, NeuralAMRNet):
                    pr, st = m(Xn_te, return_stats=True)
                    fl = st.active_flops
                    zp = st.level_zoom_rates[0] * 100.0 if st.level_zoom_rates else 0.0
                else:
                    pr = m(Xn_te)
                    fl = float(m.flops_per_sample())  # type: ignore[operator]
                    zp = 100.0
                pr_phys = pr * y_std + y_mean
                sq = (((pr_phys - Y_te) / y_std) ** 2).mean(dim=-1)
                pw_p, pw_t = pr_phys[W_te, 2], Y_te[W_te, 2]
                p_rel = float((torch.linalg.norm(pw_p - pw_t) / torch.linalg.norm(pw_t).clamp_min(1e-8)).item())
            lat_1m = time_forward_ms(m, Xn_te[: min(4900, Xn_te.size(0))].contiguous())
            return {
                "params": float(count_parameters(m)),
                "flops": float(fl),
                "zoom_pct": zp,
                "lat_mesh_ms": lat_1m,
                "all_mse": float(sq.mean().item()),
                "wall_mse": float(sq[W_te].mean().item()),
                "cliff_mse": float(sq[C_te].mean().item()),
                "p_wall_rel_l2": p_rel,
            }

        # ---- A. 40K Sparse Vertex Budget (`4.1%` of vertices) ----
        Xn_p1 = (X_pool[idx_p1] - x_mean) / x_std
        Yn_p1 = (Y_pool[idx_p1] - y_mean) / y_std
        Xn_rem = (X_pool[rem_idx] - x_mean) / x_std

        amr_40 = NeuralAMRNet(
            16, 4, coarse_width=48, refine_width=64, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=1e-3
        ).to(device)
        opt_a = torch.optim.AdamW(amr_40.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_a.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        train_point_amr(amr_40, opt_a, Xn_p1, Yn_p1, None, 1, ep_p1, ep_coord, 2.5e-3, batch_size=2048, min_epochs_split=max(3, ep_p1 // 3), seed=seed)
        if amr_40.num_refinement_levels == 0:
            amr_40.subdivide(optimizer=opt_a, lr=2.5e-3, birth_epoch=ep_p1)
            train_point_amr(amr_40, opt_a, Xn_p1, Yn_p1, None, ep_p1 + 1, ep_p1 + 4, ep_coord + 4, 2.5e-3, batch_size=2048, seed=seed)

        amr_40.eval()
        with torch.no_grad():
            g_p1: torch.Tensor = amr_40.inspect_gates(Xn_p1)["active_depth"] >= 1  # type: ignore[assignment, operator]
            g_rem: torch.Tensor = amr_40.inspect_gates(Xn_rem)["active_depth"] >= 1  # type: ignore[assignment, operator]
        idx_act, fl_act, p_amr, n_open = exp05._select_active_pool_indices(rem_idx, Xn_rem, g_rem, n_p2, seed)
        w_amr = compute_mis_weights(g_p1, fl_act, p_amr, n_open)
        idx_tot_amr = torch.cat([idx_p1, idx_act], dim=0)
        Xn_amr = (X_pool[idx_tot_amr] - x_mean) / x_std
        Yn_amr = (Y_pool[idx_tot_amr] - y_mean) / y_std

        train_point_amr(
            amr_40, opt_a, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_coord, ep_coord, 2.5e-3,
            batch_size=2048, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 20, reset_birth=True,
        )
        records.setdefault("40K Sparse | NeuralAMR (Coord Active)", []).append(_eval_coord_af(amr_40))

        res_amr = ResNetMLP(16, 4, width=96, num_blocks=3).to(device)
        train_point_dense(res_amr, Xn_amr, Yn_amr, w_amr, epochs=ep_coord, batch_size=2048, lr=2.5e-3, seed=seed)
        records.setdefault("40K Sparse | ResNet-L + ActiveAMR (Coord)", []).append(_eval_coord_af(res_amr))

        # Build 40K Uniform and 40K ActiveAMR vertex supervision weight tensors on padded meshes
        W_unif40 = torch.zeros_like(Mp_tr, dtype=torch.float32)
        c_u = valid_coords[idx_unif40]
        W_unif40[c_u[:, 0], c_u[:, 1]] = 1.0

        W_amr40 = torch.zeros_like(Mp_tr, dtype=torch.float32)
        c_a = valid_coords[idx_tot_amr]
        W_amr40[c_a[:, 0], c_a[:, 1]] = w_amr

        pn_40 = PointNetAirfRANS(16, 4, width=w_trans).to(device)
        _train_mesh_operator(pn_40, Xp_tr_n, Yp_tr_n, Mp_tr, W_unif40, epochs=ep_mesh_40k, batch_meshes=8, seed=seed)
        records.setdefault("40K Sparse | PointNet (NeurIPS'22 Unif)", []).append(
            _eval_airfrans_mesh_model(pn_40, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        tr_40 = TransolverAirfRANS(16, 4, width=w_trans, num_layers=3 if quick else 4, heads=h_trans, use_amr_head=False).to(device)
        _train_mesh_operator(tr_40, Xp_tr_n, Yp_tr_n, Mp_tr, W_unif40, epochs=ep_mesh_40k, batch_meshes=8, seed=seed)
        records.setdefault("40K Sparse | Transolver (ICML'24 Unif)", []).append(
            _eval_airfrans_mesh_model(tr_40, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        tr_amr40 = TransolverAirfRANS(16, 4, width=w_trans, num_layers=3 if quick else 4, heads=h_trans, use_amr_head=False).to(device)
        _train_mesh_operator(tr_amr40, Xp_tr_n, Yp_tr_n, Mp_tr, W_amr40, epochs=ep_mesh_40k, batch_meshes=8, seed=seed + 10)
        records.setdefault("40K Sparse | Transolver + ActiveAMR Labels", []).append(
            _eval_airfrans_mesh_model(tr_amr40, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        # ---- B. 100% Full-Mesh Supervision (`980,600` vertices across all 200 airfoils) ----
        n_c_full = min(X_pool.size(0), 10_000 if quick else X_pool.size(0))
        Xn_full = (X_pool[:n_c_full] - x_mean) / x_std
        Yn_full = (Y_pool[:n_c_full] - y_mean) / y_std
        amr_full = NeuralAMRNet(
            16, 4, coarse_width=48, refine_width=64, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=5e-4
        ).to(device)
        opt_af = torch.optim.AdamW(amr_full.parameters(), lr=3e-3, weight_decay=1e-4)
        for pg in opt_af.param_groups:
            pg["initial_lr"] = 3e-3
            pg["birth_epoch"] = 1
        ep_cf = 6 if quick else 18
        train_point_amr(
            amr_full, opt_af, Xn_full, Yn_full, None, 1, ep_cf, ep_cf, 3e-3,
            batch_size=16384, min_epochs_split=max(2, ep_cf // 4), seed=seed,
        )
        records.setdefault("100% Full Mesh | NeuralAMR (Coord Only)", []).append(_eval_coord_af(amr_full))

        pn_full = PointNetAirfRANS(16, 4, width=w_trans).to(device)
        _train_mesh_operator(pn_full, Xp_tr_n, Yp_tr_n, Mp_tr, None, epochs=ep_mesh_full, batch_meshes=8, seed=seed)
        records.setdefault("100% Full Mesh | PointNet (NeurIPS'22)", []).append(
            _eval_airfrans_mesh_model(pn_full, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        tr_full = TransolverAirfRANS(16, 4, width=w_trans, num_layers=3 if quick else 4, heads=h_trans, use_amr_head=False).to(device)
        _train_mesh_operator(tr_full, Xp_tr_n, Yp_tr_n, Mp_tr, None, epochs=ep_mesh_full, batch_meshes=8, seed=seed)
        records.setdefault("100% Full Mesh | Transolver (ICML'24)", []).append(
            _eval_airfrans_mesh_model(tr_full, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        tr_hyb = TransolverAirfRANS(16, 4, width=w_trans, num_layers=3 if quick else 4, heads=h_trans, use_amr_head=True).to(device)
        _train_mesh_operator(tr_hyb, Xp_tr_n, Yp_tr_n, Mp_tr, None, epochs=ep_mesh_full, batch_meshes=8, seed=seed + 30)
        ev_trh = _eval_airfrans_mesh_model(tr_hyb, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        records.setdefault("100% Full Mesh | Transolver + NeuralAMR Head", []).append(ev_trh)
        print(f"  [7D Seed {seed} done] Transolver+AMR Wall MSE: {ev_trh['wall_mse']:.4f}, Cliff: {ev_trh['cliff_mse']:.4f}", flush=True)

    summary: dict[str, Any] = {}
    print(
        f"\n{'Model':<45s} | {'FLOPs/vtx':>9s} | {'Mesh Lat':>8s} | {'All MSE':>8s} | "
        f"{'Wall MSE':>8s} | {'Cliff MSE':>9s} | {'p_wall L2':>9s}"
    )
    print("-" * 114)
    for name, recs in records.items():
        agg = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
        agg["all_mse_std"] = float(np.std([r["all_mse"] for r in recs]))
        agg["wall_mse_std"] = float(np.std([r["wall_mse"] for r in recs]))
        agg["cliff_mse_std"] = float(np.std([r["cliff_mse"] for r in recs]))
        summary[name] = agg
        print(
            f"{name:<45s} | {agg['flops']:>9,.0f} | {agg['lat_mesh_ms']:>6.2f}ms | {agg['all_mse']:>8.4f} | "
            f"{agg['wall_mse']:>8.4f} | {agg['cliff_mse']:>9.4f} | {agg['p_wall_rel_l2']:>9.4f}",
            flush=True,
        )
    return summary


# =====================================================================
# Publication 2x2 Summary Dashboard Plotting
# =====================================================================
def plot_sota_dashboard(payload: dict[str, Any], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.4), dpi=170)
    plt.subplots_adjust(hspace=0.35, wspace=0.46)

    # Panel A: 7A Dimension Crossover
    ax = axes[0, 0]
    if "7a" in payload:
        d7a = payload["7a"]
        dims = [int(d) for d in d7a["dims"]]
        rbd = d7a["results_by_dim"]
        styles = [
            ("Instant-NGP (2^d HashGrid)", "#d95f02", "s--"),
            ("Simplicial-NGP (d+1 HashGrid)", "#e7298a", "^--"),
            ("ResNetMLP (Large)", "#7570b3", "o:"),
            ("MultiScaleFourierMLP", "#66a61e", "d:"),
            ("NeuralAMRNet", "#1b9e77", "*-"),
        ]
        for m_name, col, mk in styles:
            xs, ys = [], []
            for d in dims:
                rec = rbd[str(d)].get(m_name, {})
                if rec and not rec.get("oom", True):
                    xs.append(d)
                    ys.append(rec["shock_mse_mean"])
            if xs:
                lw = 2.6 if m_name == "NeuralAMRNet" else 1.8
                ms = 9 if m_name == "NeuralAMRNet" else 6
                ax.plot(xs, ys, mk, color=col, lw=lw, markersize=ms, label=m_name)
        ax.set_yscale("log")
        ax.set_xticks(dims)
        ax.set_xlabel("Input Ambient Dimension $d$")
        ax.set_ylabel("Curved-Shock Manifold MSE (log scale)")
        ax.set_title("7A: Spatial Hash Grids (Instant-NGP) vs. NeuralAMR ($d = 2 \\to 24$)", fontweight="bold", fontsize=10.5)
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8.0, loc="best")

    # Panel B: 7B ContactNets LCP vs NeuralAMR & Hybrid
    ax = axes[0, 1]
    if "7b" in payload:
        s7b = payload["7b"]
        keys_b = list(s7b.keys())
        short_b = [
            k.replace("LCPContactNet (CoRL'20, 0-CAD)", "LCP ContactNet (0-CAD)")
            .replace("LCPContactNet (Oracle CAD)", "LCP ContactNet (Oracle CAD)")
            .replace("Hybrid LCP + NeuralAMR (Plug-In)", "Hybrid LCP + NeuralAMR")
            .replace("ResNet-L + ActiveAMR (Black-Box)", "ResNet-L + ActiveAMR")
            .replace("NeuralAMR (Black-Box Active)", "NeuralAMR (Active)")
            .replace("NeuralAMR (Black-Box)", "NeuralAMR")
            for k in keys_b
        ]
        imp_mse = [s7b[k]["mse_impact"] for k in keys_b]
        pen_pct = [s7b[k]["pen_pct"] for k in keys_b]
        y_pos = np.arange(len(keys_b))
        h_bar = 0.38
        ax.barh(y_pos - h_bar / 2, imp_mse, height=h_bar, color="#2b8cbe", label="1-Step Stiff-Impact MSE")
        ax2 = ax.twiny()
        ax2.barh(y_pos + h_bar / 2, pen_pct, height=h_bar, color="#e34a33", alpha=0.82, label="105-Step Penetration (%)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_b, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("1-Step Stiff-Impact MSE (blue, lower is better)", color="#1c638d", fontsize=9)
        ax2.set_xlabel("Closed-Loop Hardware Rollout Ground Penetration % (red)", color="#b3301e", fontsize=9)
        ax.set_title("7B: Hardware ContactNets — White/Gray-Box LCP vs. NeuralAMR", fontweight="bold", fontsize=10.5)
        ax.grid(True, axis="x", alpha=0.25)

    # Panel C: 7C PDEBench Shocks (ModernResUNet & CNO vs FNO & NeuralAMR)
    ax = axes[1, 0]
    if "7c" in payload:
        s7c = payload["7c"]
        keys_c = list(s7c.keys())
        short_c = [
            k.replace("32K Scattered | ", "32K: ")
            .replace("100% Full Grid | ", "100%: ")
            .replace(" (ICLR'21)", "")
            .replace(" (TMLR'23)", "")
            .replace(" (NeurIPS'23 Unif)", "")
            .replace(" (NeurIPS'23)", "")
            for k in keys_c
        ]
        shock_vals = [s7c[k]["shock_mse"] for k in keys_c]
        cols_c = [
            "#1b9e77" if ("AMR" in k) else ("#d95f02" if "CNO" in k or "UNet" in k else "#7570b3")
            for k in keys_c
        ]
        yp = np.arange(len(keys_c))
        ax.barh(yp, shock_vals, color=cols_c, alpha=0.88)
        ax.set_yticks(yp)
        ax.set_yticklabels(short_c, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("Compressible Navier–Stokes Shock-Front MSE (lower is better)")
        ax.set_title("7C: PDEBench Shocks — ModernResUNet & CNO vs. FNO & NeuralAMR", fontweight="bold", fontsize=10.5)
        ax.grid(True, axis="x", alpha=0.28)

    # Panel D: 7D AirfRANS Unstructured CFD (PointNet & Transolver vs NeuralAMR & Plug-In)
    ax = axes[1, 1]
    if "7d" in payload:
        s7d = payload["7d"]
        keys_d = list(s7d.keys())
        short_d = [
            k.replace("40K Sparse | ", "40K: ")
            .replace("100% Full Mesh | ", "100%: ")
            .replace(" (NeurIPS'22 Unif)", "")
            .replace(" (NeurIPS'22)", "")
            .replace(" (ICML'24 Unif)", "")
            .replace(" (ICML'24)", "")
            for k in keys_d
        ]
        wall_vals = [s7d[k]["wall_mse"] for k in keys_d]
        cliff_vals = [s7d[k]["cliff_mse"] for k in keys_d]
        yp = np.arange(len(keys_d))
        hb = 0.38
        ax.barh(yp - hb / 2, wall_vals, height=hb, color="#3182bd", label="Official Near-Wall MSE")
        ax.barh(yp + hb / 2, cliff_vals, height=hb, color="#31a354", label="Suction-Cliff MSE")
        ax.set_yticks(yp)
        ax.set_yticklabels(short_d, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("Unstructured Airfoil RANS Test MSE (200 unseen airfoils)")
        ax.set_title("7D: AirfRANS CFD — PointNet & Transolver (ICML'24) vs. NeuralAMR", fontweight="bold", fontsize=10.5)
        ax.legend(fontsize=8.0, loc="lower right")
        ax.grid(True, axis="x", alpha=0.28)

    fig.suptitle(
        "Head-to-Head & Plug-In Evaluation Against Domain-Specific SOTA (NVIDIA L4, 3 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved SOTA dashboard figure -> {out_png}]")


# =====================================================================
# SUITE 7E: Transolver-3 (Zhou, Wu et al., ICML 2026, arXiv:2602.04940)
# =====================================================================
class Transolver3PhysicsAttention(nn.Module):
    """
    Exact Physics-Attention with Faster Slice & Deslice (Matrix Multiplication Associativity),
    Geometry Slice Tiling, and Two-Stage Physical State Caching from official
    `thuml/Transolver-3` (`models/Transolver_chunk_opt_matrix_mul.py`, ICML 2026):
      1. Fuses `in_project_slice @ w_in` in parameter space (`C -> H * G` in 1 matmul).
      2. Aggregates raw mesh features `x` into `G` slice tokens FIRST (`O(N * H * G * C)`),
         then projects `w_fx` inside the compact `G`-slice domain (`O(G * C * D)` instead of `O(N * C^2)`).
      3. Runs `scaled_dot_product_attention` over the `G` physical tokens (`O(G^2 * D)`).
      4. Projects `w_out` inside the compact `G`-slice domain FIRST (`projected_slices = s_out'`),
         then deslices back to mesh coordinates (`O(N * H * G * C)` instead of `O(N * C^2)`).
      5. Supports Geometry Slice Tiling (`tile_size`) so the `(B, H, N, G)` slice-weight matrix
         is never materialized at once, plus Stage-1/Stage-2 Physical State Caching (`build_state_cache`
         and `decode_from_cache`) and MIS-unbiased measure weights `node_mass` during amortized training!
    """

    def __init__(self, dim: int, heads: int = 4, dim_head: int = 24, slice_num: int = 16):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.slice_num = slice_num

        self.in_project = nn.Linear(dim, 2 * heads * dim_head)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        nn.init.orthogonal_(self.in_project_slice.weight)
        nn.init.zeros_(self.in_project_slice.bias)
        self.to_out_linear = nn.Linear(heads * dim_head, dim)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))

        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)

    def _get_fused_weight_slice(self) -> tuple[torch.Tensor, torch.Tensor]:
        H, D, G = self.heads, self.dim_head, self.slice_num
        w_in = self.in_project.weight[H * D :].view(H, D, -1)  # (H, D, C)
        w_slice = self.in_project_slice.weight.unsqueeze(0)  # (1, G, D)
        fused_w = torch.matmul(w_slice, w_in).reshape(H * G, -1)  # (H * G, C)
        b_in = self.in_project.bias[H * D :].view(H, D, 1)
        fused_b = (torch.matmul(w_slice, b_in).squeeze(-1) + self.in_project_slice.bias.unsqueeze(0)).reshape(H * G)
        return fused_w, fused_b

    def chunk_weights(self, x: torch.Tensor, fused_w: torch.Tensor, fused_b: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        tau = torch.clamp(self.temperature, min=0.1, max=5.0).view(1, 1, self.heads, 1)
        logits = F.linear(x, fused_w, fused_b).view(B, N, self.heads, self.slice_num)
        return F.softmax(logits / tau, dim=-1)  # (B, N, H, G)

    def _attend_and_project_slices(self, raw_states: torch.Tensor) -> torch.Tensor:
        H, D = self.heads, self.dim_head
        C = raw_states.size(-1)
        w_fx_t = self.in_project.weight[: H * D].view(H, D, C).transpose(1, 2).unsqueeze(0)  # (1, H, C, D)
        b_fx = self.in_project.bias[: H * D].view(1, H, 1, D)
        slice_token = torch.matmul(raw_states, w_fx_t) + b_fx  # (B, H, G, D)

        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        out_slice = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        w_out = self.to_out_linear.weight.view(C, H, D).permute(1, 2, 0).unsqueeze(0)  # (1, H, D, C)
        return torch.matmul(out_slice, w_out)  # s_out'^(l) in (B, H, G, C)

    def compute_projected_state_cache(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        node_mass: torch.Tensor | None = None,
        tile_size: int | None = None,
    ) -> torch.Tensor:
        """Stage-1 Physical State Caching (with optional Geometry Slice Tiling)."""
        B, N, C = x.shape
        H, G = self.heads, self.slice_num
        HG = H * G
        f_w, f_b = self._get_fused_weight_slice()

        mass = node_mass if node_mass is not None else (mask.to(x.dtype) if mask is not None else None)
        t_step = N if (tile_size is None or tile_size >= N) else tile_size

        raw_num = torch.zeros((B, HG, C), dtype=x.dtype, device=x.device)
        raw_den = torch.zeros((B, HG), dtype=x.dtype, device=x.device)
        for s in range(0, N, t_step):
            xt = x[:, s : s + t_step, :]
            Nt = xt.size(1)
            wt = self.chunk_weights(xt, f_w, f_b)  # (B, Nt, H, G)
            if mass is not None:
                mt = mass[:, s : s + t_step].to(wt.dtype)
                eff_wt = (wt * mt[:, :, None, None]).reshape(B, Nt, HG)
            else:
                eff_wt = wt.reshape(B, Nt, HG)
            raw_num = raw_num + torch.bmm(eff_wt.transpose(1, 2), xt)
            raw_den = raw_den + eff_wt.sum(dim=1)

        raw_states = (raw_num / (raw_den.unsqueeze(-1) + 1e-5)).view(B, H, G, C)
        return self._attend_and_project_slices(raw_states)

    def decode_with_state_cache(
        self,
        x: torch.Tensor,
        projected_slices: torch.Tensor,
        tile_size: int | None = None,
    ) -> torch.Tensor:
        """Stage-2 Coordinate/Mesh Decoding against cached `s_out'^(l)` (`Eq. 5` in Transolver-3)."""
        B, N, C = x.shape
        HG = self.heads * self.slice_num
        f_w, f_b = self._get_fused_weight_slice()
        proj_flat = projected_slices.reshape(B, HG, C)
        t_step = N if (tile_size is None or tile_size >= N) else tile_size
        if t_step >= N:
            wt = self.chunk_weights(x, f_w, f_b).reshape(B, N, HG)
            return torch.bmm(wt, proj_flat) + self.to_out_linear.bias

        outs = []
        for s in range(0, N, t_step):
            xt = x[:, s : s + t_step, :]
            wt = self.chunk_weights(xt, f_w, f_b).reshape(B, xt.size(1), HG)
            outs.append(torch.bmm(wt, proj_flat) + self.to_out_linear.bias)
        return torch.cat(outs, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        node_mass: torch.Tensor | None = None,
        tile_size: int | None = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        if tile_size is not None and tile_size < N:
            s_cache = self.compute_projected_state_cache(x, mask=mask, node_mass=node_mass, tile_size=tile_size)
            return self.decode_with_state_cache(x, s_cache, tile_size=tile_size)

        H, G = self.heads, self.slice_num
        HG = H * G
        f_w, f_b = self._get_fused_weight_slice()
        slice_weights = self.chunk_weights(x, f_w, f_b)  # (B, N, H, G)
        mass = node_mass if node_mass is not None else (mask.to(slice_weights.dtype) if mask is not None else None)
        eff_w = (slice_weights * mass[:, :, None, None].to(slice_weights.dtype) if mass is not None else slice_weights).reshape(
            B, N, HG
        )
        slice_norm = eff_w.sum(dim=1).unsqueeze(-1) + 1e-5  # (B, HG, 1)
        raw_states = (torch.bmm(eff_w.transpose(1, 2), x) / slice_norm).view(B, H, G, C)
        projected_slices = self._attend_and_project_slices(raw_states).reshape(B, HG, C)
        return torch.bmm(slice_weights.reshape(B, N, HG), projected_slices) + self.to_out_linear.bias


class _Transolver3Block(nn.Module):
    def __init__(self, dim: int, heads: int = 4, slice_num: int = 16, mlp_ratio: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Transolver3PhysicsAttention(dim, heads=heads, dim_head=dim // heads, slice_num=slice_num)
        self.ln2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        node_mass: torch.Tensor | None = None,
        tile_size: int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask=mask, node_mass=node_mass, tile_size=tile_size)
        x = x + self.ffn(self.ln2(x))
        return x


class Transolver3AirfRANS(nn.Module):
    """
    Transolver-3 (Zhou, Wu et al., ICML 2026, `arXiv:2602.04940`):
      - Faster Slice & Deslice via matrix associativity (`-43%` Physics-Attention FLOPs at `H*G < W`).
      - Geometry Slice Tiling (`tile_size`) eliminating full `(B, H, N, G)` slice-weight materialization.
      - Two-Stage Decoupled Inference (`build_physical_state_cache` + `decode_from_state_cache`),
        allowing sub-millisecond surface-only (`wall`) aerodynamic pressure decoding once `s_cache` is built.
      - Supports MIS-unbiased `NeuralAMR` geometry-amortized subset training (`node_mass`) and
        optional localized `NeuralAMR` boundary-layer refinement head (`use_amr_head=True`).
    """

    ema_err: torch.Tensor

    def __init__(
        self,
        in_dim: int = 16,
        out_dim: int = 4,
        width: int = 96,
        num_layers: int = 4,
        heads: int = 4,
        slice_num: int = 16,
        use_amr_head: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_layers = num_layers
        self.heads = heads
        self.slice_num = slice_num
        self.use_amr_head = use_amr_head

        self.lift = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([_Transolver3Block(width, heads=heads, slice_num=slice_num) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

        if use_amr_head:
            self.amr_gate = LocalizedZoomGate(in_dim=in_dim, feat_dim=width, hidden_dim=32)
            self.amr_core = RefinementCore(
                in_dim=in_dim, prev_width=width, out_dim=out_dim, width=64, num_blocks=2, freq_scale=2.4
            )
            self.register_buffer("ema_err", torch.tensor(1.0))

    def forward_backbone(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        node_mass: torch.Tensor | None = None,
        tile_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.lift(x)
        for blk in self.blocks:
            h = blk(h, mask=mask, node_mass=node_mass, tile_size=tile_size)
        h_norm = self.ln_out(h)
        return self.head(h_norm), h_norm

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        node_mass: torch.Tensor | None = None,
        tile_size: int | None = None,
    ) -> torch.Tensor:
        y0, h_norm = self.forward_backbone(x, mask=mask, node_mass=node_mass, tile_size=tile_size)
        if not self.use_amr_head:
            return y0
        B, N, C = x.shape
        xf = x.reshape(B * N, C)
        hf = h_norm.reshape(B * N, self.width)
        g1, _ = self.amr_gate(xf, hf.detach())
        if not self.training:
            valid = mask.reshape(-1) if mask is not None else torch.ones(B * N, dtype=torch.bool, device=x.device)
            active = (g1.squeeze(-1) > 0.0) & valid
            if not bool(active.any()):
                return y0
            corr = torch.zeros((B * N, self.out_dim), dtype=y0.dtype, device=y0.device)
            corr[active] = g1[active].to(y0.dtype) * self.amr_core(xf[active], hf[active])[0].to(y0.dtype)
            return y0 + corr.view(B, N, self.out_dim)
        corr_all = (g1 * self.amr_core(xf, hf.detach())[0]).view(B, N, self.out_dim)
        return y0 + corr_all

    @torch.no_grad()
    def build_physical_state_cache(
        self,
        x_full: torch.Tensor,
        mask: torch.Tensor | None = None,
        tile_size: int = 1024,
    ) -> list[torch.Tensor]:
        """Stage 1 of Transolver-3 Decoupled Inference: builds `s_cache = {s_out'^(l)}_{l=1..L}` across tiles."""
        h = self.lift(x_full)
        cache: list[torch.Tensor] = []
        for blk in self.blocks:
            assert isinstance(blk, _Transolver3Block)
            u = blk.ln1(h)
            s_l = blk.attn.compute_projected_state_cache(u, mask=mask, tile_size=tile_size)
            cache.append(s_l)
            h = h + blk.attn.decode_with_state_cache(u, s_l, tile_size=tile_size)
            h = h + blk.ffn(blk.ln2(h))
        return cache

    @torch.no_grad()
    def decode_coordinates_from_cache(
        self,
        x_query: torch.Tensor,
        state_cache: list[torch.Tensor],
        tile_size: int | None = None,
    ) -> torch.Tensor:
        """Stage 2 of Transolver-3 Decoupled Inference: decodes arbitrary query coordinates (e.g. airfoil surface!)."""
        h = self.lift(x_query)
        for blk, s_l in zip(self.blocks, state_cache):
            assert isinstance(blk, _Transolver3Block)
            h = h + blk.attn.decode_with_state_cache(blk.ln1(h), s_l, tile_size=tile_size)
            h = h + blk.ffn(blk.ln2(h))
        h_norm = self.ln_out(h)
        y0 = self.head(h_norm)
        if not self.use_amr_head:
            return y0
        B, N, C = x_query.shape
        xf = x_query.reshape(B * N, C)
        hf = h_norm.reshape(B * N, self.width)
        g1, _ = self.amr_gate(xf, hf)
        active = g1.squeeze(-1) > 0.0
        if not bool(active.any()):
            return y0
        corr = torch.zeros((B * N, self.out_dim), dtype=y0.dtype, device=y0.device)
        corr[active] = g1[active].to(y0.dtype) * self.amr_core(xf[active], hf[active])[0].to(y0.dtype)
        return y0 + corr.view(B, N, self.out_dim)

    def flops_per_vertex(self, n_avg: int = 4900, zoom_rate: float = 0.0) -> float:
        w, h, g = self.width, self.heads, self.slice_num
        d = w // h
        fl = 2 * self.in_dim * w + 2 * w * w + 2 * w * self.out_dim
        # O(N) terms in Transolver-3: fused slice logits (2*w*h*g) + raw_agg (2*w*h*g) + deslice (2*w*h*g) + FFN (8*w^2)
        blk_n = 6 * w * (h * g) + 2 * (2 * w * (2 * w))
        # O(G) slice-domain projections & attention amortized across n_avg mesh cells
        blk_g = h * g * (2 * w * d + 6 * d * d + 4 * g * d + 2 * d * w) + 2 * h * g * d * w
        fl += self.num_layers * (blk_n + int(blk_g / max(1, n_avg)))
        if self.use_amr_head:
            fl += int(self.amr_gate.flops_per_sample() + zoom_rate * self.amr_core.flops_per_sample())
        return float(fl)


def _train_transolver3_amortized(
    model: Transolver3AirfRANS,
    Xp_tr_n: torch.Tensor,
    Yp_tr_n: torch.Tensor,
    q_prob: torch.Tensor,
    mis_weights: torch.Tensor | None,
    n_subset: int,
    epochs: int,
    batch_meshes: int = 16,
    lr: float = 2.8e-3,
    seed: int = 0,
) -> None:
    """
    Geometry Amortized Training (Section 3.2 of Transolver-3, ICML 2026):
    Each iteration draws `n_subset` vertices without replacement per mesh (`q_prob`),
    with optional exact Veach-Guibas MIS Radon-Nikodym weights `mis_weights` in BOTH
    Transolver-3's slice integral (`node_mass`) and MSE objective so Stage-1 full-mesh
    Physical State Caching remains statistically unbiased at inference!
    """
    dev = Xp_tr_n.device
    n_m = Xp_tr_n.size(0)
    use_amp = dev.type == "cuda"

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=use_amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    model.train()

    log_q = torch.where(q_prob > 0.0, torch.log(q_prob.clamp_min(1e-12)), torch.full_like(q_prob, -1e9))
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(9400 + seed * 73 + ep)
        perm = torch.randperm(n_m, generator=g).to(dev)
        for s in range(0, n_m, batch_meshes):
            idx = perm[s : s + batch_meshes]
            B = idx.numel()
            u_rand = torch.empty((B, q_prob.size(1)), device=dev, dtype=torch.float32).uniform_(1e-7, 1.0 - 1e-7)
            gumbel_keys = log_q[idx] - torch.log(-torch.log(u_rand))
            sub_idx = torch.topk(gumbel_keys, k=n_subset, dim=-1).indices  # (B, n_sub)
            idx_col = idx.unsqueeze(1)
            xb = Xp_tr_n[idx_col, sub_idx]
            yb = Yp_tr_n[idx_col, sub_idx]
            wb = mis_weights[idx_col, sub_idx] if mis_weights is not None else None

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(xb, node_mass=wb)
                sq = ((pred - yb) ** 2).mean(dim=-1)
                loss = (sq * wb).sum() / wb.sum().clamp_min(1e-6) if wb is not None else sq.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


def run_suite_7e_transolver3(
    cache_dir: Path,
    device: torch.device,
    seeds: list[int],
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 102)
    print("SUITE 7E: TRANSOLVER-3 (ICML 2026) — FASTER SLICE/DESLICE, TILED STATE CACHE & NEURAL-AMR AMORTIZATION")
    print("=" * 102)
    exp05 = _load_exp05_module()
    af = exp05.load_airfrans_dataset(cache_dir)

    max_m = 16 if quick else None
    Xp_tr, Yp_tr, Mp_tr = _pack_padded_airfoils(af["X_tr"], af["Y_tr"], af["cnt_tr"], max_meshes=max_m)
    Xp_te, Yp_te, Mp_te = _pack_padded_airfoils(af["X_te"], af["Y_te"], af["cnt_te"], max_meshes=max_m)
    Xp_tr, Yp_tr, Mp_tr = Xp_tr.to(device), Yp_tr.to(device), Mp_tr.to(device)
    Xp_te, Yp_te, Mp_te = Xp_te.to(device), Yp_te.to(device), Mp_te.to(device)

    X_pool = Xp_tr[Mp_tr]
    Y_pool = Yp_tr[Mp_tr]
    Y_te = Yp_te[Mp_te]
    n_te_v = int(Y_te.size(0))
    W_te = torch.from_numpy(af["W_te"][:n_te_v]).to(device)
    C_te = torch.from_numpy(af["C_te"][:n_te_v]).to(device)
    valid_coords = torch.nonzero(Mp_tr, as_tuple=False)

    n_p1 = 1500 if quick else 16_000
    n_p2 = 2500 if quick else 24_000
    n_40k = n_p1 + n_p2
    n_sub = 128 if quick else 256  # ~5.2% per-step Geometry Amortized Training subset!
    ep_probe = 8 if quick else 24
    ep_amort = 12 if quick else 110
    ep_40k = 12 if quick else 105
    ep_full = 12 if quick else 105
    bm_full = 4 if quick else 8
    w_tr = 48 if quick else 96
    n_lay = 3 if quick else 4
    n_hd = 4
    n_sl = 16  # H * G = 64 < W = 96 -> exact Faster Slice & Deslice regime!

    records: dict[str, list[dict[str, float]]] = {}

    for seed in seeds:
        t_s0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(200 + seed)
        perm = torch.randperm(X_pool.size(0), generator=gen).to(device)
        idx_p1 = perm[:n_p1]
        idx_unif40 = perm[:n_40k]
        rem_idx = perm[n_p1 : min(X_pool.size(0), n_p1 + (5000 if quick else 240_000))]

        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)

        Xp_tr_n = torch.where(Mp_tr.unsqueeze(-1), (Xp_tr - x_mean.view(1, 1, -1)) / x_std.view(1, 1, -1), torch.zeros_like(Xp_tr))
        Yp_tr_n = torch.where(Mp_tr.unsqueeze(-1), (Yp_tr - y_mean.view(1, 1, -1)) / y_std.view(1, 1, -1), torch.zeros_like(Yp_tr))
        Xp_te_n = torch.where(Mp_te.unsqueeze(-1), (Xp_te - x_mean.view(1, 1, -1)) / x_std.view(1, 1, -1), torch.zeros_like(Xp_te))

        # 0. Fast Zero-Label NeuralAMR Probe (`~1.5s` on L4) discovering aerodynamic boundary-layer/wake pockets
        amr_probe = NeuralAMRNet(
            16, 4, coarse_width=48, refine_width=64, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=1e-3
        ).to(device)
        opt_pr = torch.optim.AdamW(amr_probe.parameters(), lr=3e-3, weight_decay=1e-4)
        for pg in opt_pr.param_groups:
            pg["initial_lr"] = 3e-3
            pg["birth_epoch"] = 1
        Xn_p1 = (X_pool[idx_p1] - x_mean) / x_std
        Yn_p1 = (Y_pool[idx_p1] - y_mean) / y_std
        train_point_amr(amr_probe, opt_pr, Xn_p1, Yn_p1, None, 1, ep_probe, ep_probe * 2, 3e-3, batch_size=2048, min_epochs_split=max(2, ep_probe // 3), seed=seed)
        if amr_probe.num_refinement_levels == 0:
            amr_probe.subdivide(optimizer=opt_pr, lr=3e-3, birth_epoch=ep_probe)
            train_point_amr(amr_probe, opt_pr, Xn_p1, Yn_p1, None, ep_probe + 1, ep_probe + 4, ep_probe * 2, 3e-3, batch_size=2048, seed=seed)

        amr_probe.eval()
        with torch.no_grad():
            gate_flat: torch.Tensor = amr_probe.inspect_gates(Xp_tr_n[Mp_tr])["active_depth"] >= 1  # type: ignore[assignment, operator]
            gate_padded = torch.zeros_like(Mp_tr)
            gate_padded[valid_coords[:, 0], valid_coords[:, 1]] = gate_flat

            n_valid = Mp_tr.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            q_unif = Mp_tr.float() / n_valid

            n_open = (gate_padded & Mp_tr).float().sum(dim=1, keepdim=True)
            use_gate_m = (n_open >= 16.0) & (n_open < 0.85 * n_valid)
            q_mix = Mp_tr.float() * (0.40 / n_valid + 0.60 * gate_padded.float() / n_open.clamp_min(1.0))
            q_amr = torch.where(use_gate_m, q_mix, q_unif)
            mis_padded = torch.where(Mp_tr, 1.0 / (n_valid * q_amr).clamp_min(1e-6), torch.zeros_like(q_amr))

        # ---- 1. Geometry Amortized Training (`n = 256` vertices/mesh/step = 5.2% subset!) ----
        t3_am_unif = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl).to(device)
        _train_transolver3_amortized(t3_am_unif, Xp_tr_n, Yp_tr_n, q_unif, None, n_sub, epochs=ep_amort, seed=seed)
        records.setdefault("Amortized (n=256/mesh) | Transolver-3 (ICML'26 Unif)", []).append(
            _eval_airfrans_mesh_model(t3_am_unif, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        t3_am_naive = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl).to(device)
        _train_transolver3_amortized(t3_am_naive, Xp_tr_n, Yp_tr_n, q_amr, None, n_sub, epochs=ep_amort, seed=seed + 5)
        records.setdefault("Amortized (n=256/mesh) | Transolver-3 + Naive Gate (No MIS)", []).append(
            _eval_airfrans_mesh_model(t3_am_naive, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        t3_am_mis = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl).to(device)
        _train_transolver3_amortized(t3_am_mis, Xp_tr_n, Yp_tr_n, q_amr, mis_padded, n_sub, epochs=ep_amort, seed=seed + 10)
        records.setdefault("Amortized (n=256/mesh) | Transolver-3 + NeuralAMR MIS", []).append(
            _eval_airfrans_mesh_model(t3_am_mis, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )
        print(
            f"  [7E s{seed} Stage 1 Amortized done in {time.time() - t_s0:.1f}s] "
            f"Unif Wall: {records['Amortized (n=256/mesh) | Transolver-3 (ICML\'26 Unif)'][-1]['wall_mse']:.4f} | "
            f"Naive Wall: {records['Amortized (n=256/mesh) | Transolver-3 + Naive Gate (No MIS)'][-1]['wall_mse']:.4f} | "
            f"AMR-MIS Wall: {records['Amortized (n=256/mesh) | Transolver-3 + NeuralAMR MIS'][-1]['wall_mse']:.4f}",
            flush=True,
        )

        # ---- 2. Sparse 40K CFD Vertex Label Budget (`4.1%` total labeled vertices) ----
        with torch.no_grad():
            Xn_rem = (X_pool[rem_idx] - x_mean) / x_std
            g_p1: torch.Tensor = amr_probe.inspect_gates(Xn_p1)["active_depth"] >= 1  # type: ignore[assignment, operator]
            g_rem: torch.Tensor = amr_probe.inspect_gates(Xn_rem)["active_depth"] >= 1  # type: ignore[assignment, operator]
        idx_act, fl_act, p_amr, n_open_p = exp05._select_active_pool_indices(rem_idx, Xn_rem, g_rem, n_p2, seed)
        w_amr40 = compute_mis_weights(g_p1, fl_act, p_amr, n_open_p)
        idx_tot_amr = torch.cat([idx_p1, idx_act], dim=0)

        W_unif40 = torch.zeros_like(Mp_tr, dtype=torch.float32)
        cu = valid_coords[idx_unif40]
        W_unif40[cu[:, 0], cu[:, 1]] = 1.0

        W_amr40 = torch.zeros_like(Mp_tr, dtype=torch.float32)
        ca = valid_coords[idx_tot_amr]
        W_amr40[ca[:, 0], ca[:, 1]] = w_amr40

        t3_40u = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl).to(device)
        _train_mesh_operator(t3_40u, Xp_tr_n, Yp_tr_n, Mp_tr, W_unif40, epochs=ep_40k, batch_meshes=bm_full, seed=seed)
        records.setdefault("40K Sparse Labels | Transolver-3 (ICML'26 Unif)", []).append(
            _eval_airfrans_mesh_model(t3_40u, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        t3_40a = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl).to(device)
        _train_mesh_operator(t3_40a, Xp_tr_n, Yp_tr_n, Mp_tr, W_amr40, epochs=ep_40k, batch_meshes=bm_full, seed=seed + 15)
        records.setdefault("40K Sparse Labels | Transolver-3 + ActiveAMR Labels", []).append(
            _eval_airfrans_mesh_model(t3_40a, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )
        print(f"  [7E s{seed} Stage 2 40K Sparse done in {time.time() - t_s0:.1f}s]", flush=True)

        # ---- 3. 100% Full-Mesh (`980,600` vertices) Head-to-Head (`Transolver` ICML'24 vs `Transolver-3` ICML'26) ----
        t1_full = TransolverAirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl, use_amr_head=False).to(device)
        _train_mesh_operator(t1_full, Xp_tr_n, Yp_tr_n, Mp_tr, None, epochs=ep_full, batch_meshes=bm_full, seed=seed)
        records.setdefault("100% Full Mesh | Transolver (ICML'24)", []).append(
            _eval_airfrans_mesh_model(t1_full, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        )

        t3_full = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl, use_amr_head=False).to(device)
        _train_mesh_operator(t3_full, Xp_tr_n, Yp_tr_n, Mp_tr, None, epochs=ep_full, batch_meshes=bm_full, seed=seed)
        ev_t3 = _eval_airfrans_mesh_model(t3_full, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        one_m = Xp_te_n[0:1].contiguous()
        one_mk = Mp_te[0:1].contiguous()
        s_cache_0 = t3_full.build_physical_state_cache(one_m, mask=one_mk, tile_size=1024)
        surf_q = one_m[:, : min(1100, one_m.size(1)), :].contiguous()
        ev_t3["lat_surf_decode_ms"] = time_forward_ms(lambda q: t3_full.decode_coordinates_from_cache(q, s_cache_0), surf_q)
        records.setdefault("100% Full Mesh | Transolver-3 (ICML'26)", []).append(ev_t3)

        t3_hyb = Transolver3AirfRANS(16, 4, width=w_tr, num_layers=n_lay, heads=n_hd, slice_num=n_sl, use_amr_head=True).to(device)
        _train_transolver3_full_amr_head(t3_hyb, Xp_tr_n, Yp_tr_n, Mp_tr, epochs=ep_full, batch_meshes=bm_full, seed=seed + 25)
        ev_t3h = _eval_transolver3_model(t3_hyb, Xp_te_n, Mp_te, Y_te, y_mean, y_std, W_te, C_te)
        records.setdefault("100% Full Mesh | Transolver-3 + NeuralAMR Head", []).append(ev_t3h)
        print(
            f"  [7E Seed {seed} done in {time.time() - t_s0:.1f}s] T3-UnifAmort Wall: "
            f"{records['Amortized (n=256/mesh) | Transolver-3 (ICML\'26 Unif)'][-1]['wall_mse']:.4f} "
            f"-> T3+AMR-MIS Wall: {records['Amortized (n=256/mesh) | Transolver-3 + NeuralAMR MIS'][-1]['wall_mse']:.4f} | "
            f"T1-Full Lat: {records['100% Full Mesh | Transolver (ICML\'24)'][-1]['lat_mesh_ms']:.2f}ms -> "
            f"T3-Full Lat: {ev_t3['lat_mesh_ms']:.2f}ms (SurfDecode: {ev_t3['lat_surf_decode_ms']:.2f}ms)",
            flush=True,
        )

    summary: dict[str, Any] = {}
    print(
        f"\n{'Model':<52s} | {'FLOPs/vtx':>9s} | {'Mesh Lat':>8s} | {'All MSE':>8s} | "
        f"{'Wall MSE':>8s} | {'Cliff MSE':>9s} | {'p_wall L2':>9s}"
    )
    print("-" * 121)
    for name, recs in records.items():
        agg = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
        for mk in ("all_mse", "wall_mse", "cliff_mse", "p_wall_rel_l2"):
            agg[f"{mk}_std"] = float(np.std([r[mk] for r in recs]))
        summary[name] = agg
        print(
            f"{name:<52s} | {agg['flops']:>9,.0f} | {agg['lat_mesh_ms']:>6.2f}ms | {agg['all_mse']:>8.4f} | "
            f"{agg['wall_mse']:>8.4f} | {agg['cliff_mse']:>9.4f} | {agg['p_wall_rel_l2']:>9.4f}",
            flush=True,
        )
    return summary


def _train_transolver3_full_amr_head(
    model: Transolver3AirfRANS,
    Xp_tr_n: torch.Tensor,
    Yp_tr_n: torch.Tensor,
    Mp_tr: torch.Tensor,
    epochs: int,
    batch_meshes: int = 8,
    lr: float = 2.2e-3,
    seed: int = 0,
) -> None:
    dev = Xp_tr_n.device
    n_m = Xp_tr_n.size(0)
    use_amp = dev.type == "cuda"
    tau_eff = calibrated_tau_eff(1.65, 4)
    pos_w = torch.tensor(2.0, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=use_amp)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    model.train()
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(8900 + seed * 61 + ep)
        perm = torch.randperm(n_m, generator=g).to(dev)
        for s in range(0, n_m, batch_meshes):
            idx = perm[s : s + batch_meshes]
            xb, yb, mb = Xp_tr_n[idx], Yp_tr_n[idx], Mp_tr[idx]
            wb_f = mb.float().reshape(-1)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                y0, h_norm = model.forward_backbone(xb, mask=mb)
                sq0 = ((y0 - yb) ** 2).mean(dim=-1)
                if ep < max(1, int(0.55 * epochs)):
                    loss = (sq0.reshape(-1) * wb_f).sum() / wb_f.sum().clamp_min(1e-6)
                else:
                    res_n = (yb - y0.detach()).reshape(-1, 4)
                    xf = xb.reshape(-1, xb.size(-1))
                    hf = h_norm.detach().reshape(-1, h_norm.size(-1))
                    err0 = sq0.detach().reshape(-1)
                    sup = wb_f > 0
                    if bool(sup.any()):
                        mean_e = float((err0[sup] * wb_f[sup]).sum().item() / wb_f[sup].sum().item())
                        model.ema_err.fill_(0.95 * float(model.ema_err.item()) + 0.05 * mean_e)
                    g1, logits = model.amr_gate(xf, hf)
                    t_gate = (err0 > tau_eff * float(model.ema_err.item())).float().unsqueeze(-1)
                    bce = F.binary_cross_entropy_with_logits(logits.float(), t_gate, pos_weight=pos_w, reduction="none").squeeze(-1)
                    collar = ((logits.detach().squeeze(-1) > -1.2) | (t_gate.squeeze(-1) > 0.5)).float()
                    c_pred, _ = model.amr_core(xf, hf)
                    c_mse = ((c_pred - res_n) ** 2).mean(dim=-1) * collar
                    tot_sq = (((y0.detach() + (g1 * c_pred).view_as(y0)) - yb) ** 2).mean(dim=-1).reshape(-1)
                    row = 0.5 * sq0.reshape(-1) + tot_sq + 0.35 * c_mse + 0.08 * bce
                    loss = (row * wb_f).sum() / wb_f.sum().clamp_min(1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


@torch.no_grad()
def _eval_transolver3_model(
    model: Transolver3AirfRANS,
    Xp_te_n: torch.Tensor,
    Mp_te: torch.Tensor,
    Y_te_flat: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    W_te: torch.Tensor,
    C_te: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    preds_flat = []
    zoom_num = 0.0
    zoom_den = 0.0
    for s in range(0, Xp_te_n.size(0), 16):
        xb = Xp_te_n[s : s + 16]
        mb = Mp_te[s : s + 16]
        pr = model(xb, mask=mb, tile_size=1024)
        preds_flat.append(pr[mb])
        if model.use_amr_head:
            _, hn = model.forward_backbone(xb, mask=mb)
            g1, _ = model.amr_gate(xb[mb], hn[mb])
            zoom_num += float((g1.squeeze(-1) > 0.0).float().sum().item())
            zoom_den += float(mb.sum().item())

    pred_phys = torch.cat(preds_flat, dim=0) * y_std + y_mean
    sq_err = (((pred_phys - Y_te_flat) / y_std) ** 2).mean(dim=-1)
    pw_p, pw_t = pred_phys[W_te, 2], Y_te_flat[W_te, 2]
    p_rel = float((torch.linalg.norm(pw_p - pw_t) / torch.linalg.norm(pw_t).clamp_min(1e-8)).item())

    one_m = Xp_te_n[0:1].contiguous()
    one_mk = Mp_te[0:1].contiguous()
    lat_1m = time_forward_ms(lambda z: model(z, mask=one_mk), one_m)
    zr = zoom_num / max(1.0, zoom_den)
    return {
        "params": float(count_parameters(model)),
        "flops": model.flops_per_vertex(zoom_rate=zr),
        "zoom_pct": zr * 100.0,
        "lat_mesh_ms": lat_1m,
        "all_mse": float(sq_err.mean().item()),
        "wall_mse": float(sq_err[W_te].mean().item()),
        "cliff_mse": float(sq_err[C_te].mean().item()),
        "p_wall_rel_l2": p_rel,
    }


def plot_suite_7e_transolver3(s7e: dict[str, Any], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(17.4, 6.4), dpi=170)
    plt.subplots_adjust(wspace=0.34)

    keys = list(s7e.keys())
    short = [
        k.replace("Amortized (n=256/mesh) | ", "Amortized 5%: ")
        .replace("40K Sparse Labels | ", "40K Labels: ")
        .replace("100% Full Mesh | ", "100% Mesh: ")
        for k in keys
    ]
    wall_v = [s7e[k]["wall_mse"] for k in keys]
    cliff_v = [s7e[k]["cliff_mse"] for k in keys]
    p_rel = [s7e[k]["p_wall_rel_l2"] * 100.0 for k in keys]
    lat_v = [s7e[k]["lat_mesh_ms"] for k in keys]

    ax = axes[0]
    yp = np.arange(len(keys))
    hb = 0.38
    ax.barh(yp - hb / 2, wall_v, height=hb, color="#2b8cbe", label="Official Near-Wall MSE")
    ax.barh(yp + hb / 2, cliff_v, height=hb, color="#31a354", label="Suction-Cliff MSE")
    ax.set_yticks(yp)
    ax.set_yticklabels(short, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Unstructured Airfoil RANS Test MSE (200 unseen airfoils, lower is better)")
    ax.set_title("7E-1: Transolver-3 (ICML 2026) + NeuralAMR Amortization & Plug-Ins", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, axis="x", alpha=0.28)

    ax2 = axes[1]
    cols = ["#1b9e77" if "AMR" in k else ("#d95f02" if "Transolver-3" in k else "#7570b3") for k in keys]
    for i, k in enumerate(keys):
        ax2.scatter(lat_v[i], p_rel[i], s=125, color=cols[i], edgecolor="black", linewidth=0.8, zorder=4)
        dx, dy, ha = 7, 3, "left"
        if "Amortized" in k and "Unif" in k:
            dx, dy = 7, 7
        elif "Amortized" in k and "MIS" in k:
            dx, dy = 7, -10
        elif "Amortized" in k and "Naive" in k:
            dx, dy = 7, -4
        elif "NeuralAMR Head" in k:
            dx, dy, ha = -8, 6, "right"
        ax2.annotate(short[i], (lat_v[i], p_rel[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.0)

    t3_full_rec = s7e.get("100% Full Mesh | Transolver-3 (ICML'26)")
    if t3_full_rec and "lat_surf_decode_ms" in t3_full_rec:
        ls = t3_full_rec["lat_surf_decode_ms"]
        ps = t3_full_rec["p_wall_rel_l2"] * 100.0
        ax2.scatter(ls, ps, s=180, marker="*", color="#e7298a", edgecolor="black", linewidth=0.8, zorder=5)
        ax2.annotate(
            "100% Mesh: Transolver-3\n(Stage-2 Cached Surface Query)",
            (ls, ps),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#980043",
        )
        ax2.plot([ls, t3_full_rec["lat_mesh_ms"]], [ps, ps], "--", color="#e7298a", lw=1.2, alpha=0.7)

    all_x = lat_v + ([t3_full_rec["lat_surf_decode_ms"]] if t3_full_rec and "lat_surf_decode_ms" in t3_full_rec else [])
    ax2.set_xlim(min(all_x) - 0.45, max(all_x) + 1.55)
    ax2.set_ylim(min(p_rel) - 0.35, max(p_rel) + 0.45)
    ax2.set_xlabel("Airfoil Inference Latency on NVIDIA L4 (ms)")
    ax2.set_ylabel("Surface Pressure $p_{\\mathrm{wall}}$ Relative $L_2$ Error (%)")
    ax2.set_title("7E-2: Surface Pressure Accuracy vs. NVIDIA L4 Latency (& Stage-2 Cache)", fontweight="bold", fontsize=10.5)
    ax2.grid(True, alpha=0.28)

    fig.suptitle(
        "Transolver-3 (ICML 2026) vs. Transolver (ICML 2024) & NeuralAMR Plug-In Synergy on AirfRANS (3 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved Transolver-3 figure -> {out_png}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 07: Domain-SOTA Head-to-Head & Plug-In Suite")
    parser.add_argument("--suite", choices=["all", "7a", "7b", "7c", "7d", "7e"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "sciml_cache")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "outputs" / "exp07_sota_results.json")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "outputs" / "exp07_sota_head_to_head.png")
    parser.add_argument("--plot-from-jsons", type=Path, nargs="*", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.plot_from_jsons:
        merged: dict[str, Any] = {}
        for jf in args.plot_from_jsons:
            merged.update(json.loads(jf.read_text()))
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(merged, indent=2))
        if "7e" in merged and len(merged) == 1:
            plot_suite_7e_transolver3(merged["7e"], args.out_png)
        else:
            plot_sota_dashboard(merged, args.out_png)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [0] if args.quick else list(args.seeds)
    print(f"[Exp 07] Device={device} | Suite={args.suite} | Seeds={seeds} | Quick={args.quick}")

    payload: dict[str, Any] = {}
    if args.suite in ("all", "7a"):
        payload["7a"] = run_suite_7a_dimension_crossover(device, seeds, quick=args.quick)
    if args.suite in ("all", "7b"):
        payload["7b"] = run_suite_7b_lcp_contactnets(device, seeds, quick=args.quick)
    if args.suite in ("all", "7c"):
        payload["7c"] = run_suite_7c_pdebench_shock_operators(args.cache_dir, device, seeds, quick=args.quick)
    if args.suite in ("all", "7d"):
        payload["7d"] = run_suite_7d_airfrans_transolver(args.cache_dir, device, seeds, quick=args.quick)
    if args.suite in ("all", "7e"):
        payload["7e"] = run_suite_7e_transolver3(args.cache_dir, device, seeds, quick=args.quick)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    if args.suite == "7e":
        plot_suite_7e_transolver3(payload["7e"], args.out_png)
    elif args.suite == "all":
        plot_sota_dashboard(payload, args.out_png)


if __name__ == "__main__":
    main()

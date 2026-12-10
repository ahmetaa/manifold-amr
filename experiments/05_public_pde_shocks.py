"""
Experiment 05 (Phase 3): Public SciML Fluid & Aerodynamic Shock Benchmarks
==========================================================================
Evaluates Manifold-Localized Neural AMR (`NeuralAMRNet` & `Tree-AMR`) on two
landmark public Scientific ML CFD benchmarks on CUDA GPU / CPU:

  Benchmark 5A — Public PDEBench Compressible Navier-Stokes (Takamoto et al., NeurIPS 2022):
    Official `pdebench/1D-Compressible-Navier-Stokes` inviscid (`eta = zeta = 1e-8`)
    Riemann colliding-shockwave, contact-discontinuity, and rarefaction-fan simulations
    plus viscous (`eta = zeta = 1e-2`) compressible flows across coupled `(rho, Vx, pressure)`.
    Compares uniform `ResNetMLP`, `MultiScaleFourierMLP`, `FlatMoE`, grid-based spectral
    `SpacetimeFNO1d`, `10`-pass `MCDropout`, `5x DeepEnsemble`, `NeuralAMR (k=1)`, and
    `NeuralAMR (Tree-AMR k=4)` under an identical `32,000`-point spacetime collocation budget
    (`14,000` uniform + `18,000` active with exact Veach-Guibas MIS balance weights).

  Benchmark 5B — Public AirfRANS Unstructured OpenFOAM RANS Airfoil CFD (Bonnet et al., NeurIPS 2022):
    Official `full` split unstructured anisotropic boundary-layer triangulations (`200` train
    airfoils, `200` unseen test airfoils, `~4,900` vertices/mesh = `~980,000` test CFD vertices)
    predicting 4D steady RANS fields `(u_x, u_y, p, nu_t)` from unstructured geometry & inlet
    conditions `(x, y, u_inf, v_inf, sdf_wall, log_sdf, n_x, n_y)` where FFT-grid `FNO` cannot
    operate directly. Evaluates Volume MSE, Official Near-Wall Surface Boundary-Layer MSE
    (`wall == True`), Suction-Peak Stagnation/Shock Cliff MSE, Surface Pressure `p_wall` Rel L2,
    Active FLOPs, and CUDA Graph Full-Mesh Inference Latency (`ms`).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_amr import (
    DeepEnsembleResNet,
    FlatMoE,
    MCDropoutResNetMLP,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    ResNetMLP,
    count_parameters,
    update_amr_cosine_lr,
)

torch.set_flush_denormal(True)

PDEBENCH_SHOCK_URL = (
    "https://huggingface.co/datasets/pdebench/1D-Compressible-Navier-Stokes/resolve/main/"
    "1D_CFD_Shock_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5"
)
PDEBENCH_VISC_URL = (
    "https://huggingface.co/datasets/pdebench/1D-Compressible-Navier-Stokes/resolve/main/"
    "1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5"
)
AIRFRANS_TRAIN0_URL = "https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans/resolve/main/train_0.tar"
AIRFRANS_TEST_URL = "https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans/resolve/main/test.tar"


# =====================================================================
# Shared Exact Veach-Guibas MIS Balance-Heuristic Weights
# =====================================================================
def compute_mis_weights(
    unif_in_omega: torch.Tensor,
    act_in_omega: torch.Tensor,
    p_base: float,
    n_open_act: int,
) -> torch.Tensor:
    """
    Exact Veach-Guibas MIS balance-heuristic weights for two-phase mixture
    `q_mix(x) = alpha * p_unif(x) + (1 - alpha) * p_unif(x | x in Omega_1)`:
      w(x) = 1 / [alpha + (1 - alpha) * I(x in Omega_1) / p_base], normalized to mean 1.
    """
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


# =====================================================================
# Spectral Neural Operator Baseline (1D Spacetime FNO for PDEBench 5A)
# =====================================================================
class _SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.width = width
        self.modes = modes
        scale = 1.0 / float(width * width)
        self.weights_real = nn.Parameter(scale * torch.randn(width, width, modes))
        self.weights_imag = nn.Parameter(scale * torch.randn(width, width, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, X)
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x.float(), dim=-1)
        m = min(self.modes, x_ft.size(-1))
        w = torch.complex(self.weights_real[:, :, :m], self.weights_imag[:, :, :m])
        out_ft = torch.zeros(B, C, x_ft.size(-1), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], w)
        return torch.fft.irfft(out_ft, n=N, dim=-1).to(x.dtype)


class SpacetimeFNO1d(nn.Module):
    """
    Time-conditioned 1D Fourier Neural Operator mapping `(u_0(x), x, t, log_eta)` across
    spatial grid `X` at query time `t` to `Delta u(x, t)` (`(B_t, X, in_ch) -> (B_t, X, out_ch)`).
    """

    def __init__(self, in_ch: int = 6, out_ch: int = 3, width: int = 40, modes: int = 20, num_layers: int = 4):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.width = width
        self.modes = modes
        self.num_layers = num_layers

        self.lift = nn.Linear(in_ch, width)
        self.spec_convs = nn.ModuleList([_SpectralConv1d(width, modes) for _ in range(num_layers)])
        self.point_convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(num_layers)])
        self.proj1 = nn.Linear(width, width)
        self.proj2 = nn.Linear(width, out_ch)

    def forward(self, grid_in: torch.Tensor) -> torch.Tensor:
        # grid_in: (B_slices, X, in_ch)
        h = self.lift(grid_in)  # (B, X, W)
        h_c = h.transpose(1, 2)  # (B, W, X)
        for s_conv, p_conv, ln in zip(self.spec_convs, self.point_convs, self.norms):
            z = s_conv(h_c) + p_conv(h_c)
            h_c = h_c + F.gelu(ln(z.transpose(1, 2))).transpose(1, 2)
        out = F.gelu(self.proj1(h_c.transpose(1, 2)))
        return self.proj2(out)

    def flops_per_point(self, nx: int = 256) -> float:
        # Lift + proj + pointwise 1x1 convs + complex spectral mode matmuls + FFT (~5 N log2 N)
        fl = 2 * self.in_ch * self.width + 2 * self.width * self.width + 2 * self.width * self.out_ch
        fl += self.num_layers * (2 * self.width * self.width)
        spec_per_grid = self.num_layers * (8 * self.modes * self.width * self.width + 10 * nx * int(math.log2(nx)) * self.width)
        return float(fl + spec_per_grid / float(nx))


# =====================================================================
# Dataset Loaders (Cached .npz with HTTP Range Streaming & Quick Fallback)
# =====================================================================
def load_pdebench_cns_dataset(cache_dir: Path, n_shock: int = 160, n_visc: int = 60) -> dict[str, np.ndarray]:
    """
    Streams `n_shock` inviscid (`eta=1e-8`) Riemann shock trajectories and `n_visc` viscous
    (`eta=1e-2`) trajectories from official `pdebench/1D-Compressible-Navier-Stokes` on HuggingFace,
    subsampling space `1024 -> 256` and time `81 -> 41` (`1,049,600` spacetime points/split).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"pdebench_cns_s{n_shock}_v{n_visc}_256x41.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return {k: data[k] for k in data.files}

    import h5py
    import remfile

    print(f"[5A] Streaming {n_shock} inviscid shock + {n_visc} viscous CNS trajectories from PDEBench...")
    t0 = time.time()
    with h5py.File(remfile.File(PDEBENCH_SHOCK_URL), "r") as fs:
        rho_s = np.asarray(fs["density"][:n_shock], dtype=np.float32)[:, :81:2, ::4]  # (N_s, 41, 256)
        vx_s = np.asarray(fs["Vx"][:n_shock], dtype=np.float32)[:, :81:2, ::4]
        pr_s = np.asarray(fs["pressure"][:n_shock], dtype=np.float32)[:, :81:2, ::4]
        x_coord = np.asarray(fs["x-coordinate"][:], dtype=np.float32)[::4]
        t_coord = np.asarray(fs["t-coordinate"][:], dtype=np.float32)[:81:2]

    with h5py.File(remfile.File(PDEBENCH_VISC_URL), "r") as fv:
        rho_v = np.asarray(fv["density"][:n_visc], dtype=np.float32)[:, :81:2, ::4]
        vx_v = np.asarray(fv["Vx"][:n_visc], dtype=np.float32)[:, :81:2, ::4]
        pr_v = np.asarray(fv["pressure"][:n_visc], dtype=np.float32)[:, :81:2, ::4]

    fields_s = np.stack([rho_s, vx_s, pr_s], axis=-1)  # (N_s, 41, 256, 3)
    fields_v = np.stack([rho_v, vx_v, pr_v], axis=-1)  # (N_v, 41, 256, 3)

    # Interleave deterministically so train (first 176) and test (last 44) have identical shock/viscous mix
    rng = np.random.default_rng(2026)
    idx_s = rng.permutation(n_shock)
    idx_v = rng.permutation(n_visc)
    n_tr_s = int(round(0.8 * n_shock))
    n_tr_v = int(round(0.8 * n_visc))

    u_tr = np.concatenate([fields_s[idx_s[:n_tr_s]], fields_v[idx_v[:n_tr_v]]], axis=0)
    eta_tr = np.concatenate(
        [np.full(n_tr_s, -8.0, dtype=np.float32), np.full(n_tr_v, -2.0, dtype=np.float32)], axis=0
    )
    u_te = np.concatenate([fields_s[idx_s[n_tr_s:]], fields_v[idx_v[n_tr_v:]]], axis=0)
    eta_te = np.concatenate(
        [np.full(n_shock - n_tr_s, -8.0, dtype=np.float32), np.full(n_visc - n_tr_v, -2.0, dtype=np.float32)], axis=0
    )

    np.savez_compressed(
        cache_file,
        u_tr=u_tr,
        eta_tr=eta_tr,
        u_te=u_te,
        eta_te=eta_te,
        x_coord=x_coord,
        t_coord=t_coord,
    )
    print(f"[5A] Cached PDEBench CNS ({u_tr.shape[0]} train, {u_te.shape[0]} test) in {time.time() - t0:.1f}s")
    return {
        "u_tr": u_tr,
        "eta_tr": eta_tr,
        "u_te": u_te,
        "eta_te": eta_te,
        "x_coord": x_coord,
        "t_coord": t_coord,
    }


def build_cns_point_features(
    u: np.ndarray,
    log_eta: np.ndarray,
    x_coord: np.ndarray,
    t_coord: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Converts `(N_traj, T, X, 3)` CNS trajectories into CFL-complete coordinate-operator tuples:
      - `X_feat`: `(N_traj * (T - 1) * X, 48)` =
          `[x, t_norm, log_eta / 8.0 (3D),`
          ` u_0(x + c_k * t) along 7 backward Mach characteristic rays c_k in [-3.8, +3.8] (21D),`
          ` u_0(x_sensor_8) global DeepONet initial-state sensors across [-1, 1] (24D)]`
      - `Y_delta`: `(N_traj * (T - 1) * X, 3)` = `u(x, t) - u_0(x)`
      - `shock_mask`: boolean top-10% spatial discontinuity mask `|d_x rho|/std_rho + |d_x p|/std_p`
    """
    N_traj, T, NX, _ = u.shape
    u0 = u[:, 0, :, :]  # (N_traj, NX, 3)
    Tm1 = T - 1
    u_future = u[:, 1:, :, :]  # (N_traj, Tm1, NX, 3)
    dy = u_future - u0[:, None, :, :]

    x_min = float(x_coord[0])
    x_span = max(float(x_coord[-1] - x_coord[0]), 1e-6)
    t_vals = t_coord[1:]  # (Tm1,)

    # 1. Backward Mach characteristic cone probes u_0(x + alpha * t) via linear grid interpolation
    char_speeds = (-3.8, -2.5, -1.2, 0.0, 1.2, 2.5, 3.8)
    cone_parts = []
    for c_vel in char_speeds:
        # foot_x: (Tm1, NX)
        foot_x = x_coord[None, :] + c_vel * t_vals[:, None]
        pos_f = np.clip((foot_x - x_min) / x_span * (NX - 1), 0.0, float(NX - 1))
        i0 = np.floor(pos_f).astype(np.int32)
        i1 = np.minimum(i0 + 1, NX - 1)
        w1 = (pos_f - i0).astype(np.float32)[None, :, :, None]
        # Advanced indexing on axis 1 of u0: (N_traj, Tm1, NX, 3)
        val = (1.0 - w1) * u0[:, i0, :] + w1 * u0[:, i1, :]
        cone_parts.append(val)
    cone_feat = np.concatenate(cone_parts, axis=-1)  # (N_traj, Tm1, NX, 21)

    # 2. Global 8-sensor DeepONet summary of u_0 across [-1, 1]
    sensor_idx = np.linspace(4, NX - 5, 8).round().astype(np.int32)
    u0_sensors = u0[:, sensor_idx, :].reshape(N_traj, 1, 1, 24)
    sensor_grid = np.broadcast_to(u0_sensors, (N_traj, Tm1, NX, 24))

    x_grid = np.broadcast_to(x_coord[None, None, :, None], (N_traj, Tm1, NX, 1))
    t_grid = np.broadcast_to((t_vals[None, :, None, None] / max(float(t_coord[-1]), 1e-6)), (N_traj, Tm1, NX, 1))
    eta_grid = np.broadcast_to((log_eta[:, None, None, None] / 8.0), (N_traj, Tm1, NX, 1))

    X_all = np.concatenate([x_grid, t_grid, eta_grid, cone_feat, sensor_grid], axis=-1).reshape(-1, 48).astype(np.float32)
    Y_all = dy.reshape(-1, 3).astype(np.float32)

    # Physical shock / contact-discontinuity detector via centered spatial gradient magnitude of (rho, Vx, p)
    std_ch = u_future.reshape(-1, 3).std(axis=0).clip(1e-6)
    grad_x = np.zeros_like(u_future)
    grad_x[:, :, 1:-1, :] = 0.5 * np.abs(u_future[:, :, 2:, :] - u_future[:, :, :-2, :])
    grad_x[:, :, 0, :] = np.abs(u_future[:, :, 1, :] - u_future[:, :, 0, :])
    grad_x[:, :, -1, :] = np.abs(u_future[:, :, -1, :] - u_future[:, :, -2, :])
    shock_score = (grad_x / std_ch[None, None, None, :]).sum(axis=-1).reshape(-1)
    thresh = float(np.quantile(shock_score, 0.90))
    shock_mask = shock_score >= thresh

    return torch.from_numpy(X_all), torch.from_numpy(Y_all), torch.from_numpy(shock_mask)


def extract_airfoil_shape_6d(pos: np.ndarray, xf: np.ndarray, wall: np.ndarray) -> np.ndarray:
    """
    Extracts a 6D chordwise airfoil thickness/camber geometry descriptor `[y_upper(x_k), y_lower(x_k)]`
    at `x_k in {0.10, 0.35, 0.70}` directly from the airfoil boundary vertices (`||n|| > 0.5` or lowest SDF).
    """
    n_norm = xf[:, 3] ** 2 + xf[:, 4] ** 2
    surf = pos[n_norm > 0.25]
    if surf.shape[0] < 12:
        surf = pos[wall]
    if surf.shape[0] < 6:
        return np.zeros((1, 6), dtype=np.float32)

    desc: list[float] = []
    for xc, win in ((0.10, 0.08), (0.35, 0.12), (0.70, 0.14)):
        band = surf[np.abs(surf[:, 0] - xc) <= win]
        if band.shape[0] == 0:
            band = surf
        desc.append(float(np.max(band[:, 1])))
        desc.append(float(np.min(band[:, 1])))
    return np.array([desc], dtype=np.float32)


def load_airfrans_dataset(cache_dir: Path) -> dict[str, Any]:
    """
    Downloads and caches the official 200-case `train_0` (`__s0` canonical meshes) and 200-case
    `test` unstructured OpenFOAM RANS airfoil CFD meshes (`Bonnet et al., NeurIPS 2022`).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "airfrans_official_200tr_200te_s0_v2.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    print("[5B] Downloading official AirfRANS unstructured OpenFOAM CFD meshes (train_0 + test)...")
    t0 = time.time()

    def _extract_s0_meshes(url: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = urllib.request.urlopen(url, timeout=120).read()
        tf = tarfile.open(fileobj=io.BytesIO(raw))
        members = sorted([m for m in tf.getmembers() if m.name.endswith("__s0.npz")], key=lambda m: m.name)
        xs_list, ys_list, wall_list, cliff_list, counts = [], [], [], [], []
        for m in members:
            fobj = tf.extractfile(m)
            assert fobj is not None
            arr = np.load(io.BytesIO(fobj.read()))
            pos = arr["pos"].astype(np.float32)  # (N, 2)
            xf = arr["x_feat"].astype(np.float32)  # (N, 5): [u_inf, v_inf, sdf, nx, ny]
            yv = arr["y"].astype(np.float32)  # (N, 4): [u_x, u_y, p, nu_t]
            wall = arr["wall"].astype(bool)  # (N,)
            faces = arr["faces"].astype(np.int32)  # (F, 3)

            sdf = np.maximum(xf[:, 2:3], 0.0)
            log_sdf = np.log10(sdf + 1e-4).astype(np.float32)
            v_mag = np.sqrt(xf[:, 0:1] ** 2 + xf[:, 1:2] ** 2).clip(1e-3)
            aoa = np.arctan2(xf[:, 1:2], xf[:, 0:1]).astype(np.float32)
            shape6 = np.broadcast_to(extract_airfoil_shape_6d(pos, xf, wall), (pos.shape[0], 6))
            feat16 = np.concatenate([pos, xf, log_sdf, v_mag, aoa, shape6], axis=-1).astype(np.float32)  # (N, 16)

            edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
            dp_pos = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=-1).clip(1e-4)
            y_scale = yv.std(axis=0).clip(1e-6)
            dy_edge = np.linalg.norm((yv[edges[:, 0]] - yv[edges[:, 1]]) / y_scale[None, :], axis=-1) / dp_pos
            v_grad = np.zeros(pos.shape[0], dtype=np.float32)
            np.maximum.at(v_grad, edges[:, 0], dy_edge)
            np.maximum.at(v_grad, edges[:, 1], dy_edge)
            cliff = v_grad >= float(np.quantile(v_grad, 0.94))

            xs_list.append(feat16)
            ys_list.append(yv)
            wall_list.append(wall)
            cliff_list.append(cliff)
            counts.append(pos.shape[0])

        return (
            np.concatenate(xs_list, axis=0),
            np.concatenate(ys_list, axis=0),
            np.concatenate(wall_list, axis=0),
            np.concatenate(cliff_list, axis=0),
            np.array(counts, dtype=np.int32),
        )

    X_tr, Y_tr, W_tr, C_tr, cnt_tr = _extract_s0_meshes(AIRFRANS_TRAIN0_URL)
    raw_te = urllib.request.urlopen(AIRFRANS_TEST_URL, timeout=120).read()
    tf_te = tarfile.open(fileobj=io.BytesIO(raw_te))
    te_members = sorted([m for m in tf_te.getmembers() if m.name.endswith("__s0.npz")], key=lambda m: m.name)

    xs_te, ys_te, w_te, c_te, cnt_te = [], [], [], [], []
    viz_mesh: dict[str, np.ndarray] = {}
    best_aoa = -1.0
    for m in te_members:
        fobj = tf_te.extractfile(m)
        assert fobj is not None
        arr = np.load(io.BytesIO(fobj.read()))
        pos = arr["pos"].astype(np.float32)
        xf = arr["x_feat"].astype(np.float32)
        yv = arr["y"].astype(np.float32)
        wall = arr["wall"].astype(bool)
        faces = arr["faces"].astype(np.int32)

        sdf = np.maximum(xf[:, 2:3], 0.0)
        log_sdf = np.log10(sdf + 1e-4).astype(np.float32)
        v_mag = np.sqrt(xf[:, 0:1] ** 2 + xf[:, 1:2] ** 2).clip(1e-3)
        aoa = np.arctan2(xf[:, 1:2], xf[:, 0:1]).astype(np.float32)
        shape6 = np.broadcast_to(extract_airfoil_shape_6d(pos, xf, wall), (pos.shape[0], 6))
        feat16 = np.concatenate([pos, xf, log_sdf, v_mag, aoa, shape6], axis=-1).astype(np.float32)

        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        dp_pos = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=-1).clip(1e-4)
        y_scale = yv.std(axis=0).clip(1e-6)
        dy_edge = np.linalg.norm((yv[edges[:, 0]] - yv[edges[:, 1]]) / y_scale[None, :], axis=-1) / dp_pos
        v_grad = np.zeros(pos.shape[0], dtype=np.float32)
        np.maximum.at(v_grad, edges[:, 0], dy_edge)
        np.maximum.at(v_grad, edges[:, 1], dy_edge)
        cliff = v_grad >= float(np.quantile(v_grad, 0.94))

        xs_te.append(feat16)
        ys_te.append(yv)
        w_te.append(wall)
        c_te.append(cliff)
        cnt_te.append(pos.shape[0])

        aoa_deg = abs(float(aoa[0, 0]) * 180.0 / math.pi)
        if aoa_deg > best_aoa and float(v_mag[0, 0]) > 45.0:
            best_aoa = aoa_deg
            viz_mesh = {"pos": pos, "faces": faces, "feat10": feat16, "y": yv, "wall": wall}

    X_te = np.concatenate(xs_te, axis=0)
    Y_te = np.concatenate(ys_te, axis=0)
    W_te = np.concatenate(w_te, axis=0)
    C_te = np.concatenate(c_te, axis=0)

    np.savez_compressed(
        cache_file,
        X_tr=X_tr,
        Y_tr=Y_tr,
        W_tr=W_tr,
        C_tr=C_tr,
        cnt_tr=cnt_tr,
        X_te=X_te,
        Y_te=Y_te,
        W_te=W_te,
        C_te=C_te,
        cnt_te=np.array(cnt_te, dtype=np.int32),
        viz_pos=viz_mesh["pos"],
        viz_faces=viz_mesh["faces"],
        viz_feat10=viz_mesh["feat10"],
        viz_y=viz_mesh["y"],
        viz_wall=viz_mesh["wall"],
    )
    print(
        f"[5B] Cached AirfRANS ({X_tr.shape[0]:,} train vertices, {X_te.shape[0]:,} unseen test vertices) in {time.time() - t0:.1f}s"
    )
    d = np.load(cache_file)
    return {k: d[k] for k in d.files}


# =====================================================================
# Training & Active Pool Acquisition Helpers (GPU / CPU Agnostic)
# =====================================================================
def _train_dense_model(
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
    gen = torch.Generator(device="cpu").manual_seed(5000 + seed)
    if isinstance(model, DeepEnsembleResNet):
        member_opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd) for m in model.members]
        member_scheds = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, epochs), eta_min=lr * 0.05) for o in member_opts
        ]
        model.train()
        for ep_i in range(epochs):
            for m_idx, (member, m_opt) in enumerate(zip(model.members, member_opts)):
                m_gen = torch.Generator(device="cpu").manual_seed(5000 + seed * 31 + m_idx * 997 + ep_i)
                perm_m = torch.randperm(N, generator=m_gen).to(dev)
                for s in range(0, N, batch_size):
                    idx = perm_m[s : s + batch_size]
                    xb = X_n.index_select(0, idx)
                    yb = Y_n.index_select(0, idx)
                    wb = weights.index_select(0, idx) if weights is not None else None
                    m_opt.zero_grad()
                    pred_m = member(xb)
                    sq_m = ((pred_m - yb) ** 2).mean(dim=-1)
                    loss_m = (wb * sq_m).sum() / (wb.sum() + 1e-8) if wb is not None else sq_m.mean()
                    loss_m.backward()
                    nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                    m_opt.step()
            for ms in member_scheds:
                ms.step()
        return

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_n.index_select(0, idx)
            yb = Y_n.index_select(0, idx)
            wb = weights.index_select(0, idx) if weights is not None else None

            opt.zero_grad()
            if isinstance(model, FlatMoE):
                pred, lb_loss = model(xb)
                aux = 0.01 * lb_loss
            else:
                pred = model(xb)
                aux = torch.tensor(0.0, device=dev)
            sq = ((pred - yb) ** 2).mean(dim=-1)
            fit = (wb * sq).sum() / (wb.sum() + 1e-8) if wb is not None else sq.mean()
            (fit + aux).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


def _train_amr_epochs(
    amr: NeuralAMRNet,
    opt: torch.optim.Optimizer,
    X_n: torch.Tensor,
    Y_n: torch.Tensor,
    weights: torch.Tensor | None,
    start_ep: int,
    end_ep: int,
    total_ep: int,
    base_lr: float,
    batch_size: int = 1024,
    min_epochs_split: int = 14,
    seed: int = 0,
    reset_birth_at_start: bool = False,
) -> None:
    dev = X_n.device
    N = X_n.size(0)
    if reset_birth_at_start:
        for pg in opt.param_groups:
            pg["birth_epoch"] = start_ep
            pg["initial_lr"] = base_lr
    gen = torch.Generator(device="cpu").manual_seed(7000 + seed + start_ep)
    amr.train()
    tail_guard = max(2, total_ep // 10)
    for ep in range(start_ep, end_ep + 1):
        update_amr_cosine_lr(opt, epoch=ep, total_epochs=total_ep, min_lr_scale=0.05)
        perm = torch.randperm(N, generator=gen).to(dev)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_n.index_select(0, idx)
            yb = Y_n.index_select(0, idx)
            wb = weights.index_select(0, idx) if weights is not None else None
            opt.zero_grad()
            loss, _ = amr.compute_training_loss(xb, yb, sample_weights=wb)
            loss.backward()
            amr.update_conflict_stats()
            amr.clip_gradients(2.0)
            opt.step()
        amr.step_epoch()
        if ep <= total_ep - tail_guard:
            amr.maybe_subdivide(
                epoch=ep,
                optimizer=opt,
                lr=base_lr,
                min_epochs_before_split=min_epochs_split,
                min_conflict_ratio=0.75,
                min_error_kurtosis=4.0,
            )


@torch.no_grad()
def _select_active_pool_indices(
    rem_idx: torch.Tensor,
    X_rem_n: torch.Tensor,
    in_omega_rem: torch.Tensor,
    n_act: int,
    seed: int,
    scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Selects `n_act` active queries from remaining candidate pool `rem_idx`:
      - If `scores is None` (level-set gate indicator `in_omega_rem`), samples uniformly across `in_omega_rem`
        (covering both onset collar and interior shock/boundary-layer states) with unbiased random top-up if needed.
      - If `scores is not None` (epistemic variance oracle), selects top-`n_act` highest-variance candidates
        and defines `Omega_1` as the corresponding top-quantile set for MIS weighting.
    """
    M = rem_idx.numel()
    gen = torch.Generator(device="cpu").manual_seed(9100 + seed)
    if scores is not None:
        top_pos = torch.topk(scores, k=min(n_act, M), largest=True).indices
        p_base = float(min(n_act, M)) / float(max(1, M))
        return rem_idx[top_pos], torch.ones(top_pos.numel(), dtype=torch.bool, device=rem_idx.device), p_base, int(top_pos.numel())

    p_base = float(in_omega_rem.float().mean().item())
    open_pos = torch.where(in_omega_rem)[0]
    closed_pos = torch.where(~in_omega_rem)[0]
    n_open = min(n_act, int(open_pos.numel()))
    chosen_parts = []
    omega_flags = []
    if n_open > 0:
        p_open = torch.randperm(open_pos.numel(), generator=gen, device="cpu").to(rem_idx.device)[:n_open]
        chosen_parts.append(open_pos[p_open])
        omega_flags.append(torch.ones(n_open, dtype=torch.bool, device=rem_idx.device))
    n_fill = n_act - n_open
    if n_fill > 0 and closed_pos.numel() > 0:
        p_cl = torch.randperm(closed_pos.numel(), generator=gen, device="cpu").to(rem_idx.device)[:n_fill]
        chosen_parts.append(closed_pos[p_cl])
        omega_flags.append(torch.zeros(p_cl.numel(), dtype=torch.bool, device=rem_idx.device))
    pos_all = torch.cat(chosen_parts, dim=0)
    fl_all = torch.cat(omega_flags, dim=0)
    return rem_idx[pos_all], fl_all, p_base, n_open


@torch.no_grad()
def _eval_point_model(
    model: nn.Module,
    X_te_n: torch.Tensor,
    Y_te: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    mask_primary: torch.Tensor,
    mask_secondary: torch.Tensor | None = None,
    eval_chunk: int = 32768,
) -> dict[str, Any]:
    """Evaluates normalized per-channel MSE across All, Primary Stiff/Wall, Bulk, Active FLOPs, and Field Latency."""
    model.eval()
    N = X_te_n.size(0)
    preds_n = torch.empty((N, Y_te.size(-1)), dtype=torch.float32, device=X_te_n.device)
    total_flops = 0.0
    zoom_acc: list[float] = []
    patch_counts: list[int] = []

    for s in range(0, N, eval_chunk):
        xb = X_te_n[s : s + eval_chunk]
        bs = xb.size(0)
        if isinstance(model, NeuralAMRNet):
            yb, st = model(xb, return_stats=True)
            total_flops += st.active_flops * bs
            if not zoom_acc:
                zoom_acc = [0.0 for _ in st.level_zoom_rates]
                patch_counts = list(st.level_patch_counts)
            for li, zr in enumerate(st.level_zoom_rates):
                if li < len(zoom_acc):
                    zoom_acc[li] += zr * bs
        elif isinstance(model, FlatMoE):
            yb, _ = model(xb)
            total_flops += model.active_flops_per_sample() * bs
        elif isinstance(model, (ResNetMLP, MultiScaleFourierMLP, MCDropoutResNetMLP, DeepEnsembleResNet)):
            yb = model(xb)
            total_flops += model.flops_per_sample() * bs
        else:
            yb = model(xb)
        preds_n[s : s + eval_chunk] = yb

    avg_flops = total_flops / float(max(1, N))
    zoom_rates = [z / float(max(1, N)) for z in zoom_acc]

    pred_phys = preds_n * y_std + y_mean
    sq_err_n = (((pred_phys - Y_te) / y_std) ** 2).mean(dim=-1)

    all_mse = float(sq_err_n.mean().item())
    prim_mse = float(sq_err_n[mask_primary].mean().item())
    bulk_mse = float(sq_err_n[~mask_primary].mean().item())
    sec_mse = float(sq_err_n[mask_secondary].mean().item()) if (mask_secondary is not None and mask_secondary.any()) else prim_mse

    # Measure forward latency on a standard 20,480-point full-field / multi-airfoil batch
    x_lat = X_te_n[: min(20480, N)].contiguous()
    lat_ms = _time_forward_ms(model, x_lat)

    return {
        "active_flops": avg_flops,
        "all_mse": all_mse,
        "prim_mse": prim_mse,
        "sec_mse": sec_mse,
        "bulk_mse": bulk_mse,
        "lat_20k_ms": lat_ms,
        "zoom_rates": zoom_rates,
        "patch_counts": patch_counts,
        "pred_phys": pred_phys,
    }


def _time_forward_ms(model: nn.Module, x: torch.Tensor, iters: int = 25) -> float:
    model.eval()
    if x.is_cuda:
        with torch.no_grad():
            for _ in range(8):
                _ = model(x)
        torch.cuda.synchronize(x.device)
        ts = []
        with torch.no_grad():
            for _ in range(iters):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = model(x)
                e1.record()
                torch.cuda.synchronize(x.device)
                ts.append(float(e0.elapsed_time(e1)))
        return float(np.median(ts))

    with torch.no_grad():
        for _ in range(3):
            _ = model(x)
        ts_c = []
        for _ in range(8):
            t0 = time.perf_counter()
            _ = model(x)
            ts_c.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts_c))


@torch.no_grad()
def _active_depth(amr: NeuralAMRNet, x: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    outs = []
    for s in range(0, x.size(0), chunk):
        d = amr.inspect_gates(x[s : s + chunk])["active_depth"]
        assert isinstance(d, torch.Tensor)
        outs.append(d)
    return torch.cat(outs, dim=0)


# =====================================================================
# Benchmark 5A: Public PDEBench Compressible Navier-Stokes Shocks
# =====================================================================
def run_benchmark_5a_pdebench_cns(
    cache_dir: Path,
    out_png: Path,
    seeds: list[int],
    device: torch.device,
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 98)
    print(f"BENCHMARK 5A: PUBLIC PDEBENCH COMPRESSIBLE NAVIER-STOKES SHOCKS ({device})")
    print("=" * 98)

    if quick:
        rng = np.random.default_rng(0)
        x_coord = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
        t_coord = np.linspace(0.0, 0.4, 17, dtype=np.float32)
        u_tr = np.tanh(4.0 * (x_coord[None, None, :, None] - 0.5 * t_coord[None, :, None, None])) + 0.02 * rng.standard_normal((16, 17, 64, 3)).astype(np.float32)
        u_te = np.tanh(4.0 * (x_coord[None, None, :, None] - 0.5 * t_coord[None, :, None, None])) + 0.02 * rng.standard_normal((6, 17, 64, 3)).astype(np.float32)
        eta_tr = np.full(16, -8.0, dtype=np.float32)
        eta_te = np.full(6, -8.0, dtype=np.float32)
    else:
        cns = load_pdebench_cns_dataset(cache_dir)
        u_tr, eta_tr = cns["u_tr"], cns["eta_tr"]
        u_te, eta_te = cns["u_te"], cns["eta_te"]
        x_coord, t_coord = cns["x_coord"], cns["t_coord"]

    X_pool_cpu, Y_pool_cpu, shock_pool_cpu = build_cns_point_features(u_tr, eta_tr, x_coord, t_coord)
    X_te_cpu, Y_te_cpu, shock_te_cpu = build_cns_point_features(u_te, eta_te, x_coord, t_coord)

    X_pool = X_pool_cpu.to(device)
    Y_pool = Y_pool_cpu.to(device)
    shock_pool = shock_pool_cpu.to(device)
    X_te = X_te_cpu.to(device)
    Y_te = Y_te_cpu.to(device)
    shock_te = shock_te_cpu.to(device)

    n_p1 = 1000 if quick else 14_000
    n_p2 = 1000 if quick else 18_000
    n_budget = n_p1 + n_p2
    n_ref = min(X_pool.size(0), 3000 if quick else 128_000)
    ep_p1 = 8 if quick else 30
    ep_tot = 16 if quick else 72
    bs = 256 if quick else 2048
    in_dim, out_dim = int(X_pool.size(-1)), 3

    base_shock_rate = float(shock_pool.float().mean().item()) * 100.0
    print(
        f"Pool: {X_pool.size(0):,} pts | Unseen Test: {X_te.size(0):,} pts ({float(shock_te.float().mean())*100:.1f}% shock fronts) | "
        f"Budget: {n_budget:,} ({n_p1:,} unif + {n_p2:,} active)"
    )

    records_by_model: dict[str, list[dict[str, Any]]] = {}

    def _add(name: str, rec: dict[str, Any]) -> None:
        records_by_model.setdefault(name, []).append(rec)

    viz_payload: dict[str, Any] = {}

    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(100 + seed)
        perm = torch.randperm(X_pool.size(0), generator=gen).to(device)

        idx_p1 = perm[:n_p1]
        idx_unif = perm[:n_budget]
        rem_idx = perm[n_p1 : min(X_pool.size(0), n_p1 + (4000 if quick else 180_000))]

        # Strict Phase-1-only normalization across ALL uniform & active methods (zero target leakage)
        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)

        Xn_unif = (X_pool[idx_unif] - x_mean) / x_std
        Yn_unif = (Y_pool[idx_unif] - y_mean) / y_std
        Xn_p1 = (X_pool[idx_p1] - x_mean) / x_std
        Yn_p1 = (Y_pool[idx_p1] - y_mean) / y_std
        Xn_rem = (X_pool[rem_idx] - x_mean) / x_std
        Xn_te = (X_te - x_mean) / x_std
        unif_enrich = float(shock_pool[idx_unif].float().mean().item()) * 100.0

        # 1. Uniform Baselines (32K)
        unif_specs: list[tuple[str, nn.Module]] = [
            ("ResNetMLP (Small, 32K Unif)", ResNetMLP(in_dim, out_dim, width=40, num_blocks=2).to(device)),
            ("FlatMoE (6x48 top-2, 32K Unif)", FlatMoE(in_dim, out_dim, num_experts=6, expert_hidden=48, top_k=2).to(device)),
            ("ResNetMLP (Med, 32K Unif)", ResNetMLP(in_dim, out_dim, width=68, num_blocks=3).to(device)),
            ("MultiScaleFourierMLP (32K Unif)", MultiScaleFourierMLP(in_dim, out_dim, width=68, num_blocks=3).to(device)),
            ("ResNetMLP (Large, 32K Unif)", ResNetMLP(in_dim, out_dim, width=96, num_blocks=3).to(device)),
        ]
        res_l_unif_ref: nn.Module | None = None
        for m_name, m_obj in unif_specs:
            _train_dense_model(m_obj, Xn_unif, Yn_unif, None, epochs=ep_tot, batch_size=bs, seed=seed)
            ev = _eval_point_model(m_obj, Xn_te, Y_te, y_mean, y_std, shock_te)
            ev["enrich"] = unif_enrich
            ev["params"] = count_parameters(m_obj)
            _add(m_name, ev)
            if "Large" in m_name:
                res_l_unif_ref = m_obj

        # 2. Spectral SpacetimeFNO1d Baseline (matched 32K supervised grid points!)
        fno = _train_and_eval_cns_fno(
            u_tr, eta_tr, u_te, eta_te, x_coord, t_coord, y_mean, y_std, shock_te,
            n_budget=n_budget, epochs=ep_tot, device=device, seed=seed, quick=quick,
        )
        _add("SpacetimeFNO1d (Spectral, 32K)", fno)

        # 3. Static Uniform NeuralAMR (32K)
        amr_stat = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=56, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=2e-3
        ).to(device)
        opt_st = torch.optim.AdamW(amr_stat.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_st.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_stat, opt_st, Xn_unif, Yn_unif, None, 1, ep_tot, ep_tot, 2.5e-3, batch_size=bs, seed=seed)
        ev_st = _eval_point_model(amr_stat, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_st["enrich"] = unif_enrich
        ev_st["params"] = count_parameters(amr_stat)
        _add("NeuralAMR (Static 32K Unif)", ev_st)

        # 4. 5x DeepEnsemble Active Variance (14K + 18K) + ResNet-L + Ensemble Data
        ens = DeepEnsembleResNet(in_dim, out_dim, num_members=5, width=64, num_blocks=3).to(device)
        _train_dense_model(ens, Xn_p1, Yn_p1, None, epochs=ep_p1, batch_size=bs, seed=seed)
        with torch.no_grad():
            _, v_sc_rem = ens.predict_with_uncertainty(Xn_rem)
            _, v_sc_p1 = ens.predict_with_uncertainty(Xn_p1)
        idx_act_ens, fl_act_ens, p_ens, n_open_ens = _select_active_pool_indices(
            rem_idx, Xn_rem, torch.zeros_like(v_sc_rem, dtype=torch.bool), n_p2, seed, scores=v_sc_rem
        )
        v_thr = float(torch.quantile(v_sc_rem, max(0.0, 1.0 - p_ens)).item())
        w_ens = compute_mis_weights(v_sc_p1 >= v_thr, fl_act_ens, p_ens, n_open_ens)
        idx_tot_ens = torch.cat([idx_p1, idx_act_ens], dim=0)
        Xn_ens = (X_pool[idx_tot_ens] - x_mean) / x_std
        Yn_ens = (Y_pool[idx_tot_ens] - y_mean) / y_std
        ens_enrich = float(shock_pool[idx_act_ens].float().mean().item()) * 100.0

        _train_dense_model(ens, Xn_ens, Yn_ens, w_ens, epochs=ep_tot - ep_p1, batch_size=bs, lr=1.5e-3, seed=seed + 10)
        ev_ens = _eval_point_model(ens, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_ens["enrich"] = ens_enrich
        ev_ens["params"] = count_parameters(ens)
        _add("DeepEnsemble (5x Med Active)", ev_ens)

        res_ens_d = ResNetMLP(in_dim, out_dim, width=96, num_blocks=3).to(device)
        _train_dense_model(res_ens_d, Xn_ens, Yn_ens, w_ens, epochs=ep_tot, batch_size=bs, seed=seed + 20)
        ev_red = _eval_point_model(res_ens_d, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_red["enrich"] = ens_enrich
        ev_red["params"] = count_parameters(res_ens_d)
        _add("ResNet-L + Ensemble Data", ev_red)

        # 5. NeuralAMR (Active Gate k=1, 14K + 18K) + ResNet-L + ActiveAMR Data
        amr_act = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=56, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=2e-3
        ).to(device)
        opt_ac = torch.optim.AdamW(amr_act.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_ac.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_act, opt_ac, Xn_p1, Yn_p1, None, 1, ep_p1, ep_tot, 2.5e-3, batch_size=bs, min_epochs_split=max(4, ep_p1 // 3), seed=seed)
        if amr_act.num_refinement_levels == 0:
            amr_act.subdivide(optimizer=opt_ac, lr=2.5e-3, birth_epoch=ep_p1)
            _train_amr_epochs(amr_act, opt_ac, Xn_p1, Yn_p1, None, ep_p1 + 1, ep_p1 + 6, ep_tot + 6, 2.5e-3, batch_size=bs, seed=seed)

        with torch.no_grad():
            g_p1 = _active_depth(amr_act, Xn_p1) >= 1
            g_rem = _active_depth(amr_act, Xn_rem) >= 1
        idx_act_amr, fl_act_amr, p_amr, n_open_amr = _select_active_pool_indices(rem_idx, Xn_rem, g_rem, n_p2, seed)
        w_amr = compute_mis_weights(g_p1, fl_act_amr, p_amr, n_open_amr)
        idx_tot_amr = torch.cat([idx_p1, idx_act_amr], dim=0)
        Xn_amr = (X_pool[idx_tot_amr] - x_mean) / x_std
        Yn_amr = (Y_pool[idx_tot_amr] - y_mean) / y_std
        amr_enrich = float(shock_pool[idx_act_amr].float().mean().item()) * 100.0

        _train_amr_epochs(
            amr_act, opt_ac, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_tot, ep_tot, 2.5e-3,
            batch_size=bs, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 30, reset_birth_at_start=True,
        )
        ev_amr = _eval_point_model(amr_act, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_amr["enrich"] = amr_enrich
        ev_amr["params"] = count_parameters(amr_act)
        _add("NeuralAMR (Active Gate, 32K)", ev_amr)

        # 6. NeuralAMR (Tree-AMR k=4, 14K + 18K): separates shock front vs contact discontinuity vs rarefaction corner
        amr_tree = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=32, coarse_blocks=2, refine_blocks=1,
            max_levels=2, max_patches_per_level=4, child_weight_decay=2e-3
        ).to(device)
        opt_tr = torch.optim.AdamW(amr_tree.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_tr.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_tree, opt_tr, Xn_p1, Yn_p1, None, 1, ep_p1, ep_tot, 2.5e-3, batch_size=bs, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 40)
        if amr_tree.num_refinement_levels == 0:
            amr_tree.subdivide(optimizer=opt_tr, lr=2.5e-3, birth_epoch=ep_p1)
        _train_amr_epochs(
            amr_tree, opt_tr, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_tot, ep_tot, 2.5e-3,
            batch_size=bs, min_epochs_split=max(3, ep_p1 // 4), seed=seed + 50, reset_birth_at_start=True,
        )
        ev_tree = _eval_point_model(amr_tree, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_tree["enrich"] = amr_enrich
        ev_tree["params"] = count_parameters(amr_tree)
        _add("NeuralAMR (Tree-AMR k=4, 32K)", ev_tree)

        # 7. ResNet-L + ActiveAMR Data
        res_amr_d = ResNetMLP(in_dim, out_dim, width=96, num_blocks=3).to(device)
        _train_dense_model(res_amr_d, Xn_amr, Yn_amr, w_amr, epochs=ep_tot, batch_size=bs, seed=seed + 60)
        ev_rad = _eval_point_model(res_amr_d, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_rad["enrich"] = amr_enrich
        ev_rad["params"] = count_parameters(res_amr_d)
        _add("ResNet-L + ActiveAMR Data", ev_rad)

        # 8. 4x-Budget Offline Reference (128K Uniform)
        idx_ref = perm[:n_ref]
        Xn_ref = (X_pool[idx_ref] - x_mean) / x_std
        Yn_ref = (Y_pool[idx_ref] - y_mean) / y_std
        res_full = ResNetMLP(in_dim, out_dim, width=96, num_blocks=3).to(device)
        _train_dense_model(res_full, Xn_ref, Yn_ref, None, epochs=max(12, int(0.65 * ep_tot)), batch_size=bs * 2, seed=seed + 70)
        ev_full = _eval_point_model(res_full, Xn_te, Y_te, y_mean, y_std, shock_te)
        ev_full["enrich"] = base_shock_rate
        ev_full["params"] = count_parameters(res_full)
        _add("ResNetMLP (Large, 128K 4x Ref)", ev_full)

        if seed == seeds[0]:
            # Capture an unseen inviscid shock trajectory slice at t = 0.25s for Panel 1 visual comparison
            inviscid_ids = np.where(eta_te <= -6.0)[0]
            tr_id = int(inviscid_ids[0]) if len(inviscid_ids) > 0 else 0
            Tm1 = len(t_coord) - 1
            NX = len(x_coord)
            t_idx = int(0.65 * Tm1)
            sl_start = (tr_id * Tm1 + t_idx) * NX
            sl_end = sl_start + NX
            u0_slice = u_te[tr_id, 0, :, 0]
            true_rho = u_te[tr_id, t_idx + 1, :, 0]
            with torch.no_grad():
                x_sl = Xn_te[sl_start:sl_end]
                assert res_l_unif_ref is not None
                p_res = (res_l_unif_ref(x_sl) * y_std + y_mean)[:, 0].cpu().numpy() + u0_slice
                p_tree = (amr_tree(x_sl) * y_std + y_mean)[:, 0].cpu().numpy() + u0_slice
                g_sl = _active_depth(amr_tree, x_sl).cpu().numpy()
            viz_payload = {
                "x_coord": x_coord,
                "true_rho": true_rho,
                "pred_res_rho": p_res,
                "pred_tree_rho": p_tree,
                "pred_fno_rho": fno["viz_slice_rho"] if (tr_id == 0 and "viz_slice_rho" in fno) else p_res,
                "amr_depths": g_sl,
                "base_shock_rate": base_shock_rate,
            }
        print(f"  [Seed {seed} done] Tree-AMR Shock MSE: {ev_tree['prim_mse']:.5f} (Enrich: {amr_enrich:.1f}%, FLOPs: {ev_tree['active_flops']:,.0f})")

    summary_5a = _summarize_and_print_table("5A: PDEBENCH COMPRESSIBLE NAVIER-STOKES", records_by_model, "Shock MSE", "Smooth MSE")
    _plot_benchmark_5a(out_png, summary_5a, viz_payload, str(device))
    return summary_5a


def _train_and_eval_cns_fno(
    u_tr: np.ndarray,
    eta_tr: np.ndarray,
    u_te: np.ndarray,
    eta_te: np.ndarray,
    x_coord: np.ndarray,
    t_coord: np.ndarray,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    shock_te: torch.Tensor,
    n_budget: int,
    epochs: int,
    device: torch.device,
    seed: int,
    quick: bool,
) -> dict[str, Any]:
    """Trains 1D Spectral `SpacetimeFNO1d` on an exact `n_budget` supervised spacetime point mask."""
    torch.manual_seed(300 + seed)
    N_tr, T, NX, _ = u_tr.shape
    Tm1 = T - 1

    def _make_fno_grids(u_arr: np.ndarray, eta_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        N_a = u_arr.shape[0]
        u0 = u_arr[:, 0:1, :, :]  # (N_a, 1, NX, 3)
        u0_b = np.broadcast_to(u0, (N_a, Tm1, NX, 3))
        xg = np.broadcast_to(x_coord[None, None, :, None], (N_a, Tm1, NX, 1))
        tg = np.broadcast_to((t_coord[1:][None, :, None, None] / max(float(t_coord[-1]), 1e-6)), (N_a, Tm1, NX, 1))
        eg = np.broadcast_to((eta_arr[:, None, None, None] / 8.0), (N_a, Tm1, NX, 1))
        gin = np.concatenate([u0_b, xg, tg, eg], axis=-1).reshape(N_a * Tm1, NX, 6).astype(np.float32)
        gdy = (u_arr[:, 1:, :, :] - u0).reshape(N_a * Tm1, NX, 3).astype(np.float32)
        return torch.from_numpy(gin), torch.from_numpy(gdy)

    gin_tr, gdy_tr = _make_fno_grids(u_tr, eta_tr)
    gin_te, gdy_te = _make_fno_grids(u_te, eta_te)

    # Subsample exact n_budget spacetime supervision points across grid slices for strict budget parity
    n_slices = max(4, min(gin_tr.size(0), int(math.ceil(n_budget / float(NX)))))
    gen = torch.Generator().manual_seed(400 + seed)
    sel_slices = torch.randperm(gin_tr.size(0), generator=gen)[:n_slices]
    gin_sub = gin_tr[sel_slices].to(device)
    gdy_sub = ((gdy_tr[sel_slices].to(device) - y_mean.view(1, 1, 3)) / y_std.view(1, 1, 3))

    in_mean = gin_sub.mean(dim=(0, 1), keepdim=True)
    in_std = gin_sub.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
    gin_sub_n = (gin_sub - in_mean) / in_std

    fno = SpacetimeFNO1d(in_ch=6, out_ch=3, width=24 if quick else 40, modes=12 if quick else 20, num_layers=3 if quick else 4).to(device)
    opt = torch.optim.AdamW(fno.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    bs_grid = max(4, min(32, gin_sub_n.size(0)))

    fno.train()
    for _ in range(epochs):
        p = torch.randperm(gin_sub_n.size(0), device=device)
        for s in range(0, gin_sub_n.size(0), bs_grid):
            idx = p[s : s + bs_grid]
            opt.zero_grad()
            pred = fno(gin_sub_n[idx])
            loss = F.mse_loss(pred, gdy_sub[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(fno.parameters(), 2.0)
            opt.step()
        sched.step()

    fno.eval()
    gin_te_n = (gin_te.to(device) - in_mean) / in_std
    preds_list = []
    with torch.no_grad():
        for s in range(0, gin_te_n.size(0), 64):
            preds_list.append(fno(gin_te_n[s : s + 64]))
    pred_n = torch.cat(preds_list, dim=0).reshape(-1, 3)
    pred_phys = pred_n * y_std + y_mean
    Y_te_flat = gdy_te.to(device).reshape(-1, 3)
    sq_err = (((pred_phys - Y_te_flat) / y_std) ** 2).mean(dim=-1)

    n_20k_slices = max(1, 20480 // NX)
    lat_ms = _time_forward_ms(fno, gin_te_n[: min(gin_te_n.size(0), n_20k_slices)].contiguous())

    t_idx = int(0.65 * Tm1)
    viz_rho = (pred_phys.view(u_te.shape[0], Tm1, NX, 3)[0, t_idx, :, 0].cpu().numpy() + u_te[0, 0, :, 0])
    return {
        "active_flops": fno.flops_per_point(NX),
        "all_mse": float(sq_err.mean().item()),
        "prim_mse": float(sq_err[shock_te].mean().item()),
        "sec_mse": float(sq_err[shock_te].mean().item()),
        "bulk_mse": float(sq_err[~shock_te].mean().item()),
        "lat_20k_ms": lat_ms,
        "zoom_rates": [],
        "patch_counts": [],
        "enrich": float(shock_te.float().mean().item()) * 100.0,
        "params": count_parameters(fno),
        "viz_slice_rho": viz_rho,
    }


# =====================================================================
# Benchmark 5B: Public AirfRANS Unstructured OpenFOAM RANS Airfoil CFD
# =====================================================================
def run_benchmark_5b_airfrans(
    cache_dir: Path,
    out_png: Path,
    seeds: list[int],
    device: torch.device,
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 98)
    print(f"BENCHMARK 5B: PUBLIC AIRFRANS UNSTRUCTURED OPENFOAM RANS AIRFOIL CFD ({device})")
    print("=" * 98)

    if quick:
        rng = np.random.default_rng(1)
        X_tr_np = rng.standard_normal((4000, 16)).astype(np.float32)
        W_tr_np = np.abs(X_tr_np[:, 4]) < 0.35
        C_tr_np = np.abs(X_tr_np[:, 4]) < 0.10
        Y_tr_np = np.sin(X_tr_np[:, :4]) + 3.0 * C_tr_np[:, None].astype(np.float32)
        X_te_np = rng.standard_normal((1500, 16)).astype(np.float32)
        W_te_np = np.abs(X_te_np[:, 4]) < 0.35
        C_te_np = np.abs(X_te_np[:, 4]) < 0.10
        Y_te_np = np.sin(X_te_np[:, :4]) + 3.0 * C_te_np[:, None].astype(np.float32)
        viz_feat10, viz_pos, viz_y, viz_wall = X_te_np[:400], X_te_np[:400, :2], Y_te_np[:400], W_te_np[:400]
    else:
        af = load_airfrans_dataset(cache_dir)
        X_tr_np, Y_tr_np, W_tr_np = af["X_tr"], af["Y_tr"], af["W_tr"]
        X_te_np, Y_te_np, W_te_np, C_te_np = af["X_te"], af["Y_te"], af["W_te"], af["C_te"]
        viz_feat10, viz_pos, viz_y, viz_wall = af["viz_feat10"], af["viz_pos"], af["viz_y"], af["viz_wall"]

    X_pool = torch.from_numpy(X_tr_np).to(device)
    Y_pool = torch.from_numpy(Y_tr_np).to(device)
    wall_pool = torch.from_numpy(W_tr_np).to(device)

    X_te = torch.from_numpy(X_te_np).to(device)
    Y_te = torch.from_numpy(Y_te_np).to(device)
    wall_te = torch.from_numpy(W_te_np).to(device)
    cliff_te = torch.from_numpy(C_te_np).to(device)

    n_p1 = 1000 if quick else 16_000
    n_p2 = 1000 if quick else 24_000
    n_budget = n_p1 + n_p2
    n_ref = min(X_pool.size(0), 3000 if quick else 160_000)
    ep_p1 = 8 if quick else 30
    ep_tot = 16 if quick else 72
    bs = 256 if quick else 2048
    in_dim, out_dim = int(X_pool.size(-1)), 4

    base_wall_rate = float(wall_pool.float().mean().item()) * 100.0
    print(
        f"AirfRANS Pool: {X_pool.size(0):,} CFD vertices | Unseen Test (200 airfoils): {X_te.size(0):,} vertices "
        f"(Near-Wall: {float(wall_te.float().mean())*100:.1f}%, Suction Cliff: {float(cliff_te.float().mean())*100:.1f}%) | "
        f"Budget: {n_budget:,} ({n_p1:,} unif + {n_p2:,} active)"
    )

    records_by_model: dict[str, list[dict[str, Any]]] = {}

    def _add(name: str, rec: dict[str, Any]) -> None:
        records_by_model.setdefault(name, []).append(rec)

    viz_5b: dict[str, Any] = {}

    for seed in seeds:
        torch.manual_seed(20 + seed)
        gen = torch.Generator(device="cpu").manual_seed(600 + seed)
        perm = torch.randperm(X_pool.size(0), generator=gen).to(device)

        idx_p1 = perm[:n_p1]
        idx_unif = perm[:n_budget]
        rem_idx = perm[n_p1 : min(X_pool.size(0), n_p1 + (2000 if quick else 220_000))]

        x_mean = X_pool[idx_p1].mean(dim=0, keepdim=True)
        x_std = X_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)
        y_mean = Y_pool[idx_p1].mean(dim=0, keepdim=True)
        y_std = Y_pool[idx_p1].std(dim=0, keepdim=True).clamp_min(1e-5)

        Xn_unif = (X_pool[idx_unif] - x_mean) / x_std
        Yn_unif = (Y_pool[idx_unif] - y_mean) / y_std
        Xn_p1 = (X_pool[idx_p1] - x_mean) / x_std
        Yn_p1 = (Y_pool[idx_p1] - y_mean) / y_std
        Xn_rem = (X_pool[rem_idx] - x_mean) / x_std
        Xn_te = (X_te - x_mean) / x_std
        unif_enrich = float(wall_pool[idx_unif].float().mean().item()) * 100.0

        # 1. Uniform Unstructured Mesh Baselines (40K)
        unif_specs: list[tuple[str, nn.Module]] = [
            ("ResNetMLP (Small, 40K Unif)", ResNetMLP(in_dim, out_dim, width=40, num_blocks=2).to(device)),
            ("FlatMoE (6x48 top-2, 40K Unif)", FlatMoE(in_dim, out_dim, num_experts=6, expert_hidden=48, top_k=2).to(device)),
            ("ResNetMLP (Med, 40K Unif)", ResNetMLP(in_dim, out_dim, width=72, num_blocks=3).to(device)),
            ("MultiScaleFourierMLP (40K Unif)", MultiScaleFourierMLP(in_dim, out_dim, width=72, num_blocks=3).to(device)),
            ("ResNetMLP (Large, 40K Unif)", ResNetMLP(in_dim, out_dim, width=104, num_blocks=3).to(device)),
        ]
        res_l_unif: nn.Module | None = None
        for m_name, m_obj in unif_specs:
            _train_dense_model(m_obj, Xn_unif, Yn_unif, None, epochs=ep_tot, batch_size=bs, seed=seed)
            ev = _eval_point_model(m_obj, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
            ev["enrich"] = unif_enrich
            ev["params"] = count_parameters(m_obj)
            _add(m_name, ev)
            if "Large" in m_name:
                res_l_unif = m_obj

        # 2. Static NeuralAMR (40K Unif)
        amr_stat = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=60, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=1.5e-3
        ).to(device)
        opt_st = torch.optim.AdamW(amr_stat.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_st.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_stat, opt_st, Xn_unif, Yn_unif, None, 1, ep_tot, ep_tot, 2.5e-3, batch_size=bs, seed=seed)
        ev_st = _eval_point_model(amr_stat, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_st["enrich"] = unif_enrich
        ev_st["params"] = count_parameters(amr_stat)
        _add("NeuralAMR (Static 40K Unif)", ev_st)

        # 3. 5x DeepEnsemble Active (16K + 24K) + ResNet-L + Ensemble Data
        ens = DeepEnsembleResNet(in_dim, out_dim, num_members=5, width=68, num_blocks=3).to(device)
        _train_dense_model(ens, Xn_p1, Yn_p1, None, epochs=ep_p1, batch_size=bs, seed=seed)
        with torch.no_grad():
            _, v_sc_rem = ens.predict_with_uncertainty(Xn_rem)
            _, v_sc_p1 = ens.predict_with_uncertainty(Xn_p1)
        idx_act_ens, fl_act_ens, p_ens, n_open_ens = _select_active_pool_indices(
            rem_idx, Xn_rem, torch.zeros_like(v_sc_rem, dtype=torch.bool), n_p2, seed, scores=v_sc_rem
        )
        v_thr = float(torch.quantile(v_sc_rem, max(0.0, 1.0 - p_ens)).item())
        w_ens = compute_mis_weights(v_sc_p1 >= v_thr, fl_act_ens, p_ens, n_open_ens)
        idx_tot_ens = torch.cat([idx_p1, idx_act_ens], dim=0)
        Xn_ens = (X_pool[idx_tot_ens] - x_mean) / x_std
        Yn_ens = (Y_pool[idx_tot_ens] - y_mean) / y_std
        ens_enrich = float(wall_pool[idx_act_ens].float().mean().item()) * 100.0

        _train_dense_model(ens, Xn_ens, Yn_ens, w_ens, epochs=ep_tot - ep_p1, batch_size=bs, lr=1.5e-3, seed=seed + 10)
        ev_ens = _eval_point_model(ens, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_ens["enrich"] = ens_enrich
        ev_ens["params"] = count_parameters(ens)
        _add("DeepEnsemble (5x Med Active)", ev_ens)

        res_ens_d = ResNetMLP(in_dim, out_dim, width=104, num_blocks=3).to(device)
        _train_dense_model(res_ens_d, Xn_ens, Yn_ens, w_ens, epochs=ep_tot, batch_size=bs, seed=seed + 20)
        ev_red = _eval_point_model(res_ens_d, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_red["enrich"] = ens_enrich
        ev_red["params"] = count_parameters(res_ens_d)
        _add("ResNet-L + Ensemble Data", ev_red)

        # 4. NeuralAMR (Active Gate k=1, 16K + 24K) + Tree-AMR (k=4) + ResNet-L + ActiveAMR Data
        amr_act = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=60, coarse_blocks=2, refine_blocks=2, max_levels=2, child_weight_decay=1.5e-3
        ).to(device)
        opt_ac = torch.optim.AdamW(amr_act.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_ac.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_act, opt_ac, Xn_p1, Yn_p1, None, 1, ep_p1, ep_tot, 2.5e-3, batch_size=bs, min_epochs_split=max(4, ep_p1 // 3), seed=seed)
        if amr_act.num_refinement_levels == 0:
            amr_act.subdivide(optimizer=opt_ac, lr=2.5e-3, birth_epoch=ep_p1)
            _train_amr_epochs(amr_act, opt_ac, Xn_p1, Yn_p1, None, ep_p1 + 1, ep_p1 + 6, ep_tot + 6, 2.5e-3, batch_size=bs, seed=seed)

        with torch.no_grad():
            g_p1 = _active_depth(amr_act, Xn_p1) >= 1
            g_rem = _active_depth(amr_act, Xn_rem) >= 1
        idx_act_amr, fl_act_amr, p_amr, n_open_amr = _select_active_pool_indices(rem_idx, Xn_rem, g_rem, n_p2, seed)
        w_amr = compute_mis_weights(g_p1, fl_act_amr, p_amr, n_open_amr)
        idx_tot_amr = torch.cat([idx_p1, idx_act_amr], dim=0)
        Xn_amr = (X_pool[idx_tot_amr] - x_mean) / x_std
        Yn_amr = (Y_pool[idx_tot_amr] - y_mean) / y_std
        amr_enrich = float(wall_pool[idx_act_amr].float().mean().item()) * 100.0

        _train_amr_epochs(
            amr_act, opt_ac, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_tot, ep_tot, 2.5e-3,
            batch_size=bs, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 30, reset_birth_at_start=True,
        )
        ev_amr = _eval_point_model(amr_act, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_amr["enrich"] = amr_enrich
        ev_amr["params"] = count_parameters(amr_act)
        _add("NeuralAMR (Active Gate, 40K)", ev_amr)

        amr_tree = NeuralAMRNet(
            in_dim, out_dim, coarse_width=48, refine_width=34, coarse_blocks=2, refine_blocks=1,
            max_levels=2, max_patches_per_level=4, child_weight_decay=1.5e-3
        ).to(device)
        opt_tr = torch.optim.AdamW(amr_tree.parameters(), lr=2.5e-3, weight_decay=1e-4)
        for pg in opt_tr.param_groups:
            pg["initial_lr"] = 2.5e-3
            pg["birth_epoch"] = 1
        _train_amr_epochs(amr_tree, opt_tr, Xn_p1, Yn_p1, None, 1, ep_p1, ep_tot, 2.5e-3, batch_size=bs, min_epochs_split=max(3, ep_p1 // 3), seed=seed + 40)
        if amr_tree.num_refinement_levels == 0:
            amr_tree.subdivide(optimizer=opt_tr, lr=2.5e-3, birth_epoch=ep_p1)
        _train_amr_epochs(
            amr_tree, opt_tr, Xn_amr, Yn_amr, w_amr, ep_p1 + 1, ep_tot, ep_tot, 2.5e-3,
            batch_size=bs, min_epochs_split=max(3, ep_p1 // 4), seed=seed + 50, reset_birth_at_start=True,
        )
        ev_tree = _eval_point_model(amr_tree, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_tree["enrich"] = amr_enrich
        ev_tree["params"] = count_parameters(amr_tree)
        _add("NeuralAMR (Tree-AMR k=4, 40K)", ev_tree)

        res_amr_d = ResNetMLP(in_dim, out_dim, width=104, num_blocks=3).to(device)
        _train_dense_model(res_amr_d, Xn_amr, Yn_amr, w_amr, epochs=ep_tot, batch_size=bs, seed=seed + 60)
        ev_rad = _eval_point_model(res_amr_d, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_rad["enrich"] = amr_enrich
        ev_rad["params"] = count_parameters(res_amr_d)
        _add("ResNet-L + ActiveAMR Data", ev_rad)

        # 5. 4x-Budget Offline Reference (160K Uniform)
        idx_ref = perm[:n_ref]
        Xn_ref = (X_pool[idx_ref] - x_mean) / x_std
        Yn_ref = (Y_pool[idx_ref] - y_mean) / y_std
        res_full = ResNetMLP(in_dim, out_dim, width=104, num_blocks=3).to(device)
        _train_dense_model(res_full, Xn_ref, Yn_ref, None, epochs=max(12, int(0.65 * ep_tot)), batch_size=bs * 2, seed=seed + 70)
        ev_full = _eval_point_model(res_full, Xn_te, Y_te, y_mean, y_std, wall_te, mask_secondary=cliff_te)
        ev_full["enrich"] = base_wall_rate
        ev_full["params"] = count_parameters(res_full)
        _add("ResNetMLP (Large, 160K 4x Ref)", ev_full)

        if seed == seeds[0]:
            with torch.no_grad():
                xv_n = (torch.from_numpy(viz_feat10).to(device) - x_mean) / x_std
                assert res_l_unif is not None
                yv_res = (res_l_unif(xv_n) * y_std + y_mean).cpu().numpy()
                yv_tree = (amr_tree(xv_n) * y_std + y_mean).cpu().numpy()
                dv_tree = _active_depth(amr_tree, xv_n).cpu().numpy()
            viz_5b = {
                "pos": viz_pos,
                "true_y": viz_y,
                "res_y": yv_res,
                "tree_y": yv_tree,
                "wall": viz_wall,
                "depths": dv_tree,
                "base_wall_rate": base_wall_rate,
            }
        print(
            f"  [Seed {seed} done] Tree-AMR Near-Wall MSE: {ev_tree['prim_mse']:.5f}, Cliff MSE: {ev_tree['sec_mse']:.5f} "
            f"(Wall Enrich: {amr_enrich:.1f}%, FLOPs: {ev_tree['active_flops']:,.0f})"
        )

    summary_5b = _summarize_and_print_table("5B: AIRFRANS UNSTRUCTURED OPENFOAM RANS CFD", records_by_model, "Near-Wall MSE", "Freestream MSE", sec_label="Suction-Cliff MSE")
    _plot_benchmark_5b(out_png, summary_5b, viz_5b, str(device))
    return summary_5b


def _summarize_and_print_table(
    title: str,
    records_by_model: dict[str, list[dict[str, Any]]],
    prim_label: str,
    bulk_label: str,
    sec_label: str | None = None,
) -> dict[str, Any]:
    print("\n" + "-" * 114)
    hdr = f"{'Model':<32} | {'Enrich':>6} | {'FLOPs':>8} | {'20K Lat':>8} | {'All MSE':<15} | {prim_label:<9} | {bulk_label:<9}"
    if sec_label:
        hdr += f" | {sec_label:<9}"
    print(f"[{title}]\n" + hdr)
    print("-" * 114)

    out: dict[str, Any] = {}
    for name, recs in records_by_model.items():
        all_v = [r["all_mse"] for r in recs]
        prim_v = [r["prim_mse"] for r in recs]
        sec_v = [r["sec_mse"] for r in recs]
        bulk_v = [r["bulk_mse"] for r in recs]
        fl_v = float(np.mean([r["active_flops"] for r in recs]))
        lat_v = float(np.mean([r["lat_20k_ms"] for r in recs]))
        enr_v = float(np.mean([r["enrich"] for r in recs]))

        z_len = max((len(r["zoom_rates"]) for r in recs), default=0)
        z_avg = [float(np.mean([r["zoom_rates"][i] for r in recs if len(r["zoom_rates"]) > i])) for i in range(z_len)]
        pc = recs[0].get("patch_counts", [])

        row = (
            f"{name:<32} | {enr_v:5.1f}% | {fl_v:8,.0f} | {lat_v:6.2f}ms | "
            f"{np.mean(all_v):.4f} ± {np.std(all_v):.4f} | {np.mean(prim_v):9.4f} | {np.mean(bulk_v):9.5f}"
        )
        if sec_label:
            row += f" | {np.mean(sec_v):9.4f}"
        if z_avg:
            z_str = ", ".join(
                f"d{i+1}({pc[i]}p):{z*100:.1f}%" if (i < len(pc) and pc[i] > 1) else f"d{i+1}:{z*100:.1f}%"
                for i, z in enumerate(z_avg)
            )
            row += f" | [{z_str}]"
        print(row)

        out[name] = {
            "params": recs[0]["params"],
            "enrich_pct": enr_v,
            "active_flops": fl_v,
            "lat_20k_ms": lat_v,
            "all_mse_mean": float(np.mean(all_v)),
            "all_mse_std": float(np.std(all_v)),
            "prim_mse_mean": float(np.mean(prim_v)),
            "prim_mse_std": float(np.std(prim_v)),
            "sec_mse_mean": float(np.mean(sec_v)),
            "bulk_mse_mean": float(np.mean(bulk_v)),
            "zoom_rates": z_avg,
            "patch_counts": pc,
        }
    print("-" * 114)
    return out


def _plot_benchmark_5a(out_png: Path, summary: dict[str, Any], viz: dict[str, Any], dev_str: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.8))

    # Panel 1: Inviscid Colliding-Shock Density Profile + AMR Zoom Intervals
    ax0 = axes[0]
    xc = viz["x_coord"]
    depths = viz["amr_depths"]
    for i in range(len(xc) - 1):
        if depths[i] >= 2:
            ax0.axvspan(xc[i], xc[i + 1], color="#ff6b6b", alpha=0.26, lw=0)
        elif depths[i] == 1:
            ax0.axvspan(xc[i], xc[i + 1], color="#ffb347", alpha=0.20, lw=0)
    ax0.plot(xc, viz["true_rho"], color="black", lw=2.2, label="True PDEBench Shock ρ(x, t*)")
    if "pred_fno_rho" in viz:
        ax0.plot(xc, viz["pred_fno_rho"], ":", color="#2ca02c", lw=1.7, label="SpacetimeFNO1d (32K)")
    ax0.plot(xc, viz["pred_res_rho"], "--", color="#666666", lw=1.6, label="ResNetMLP Large (32K Unif)")
    ax0.plot(xc, viz["pred_tree_rho"], "-", color="#d62728", lw=2.0, label="NeuralAMR Tree-AMR (32K)")
    ax0.set_xlabel("Spatial Coordinate x")
    ax0.set_ylabel("Fluid Density ρ(x, t*)")
    ax0.set_title("1. Unseen Inviscid Shock Tube (Shaded = AMR)", fontsize=10.5, fontweight="bold")
    ax0.legend(fontsize=7.8, loc="best")
    ax0.grid(True, alpha=0.25)

    # Panel 2: Active FLOPs vs Shock/Contact-Discontinuity MSE Pareto
    ax1 = axes[1]
    style_map = {
        "ResNetMLP (Small, 32K Unif)": ("o", "#999999"),
        "FlatMoE (6x48 top-2, 32K Unif)": ("^", "#e66101"),
        "ResNetMLP (Med, 32K Unif)": ("o", "#555555"),
        "MultiScaleFourierMLP (32K Unif)": ("s", "#1f78b4"),
        "ResNetMLP (Large, 32K Unif)": ("o", "#111111"),
        "SpacetimeFNO1d (Spectral, 32K)": ("D", "#2ca02c"),
        "NeuralAMR (Static 32K Unif)": ("v", "#984ea3"),
        "DeepEnsemble (5x Med Active)": ("P", "#377eb8"),
        "ResNet-L + Ensemble Data": ("X", "#4daf4a"),
        "NeuralAMR (Active Gate, 32K)": ("*", "#e41a1c"),
        "NeuralAMR (Tree-AMR k=4, 32K)": ("*", "#b30000"),
        "ResNet-L + ActiveAMR Data": ("p", "#008080"),
    }
    for name, (mk, col) in style_map.items():
        if name not in summary:
            continue
        r = summary[name]
        sz = 140 if mk == "*" else 70
        ax1.scatter(r["active_flops"], r["prim_mse_mean"], marker=mk, s=sz, color=col, label=name, zorder=5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Inference Active FLOPs / Point (log scale)")
    ax1.set_ylabel("Unseen Shock-Front MSE (log scale)")
    ax1.set_title("2. PDEBench CNS Shock-Front Pareto", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=6.8, loc="best")

    # Panel 3: Full-Grid (20K pts) Latency vs Shock MSE
    ax2 = axes[2]
    for name, (mk, col) in style_map.items():
        if name not in summary:
            continue
        r = summary[name]
        sz = 140 if mk == "*" else 70
        ax2.scatter(r["lat_20k_ms"], r["prim_mse_mean"], marker=mk, s=sz, color=col, zorder=5)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(f"20,480-Point Field Latency on {dev_str.upper()} (ms)")
    ax2.set_ylabel("Unseen Shock-Front MSE (log scale)")
    ax2.set_title("3. Full-Field Wall-Clock Latency vs. Error", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)

    # Panel 4: Unsupervised Shock-Front Enrichment
    ax3 = axes[3]
    bars = [
        ("Uniform\nCollocation", viz.get("base_shock_rate", 10.0), "#888888"),
        ("5× Deep\nEnsemble Var", summary["DeepEnsemble (5x Med Active)"]["enrich_pct"], "#377eb8"),
        ("NeuralAMR\nGate (1-Pass!)", summary["NeuralAMR (Active Gate, 32K)"]["enrich_pct"], "#d62728"),
    ]
    for bi, (lbl, val, col) in enumerate(bars):
        ax3.bar(bi, val, color=col, width=0.55)
        ax3.text(bi, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax3.set_xticks(range(len(bars)), [b[0] for b in bars])
    ax3.set_ylim(0, max(b[1] for b in bars) * 1.22 + 5.0)
    ax3.set_ylabel("True Shock-Front Hit Rate (%)")
    ax3.set_title("4. Unsupervised Shock Discovery (0 Labels)", fontsize=10.5, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_benchmark_5b(out_png: Path, summary: dict[str, Any], viz: dict[str, Any], dev_str: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.8))

    # Panel 1: Unstructured Airfoil CFD Mesh Colored by Tree-AMR Zoom Depth
    ax0 = axes[0]
    pos = viz["pos"]
    depths = viz["depths"]
    near = (pos[:, 0] > -0.45) & (pos[:, 0] < 1.65) & (pos[:, 1] > -0.65) & (pos[:, 1] < 0.65)
    p_sub = pos[near] if near.sum() > 50 else pos
    d_sub = depths[near] if near.sum() > 50 else depths
    cmap_cols = np.where(d_sub >= 2, "#d62728", np.where(d_sub == 1, "#ff7f0e", "#cbd5e1"))
    sz_pts = np.where(d_sub >= 1, 7.0, 2.0)
    ax0.scatter(p_sub[:, 0], p_sub[:, 1], c=cmap_cols, s=sz_pts, alpha=0.85, linewidths=0)
    ax0.scatter([], [], c="#cbd5e1", s=20, label="d=0 Freestream (Coarse)")
    ax0.scatter([], [], c="#ff7f0e", s=28, label="d=1 Boundary Layer / Wake")
    ax0.scatter([], [], c="#d62728", s=28, label="d=2 Leading-Edge Suction Cliff")
    ax0.set_xlabel("Chordwise x / c")
    ax0.set_ylabel("Vertical y / c")
    ax0.set_title("1. Unseen AirfRANS Unstructured Mesh Zoom", fontsize=10.5, fontweight="bold")
    ax0.legend(fontsize=7.8, loc="upper right")
    ax0.grid(True, alpha=0.2)

    # Panel 2: Active FLOPs vs Official Near-Wall Surface MSE Pareto
    ax1 = axes[1]
    style_map = {
        "ResNetMLP (Small, 40K Unif)": ("o", "#999999"),
        "FlatMoE (6x48 top-2, 40K Unif)": ("^", "#e66101"),
        "ResNetMLP (Med, 40K Unif)": ("o", "#555555"),
        "MultiScaleFourierMLP (40K Unif)": ("s", "#1f78b4"),
        "ResNetMLP (Large, 40K Unif)": ("o", "#111111"),
        "NeuralAMR (Static 40K Unif)": ("v", "#984ea3"),
        "DeepEnsemble (5x Med Active)": ("P", "#377eb8"),
        "ResNet-L + Ensemble Data": ("X", "#4daf4a"),
        "NeuralAMR (Active Gate, 40K)": ("*", "#e41a1c"),
        "NeuralAMR (Tree-AMR k=4, 40K)": ("*", "#b30000"),
        "ResNet-L + ActiveAMR Data": ("p", "#008080"),
        "ResNetMLP (Large, 160K 4x Ref)": ("h", "#666666"),
    }
    for name, (mk, col) in style_map.items():
        if name not in summary:
            continue
        r = summary[name]
        sz = 140 if mk == "*" else 70
        ax1.scatter(r["active_flops"], r["prim_mse_mean"], marker=mk, s=sz, color=col, label=name, zorder=5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Inference Active FLOPs / Vertex (log scale)")
    ax1.set_ylabel("Official Near-Wall Surface MSE (log scale)")
    ax1.set_title("2. AirfRANS Near-Wall Boundary-Layer Pareto", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=6.8, loc="best")

    # Panel 3: Unseen Airfoil Near-Wall Pressure Distribution p(x/c)
    ax2 = axes[2]
    wall_m = viz["wall"]
    pw = viz["pos"][wall_m]
    order = np.argsort(pw[:, 0])
    if len(order) > 10:
        xw = pw[order, 0]
        ax2.scatter(xw, viz["true_y"][wall_m][order, 2], s=8, color="black", alpha=0.7, label="True OpenFOAM Wall p")
        ax2.scatter(xw, viz["res_y"][wall_m][order, 2], s=7, color="#377eb8", alpha=0.55, label="ResNet-L (40K Unif)")
        ax2.scatter(xw, viz["tree_y"][wall_m][order, 2], s=7, color="#d62728", alpha=0.65, label="Tree-AMR (40K Active)")
    ax2.set_xlabel("Airfoil Chordwise x / c")
    ax2.set_ylabel("Near-Wall Static Pressure p (Pa)")
    ax2.set_title("3. Unseen High-AoA Airfoil Wall Pressure", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="best")
    ax2.grid(True, alpha=0.25)

    # Panel 4: Unsupervised Boundary-Layer Enrichment + Suction-Cliff Comparison
    ax3 = axes[3]
    bars = [
        ("Uniform\nMesh Pool", viz.get("base_wall_rate", 22.0), "#888888"),
        ("5× Deep\nEnsemble Var", summary["DeepEnsemble (5x Med Active)"]["enrich_pct"], "#377eb8"),
        ("NeuralAMR\nGate (1-Pass!)", summary["NeuralAMR (Active Gate, 40K)"]["enrich_pct"], "#d62728"),
    ]
    for bi, (lbl, val, col) in enumerate(bars):
        ax3.bar(bi, val, color=col, width=0.55)
        ax3.text(bi, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax3.set_xticks(range(len(bars)), [b[0] for b in bars])
    ax3.set_ylim(0, min(105.0, max(b[1] for b in bars) * 1.22 + 5.0))
    ax3.set_ylabel("Near-Wall Boundary-Layer Hit Rate (%)")
    ax3.set_title("4. Unsupervised Boundary-Layer Discovery", fontsize=10.5, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 05: Public SciML PDEBench & AirfRANS Shock Suite")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/manifold_amr_sciml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--only", choices=["all", "5a", "5b"], default="all")
    parser.add_argument("--quick", action="store_true", help="Offline fast smoke test for unit/CI checks")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seeds = [0] if args.quick else list(args.seeds)
    res_all: dict[str, Any] = {"hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}

    if args.only in ("all", "5a"):
        res_all["5a_pdebench_cns"] = run_benchmark_5a_pdebench_cns(
            cache_dir=args.cache_dir,
            out_png=args.out_dir / "exp05a_pdebench_compressible_ns.png",
            seeds=seeds,
            device=dev,
            quick=args.quick,
        )
    if args.only in ("all", "5b"):
        res_all["5b_airfrans"] = run_benchmark_5b_airfrans(
            cache_dir=args.cache_dir,
            out_png=args.out_dir / "exp05b_airfrans_rans_airfoil.png",
            seeds=seeds,
            device=dev,
            quick=args.quick,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res_all, indent=2))


if __name__ == "__main__":
    main()

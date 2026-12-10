"""
Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)
===================================================================
Starts with a compact coarse residual network (`CoarseTrunk`, depth d = 0) and dynamically
grows function-preserving, multi-scale localized refinement levels (`RefinementLevel`, d = 1, 2, ...)
ONLY when and where representational conflict + localized residual kurtosis demand it:

    y_L(x) = f_0(x) + sum_{d=1}^L (prod_{k=1}^d g_k(x, h_{k-1})) * Delta_f_d(x, h_{d-1})

Three core principles fixing naive neural subdivision:
  1. Exact Weighted Per-Sample Conflict + Multi-Output Kurtosis Trigger (`ConflictMonitor`):
     Subdivides only when within-batch sample gradients cancel out (`conflict_ratio >= 0.78`)
     AND residual error is localized/leptokurtic (`error_kurtosis >= 4.2`, vs universal `3.0`
     for homoscedastic Gaussian noise across any output dimension `K = out_dim >= 1`).
  2. Decoupled Multi-Resolution Supervision + C^2-Smooth Neural A-Posteriori Error Gating:
     Coarse levels optimize global accuracy independently (`sg(y_{d-1}), sg(h_{d-1})`), while each
     `LocalizedZoomGate` trains as a self-supervised a-posteriori error estimator predicting
     `P(e_{d-1}(x) > tau_eff * EMA(e_{d-1}) | x)` (`tau_refine = 1.65`, `pos_weight = 2.0`,
     `P(chi_1^2 > 1.65) = 0.199 < 1/3`). Using the quintic Hermite gate collar
     `g_d = psi_C2(clamp(2.5 * sigmoid(z_d) - 1.25, 0, 1))` guarantees exact `0.0` for `z_d <= 0`,
     exact `1.0` for `z_d >= ln(9)`, and continuous 1st & 2nd spatial derivatives everywhere.
     Note on collar residual target: `Delta_f_d` fits bounded `r_{d-1}` directly over a
     boundary-anchoring collar (`z_d > -1.2`) rather than `(r_{d-1} - g_d Delta_f_d)^2`,
     deliberately avoiding `1 / g_d` inverse-gate weight blowups where `0 < g_d << 1`.
  3. Subspace-Inherited 3-Way Multi-Scale Basis + Exact Nested Skipping:
     Refinement level `d` splits features into `1/4 sin(omega_d z)` periodic wavelets,
     `1/4 SiLU(omega_d z) / sqrt(omega_d)` steepened unilateral hinges, and `1/2 SiLU(z)` smooth
     context (`omega_d = freq_base^d`, default `freq_base = 2.2`), with a zero-initialized readout
     (`0.0` loss jump). Samples with `g_d(x) == 0.0` exit early without evaluating `Delta_f_d` or
     any deeper gates/levels.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_amr.conflict import (
    ConflictMonitor,
    ConflictStats,
    calibrated_tau_eff,
    effective_output_dim,
)
from manifold_amr.gates import LocalizedZoomGate


@dataclass
class AMRStats:
    active_flops: float
    max_flops: float
    num_levels: int
    level_zoom_rates: list[float]
    avg_depth: float
    level_patch_counts: list[int] = field(default_factory=list)


def extend_lr_scheduler(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    new_lrs: list[float],
) -> None:
    """
    Synchronizes a standard PyTorch `LRScheduler` after `optimizer.add_param_group(...)`
    so subsequent `scheduler.step()` calls do not fail on `base_lrs` length mismatches.
    """
    if not new_lrs:
        return
    scheduler.base_lrs.extend(new_lrs)
    if hasattr(scheduler, "_last_lr") and isinstance(scheduler._last_lr, list):
        scheduler._last_lr.extend(new_lrs)
    if hasattr(scheduler, "lr_lambdas") and isinstance(scheduler.lr_lambdas, list) and scheduler.lr_lambdas:
        scheduler.lr_lambdas.extend([scheduler.lr_lambdas[0]] * len(new_lrs))


def update_amr_cosine_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    total_epochs: int,
    min_lr_scale: float = 0.05,
) -> None:
    """
    Birth-epoch-aware cosine learning-rate schedule for dynamically growing `NeuralAMRNet`
    parameter groups: each spawned refinement level decays smoothly from `initial_lr` at its
    `birth_epoch` down to `min_lr_scale * initial_lr` at `total_epochs`.
    """
    for group in optimizer.param_groups:
        init_lr = float(group.get("initial_lr", group["lr"]))
        birth = int(group.get("birth_epoch", 1))
        span = max(1, total_epochs - birth + 1)
        prog = min(max((epoch - birth) / float(span), 0.0), 1.0)
        group["lr"] = init_lr * (min_lr_scale + (1.0 - min_lr_scale) * 0.5 * (1.0 + math.cos(math.pi * prog)))


class _PreNormResBlock(nn.Module):
    def __init__(self, width: int, num_blocks: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=math.sqrt(5.0))
        with torch.no_grad():
            self.fc2.weight.mul_(1.0 / math.sqrt(2.0 * max(1, num_blocks)))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.fc1(self.norm(h)))
        return h + self.fc2(z)


class CoarseTrunk(nn.Module):
    """Compact global Level-0 solver capturing low-frequency / smooth global structure."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 24, num_blocks: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks

        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([_PreNormResBlock(width, num_blocks=num_blocks) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class RefinementCore(nn.Module):
    """
    Multi-scale residual refinement module `Delta_f_d(x, h_{d-1})` at AMR level `d >= 1`.
    Combines three complementary non-saturating & oscillatory multi-scale bases:
      - `1/4` Periodic wavelets `sin(omega_d * z)` for localized high-frequency waves/shocks,
      - `1/4` Steepened unbounded hinges `SiLU(omega_d * z) / sqrt(omega_d)` for stiff unilateral contact kinks & shock cliffs,
      - `1/2` Smooth context `SiLU(z)` for parent coupling and large-amplitude impulses.
    Initializes `proj_x` on `omega_d`-scaled channels proportional to `1 / (omega_d * sqrt(in_dim))`
    so initial pre-activations stay well-conditioned (`O(0.6)`) across all depths without phase-wrapping noise.
    Zero-initializes `head` so subdivision is 100% function-preserving at birth.
    """

    def __init__(
        self,
        in_dim: int,
        prev_width: int,
        out_dim: int,
        width: int = 28,
        num_blocks: int = 2,
        freq_scale: float = 2.2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.prev_width = prev_width
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks
        self.freq_scale = freq_scale
        self.inv_sqrt_freq = 1.0 / (freq_scale ** 0.5)

        self.wave_dim = width // 4
        self.kink_dim = width // 4
        self.ctx_dim = width - self.wave_dim - self.kink_dim
        self.steep_dim = self.wave_dim + self.kink_dim

        self.proj_h = nn.Linear(prev_width, width)
        self.proj_x = nn.Linear(in_dim, width, bias=False)

        nn.init.xavier_uniform_(self.proj_h.weight, gain=0.5)
        nn.init.zeros_(self.proj_h.bias)
        with torch.no_grad():
            steep_std = 0.65 / (freq_scale * (in_dim ** 0.5))
            self.proj_x.weight[: self.steep_dim].normal_(0.0, steep_std)
            nn.init.kaiming_uniform_(self.proj_x.weight[self.steep_dim :], a=math.sqrt(5.0))

        self.blocks = nn.ModuleList([_PreNormResBlock(width, num_blocks=num_blocks) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj_h(h_prev) + self.proj_x(x)
        z_wave, z_kink, z_ctx = torch.split(z, [self.wave_dim, self.kink_dim, self.ctx_dim], dim=-1)
        h = torch.cat(
            [
                torch.sin(self.freq_scale * z_wave),
                F.silu(self.freq_scale * z_kink) * self.inv_sqrt_freq,
                F.silu(z_ctx),
            ],
            dim=-1,
        )
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    def flops_per_sample(self) -> float:
        flops = (
            2 * self.prev_width * self.width
            + 2 * self.in_dim * self.width
            + self.num_blocks * (4 * self.width * self.width)
            + 2 * self.width * self.out_dim
        )
        return float(flops)


class C2PrototypePatchRouter(nn.Module):
    """
    Collapse-free, C^2-smooth spherical prototype partition-of-unity router for Lateral Multi-Patch
    Tree-AMR (`sum_{m=1}^M pi_m(x, h_{d-1}) == 1` everywhere, zero Switch load-balancing loss):
      - Smoothly normalizes `[x, layer_norm(h_{d-1})]` via `rsqrt(||u||^2 + 1e-3)` (C^inf at 0).
      - Evaluates cosine similarity `s_m = temp * <u_hat, c_m>` against `M` k-means++/EMA prototypes.
      - Passes margin above smooth `logsumexp` through the C^2 quintic Hermite collar `psi_C2`,
        preserving exact `0.0` early skip on trailing patches while keeping 1st and 2nd spatial
        derivatives continuous everywhere across patch seams.
    """

    prototypes: torch.Tensor
    _temp_buf: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        feat_dim: int,
        num_patches: int,
        temp: float = 2.2,
        lse_beta: float = 3.0,
        margin_extra: float = 0.45,
        ema_decay: float = 0.998,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        self.total_dim = in_dim + feat_dim
        self.num_patches = num_patches
        self.lse_beta = lse_beta
        self.margin_extra = margin_extra
        self.ema_decay = ema_decay

        init_p = torch.randn(num_patches, self.total_dim)
        if num_patches <= self.total_dim:
            q, _ = torch.linalg.qr(init_p.t(), mode="reduced")
            init_p = q.t().contiguous()
        init_p = init_p / init_p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("prototypes", init_p)
        self.register_buffer("_temp_buf", torch.tensor(float(temp), dtype=torch.float32))

    @property
    def temp(self) -> float:
        return float(self._temp_buf.item())

    @staticmethod
    def encode_pair(x: torch.Tensor, h_prev: torch.Tensor | None, feat_dim: int) -> torch.Tensor:
        u_x = x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 0.25)
        if h_prev is not None and feat_dim > 0:
            u_h = h_prev * torch.rsqrt((h_prev * h_prev).sum(dim=-1, keepdim=True) + 0.25)
            feat = torch.cat([0.8660254 * u_x, 0.5 * u_h], dim=-1)
            return feat * torch.rsqrt((feat * feat).sum(dim=-1, keepdim=True) + 1e-6)
        return u_x

    def encode_unit(self, x: torch.Tensor, h_prev: torch.Tensor | None) -> torch.Tensor:
        return self.encode_pair(x, h_prev, self.feat_dim)

    @torch.no_grad()
    def init_kmeans_plusplus(self, u_samples: torch.Tensor) -> None:
        """Seeds the `M` spherical prototypes on distinct active-pocket clusters via k-means++ and calibrates `temp`."""
        N = u_samples.size(0)
        if N < self.num_patches:
            return
        u = u_samples / u_samples.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        centers = torch.empty_like(self.prototypes)
        # Deterministic max-energy first center for reproducibility across workers
        c0_idx = int((u * u).sum(dim=-1).argmax().item())
        centers[0] = u[c0_idx]
        min_dist_sq = (2.0 - 2.0 * (u @ centers[0:1].t()).squeeze(-1)).clamp_min(0.0)

        for m in range(1, self.num_patches):
            next_idx = int(min_dist_sq.argmax().item())
            centers[m] = u[next_idx]
            d_new = (2.0 - 2.0 * (u @ centers[m : m + 1].t()).squeeze(-1)).clamp_min(0.0)
            min_dist_sq = torch.minimum(min_dist_sq, d_new)

        # Two spherical Lloyd refinement steps on the active batch
        for _ in range(2):
            assign = (u @ centers.t()).argmax(dim=-1)
            for m in range(self.num_patches):
                sel = assign == m
                if sel.any():
                    c_mean = u[sel].mean(dim=0)
                    centers[m] = c_mean / c_mean.norm().clamp_min(1e-6)

        self.prototypes.copy_(centers)
        if self.num_patches >= 2:
            sims = u @ centers.t()
            top2 = sims.topk(k=2, dim=-1).values
            med_gap = float((top2[:, 0] - top2[:, 1]).median().item())
            delta = (math.log(float(self.num_patches)) / self.lse_beta) + self.margin_extra
            cal_temp = min(max(1.15 * delta / max(med_gap, 0.06), 2.2), 14.0)
            self._temp_buf.fill_(cal_temp)

    @torch.no_grad()
    def update_ema(self, x: torch.Tensor, h_prev: torch.Tensor | None, pi: torch.Tensor) -> None:
        if x.size(0) < self.num_patches:
            return
        u = self.encode_unit(x, h_prev)
        mass = pi.sum(dim=0)  # (M,)
        active_m = mass > 1.0
        if not active_m.any():
            return
        target = (pi.t() @ u) / mass.unsqueeze(-1).clamp_min(1e-6)
        target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        upd = self.ema_decay * self.prototypes + (1.0 - self.ema_decay) * target
        upd = upd / upd.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.prototypes.copy_(torch.where(active_m.unsqueeze(-1), upd, self.prototypes))

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        u = self.encode_unit(x, h_prev)
        p = self.prototypes * torch.rsqrt((self.prototypes * self.prototypes).sum(dim=-1, keepdim=True) + 1e-12)
        scores = self._temp_buf.to(dtype=u.dtype) * (u @ p.t())
        s_lse = torch.logsumexp(self.lse_beta * scores, dim=-1, keepdim=True) / self.lse_beta
        delta = (math.log(float(self.num_patches)) / self.lse_beta) + self.margin_extra
        t = ((scores - s_lse + delta) / delta).clamp(0.0, 1.0)
        w_raw = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        return w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def flops_per_sample(self) -> float:
        return float(2 * self.num_patches * self.total_dim)


class RefinementLevel(nn.Module):
    """
    Pairs a `LocalizedZoomGate` with either a single `RefinementCore` or `M` laterally branched
    specialist `RefinementCore` patches routed by `C2PrototypePatchRouter` at AMR depth `d >= 1`.
    """

    _epochs_trained_buf: torch.Tensor
    _ema_parent_mse_buf: torch.Tensor
    _has_ema_parent_mse_buf: torch.Tensor
    _max_zoom_rate_buf: torch.Tensor

    def __init__(
        self,
        depth: int,
        in_dim: int,
        prev_width: int,
        out_dim: int,
        width: int = 28,
        num_blocks: int = 2,
        gate_hidden: int = 20,
        freq_scale: float = 2.2,
        always_open: bool = False,
        ramp_epochs: int = 10,
    ):
        super().__init__()
        self.depth = depth
        self.in_dim = in_dim
        self.prev_width = prev_width
        self.out_dim = out_dim
        self.always_open = always_open
        self.ramp_epochs = max(1, ramp_epochs)

        self.register_buffer("_epochs_trained_buf", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_ema_parent_mse_buf", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("_has_ema_parent_mse_buf", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("_max_zoom_rate_buf", torch.tensor(1.0, dtype=torch.float32))
        self._cached_zoom_cap: float = 1.0

        self.gate = (
            None
            if always_open
            else LocalizedZoomGate(
                in_dim=in_dim,
                feat_dim=prev_width,
                hidden_dim=gate_hidden,
                init_bias=0.5,
            )
        )
        self.core = RefinementCore(
            in_dim=in_dim,
            prev_width=prev_width,
            out_dim=out_dim,
            width=width,
            num_blocks=num_blocks,
            freq_scale=freq_scale,
        )
        self.patch_router: C2PrototypePatchRouter | None = None
        self.patches: nn.ModuleList | None = None

    @property
    def num_patches(self) -> int:
        return len(self.patches) if self.patches is not None else 1

    @property
    def zoom_cap(self) -> float:
        return 1.0 if self.always_open else self._cached_zoom_cap

    def sync_cached_zoom_cap(self) -> None:
        self._cached_zoom_cap = min(max(float(self._max_zoom_rate_buf.item()), 0.05), 1.0)

    def update_zoom_cap(self, batch_open_rate: float) -> None:
        padded = min(max(1.35 * batch_open_rate, 0.06), 1.0)
        if self._cached_zoom_cap >= 0.999 and self.epochs_trained <= 1:
            new_cap = padded
        else:
            new_cap = max(padded, 0.992 * self._cached_zoom_cap)
        new_cap = min(max(new_cap, 0.06), 1.0)
        self._cached_zoom_cap = new_cap
        self._max_zoom_rate_buf.fill_(new_cap)

    @torch.no_grad()
    def branch_laterally(
        self,
        num_patches: int,
        active_unit_features: torch.Tensor | None = None,
    ) -> list[RefinementCore]:
        """
        Function-preserving lateral split (`1 -> M` specialist cores):
        Clones `self.core` into `M - 1` sibling patches (`self.patches[0]` aliases `self.core`)
        under a C^2 partition-of-unity router (`sum_m pi_m == 1`), guaranteeing an exact `0.0`
        output & feature jump at split time while breaking gradient symmetry across clusters.
        Returns the `M - 1` newly allocated `RefinementCore` modules for optimizer registration.
        """
        if num_patches <= 1 or self.patches is not None:
            return []
        dev = self.core.proj_h.weight.device
        dt = self.core.proj_h.weight.dtype
        router = C2PrototypePatchRouter(
            in_dim=self.in_dim,
            feat_dim=self.prev_width,
            num_patches=num_patches,
        ).to(device=dev, dtype=dt)
        if active_unit_features is not None and active_unit_features.size(0) >= num_patches:
            router.init_kmeans_plusplus(active_unit_features.to(device=dev, dtype=dt))

        new_cores = [copy.deepcopy(self.core).to(device=dev, dtype=dt) for _ in range(num_patches - 1)]
        self.patch_router = router
        self.patches = nn.ModuleList([self.core, *new_cores])
        return new_cores

    @property
    def epochs_trained(self) -> int:
        return int(self._epochs_trained_buf.item())

    @epochs_trained.setter
    def epochs_trained(self, val: int) -> None:
        self._epochs_trained_buf.fill_(int(val))

    @property
    def ema_parent_mse(self) -> float | None:
        if not bool(self._has_ema_parent_mse_buf.item()):
            return None
        return float(self._ema_parent_mse_buf.item())

    @ema_parent_mse.setter
    def ema_parent_mse(self, val: float | None) -> None:
        if val is None:
            self._has_ema_parent_mse_buf.fill_(False)
            self._ema_parent_mse_buf.zero_()
        else:
            self._has_ema_parent_mse_buf.fill_(True)
            self._ema_parent_mse_buf.fill_(float(val))

    @property
    def penalty_scale(self) -> float:
        if self.always_open:
            return 0.0
        return min(1.0, self.epochs_trained / float(self.ramp_epochs))

    def eval_gate(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.always_open or self.gate is None:
            out_shape = x.shape[:-1] + (1,)
            ones = torch.ones(out_shape, device=x.device, dtype=x.dtype)
            zeros = torch.zeros(out_shape, device=x.device, dtype=x.dtype)
            return ones, zeros, 0.0
        g, logits = self.gate(x, h_prev)
        return g, logits, self.gate.flops_per_sample()

    def eval_core(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        sparse_dispatch: bool = True,
        update_router_ema: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """
        Evaluates either the single `RefinementCore` or the `M`-patch `C2PrototypePatchRouter` mixture.
        Returns `(dy, h_next, avg_core_flops_per_eval_sample)`.
        """
        if self.patches is None or self.patch_router is None:
            dy, h_next = self.core(x, h_prev)
            return dy, h_next, self.core.flops_per_sample()

        N = x.size(0)
        if N == 0:
            return (
                torch.empty(0, self.out_dim, device=x.device, dtype=x.dtype),
                torch.empty(0, self.core.width, device=x.device, dtype=x.dtype),
                0.0,
            )

        pi = self.patch_router(x, h_prev)  # (N, M)
        if update_router_ema and self.training:
            self.patch_router.update_ema(x.detach(), h_prev.detach(), pi.detach())

        core_fl = self.core.flops_per_sample()
        router_fl = self.patch_router.flops_per_sample()

        if not sparse_dispatch:
            # Zero-sync static-shape evaluation for CUDA / torch.compile
            dy_acc = torch.zeros(N, self.out_dim, device=x.device, dtype=x.dtype)
            h_acc = torch.zeros(N, self.core.width, device=x.device, dtype=x.dtype)
            for m_idx, p_core in enumerate(self.patches):
                assert isinstance(p_core, RefinementCore)
                wm = pi[:, m_idx : m_idx + 1]
                dy_m, h_m = p_core(x, h_prev)
                dy_acc = dy_acc + wm * dy_m
                h_acc = h_acc + wm * h_m
            return dy_acc, h_acc, router_fl + float(len(self.patches)) * core_fl

        dy_acc = torch.zeros(N, self.out_dim, device=x.device, dtype=x.dtype)
        h_acc = torch.zeros(N, self.core.width, device=x.device, dtype=x.dtype)
        active_patch_frac = 0.0
        for m_idx, p_core in enumerate(self.patches):
            assert isinstance(p_core, RefinementCore)
            m_mask = pi[:, m_idx] > 0.0
            n_m = int(m_mask.sum().item())
            if n_m == 0:
                continue
            active_patch_frac += n_m / float(N)
            wm = pi[m_mask, m_idx : m_idx + 1]
            dy_m, h_m = p_core(x[m_mask], h_prev[m_mask])
            dy_acc[m_mask] = dy_acc[m_mask] + wm * dy_m
            h_acc[m_mask] = h_acc[m_mask] + wm * h_m

        return dy_acc, h_acc, router_fl + active_patch_frac * core_fl


class NeuralAMRNet(nn.Module):
    """
    Self-Refining Neural Adaptive Mesh Network (`NeuralAMR` / `Manifold Tree-AMR`).

    Supports:
      - `detach_coarse=True` (default): decouples parent trunk/features via stop-gradient `sg(.)`.
      - `gate_mode="error_indicator"` (default): self-supervised a-posteriori BCE error gating
        with Wilson-Hilferty `chi^2_{K_eff}` threshold calibration across any `out_dim >= 1`.
      - `max_patches_per_level=1` (default; set e.g. `4` for multi-contact Tree-AMR): spawns `M`
        C^2-smooth prototype-routed lateral specialist patches when within-pocket conflict remains
        high without leptokurtic single-spike concentration.
      - `forward_mode="auto"` (`"auto" | "dynamic" | "masked_dense" | "static_topk"`): eliminates
        CUDA host-device synchronizations on GPUs while preserving CPU early-exit speedups.
    """

    _frontier_epochs_buf: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        coarse_width: int = 24,
        coarse_blocks: int = 2,
        refine_width: int = 24,
        refine_blocks: int = 1,
        gate_hidden: int = 20,
        freq_base: float = 2.2,
        max_levels: int = 2,
        max_patches_per_level: int = 1,
        tau_refine: float = 1.65,
        alpha_cost: float = 0.25,
        child_weight_decay: float = 3e-3,
        ramp_epochs: int = 10,
        detach_coarse: bool = True,
        always_open_gates: bool = False,
        gate_mode: str = "error_indicator",
        forward_mode: str = "auto",
        cuda_graph_eval: bool = True,
    ):
        super().__init__()
        if gate_mode not in ("error_indicator", "cost_penalized"):
            raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected 'error_indicator' or 'cost_penalized'.")
        if forward_mode not in ("auto", "dynamic", "masked_dense", "static_topk"):
            raise ValueError(
                f"Unsupported forward_mode={forward_mode!r}; expected 'auto', 'dynamic', 'masked_dense', or 'static_topk'."
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.coarse_width = coarse_width
        self.coarse_blocks = coarse_blocks
        self.refine_width = refine_width
        self.refine_blocks = refine_blocks
        self.gate_hidden = gate_hidden
        self.freq_base = freq_base
        self.max_levels = max_levels
        self.max_patches_per_level = max(1, int(max_patches_per_level))
        self.tau_refine = tau_refine
        self.alpha_cost = alpha_cost
        self.child_weight_decay = child_weight_decay
        self.ramp_epochs = ramp_epochs
        self.detach_coarse = detach_coarse
        self.always_open_gates = always_open_gates
        self.gate_mode = gate_mode
        self.forward_mode = forward_mode
        self.cuda_graph_eval = cuda_graph_eval
        self._cuda_graph_cache: dict[tuple[Any, ...], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

        self.coarse = CoarseTrunk(in_dim, out_dim, width=coarse_width, num_blocks=coarse_blocks)
        self.levels = nn.ModuleList()
        self.register_buffer("_frontier_epochs_buf", torch.tensor(0, dtype=torch.long))

        self.conflict_monitor = ConflictMonitor(self.coarse)
        self._last_frontier_sq_err: torch.Tensor | None = None
        self._last_frontier_weights: torch.Tensor | None = None
        self._last_frontier_unit_feats: torch.Tensor | None = None
        self.subdivision_log: list[dict[str, Any]] = []

    def invalidate_cuda_graphs(self) -> None:
        self._cuda_graph_cache.clear()

    def train(self, mode: bool = True) -> NeuralAMRNet:
        if mode:
            self.invalidate_cuda_graphs()
        super().train(mode)
        return self

    def _apply(self, fn: Any, recurse: bool = True) -> NeuralAMRNet:
        self.invalidate_cuda_graphs()
        super()._apply(fn, recurse=recurse)
        return self

    @property
    def _frontier_epochs(self) -> int:
        return int(self._frontier_epochs_buf.item())

    @_frontier_epochs.setter
    def _frontier_epochs(self, val: int) -> None:
        self._frontier_epochs_buf.fill_(int(val))

    @property
    def num_refinement_levels(self) -> int:
        return len(self.levels)

    def _frontier_module(self) -> nn.Module:
        if len(self.levels) == 0:
            return self.coarse
        last = self.levels[-1]
        assert isinstance(last, RefinementLevel)
        return last.patches if last.patches is not None else last.core

    def step_epoch(self):
        self._frontier_epochs_buf.add_(1)
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            lvl._epochs_trained_buf.add_(1)

    def max_possible_flops(self) -> float:
        flops = self.coarse.flops_per_sample()
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if lvl.gate is not None:
                flops += lvl.gate.flops_per_sample()
            if lvl.patch_router is not None and lvl.patches is not None:
                flops += lvl.patch_router.flops_per_sample() + float(len(lvl.patches)) * lvl.core.flops_per_sample()
            else:
                flops += lvl.core.flops_per_sample()
        return flops

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        self.invalidate_cuda_graphs()
        lvl_prefix = f"{prefix}levels."
        max_idx = -1
        patch_counts: dict[int, int] = {}
        for k in state_dict:
            if k.startswith(lvl_prefix):
                rest = k[len(lvl_prefix) :]
                parts = rest.split(".")
                if parts[0].isdigit():
                    l_idx = int(parts[0])
                    max_idx = max(max_idx, l_idx)
                    if len(parts) >= 3 and parts[1] == "patches" and parts[2].isdigit():
                        p_idx = int(parts[2])
                        patch_counts[l_idx] = max(patch_counts.get(l_idx, 1), p_idx + 1)

        target_levels = max_idx + 1
        if target_levels > self.max_levels:
            self.max_levels = target_levels

        while len(self.levels) < target_levels:
            self.subdivide()

        if len(self.levels) > target_levels:
            while len(self.levels) > target_levels:
                del self.levels[-1]

        for l_idx in range(target_levels):
            lvl = self.levels[l_idx]
            assert isinstance(lvl, RefinementLevel)
            req_patches = patch_counts.get(l_idx, 1)
            if req_patches > 1 and lvl.num_patches == 1:
                if req_patches > self.max_patches_per_level:
                    self.max_patches_per_level = req_patches
                lvl.branch_laterally(req_patches)
            elif req_patches == 1 and lvl.num_patches > 1:
                lvl.patches = None
                lvl.patch_router = None

            # Backwards compatibility for pre-v0.3 checkpoints lacking _max_zoom_rate_buf
            zoom_key = f"{lvl_prefix}{l_idx}._max_zoom_rate_buf"
            if zoom_key not in state_dict:
                state_dict[zoom_key] = lvl._max_zoom_rate_buf.clone()

        self.conflict_monitor.remove()
        self.conflict_monitor = ConflictMonitor(self._frontier_module())

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            lvl.sync_cached_zoom_cap()
        self.invalidate_cuda_graphs()

    @torch.no_grad()
    def subdivide(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        lr: float | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        birth_epoch: int | None = None,
    ) -> RefinementLevel | None:
        if len(self.levels) >= self.max_levels:
            return None

        new_depth = len(self.levels) + 1
        prev_w = self.coarse_width if len(self.levels) == 0 else self.refine_width
        device = self.coarse.in_proj.weight.device
        dtype = self.coarse.in_proj.weight.dtype

        lvl = RefinementLevel(
            depth=new_depth,
            in_dim=self.in_dim,
            prev_width=prev_w,
            out_dim=self.out_dim,
            width=self.refine_width,
            num_blocks=self.refine_blocks,
            gate_hidden=self.gate_hidden,
            freq_scale=self.freq_base ** new_depth,
            always_open=self.always_open_gates,
            ramp_epochs=self.ramp_epochs,
        ).to(device=device, dtype=dtype)

        self.levels.append(lvl)
        self.invalidate_cuda_graphs()
        self.conflict_monitor.remove()
        self.conflict_monitor = ConflictMonitor(lvl.core)
        self._frontier_epochs = 0
        self._last_frontier_unit_feats = None

        if optimizer is not None:
            base_group = optimizer.param_groups[0]
            group_lr = float(lr if lr is not None else base_group.get("initial_lr", base_group["lr"]))
            base_wd = float(base_group.get("weight_decay", 1e-4))
            core_wd = max(base_wd, self.child_weight_decay * (1.5 ** (new_depth - 1)))
            b_ep = int(birth_epoch if birth_epoch is not None else 1)

            new_lrs: list[float] = []
            optimizer.add_param_group(
                {
                    "params": list(lvl.core.parameters()),
                    "lr": group_lr,
                    "initial_lr": group_lr,
                    "weight_decay": core_wd,
                    "birth_epoch": b_ep,
                }
            )
            new_lrs.append(group_lr)
            if lvl.gate is not None:
                optimizer.add_param_group(
                    {
                        "params": list(lvl.gate.parameters()),
                        "lr": group_lr,
                        "initial_lr": group_lr,
                        "weight_decay": base_wd,
                        "birth_epoch": b_ep,
                    }
                )
                new_lrs.append(group_lr)

            if scheduler is not None:
                extend_lr_scheduler(scheduler, new_lrs)

        return lvl

    @torch.no_grad()
    def branch_frontier_laterally(
        self,
        num_patches: int | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        lr: float | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        birth_epoch: int | None = None,
    ) -> int:
        """
        Laterally splits the active frontier `RefinementLevel` into `M` C^2 prototype-routed
        specialist patches (`0.0` function jump). Returns the number of newly added patches (`M - 1`).
        """
        if len(self.levels) == 0:
            return 0
        lvl = self.levels[-1]
        assert isinstance(lvl, RefinementLevel)
        target_m = int(num_patches if num_patches is not None else self.max_patches_per_level)
        if target_m <= 1 or lvl.num_patches > 1:
            return 0

        new_cores = lvl.branch_laterally(target_m, active_unit_features=self._last_frontier_unit_feats)
        if not new_cores:
            return 0

        assert lvl.patches is not None
        self.invalidate_cuda_graphs()
        self.conflict_monitor.remove()
        self.conflict_monitor = ConflictMonitor(lvl.patches)
        self._frontier_epochs = 0

        if optimizer is not None:
            base_group = optimizer.param_groups[0]
            group_lr = float(lr if lr is not None else base_group.get("initial_lr", base_group["lr"]))
            base_wd = float(base_group.get("weight_decay", 1e-4))
            core_wd = max(base_wd, self.child_weight_decay * (1.5 ** (lvl.depth - 1)))
            b_ep = int(birth_epoch if birth_epoch is not None else 1)

            src_param_ids = {id(p) for p in lvl.core.parameters()}
            for pg in optimizer.param_groups:
                if any(id(p) in src_param_ids for p in pg["params"]):
                    pg["birth_epoch"] = b_ep
                    pg["initial_lr"] = group_lr

            src_params = list(lvl.core.parameters())
            new_lrs: list[float] = []
            for p_core in new_cores:
                dst_params = list(p_core.parameters())
                optimizer.add_param_group(
                    {
                        "params": dst_params,
                        "lr": group_lr,
                        "initial_lr": group_lr,
                        "weight_decay": core_wd,
                        "birth_epoch": b_ep,
                    }
                )
                new_lrs.append(group_lr)
                for p_src, p_dst in zip(src_params, dst_params):
                    src_st = optimizer.state.get(p_src)
                    if src_st and "exp_avg_sq" in src_st:
                        dst_st = optimizer.state[p_dst]
                        dst_st["step"] = (
                            src_st["step"].clone()
                            if isinstance(src_st["step"], torch.Tensor)
                            else src_st["step"]
                        )
                        dst_st["exp_avg"] = torch.zeros_like(p_dst)
                        dst_st["exp_avg_sq"] = src_st["exp_avg_sq"].clone()
                        if "max_exp_avg_sq" in src_st:
                            dst_st["max_exp_avg_sq"] = src_st["max_exp_avg_sq"].clone()

            if scheduler is not None:
                extend_lr_scheduler(scheduler, new_lrs)

        return len(new_cores)

    @torch.no_grad()
    def maybe_subdivide(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr: float | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        min_epochs_before_split: int = 24,
        min_conflict_ratio: float = 0.78,
        min_error_kurtosis: float = 4.2,
    ) -> bool:
        if self._frontier_epochs < min_epochs_before_split:
            return False
        stats = self.conflict_monitor.stats()
        if stats.steps_recorded < 5 or stats.conflict_ratio < min_conflict_ratio:
            return False

        # 1. At d == 1 with Tree-AMR enabled (max_patches_per_level > 1):
        #    High conflict without an extreme 1D singular spike (< 3 * min_error_kurtosis, or at max_levels)
        #    indicates disjoint stiff/contact regimes pulling a single patch in opposing directions -> Lateral Split (1 -> M).
        if len(self.levels) >= 1 and self.max_patches_per_level > 1:
            frontier = self.levels[-1]
            assert isinstance(frontier, RefinementLevel)
            if (
                frontier.depth == 1
                and frontier.num_patches == 1
                and (len(self.levels) >= self.max_levels or stats.error_kurtosis < 3.0 * min_error_kurtosis)
            ):
                added = self.branch_frontier_laterally(
                    num_patches=self.max_patches_per_level,
                    optimizer=optimizer,
                    lr=lr,
                    scheduler=scheduler,
                    birth_epoch=epoch,
                )
                if added > 0:
                    self.subdivision_log.append(
                        {
                            "epoch": epoch,
                            "split_type": "lateral",
                            "new_depth": frontier.depth,
                            "num_patches": frontier.num_patches,
                            "conflict_ratio": round(stats.conflict_ratio, 4),
                            "error_kurtosis": round(stats.error_kurtosis, 2),
                        }
                    )
                    return True

        # 2. High Conflict + High Kurtosis -> Nested Depth Subdivision (d -> d + 1)
        if len(self.levels) < self.max_levels and stats.error_kurtosis >= min_error_kurtosis:
            lvl = self.subdivide(optimizer=optimizer, lr=lr, scheduler=scheduler, birth_epoch=epoch)
            if lvl is not None:
                self.subdivision_log.append(
                    {
                        "epoch": epoch,
                        "split_type": "depth",
                        "new_depth": lvl.depth,
                        "num_patches": 1,
                        "conflict_ratio": round(stats.conflict_ratio, 4),
                        "error_kurtosis": round(stats.error_kurtosis, 2),
                    }
                )
                return True

        return False

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes multi-resolution AMR training objective on inputs `x` of shape `(..., in_dim)`
        and targets `y` of shape `(..., out_dim)`.
        """
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        y_flat = y.reshape(-1, self.out_dim)
        B = x_flat.size(0)

        if sample_weights is not None:
            sw = sample_weights.reshape(-1).to(dtype=x_flat.dtype, device=x_flat.device)
            if sw.numel() != B:
                raise ValueError(f"sample_weights has {sw.numel()} elements, expected {B}.")
        else:
            sw = None

        if len(self.levels) == 0:
            self.conflict_monitor.prepare_batch(sw)

        y_0, h_0 = self.coarse(x_flat)
        err0_ch = (y_0 - y_flat) ** 2
        err0_sq = err0_ch.mean(dim=-1)

        if sw is not None:
            loss_0 = (sw * err0_sq).sum() / (sw.sum() + 1e-8)
        else:
            loss_0 = err0_sq.mean()

        if len(self.levels) == 0:
            self._last_frontier_sq_err = err0_ch.detach()
            self._last_frontier_weights = sw.detach() if sw is not None else None
            return loss_0, y_0.reshape(*lead_shape, self.out_dim)

        if self.gate_mode == "cost_penalized":
            y_curr = y_0
            h_curr = h_0
            cum_g = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
            active_m = torch.ones(B, dtype=torch.bool, device=x_flat.device)
            gate_penalties = torch.zeros((), device=x_flat.device, dtype=x_flat.dtype)
            base_scale = loss_0.detach()
            self.conflict_monitor.prepare_batch(sw)

            for lvl in self.levels:
                assert isinstance(lvl, RefinementLevel)
                h_in = h_curr.detach() if self.detach_coarse else h_curr
                g_d, z_d, _ = lvl.eval_gate(x_flat, h_in)
                dy_d, h_curr, _ = lvl.eval_core(x_flat, h_in, sparse_dispatch=False, update_router_ema=True)
                cum_g = cum_g * g_d
                y_curr = (y_curr.detach() if self.detach_coarse else y_curr) + cum_g * dy_d
                lam_d = self.alpha_cost * lvl.penalty_scale * base_scale
                open_pen = (0.85 * g_d + 0.15 * torch.sigmoid(z_d)).squeeze(-1)
                if active_m.any():
                    if sw is not None:
                        sw_act = sw[active_m]
                        pen_val = (sw_act * open_pen[active_m]).sum() / (sw_act.sum() + 1e-8)
                    else:
                        pen_val = open_pen[active_m].mean()
                    gate_penalties = gate_penalties + lam_d * pen_val
                active_m = active_m & (g_d.squeeze(-1) > 0.0)

            final_err_ch = (y_curr - y_flat) ** 2
            final_err_sq = final_err_ch.mean(dim=-1)
            final_mse = (sw * final_err_sq).sum() / (sw.sum() + 1e-8) if sw is not None else final_err_sq.mean()
            total_cost_loss = (loss_0 + final_mse if self.detach_coarse else final_mse) + gate_penalties
            self._last_frontier_sq_err = final_err_ch.detach()
            self._last_frontier_weights = sw.detach() if sw is not None else None
            return total_cost_loss, y_curr.reshape(*lead_shape, self.out_dim)

        total_loss = loss_0
        y_curr = y_0
        h_curr = h_0
        active_idx = torch.arange(B, device=x_flat.device)
        cum_g_act = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        frontier_err_ch = err0_ch
        frontier_w = sw
        frontier_lvl = self.levels[-1]
        reached_frontier = False

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if active_idx.numel() == 0:
                break

            x_sub = x_flat[active_idx]
            y_target_sub = y_flat[active_idx]
            y_parent_sub = y_curr[active_idx].detach() if self.detach_coarse else y_curr[active_idx]
            h_parent_sub = h_curr.detach() if self.detach_coarse else h_curr
            g_parent_sub = cum_g_act.detach()
            sw_sub = sw[active_idx] if sw is not None else None

            parent_err_ch_det = (y_parent_sub.detach() - y_target_sub) ** 2
            parent_err_sq_det = parent_err_ch_det.mean(dim=-1)
            if sw_sub is not None:
                batch_parent_mse = float(((sw_sub * parent_err_sq_det).sum() / (sw_sub.sum() + 1e-8)).item())
            else:
                batch_parent_mse = float(parent_err_sq_det.mean().item())

            if self.training:
                prev_ema = lvl.ema_parent_mse
                if prev_ema is None:
                    lvl.ema_parent_mse = batch_parent_mse
                else:
                    lvl.ema_parent_mse = 0.85 * prev_ema + 0.15 * batch_parent_mse
            ref_mse = lvl.ema_parent_mse if lvl.ema_parent_mse is not None else batch_parent_mse

            g_d, z_d, _ = lvl.eval_gate(x_sub, h_parent_sub.detach())
            if self.training and not lvl.always_open:
                cond_open = float((g_d.detach().squeeze(-1) > 0.0).float().mean().item())
                lvl.update_zoom_cap(cond_open)

            # Once d=1 warms up, relieve CoarseTrunk from chasing extreme g_1->1 impact outliers while keeping macro anchor
            if lvl.depth == 1 and not lvl.always_open and lvl.epochs_trained > 0 and x_sub.size(0) == B:
                ramp_1 = min(1.0, lvl.epochs_trained / float(max(1, lvl.ramp_epochs)))
                coarse_w = 1.0 - 0.65 * ramp_1 * g_d.detach().squeeze(-1)
                cw = sw * coarse_w if sw is not None else coarse_w
                loss_0_relieved = (cw * err0_sq).sum() / (cw.sum() + 1e-8)
                total_loss = total_loss - loss_0 + loss_0_relieved

            if not lvl.always_open and lvl.gate is not None:
                k_eff = effective_output_dim(parent_err_ch_det, sample_weights=sw_sub)
                tau_eff = calibrated_tau_eff(self.tau_refine, k_eff)
                err_target = (parent_err_sq_det > (tau_eff * ref_mse)).to(z_d.dtype)
                pos_w = torch.tensor(2.0, device=z_d.device, dtype=z_d.dtype)
                if sw_sub is not None:
                    bce_vec = F.binary_cross_entropy_with_logits(
                        z_d.squeeze(-1), err_target, pos_weight=pos_w, reduction="none"
                    )
                    gate_bce = (sw_sub * bce_vec).sum() / (sw_sub.sum() + 1e-8)
                else:
                    gate_bce = F.binary_cross_entropy_with_logits(
                        z_d.squeeze(-1), err_target, pos_weight=pos_w
                    )
                total_loss = total_loss + 0.25 * gate_bce
                train_mask = z_d.squeeze(-1) > -1.2
                sample_w = torch.sigmoid(z_d.detach().squeeze(-1))
            else:
                train_mask = torch.ones(x_sub.size(0), dtype=torch.bool, device=x_flat.device)
                sample_w = torch.ones(x_sub.size(0), device=x_flat.device, dtype=x_flat.dtype)

            if not train_mask.any():
                frontier_err_ch = parent_err_ch_det
                frontier_w = sw_sub
                active_idx = active_idx[:0]
                break

            tr_idx = active_idx[train_mask]
            x_tr_sub = x_sub[train_mask]
            h_tr_sub = h_parent_sub[train_mask]
            y_target_tr = y_target_sub[train_mask]
            y_parent_tr = y_parent_sub[train_mask]
            eff_g_tr = (g_parent_sub[train_mask] * g_d[train_mask]).detach()
            w_tr = sample_w[train_mask]

            if lvl is frontier_lvl:
                self.conflict_monitor.prepare_batch(w_tr)
                reached_frontier = True
                if self.max_patches_per_level > 1 and lvl.depth == 1 and lvl.num_patches == 1:
                    with torch.no_grad():
                        open_sel = g_d[train_mask].detach().squeeze(-1) > 0.1
                        if open_sel.any():
                            uf = C2PrototypePatchRouter.encode_pair(
                                x_tr_sub[open_sel].detach(), h_tr_sub[open_sel].detach(), lvl.prev_width
                            )
                            if self._last_frontier_unit_feats is None:
                                self._last_frontier_unit_feats = uf[:512].detach()
                            else:
                                cat_u = torch.cat([self._last_frontier_unit_feats, uf], dim=0)
                                self._last_frontier_unit_feats = cat_u[-512:].detach()

            # Use dense zero-sync patch evaluation when M > 1 so ConflictMonitor hooks see full batch size
            use_sparse = (lvl.num_patches == 1) and (not x_tr_sub.is_cuda)
            dy_d, h_next_tr, _ = lvl.eval_core(
                x_tr_sub, h_tr_sub, sparse_dispatch=use_sparse, update_router_ema=True
            )
            target_res = y_target_tr - y_parent_tr
            g_loc = g_d[train_mask].detach()
            open_f = (g_loc > 0.0).to(dy_d.dtype)

            lam_collar = 0.10
            fit_sq = (open_f * ((g_loc * dy_d - target_res) ** 2)).mean(dim=-1)
            damp_sq = (lam_collar * ((1.0 - g_loc) ** 2) * (dy_d ** 2)).mean(dim=-1)
            core_loss = (w_tr * (fit_sq + damp_sq)).sum() / (w_tr.sum() + 1e-6)
            total_loss = total_loss + core_loss

            y_level_tr = y_parent_tr + eff_g_tr * dy_d
            y_next = y_curr.clone()
            y_next[tr_idx] = y_level_tr
            y_curr = y_next

            open_in_tr = g_d[train_mask].squeeze(-1) > 0.0
            if open_in_tr.any():
                frontier_err_ch = (y_level_tr[open_in_tr] - y_target_tr[open_in_tr]) ** 2
                frontier_w = sw_sub[train_mask][open_in_tr] if sw_sub is not None else None
                active_idx = tr_idx[open_in_tr]
                cum_g_act = eff_g_tr[open_in_tr]
                h_curr = h_next_tr[open_in_tr]
            else:
                frontier_err_ch = parent_err_ch_det
                frontier_w = sw_sub
                active_idx = active_idx[:0]

        if not reached_frontier:
            self.conflict_monitor.prepare_batch(None)

        self._last_frontier_sq_err = frontier_err_ch.detach()
        self._last_frontier_weights = frontier_w.detach() if frontier_w is not None else None
        return total_loss, y_curr.reshape(*lead_shape, self.out_dim)

    def clip_gradients(self, max_norm: float = 2.0):
        """Clips each multi-resolution level and lateral patch independently."""
        nn.utils.clip_grad_norm_(self.coarse.parameters(), max_norm)
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if lvl.patches is not None:
                for p_core in lvl.patches:
                    nn.utils.clip_grad_norm_(p_core.parameters(), max_norm)
            else:
                nn.utils.clip_grad_norm_(lvl.core.parameters(), max_norm)
            if lvl.gate is not None:
                nn.utils.clip_grad_norm_(lvl.gate.parameters(), max_norm)

    @torch.no_grad()
    def update_conflict_stats(self) -> ConflictStats:
        stats = self.conflict_monitor.step(
            self._last_frontier_sq_err,
            sample_weights=self._last_frontier_weights,
        )
        self._last_frontier_sq_err = None
        self._last_frontier_weights = None
        return stats

    def _resolve_forward_mode(self, x_flat: torch.Tensor) -> str:
        if self.forward_mode != "auto":
            return self.forward_mode
        if not x_flat.is_cuda:
            return "dynamic"
        max_w = max(self.coarse_width, self.refine_width)
        max_p = max((lvl.num_patches for lvl in self.levels if isinstance(lvl, RefinementLevel)), default=1)
        if x_flat.size(0) * max_w * max_p <= 65536:
            return "masked_dense"
        return "static_topk"

    def _forward_zero_sync(self, x_flat: torch.Tensor, mode: str) -> torch.Tensor:
        B = x_flat.size(0)
        y_out, h_act = self.coarse(x_flat)
        if mode == "masked_dense":
            cum_g = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
            h_curr = h_act
            for lvl in self.levels:
                assert isinstance(lvl, RefinementLevel)
                g_d, _, _ = lvl.eval_gate(x_flat, h_curr)
                cum_g = cum_g * g_d
                dy_d, h_curr, _ = lvl.eval_core(x_flat, h_curr, sparse_dispatch=False)
                y_out = y_out + cum_g * dy_d
            return y_out

        act_idx = torch.arange(B, device=x_flat.device)
        cum_g_k = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        h_k = h_act
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            n_reach = act_idx.size(0)
            if n_reach == 0:
                break
            x_reach = x_flat.index_select(0, act_idx)
            g_d, _, _ = lvl.eval_gate(x_reach, h_k)
            raw_k = int(math.ceil(lvl.zoom_cap * n_reach))
            k_d = min(n_reach, max(32, ((raw_k + 31) // 32) * 32))
            if k_d < n_reach:
                g_top, loc_idx = torch.topk(g_d.squeeze(-1), k=k_d, dim=0, sorted=False)
                act_idx = act_idx.index_select(0, loc_idx)
                cum_g_k = cum_g_k.index_select(0, loc_idx) * g_top.unsqueeze(-1)
                h_k = h_k.index_select(0, loc_idx)
                x_k = x_reach.index_select(0, loc_idx)
            else:
                cum_g_k = cum_g_k * g_d
                x_k = x_reach
            dy_d, h_k, _ = lvl.eval_core(x_k, h_k, sparse_dispatch=False)
            y_out = y_out.index_add(0, act_idx, cum_g_k * dy_d)
        return y_out

    def _eval_with_cuda_graph(self, x_flat: torch.Tensor, mode: str) -> torch.Tensor:
        key = (x_flat.size(0), x_flat.dtype, x_flat.device, mode)
        entry = self._cuda_graph_cache.get(key)
        if entry is None:
            if len(self._cuda_graph_cache) >= 4:
                self._cuda_graph_cache.clear()
            static_x = torch.empty_like(x_flat)
            static_x.copy_(x_flat)
            s = torch.cuda.Stream(device=x_flat.device)
            cur_s = torch.cuda.current_stream(device=x_flat.device)
            s.wait_stream(cur_s)
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    _ = self._forward_zero_sync(static_x, mode)
            cur_s.wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.no_grad():
                static_y = self._forward_zero_sync(static_x, mode)
            cur_s.wait_stream(s)
            entry = (g, static_x, static_y)
            self._cuda_graph_cache[key] = entry
        g, static_x, static_y = entry
        static_x.copy_(x_flat)
        g.replay()
        return static_y.clone()

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, AMRStats]:
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        B = x_flat.size(0)

        if (len(self.levels) == 0 or B == 0) and not return_stats:
            y_out, _ = self.coarse(x_flat)
            return y_out.reshape(*lead_shape, self.out_dim)

        if not return_stats:
            mode = self._resolve_forward_mode(x_flat)
            if mode in ("masked_dense", "static_topk"):
                if (
                    self.cuda_graph_eval
                    and not self.training
                    and not torch.is_grad_enabled()
                    and x_flat.is_cuda
                    and B >= 16
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    return self._eval_with_cuda_graph(x_flat, mode).reshape(*lead_shape, self.out_dim)
                return self._forward_zero_sync(x_flat, mode).reshape(*lead_shape, self.out_dim)

        y_out, h_act = self.coarse(x_flat)

        active_flops = self.coarse.flops_per_sample()
        active_idx = torch.arange(B, device=x_flat.device)
        cum_g_act = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        sample_depths = torch.zeros(B, device=x_flat.device, dtype=torch.float32) if return_stats else None
        zoom_rates: list[float] = []
        patch_counts: list[int] = []

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            patch_counts.append(lvl.num_patches)
            n_reach = active_idx.numel()
            if n_reach == 0:
                if return_stats:
                    zoom_rates.append(0.0)
                continue

            g_d, _, gate_fl = lvl.eval_gate(x_flat[active_idx], h_act)
            if return_stats:
                active_flops += (n_reach / float(B)) * gate_fl

            open_mask = g_d.squeeze(-1) > 0.0
            active_idx = active_idx[open_mask]
            n_open = active_idx.numel()
            if return_stats:
                zoom_rates.append(n_open / float(B))

            if n_open == 0:
                continue

            cum_g_act = cum_g_act[open_mask] * g_d[open_mask]
            h_act = h_act[open_mask]

            dy_d, h_act, core_fl = lvl.eval_core(x_flat[active_idx], h_act, sparse_dispatch=True)
            y_out = y_out.clone() if (self.training or torch.is_grad_enabled()) else y_out
            y_out[active_idx] = y_out[active_idx] + cum_g_act * dy_d

            if return_stats:
                active_flops += (n_open / float(B)) * core_fl
                assert sample_depths is not None
                sample_depths[active_idx] = float(lvl.depth)

        y_reshaped = y_out.reshape(*lead_shape, self.out_dim)
        if not return_stats:
            return y_reshaped

        assert sample_depths is not None
        return y_reshaped, AMRStats(
            active_flops=active_flops,
            max_flops=self.max_possible_flops(),
            num_levels=len(self.levels),
            level_zoom_rates=zoom_rates,
            avg_depth=float(sample_depths.mean().item()) if B > 0 else 0.0,
            level_patch_counts=patch_counts,
        )

    @torch.no_grad()
    def inspect_gates(self, x: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        was_training = self.training
        self.eval()
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        B = x_flat.size(0)

        y_curr, h_curr = self.coarse(x_flat)
        y_levels = [y_curr.reshape(*lead_shape, self.out_dim).clone()]
        raw_gates: list[torch.Tensor] = []
        eff_gates: list[torch.Tensor] = []
        cum_g = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        active_mask = torch.ones(B, dtype=torch.bool, device=x_flat.device)
        depths = torch.zeros(B, dtype=torch.long, device=x_flat.device)

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            g_d, _, _ = lvl.eval_gate(x_flat, h_curr)
            g_d_masked = g_d * active_mask.unsqueeze(-1).to(g_d.dtype)
            cum_g = cum_g * g_d_masked
            active_mask = active_mask & (g_d.squeeze(-1) > 0.0)
            depths[active_mask] = lvl.depth

            dy_d, h_curr, _ = lvl.eval_core(x_flat, h_curr, sparse_dispatch=False)
            y_curr = y_curr + cum_g * dy_d
            raw_gates.append(g_d_masked.squeeze(-1).reshape(*lead_shape))
            eff_gates.append(cum_g.squeeze(-1).reshape(*lead_shape))
            y_levels.append(y_curr.reshape(*lead_shape, self.out_dim).clone())

        if was_training:
            self.train()
        return {
            "y_levels": y_levels,
            "raw_gates": raw_gates,
            "effective_gates": eff_gates,
            "active_depth": depths.reshape(*lead_shape),
        }

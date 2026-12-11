"""
Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet` & `NeuralAMRHead`)
=====================================================================================
Provides both:
  1. `NeuralAMRNet`: A multi-scale residual network starting from a compact low-frequency
     `CoarseTrunk` (`d = 0`) with `L` nested `RefinementLevel` modules (`d = 1, ..., L`) —
     usable either as a **fixed-depth** gated hierarchy (`init_levels=L`, zero gradient hooks,
     standard PyTorch training loop) or with **autonomous depth/patch subdivision** (`init_levels=0`):

         y_L(x) = f_0(x) + sum_{d=1}^L (prod_{k=1}^d g_k(x, h_{k-1})) * Delta_f_d(x, h_{d-1})

  2. `NeuralAMRHead`: A lightweight 3-line plug-in C^2-gated refinement head (`g_1 * Delta_f_1`)
     for attaching localized boundary-layer / shock refinement onto any global backbone
     (e.g., `Transolver`, `Transolver-3`, `PointNet`, GNNs, or ResNets).

Core mathematical invariants:
  1. Decoupled Multi-Resolution Supervision + C^2-Smooth Quintic Error Gates:
     Coarse levels optimize global accuracy independently (`sg(y_{d-1}), sg(h_{d-1})`), while each
     `LocalizedZoomGate` predicts `P(e_{d-1}(x) > tau_eff * EMA(e_{d-1}) | x)` (`pos_weight = 2.0`,
     with `tau_eff` calibrated across any output dimension `K >= 1` via the Wilson-Hilferty
     `chi^2_{K_eff} / K_eff` quantile). Passing logits through the quintic Hermite collar
     `g_d = psi_C2(clamp(2.5 * sigmoid(z_d) - 1.25, 0, 1))` guarantees exact `0.0` for `z_d <= 0`
     (early exit), exact `1.0` for `z_d >= ln(9)`, and continuous 1st & 2nd spatial derivatives.
     Over the training collar (`z_d > -1.2`), `Delta_f_d` minimizes the Tikhonov-compensated loss:
         I[g_d > 0] * ||g_d * Delta_f_d - r_{d-1}||_2^2 + lam_collar * (1 - g_d)^2 * ||Delta_f_d||_2^2
     eliminating `(1 - g_d)` collar attenuation without `1 / g_d` inverse-gate blowups.
  2. Subspace-Inherited 3-Way Multi-Scale Basis + Exact Nested Skipping:
     Splits hidden channels into `1/4 sin(omega_d z)` wavelets, `1/4 SiLU(omega_d z) / sqrt(omega_d)`
     unbounded steepened hinges, and `1/2 SiLU(z)` smooth context (`omega_d = freq_base^d`), with a
     zero-initialized readout (`0.0` function jump at birth).
  3. Optional Dynamic Growth (`ConflictMonitor`) & ROI-Safe Zero-Sync GPU Execution:
     When `init_levels < max_levels`, subdivides only when within-batch gradient conflict (`>= 0.78`)
     co-occurs with leptokurtic residual concentration (`kurtosis >= 4.2`, vs universal `3.0` on noise).
     On CUDA, `forward_mode="auto"` uses `CUDAGraph` replay with pre-capture capacity calibration, while
     `query_roi(x)` / `forward(x, exact=True)` guarantees zero token dropping on non-stationary ROI queries.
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
from manifold_amr.kernels import (
    TRITON_AVAILABLE,
    AMRInferenceWorkspace,
    AMRWorkspaceBuffers,
    FastLevelCache,
    build_fast_level_cache,
    triton_head_forward,
    triton_levels_forward,
)
from manifold_amr.router import C2PrototypePatchRouter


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
    so initial pre-activations stay inside the monotone half-period (`O(0.65)`) without phase-wrapping
    non-periodic shocks. Zero-initializes `head` so subdivision is 100% function-preserving at birth.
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


class NeuralAMRHead(nn.Module):
    """
    Drop-in C^2-gated local multi-scale refinement head (`g_1 * Delta_f_1`) for attaching
    Manifold-AMR onto any global backbone (e.g., `Transolver`, `Transolver-3`, `PointNet`, GNNs):

        y(x) = y_backbone(x) + head(x, h_backbone)

    Uses the exact same Wilson-Hilferty `chi^2_{K_eff}` self-supervised error gate and
    Tikhonov-damped collar objective as `NeuralAMRNet`, executing `Delta_f_1` during `eval()`
    strictly on active vertices/tokens where `g_1(x, h_backbone) > 0`.
    """

    _ema_parent_mse_buf: torch.Tensor
    _has_ema_buf: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        feat_dim: int,
        out_dim: int,
        width: int = 64,
        num_blocks: int = 2,
        gate_hidden: int = 32,
        freq_scale: float = 2.2,
        tau_refine: float = 1.65,
        lam_collar: float = 0.10,
        gate_init_bias: float = 0.5,
        backend: str = "auto",
    ):
        super().__init__()
        if backend not in ("auto", "triton", "eager"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'triton', or 'eager'.")
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        self.out_dim = out_dim
        self.tau_refine = tau_refine
        self.lam_collar = lam_collar
        self.backend = backend
        self._fast_cache: FastLevelCache | None = None
        self._workspace = AMRInferenceWorkspace()

        self.gate = LocalizedZoomGate(
            in_dim=in_dim,
            feat_dim=feat_dim,
            hidden_dim=gate_hidden,
            init_bias=gate_init_bias,
        )
        self.core = RefinementCore(
            in_dim=in_dim,
            prev_width=feat_dim,
            out_dim=out_dim,
            width=width,
            num_blocks=num_blocks,
            freq_scale=freq_scale,
        )
        self.register_buffer("_ema_parent_mse_buf", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("_has_ema_buf", torch.tensor(False, dtype=torch.bool))

    def invalidate_fast_cache(self) -> None:
        self._fast_cache = None

    def prepare_fast_inference(self) -> FastLevelCache | None:
        self._fast_cache = build_fast_level_cache(self.gate, [self.core], router=None)
        return self._fast_cache

    def train(self, mode: bool = True) -> NeuralAMRHead:
        self._fast_cache = None
        super().train(mode)
        return self

    def _apply(self, fn: Any, recurse: bool = True) -> NeuralAMRHead:
        self._fast_cache = None
        super()._apply(fn, recurse=recurse)
        return self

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
        self._fast_cache = None
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def set_deployment_shift(
        self,
        delta_b: float,
        slope_gain: float = 3.0,
        max_alpha: float | None = None,
    ) -> float:
        self._fast_cache = None
        return self.gate.set_deployment_shift(delta_b, slope_gain=slope_gain, max_alpha=max_alpha)

    @torch.no_grad()
    def reset_deployment_shift(self) -> None:
        self._fast_cache = None
        self.gate.reset_deployment_shift()

    @torch.no_grad()
    def calibrate_target_duty(
        self,
        x_cal: torch.Tensor,
        h_backbone: torch.Tensor,
        target_duty: float = 0.10,
        mask: torch.Tensor | None = None,
        slope_gain: float = 3.0,
        max_alpha: float | None = None,
    ) -> tuple[float, float]:
        self._fast_cache = None
        xf = x_cal.reshape(-1, self.in_dim)
        hf = h_backbone.reshape(-1, self.feat_dim)
        if mask is not None:
            vm = mask.reshape(-1).bool()
            xf = xf[vm]
            hf = hf[vm]
        return self.gate.calibrate_target_duty(
            xf, hf, target_duty=target_duty, slope_gain=slope_gain, max_alpha=max_alpha
        )

    def forward(
        self,
        x: torch.Tensor,
        h_backbone: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the gated local residual correction `g_1 * Delta_f_1` with shape `(..., out_dim)`."""
        lead_shape = x.shape[:-1]
        xf = x.reshape(-1, self.in_dim)
        hf = h_backbone.reshape(-1, self.feat_dim).detach()
        n_tot = xf.size(0)
        if n_tot == 0:
            return torch.empty(*lead_shape, self.out_dim, dtype=x.dtype, device=x.device)

        if (
            not self.training
            and not torch.is_grad_enabled()
            and self.backend != "eager"
            and len(self.gate._forward_hooks) == 0
            and (self.backend == "triton" or (TRITON_AVAILABLE and xf.is_cuda))
        ):
            w_ref = self.core.proj_h.weight
            cache = self._fast_cache
            if cache is None or cache.device != w_ref.device or cache.dtype != w_ref.dtype:
                cache = self.prepare_fast_inference()
            if (
                cache is not None
                and xf.dtype == cache.dtype
                and hf.dtype == cache.dtype
                and not (torch.is_autocast_enabled() and cache.dtype == torch.float32)
            ):
                mf = mask.reshape(-1).bool() if mask is not None else None
                corr_fast, _ = triton_head_forward(xf, hf, cache, self._workspace, mask_flat=mf)
                return corr_fast.reshape(*lead_shape, self.out_dim)

        g1, _ = self.gate(xf, hf)
        if not self.training:
            valid = mask.reshape(-1).bool() if mask is not None else None
            active = (g1.squeeze(-1) > 0.0) & valid if valid is not None else (g1.squeeze(-1) > 0.0)
            corr = torch.zeros((n_tot, self.out_dim), dtype=x.dtype, device=x.device)
            if bool(active.any()):
                dy = self.core(xf[active], hf[active])[0]
                corr[active] = (g1[active] * dy).to(x.dtype)
            return corr.reshape(*lead_shape, self.out_dim)

        dy_all = self.core(xf, hf)[0]
        corr_all = (g1 * dy_all).to(x.dtype)
        if mask is not None:
            corr_all = corr_all * mask.reshape(-1, 1).to(x.dtype)
        return corr_all.reshape(*lead_shape, self.out_dim)

    def compute_loss(
        self,
        x: torch.Tensor,
        h_backbone: torch.Tensor,
        y_backbone: torch.Tensor,
        y_target: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the unified self-supervised gate BCE + Tikhonov-damped collar refinement loss,
        returning `(head_loss, y_refined)` with parent predictions/features decoupled via stop-gradient.
        """
        lead_shape = y_backbone.shape[:-1]
        xf = x.reshape(-1, self.in_dim)
        hf = h_backbone.detach().reshape(-1, self.feat_dim)
        yp = y_backbone.detach().reshape(-1, self.out_dim)
        yt = y_target.reshape(-1, self.out_dim)
        n_tot = xf.size(0)

        sw = (
            sample_weights.reshape(-1).to(dtype=xf.dtype, device=xf.device)
            if sample_weights is not None
            else None
        )
        valid_m = (sw > 0.0) if sw is not None else torch.ones(n_tot, dtype=torch.bool, device=xf.device)
        if not bool(valid_m.any()):
            zero = xf.sum() * 0.0
            return zero, y_backbone

        res_parent = yp - yt
        err_ch = res_parent ** 2
        err_sq = err_ch.mean(dim=-1)
        if sw is not None:
            batch_mse = float(((sw * err_sq).sum() / (sw.sum() + 1e-8)).item())
        else:
            batch_mse = float(err_sq.mean().item())

        if self.training:
            if not bool(self._has_ema_buf.item()):
                self._has_ema_buf.fill_(True)
                self._ema_parent_mse_buf.fill_(batch_mse)
            else:
                prev = float(self._ema_parent_mse_buf.item())
                self._ema_parent_mse_buf.fill_(0.90 * prev + 0.10 * batch_mse)
        ref_mse = float(self._ema_parent_mse_buf.item()) if bool(self._has_ema_buf.item()) else batch_mse

        g1, z1 = self.gate(xf, hf)
        k_eff = effective_output_dim(err_ch, sample_weights=sw, residuals=res_parent)
        tau_eff = calibrated_tau_eff(self.tau_refine, k_eff)
        err_target = (err_sq > (tau_eff * ref_mse)).to(z1.dtype)
        pos_w = torch.tensor(2.0, device=z1.device, dtype=z1.dtype)
        bce_vec = F.binary_cross_entropy_with_logits(z1.squeeze(-1), err_target, pos_weight=pos_w, reduction="none")
        gate_bce = ((sw * bce_vec).sum() / (sw.sum() + 1e-8)) if sw is not None else bce_vec.mean()

        collar_m = (z1.detach().squeeze(-1) > -1.2) & valid_m
        dy = self.core(xf, hf)[0]
        res = -res_parent
        g_det = g1.detach()
        open_f = (g_det > 0.0).to(dy.dtype)
        fit_sq = (open_f * ((g_det * dy - res) ** 2)).mean(dim=-1)
        damp_sq = (self.lam_collar * ((1.0 - g_det) ** 2) * (dy ** 2)).mean(dim=-1)
        w_col = torch.sigmoid(z1.detach().squeeze(-1)) * collar_m.to(dy.dtype)
        if sw is not None:
            w_col = w_col * sw
        core_loss = (w_col * (fit_sq + damp_sq)).sum() / (w_col.sum() + 1e-6)

        y_ref = (yp + g_det * dy).reshape(*lead_shape, self.out_dim)
        return core_loss + 0.25 * gate_bce, y_ref

    @torch.no_grad()
    def zoom_rate(self, x: torch.Tensor, h_backbone: torch.Tensor, mask: torch.Tensor | None = None) -> float:
        xf = x.reshape(-1, self.in_dim)
        hf = h_backbone.reshape(-1, self.feat_dim)
        g1, _ = self.gate(xf, hf)
        open_m = g1.squeeze(-1) > 0.0
        if mask is not None:
            vm = mask.reshape(-1).bool()
            denom = float(vm.float().sum().item())
            return float((open_m & vm).float().sum().item()) / max(1.0, denom)
        return float(open_m.float().mean().item()) if xf.size(0) > 0 else 0.0

    def flops_per_sample(self, zoom_rate: float = 0.0) -> float:
        return float(self.gate.flops_per_sample() + zoom_rate * self.core.flops_per_sample())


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

    def set_zoom_cap(self, cap: float) -> None:
        clamped = min(max(float(cap), 0.03), 1.0)
        self._cached_zoom_cap = clamped
        self._max_zoom_rate_buf.fill_(clamped)

    def update_zoom_cap(self, batch_open_rate: float) -> None:
        padded = min(max(1.35 * batch_open_rate, 0.06), 1.0)
        if self._cached_zoom_cap >= 0.999 and self.epochs_trained <= 1:
            new_cap = padded
        else:
            new_cap = max(padded, 0.992 * self._cached_zoom_cap)
        self.set_zoom_cap(max(new_cap, 0.06))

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
        if self.patches is None or self.patch_router is None:
            dy, h_next = self.core(x, h_prev)
            return dy, h_next, self.core.flops_per_sample()

        n_pts = x.size(0)
        if n_pts == 0:
            return (
                torch.empty(0, self.out_dim, device=x.device, dtype=x.dtype),
                torch.empty(0, self.core.width, device=x.device, dtype=x.dtype),
                0.0,
            )

        pi = self.patch_router(x, h_prev)
        if update_router_ema and self.training:
            self.patch_router.update_ema(x.detach(), h_prev.detach(), pi.detach())

        core_fl = self.core.flops_per_sample()
        router_fl = self.patch_router.flops_per_sample()

        if not sparse_dispatch:
            dy_acc = torch.zeros(n_pts, self.out_dim, device=x.device, dtype=x.dtype)
            h_acc = torch.zeros(n_pts, self.core.width, device=x.device, dtype=x.dtype)
            for m_idx, p_core in enumerate(self.patches):
                assert isinstance(p_core, RefinementCore)
                wm = pi[:, m_idx : m_idx + 1]
                dy_m, h_m = p_core(x, h_prev)
                dy_acc = dy_acc + wm * dy_m
                h_acc = h_acc + wm * h_m
            return dy_acc, h_acc, router_fl + float(len(self.patches)) * core_fl

        dy_acc = torch.zeros(n_pts, self.out_dim, device=x.device, dtype=x.dtype)
        h_acc = torch.zeros(n_pts, self.core.width, device=x.device, dtype=x.dtype)
        active_patch_frac = 0.0
        for m_idx, p_core in enumerate(self.patches):
            assert isinstance(p_core, RefinementCore)
            m_mask = pi[:, m_idx] > 0.0
            n_m = int(m_mask.sum().item())
            if n_m == 0:
                continue
            active_patch_frac += n_m / float(n_pts)
            wm = pi[m_mask, m_idx : m_idx + 1]
            dy_m, h_m = p_core(x[m_mask], h_prev[m_mask])
            dy_acc[m_mask] = dy_acc[m_mask] + wm * dy_m
            h_acc[m_mask] = h_acc[m_mask] + wm * h_m

        return dy_acc, h_acc, router_fl + active_patch_frac * core_fl


class NeuralAMRNet(nn.Module):
    """
    Manifold-Localized Neural Adaptive Mesh Network (`NeuralAMRNet`).

    Modes of operation:
      - **Fixed-Depth Hierarchy (`init_levels = max_levels`):** All `L` refinement levels exist
        from initialization with zero `ConflictMonitor` hooks and zero mid-training optimizer
        surgery — trains with any standard PyTorch optimizer loop (`loss, pred = model.compute_training_loss(x, y)`).
      - **Self-Refining Dynamic AMR (`init_levels = 0`, default):** Starts with `CoarseTrunk` (`d = 0`)
        and spawns deeper levels (and optional lateral patches when `max_patches_per_level > 1`)
        autonomously when `ConflictMonitor` detects persistent gradient conflict + localized kurtosis.
      - **ROI-Safe GPU Inference (`forward_mode="auto"` + `query_roi`):** Uses `CUDAGraph` replay
        with pre-capture capacity calibration on stationary batches, while `query_roi(x)` or
        `forward(x, exact=True)` guarantees zero token dropping on concentrated ROI queries.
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
        init_levels: int = 0,
        max_patches_per_level: int = 1,
        tau_refine: float = 1.65,
        lam_collar: float = 0.10,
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
        if forward_mode not in ("auto", "triton", "dynamic", "masked_dense", "static_topk"):
            raise ValueError(
                f"Unsupported forward_mode={forward_mode!r}; expected 'auto', 'triton', 'dynamic', 'masked_dense', or 'static_topk'."
            )
        if init_levels < 0 or init_levels > max_levels:
            raise ValueError(f"Expected 0 <= init_levels <= max_levels ({max_levels}), got init_levels={init_levels}.")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.coarse_width = coarse_width
        self.coarse_blocks = coarse_blocks
        self.refine_width = refine_width
        self.refine_blocks = refine_blocks
        self.gate_hidden = gate_hidden
        self.freq_base = freq_base
        self.max_levels = max_levels
        self.init_levels = init_levels
        self.max_patches_per_level = max(1, int(max_patches_per_level))
        self.tau_refine = tau_refine
        self.lam_collar = lam_collar
        self.alpha_cost = alpha_cost
        self.child_weight_decay = child_weight_decay
        self.ramp_epochs = ramp_epochs
        self.detach_coarse = detach_coarse
        self.always_open_gates = always_open_gates
        self.gate_mode = gate_mode
        self.forward_mode = forward_mode
        self.cuda_graph_eval = cuda_graph_eval
        self._cuda_graph_cache: dict[
            tuple[Any, ...], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, AMRWorkspaceBuffers | None]
        ] = {}
        self._fast_level_caches: list[FastLevelCache] | None = None
        self._workspace = AMRInferenceWorkspace()

        self.coarse = CoarseTrunk(in_dim, out_dim, width=coarse_width, num_blocks=coarse_blocks)
        self.levels = nn.ModuleList()
        self.register_buffer("_frontier_epochs_buf", torch.tensor(0, dtype=torch.long))

        self.conflict_monitor: ConflictMonitor | None = None
        self._last_frontier_sq_err: torch.Tensor | None = None
        self._last_frontier_weights: torch.Tensor | None = None
        self._last_frontier_unit_feats: torch.Tensor | None = None
        self.subdivision_log: list[dict[str, Any]] = []

        for _ in range(init_levels):
            self.subdivide()

        self._refresh_conflict_monitor()

    def _needs_growth_monitor(self) -> bool:
        if len(self.levels) < self.max_levels:
            return True
        if self.max_patches_per_level > 1 and len(self.levels) >= 1:
            lvl0 = self.levels[-1]
            if isinstance(lvl0, RefinementLevel) and lvl0.depth == 1 and lvl0.num_patches == 1:
                return True
        return False

    def _refresh_conflict_monitor(self) -> None:
        if self.conflict_monitor is not None:
            self.conflict_monitor.remove()
            self.conflict_monitor = None
        if self._needs_growth_monitor():
            self.conflict_monitor = ConflictMonitor(self._frontier_module())

    def invalidate_cuda_graphs(self) -> None:
        self._cuda_graph_cache.clear()
        self._fast_level_caches = None

    def prepare_fast_inference(self) -> list[FastLevelCache] | None:
        caches: list[FastLevelCache] = []
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            cores = list(lvl.patches) if lvl.patches is not None else [lvl.core]
            lc = build_fast_level_cache(
                gate=None if lvl.always_open else lvl.gate,
                cores=cores,
                router=lvl.patch_router if lvl.patches is not None else None,
            )
            if lc is None:
                self._fast_level_caches = None
                return None
            caches.append(lc)
        self._fast_level_caches = caches
        return caches

    @torch.no_grad()
    def reset_deployment_shifts(self) -> None:
        """Restores unshifted training `fc3` parameters across all `LocalizedZoomGate` levels."""
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if lvl.gate is not None:
                lvl.gate.reset_deployment_shift()
        self.invalidate_cuda_graphs()

    @torch.no_grad()
    def calibrate_target_duties(
        self,
        x_cal: torch.Tensor,
        target_duties: list[float],
        conditional: bool = True,
        slope_gain: float = 3.0,
        max_alpha: float | None = None,
    ) -> list[float]:
        """
        Calibrates amplitude-preserving post-hoc gate duty budgets across levels on unlabeled `x_cal`
        (`conditional=True` specifies conditional open rates `P(g_d > 0 | g_{<d} > 0)`).
        Returns the achieved unconditional open rates `[p_1, p_2, ...]` over `x_cal`.
        """
        self.reset_deployment_shifts()
        xf = x_cal.reshape(-1, self.in_dim)
        n_tot = xf.size(0)
        if n_tot == 0 or len(self.levels) == 0:
            return []
        _, h_act = self.coarse(xf)
        act_idx = torch.arange(n_tot, device=xf.device)
        achieved: list[float] = []
        for d_idx, lvl in enumerate(self.levels):
            assert isinstance(lvl, RefinementLevel)
            if act_idx.numel() == 0:
                achieved.append(0.0)
                continue
            x_sub = xf[act_idx]
            if lvl.gate is not None and not lvl.always_open and d_idx < len(target_duties):
                req = float(target_duties[d_idx])
                cond_tgt = req if conditional else min(1.0, req / max(1e-8, act_idx.numel() / float(n_tot)))
                cond_rate, _ = lvl.gate.calibrate_target_duty(
                    x_sub, h_act, target_duty=cond_tgt, slope_gain=slope_gain, max_alpha=max_alpha
                )
                lvl.set_zoom_cap(min(max(1.05 * cond_rate, 0.03), 1.0))
            g_d, _, _ = lvl.eval_gate(x_sub, h_act)
            open_m = g_d.squeeze(-1) > 0.0
            act_idx = act_idx[open_m]
            achieved.append(act_idx.numel() / float(n_tot))
            if act_idx.numel() > 0 and d_idx < len(self.levels) - 1:
                _, h_act, _ = lvl.eval_core(x_sub[open_m], h_act[open_m], sparse_dispatch=True)
        self.invalidate_cuda_graphs()
        return achieved

    def reset_zoom_caps(self, cap: float = 1.0) -> None:
        """Resets static top-k capacity caps across all levels (e.g., to `1.0` prior to non-stationary ROI sweeps)."""
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            lvl.set_zoom_cap(cap)
        self.invalidate_cuda_graphs()

    @torch.no_grad()
    def _ensure_zoom_caps_cover(self, x_flat: torch.Tensor) -> None:
        """
        Pre-capture safety check: ensures every level's `zoom_cap` covers at least the active open fraction
        of `x_flat` (with a 1.15x margin) so capturing a `CUDAGraph` on a concentrated ROI batch never drops tokens.
        """
        n_tot = x_flat.size(0)
        if n_tot == 0 or len(self.levels) == 0:
            return
        _, h_act = self.coarse(x_flat)
        act_idx = torch.arange(n_tot, device=x_flat.device)
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            n_reach = act_idx.numel()
            if n_reach == 0:
                break
            x_sub = x_flat.index_select(0, act_idx)
            g_d, _, _ = lvl.eval_gate(x_sub, h_act)
            open_mask = g_d.squeeze(-1) > 0.0
            n_open = int(open_mask.sum().item())
            obs_rate = n_open / float(n_reach)
            if obs_rate > lvl.zoom_cap:
                lvl.set_zoom_cap(min(1.0, 1.15 * obs_rate))
            if n_open == 0:
                break
            act_idx = act_idx[open_mask]
            _, h_act, _ = lvl.eval_core(x_sub[open_mask], h_act[open_mask], sparse_dispatch=False)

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

    def step_epoch(self) -> None:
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

            zoom_key = f"{lvl_prefix}{l_idx}._max_zoom_rate_buf"
            if zoom_key not in state_dict:
                state_dict[zoom_key] = lvl._max_zoom_rate_buf.clone()

        self._refresh_conflict_monitor()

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
        self._refresh_conflict_monitor()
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
        self._refresh_conflict_monitor()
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
        total_epochs: int | None = None,
    ) -> bool:
        if self.conflict_monitor is None or self._frontier_epochs < min_epochs_before_split:
            return False
        if total_epochs is not None and epoch > total_epochs - max(4, total_epochs // 8):
            return False
        stats = self.conflict_monitor.stats()
        if stats.steps_recorded < 5 or stats.conflict_ratio < min_conflict_ratio:
            return False

        # 1. Optional Lateral Split (1 -> M) when multi-patch Tree-AMR is explicitly enabled (`max_patches_per_level > 1`)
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
        Computes decoupled multi-resolution AMR training objective on inputs `x` of shape `(..., in_dim)`
        and targets `y` of shape `(..., out_dim)`.
        """
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        y_flat = y.reshape(-1, self.out_dim)
        batch_n = x_flat.size(0)

        if sample_weights is not None:
            sw = sample_weights.reshape(-1).to(dtype=x_flat.dtype, device=x_flat.device)
            if sw.numel() != batch_n:
                raise ValueError(f"sample_weights has {sw.numel()} elements, expected {batch_n}.")
        else:
            sw = None

        if len(self.levels) == 0 and self.conflict_monitor is not None:
            self.conflict_monitor.prepare_batch(sw)

        y_0, h_0 = self.coarse(x_flat)
        err0_ch = (y_0 - y_flat) ** 2
        err0_sq = err0_ch.mean(dim=-1)
        loss_0 = (sw * err0_sq).sum() / (sw.sum() + 1e-8) if sw is not None else err0_sq.mean()

        if len(self.levels) == 0:
            self._last_frontier_sq_err = err0_ch.detach()
            self._last_frontier_weights = sw.detach() if sw is not None else None
            return loss_0, y_0.reshape(*lead_shape, self.out_dim)

        if self.gate_mode == "cost_penalized":
            y_curr = y_0
            h_curr = h_0
            cum_g = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
            active_m = torch.ones(batch_n, dtype=torch.bool, device=x_flat.device)
            gate_penalties = torch.zeros((), device=x_flat.device, dtype=x_flat.dtype)
            base_scale = loss_0.detach()
            if self.conflict_monitor is not None:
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
        active_idx = torch.arange(batch_n, device=x_flat.device)
        cum_g_act = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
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

            parent_res_det = y_parent_sub.detach() - y_target_sub
            parent_err_ch_det = parent_res_det ** 2
            parent_err_sq_det = parent_err_ch_det.mean(dim=-1)
            if sw_sub is not None:
                batch_parent_mse = float(((sw_sub * parent_err_sq_det).sum() / (sw_sub.sum() + 1e-8)).item())
            else:
                batch_parent_mse = float(parent_err_sq_det.mean().item())

            if self.training:
                prev_ema = lvl.ema_parent_mse
                lvl.ema_parent_mse = batch_parent_mse if prev_ema is None else (0.85 * prev_ema + 0.15 * batch_parent_mse)
            ref_mse = lvl.ema_parent_mse if lvl.ema_parent_mse is not None else batch_parent_mse

            g_d, z_d, _ = lvl.eval_gate(x_sub, h_parent_sub.detach())
            if self.training and not lvl.always_open:
                cond_open = float((g_d.detach().squeeze(-1) > 0.0).float().mean().item())
                lvl.update_zoom_cap(cond_open)

            if not lvl.always_open and lvl.gate is not None:
                k_eff = effective_output_dim(parent_err_ch_det, sample_weights=sw_sub, residuals=parent_res_det)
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

            if lvl is frontier_lvl and self.conflict_monitor is not None:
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

            use_sparse = (lvl.num_patches == 1) and (not x_tr_sub.is_cuda)
            dy_d, h_next_tr, _ = lvl.eval_core(
                x_tr_sub, h_tr_sub, sparse_dispatch=use_sparse, update_router_ema=True
            )
            target_res = y_target_tr - y_parent_tr
            g_loc = g_d[train_mask].detach()
            open_f = (g_loc > 0.0).to(dy_d.dtype)

            fit_sq = (open_f * ((g_loc * dy_d - target_res) ** 2)).mean(dim=-1)
            damp_sq = (self.lam_collar * ((1.0 - g_loc) ** 2) * (dy_d ** 2)).mean(dim=-1)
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

        if not reached_frontier and self.conflict_monitor is not None:
            self.conflict_monitor.prepare_batch(None)

        self._last_frontier_sq_err = frontier_err_ch.detach()
        self._last_frontier_weights = frontier_w.detach() if frontier_w is not None else None
        return total_loss, y_curr.reshape(*lead_shape, self.out_dim)

    def clip_gradients(self, max_norm: float = 2.0) -> None:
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
        if self.conflict_monitor is None:
            self._last_frontier_sq_err = None
            self._last_frontier_weights = None
            return ConflictStats(0.0, 0.0, 0.0, 0.0, 3.0, 0)
        stats = self.conflict_monitor.step(
            self._last_frontier_sq_err,
            sample_weights=self._last_frontier_weights,
        )
        self._last_frontier_sq_err = None
        self._last_frontier_weights = None
        return stats

    def _ensure_fast_caches(self, x_flat: torch.Tensor) -> list[FastLevelCache] | None:
        if len(self.levels) == 0:
            return None
        if self.training or torch.is_grad_enabled():
            return None
        w_ref = self.coarse.in_proj.weight
        if x_flat.dtype != w_ref.dtype or (torch.is_autocast_enabled() and w_ref.dtype == torch.float32):
            return None
        caches = self._fast_level_caches
        if caches is None or len(caches) != len(self.levels) or caches[0].device != w_ref.device or caches[0].dtype != w_ref.dtype:
            caches = self.prepare_fast_inference()
        return caches

    def _resolve_forward_mode(self, x_flat: torch.Tensor, exact: bool = False) -> str:
        if self.forward_mode == "triton":
            return "triton" if self._ensure_fast_caches(x_flat) is not None else "dynamic"
        if exact:
            if not x_flat.is_cuda:
                return "dynamic"
            if TRITON_AVAILABLE and self._ensure_fast_caches(x_flat) is not None:
                return "triton"
            max_w = max(self.coarse_width, self.refine_width)
            max_p = max((lvl.num_patches for lvl in self.levels if isinstance(lvl, RefinementLevel)), default=1)
            return "masked_dense" if x_flat.size(0) * max_w * max_p <= 262144 else "dynamic"
        if self.forward_mode != "auto":
            return self.forward_mode
        if not x_flat.is_cuda:
            return "dynamic"
        if TRITON_AVAILABLE and self._ensure_fast_caches(x_flat) is not None:
            return "triton"
        max_w = max(self.coarse_width, self.refine_width)
        max_p = max((lvl.num_patches for lvl in self.levels if isinstance(lvl, RefinementLevel)), default=1)
        if x_flat.size(0) * max_w * max_p <= 65536:
            return "masked_dense"
        return "static_topk"

    def _forward_zero_sync(self, x_flat: torch.Tensor, mode: str) -> torch.Tensor:
        batch_n = x_flat.size(0)
        y_out, h_act = self.coarse(x_flat)
        if mode == "triton":
            caches = self._ensure_fast_caches(x_flat)
            assert caches is not None
            y_triton, _ = triton_levels_forward(x_flat, y_out, h_act, caches, self._workspace)
            return y_triton
        if mode == "masked_dense":
            cum_g = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
            h_curr = h_act
            for lvl in self.levels:
                assert isinstance(lvl, RefinementLevel)
                g_d, _, _ = lvl.eval_gate(x_flat, h_curr)
                cum_g = cum_g * g_d
                dy_d, h_curr, _ = lvl.eval_core(x_flat, h_curr, sparse_dispatch=False)
                y_out = y_out + cum_g * dy_d
            return y_out

        act_idx = torch.arange(batch_n, device=x_flat.device)
        cum_g_k = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
        h_k = h_act
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            n_reach = act_idx.size(0)
            if n_reach == 0:
                break
            x_reach = x_flat.index_select(0, act_idx)
            g_d, _, _ = lvl.eval_gate(x_reach, h_k)
            raw_k = int(math.ceil(lvl.zoom_cap * n_reach))
            # On CPU (no CUDA stream sync concern), auto-expand k_d if actual active count exceeds stationary zoom_cap
            if not x_flat.is_cuda:
                raw_k = max(raw_k, int((g_d.squeeze(-1) > 0.0).sum().item()))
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
            if mode == "static_topk":
                self._ensure_zoom_caps_cover(x_flat)
            static_x = torch.empty_like(x_flat)
            static_x.copy_(x_flat)
            s = torch.cuda.Stream(device=x_flat.device)
            cur_s = torch.cuda.current_stream(device=x_flat.device)
            s.wait_stream(cur_s)
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    _ = self._forward_zero_sync(static_x, mode)
            cur_s.wait_stream(s)
            kept_ws = self._workspace._buf if mode == "triton" else None
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.no_grad():
                static_y = self._forward_zero_sync(static_x, mode)
            cur_s.wait_stream(s)
            entry = (g, static_x, static_y, kept_ws)
            self._cuda_graph_cache[key] = entry
        g, static_x, static_y, _ = entry
        static_x.copy_(x_flat)
        g.replay()
        return static_y.clone()

    def query_roi(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluates `x` with guaranteed 100% active-pocket fidelity (`exact=True`). Under the default
        Zero-Sync Triton backend, `forward(x)` and `query_roi(x)` share the exact same `CUDAGraph` path
        with `0` dropped points at any duty cycle (`0%` to `100%`).
        """
        out = self.forward(x, return_stats=False, exact=True)
        assert isinstance(out, torch.Tensor)
        return out

    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False,
        exact: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, AMRStats]:
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        batch_n = x_flat.size(0)

        if (len(self.levels) == 0 or batch_n == 0) and not return_stats:
            y_out, _ = self.coarse(x_flat)
            return y_out.reshape(*lead_shape, self.out_dim)

        if not return_stats:
            mode = self._resolve_forward_mode(x_flat, exact=exact)
            if mode in ("triton", "masked_dense", "static_topk"):
                if (
                    self.cuda_graph_eval
                    and not self.training
                    and not torch.is_grad_enabled()
                    and x_flat.is_cuda
                    and batch_n >= 16
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    return self._eval_with_cuda_graph(x_flat, mode).reshape(*lead_shape, self.out_dim)
                return self._forward_zero_sync(x_flat, mode).reshape(*lead_shape, self.out_dim)

        y_out, h_act = self.coarse(x_flat)

        active_flops = self.coarse.flops_per_sample()
        active_idx = torch.arange(batch_n, device=x_flat.device)
        cum_g_act = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
        sample_depths = torch.zeros(batch_n, device=x_flat.device, dtype=torch.float32) if return_stats else None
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
                active_flops += (n_reach / float(batch_n)) * gate_fl

            open_mask = g_d.squeeze(-1) > 0.0
            active_idx = active_idx[open_mask]
            n_open = active_idx.numel()
            if return_stats:
                zoom_rates.append(n_open / float(batch_n))

            if n_open == 0:
                continue

            cum_g_act = cum_g_act[open_mask] * g_d[open_mask]
            h_act = h_act[open_mask]

            dy_d, h_act, core_fl = lvl.eval_core(x_flat[active_idx], h_act, sparse_dispatch=True)
            y_out = y_out.clone() if (self.training or torch.is_grad_enabled()) else y_out
            y_out[active_idx] = y_out[active_idx] + cum_g_act * dy_d

            if return_stats:
                active_flops += (n_open / float(batch_n)) * core_fl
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
            avg_depth=float(sample_depths.mean().item()) if batch_n > 0 else 0.0,
            level_patch_counts=patch_counts,
        )

    @torch.no_grad()
    def inspect_gates(self, x: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        was_training = self.training
        self.eval()
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        batch_n = x_flat.size(0)

        y_curr, h_curr = self.coarse(x_flat)
        y_levels = [y_curr.reshape(*lead_shape, self.out_dim).clone()]
        raw_gates: list[torch.Tensor] = []
        eff_gates: list[torch.Tensor] = []
        cum_g = torch.ones(batch_n, 1, device=x_flat.device, dtype=x_flat.dtype)
        active_mask = torch.ones(batch_n, dtype=torch.bool, device=x_flat.device)
        depths = torch.zeros(batch_n, dtype=torch.long, device=x_flat.device)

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

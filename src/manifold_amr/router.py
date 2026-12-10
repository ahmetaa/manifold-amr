"""
Optional Lateral Multi-Patch Router (`C2PrototypePatchRouter`) for Tree-AMR
===========================================================================
Provides a collapse-free, C^2-smooth spherical prototype partition-of-unity router
(`sum_{m=1}^M pi_m(x, h_{d-1}) == 1` everywhere, zero Switch load-balancing loss)
used ONLY when `max_patches_per_level > 1` (e.g., multi-limb hybrid contact dynamics).
Isolated from the core 1-patch `NeuralAMRNet` path so single-patch AMR incurs zero
router state or dispatch complexity.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class C2PrototypePatchRouter(nn.Module):
    """
    C^2-smooth spherical prototype partition-of-unity router:
      - Smoothly normalizes `[x, h_{d-1}]` via `rsqrt(||u||^2 + 0.25)` (C^inf at 0).
      - Evaluates scaled cosine scores `s_m(x) = temp * <u_hat(x), p_m>` against `M` prototypes.
      - Passes the log-sum-exp relative margin `(s_m - LSE_beta(s) + delta) / delta` through
        the quintic Hermite smoothstep `psi_C2(t) = 6 t^5 - 15 t^4 + 10 t^3`:
          * Guaranteed `sum_j a_j(x) >= 1.0` everywhere (the winning prototype always has
            `s_max >= LSE_beta(s) - ln(M)/beta`, avoiding division-by-zero outside spherical caps).
          * Exact `0.0` sparse early skip on distant patches (`s_m <= LSE_beta(s) - delta`).
          * Continuous 1st and 2nd spatial derivatives across all patch seams.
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
            # Weight raw coordinates (sqrt(3)/2) slightly above parent features (1/2) on unit sphere
            feat = torch.cat([0.8660254 * u_x, 0.5 * u_h], dim=-1)
            return feat * torch.rsqrt((feat * feat).sum(dim=-1, keepdim=True) + 1e-6)
        return u_x

    def encode_unit(self, x: torch.Tensor, h_prev: torch.Tensor | None) -> torch.Tensor:
        return self.encode_pair(x, h_prev, self.feat_dim)

    @torch.no_grad()
    def init_kmeans_plusplus(self, u_samples: torch.Tensor) -> None:
        """Seeds the `M` spherical prototypes on distinct active-pocket clusters and calibrates `temp`."""
        n_pts = u_samples.size(0)
        if n_pts < self.num_patches:
            return
        u = u_samples / u_samples.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        centers = torch.empty_like(self.prototypes)
        c0_idx = int((u * u).sum(dim=-1).argmax().item())
        centers[0] = u[c0_idx]
        min_dist_sq = (2.0 - 2.0 * (u @ centers[0:1].t()).squeeze(-1)).clamp_min(0.0)

        for m in range(1, self.num_patches):
            next_idx = int(min_dist_sq.argmax().item())
            centers[m] = u[next_idx]
            d_new = (2.0 - 2.0 * (u @ centers[m : m + 1].t()).squeeze(-1)).clamp_min(0.0)
            min_dist_sq = torch.minimum(min_dist_sq, d_new)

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
        mass = pi.sum(dim=0)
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

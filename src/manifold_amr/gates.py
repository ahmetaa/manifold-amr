"""
Localized Zoom Gate (C^2-Smooth Neural A-Posteriori Error Indicator)
====================================================================
Implements an input- and feature-conditioned gate `g_d(x, h_{d-1}) in [0, 1]` trained via
self-supervised error-indicator estimation (`P(e_{d-1}(x) > tau_eff * ref_mse | x)` with `pos_weight = 2.0`):

  1. Exact Conditional Zero + C^2-Smooth Quintic Hermite Collar:
     Maps raw logit `z` to normalized collar coordinate `t = clamp(2.5 * sigmoid(z) - 1.25, 0.0, 1.0)`
     and applies the quintic Hermite polynomial `psi_C2(t) = 6 t^5 - 15 t^4 + 10 t^3`:
       - Exact `0.0` whenever `z <= 0.0` (`sigmoid(z) <= 0.5`), enabling exact early exit that skips
         `Delta_f_d` and all deeper AMR levels.
       - Exact `1.0` on interior active states `z >= ln(9) ≈ 2.197` (`sigmoid(z) >= 0.9`).
       - Continuous 1st and 2nd spatial derivatives everywhere (`psi'(0) = psi''(0) = psi'(1) = psi''(1) = 0`),
         eliminating boundary Dirac spikes in `nabla_x^2 y_hat` for 2nd-order PDE/PINN training.
     Note: On any homoscedastic Gaussian noise background (`tau_refine = 1.65`), `P(chi_1^2 > 1.65) = 0.199 < 1/3`,
     so with `pos_weight = 2.0` the Bayes-optimal logit satisfies `z* < 0` (`g = 0.0` everywhere on noise).
  2. 2-Hidden-Layer Geometry:
     Uses two lightweight SiLU layers (`in -> H -> H -> 1`) so a single gate cleanly carves
     bounded pockets, disks, and curved oblique submanifolds in `R^D` without hyperplane leakage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizedZoomGate(nn.Module):
    """
    2-hidden-layer C^2-smooth neural a-posteriori error gate producing
    `g = psi_C2(clamp(2.5 * sigmoid(z) - 1.25, 0, 1)) in [0, 1]`.
    """

    def __init__(
        self,
        in_dim: int,
        feat_dim: int,
        hidden_dim: int = 20,
        init_bias: float = 0.5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        self.total_in = in_dim + feat_dim
        self.hidden_dim = hidden_dim

        self.norm_h = nn.LayerNorm(feat_dim) if feat_dim > 0 else None
        self.fc1 = nn.Linear(self.total_in, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

        nn.init.kaiming_uniform_(self.fc1.weight, a=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.1)
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.fc3.bias, init_bias)

        self._base_fc3_weight: torch.Tensor | None = None
        self._base_fc3_bias: torch.Tensor | None = None
        self._deploy_delta_b: float = 0.0
        self._deploy_alpha: float = 1.0

    @property
    def deploy_delta_b(self) -> float:
        return self._deploy_delta_b

    @property
    def deploy_alpha(self) -> float:
        return self._deploy_alpha

    def _clear_deploy_snapshot(self) -> None:
        self._base_fc3_weight = None
        self._base_fc3_bias = None
        self._deploy_delta_b = 0.0
        self._deploy_alpha = 1.0

    def train(self, mode: bool = True) -> LocalizedZoomGate:
        if mode and self._base_fc3_weight is not None:
            self.reset_deployment_shift()
        super().train(mode)
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        self._clear_deploy_snapshot()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def reset_deployment_shift(self) -> None:
        """Restores unshifted training `fc3` parameters (`delta_b = 0.0, alpha = 1.0`)."""
        if self._base_fc3_weight is not None and self._base_fc3_bias is not None:
            self.fc3.weight.copy_(self._base_fc3_weight.to(device=self.fc3.weight.device, dtype=self.fc3.weight.dtype))
            self.fc3.bias.copy_(self._base_fc3_bias.to(device=self.fc3.bias.device, dtype=self.fc3.bias.dtype))
        self._clear_deploy_snapshot()

    @torch.no_grad()
    def set_deployment_shift(
        self,
        delta_b: float,
        slope_gain: float = 3.0,
        max_alpha: float | None = None,
    ) -> float:
        """
        Fuses an amplitude-preserving post-hoc level-set shift `z_deploy = alpha * (z + delta_b)`
        (`alpha = 1 + slope_gain * max(0, -delta_b)`) directly into `self.fc3` (`0` extra runtime FLOPs):
          - Exact same active set `{x : z_deploy(x) > 0} == {x : z(x) + delta_b > 0}`.
          - Preserves global `C^2(R^D)` continuity everywhere.
          - Prevents `delta_b < 0` duty tightening from trapping surviving shock/contact interior states
            inside the `0.10x-0.25x` quintic transition collar.
          - Non-destructive & idempotent: repeated calls always compute from snapshotted base `fc3` weights.
        Returns the applied collar slope multiplier `alpha`.
        """
        db = float(delta_b)
        if abs(db) <= 1e-12 and slope_gain >= 0.0:
            self.reset_deployment_shift()
            return 1.0

        if self._base_fc3_weight is None or self._base_fc3_bias is None:
            self._base_fc3_weight = self.fc3.weight.detach().clone()
            self._base_fc3_bias = self.fc3.bias.detach().clone()

        alpha = 1.0 + max(0.0, float(slope_gain)) * max(0.0, -db)
        if max_alpha is not None:
            alpha = min(alpha, max(1.0, float(max_alpha)))

        base_w = self._base_fc3_weight.to(device=self.fc3.weight.device, dtype=self.fc3.weight.dtype)
        base_b = self._base_fc3_bias.to(device=self.fc3.bias.device, dtype=self.fc3.bias.dtype)
        self.fc3.weight.copy_(base_w * alpha)
        self.fc3.bias.copy_((base_b + db) * alpha)
        self._deploy_delta_b = db
        self._deploy_alpha = alpha
        return alpha

    @torch.no_grad()
    def calibrate_target_duty(
        self,
        x_cal: torch.Tensor,
        h_cal: torch.Tensor | None = None,
        target_duty: float = 0.10,
        slope_gain: float = 3.0,
        max_alpha: float | None = None,
    ) -> tuple[float, float]:
        """
        Calibrates and fuses `z_deploy = alpha * (z + delta_b)` on unlabeled inputs `(x_cal, h_cal)`
        to hit `target_duty in [0, 1]` without retraining while saturating interior active states (`g -> 1`).
        Returns `(actual_duty, delta_b)`.
        """
        tgt = min(max(float(target_duty), 0.0), 1.0)
        self.reset_deployment_shift()
        if x_cal.numel() == 0:
            return 0.0, 0.0
        z0 = self.logits(x_cal, h_cal).reshape(-1).float()
        if tgt <= 0.0:
            db = -float(z0.max().item()) - 1e-3
        elif tgt >= 1.0:
            db = -float(z0.min().item()) + 1e-3
        else:
            q = float(torch.quantile(z0, max(0.0, min(1.0, 1.0 - tgt))).item())
            db = -q

        eff_gain = float(slope_gain)
        z_surv = (z0 + db)[(z0 + db) > 0.0]
        if db < 0.0 and eff_gain > 0.0 and z_surv.numel() >= 4:
            q25 = float(torch.quantile(z_surv, 0.25).item())
            if q25 > 1e-6:
                auto_cap = 4.0 if self.fc3.weight.dtype in (torch.float16, torch.bfloat16) else 12.0
                alpha_needed = min(auto_cap, 2.1972246 / q25)
                if alpha_needed > 1.0 + eff_gain * (-db):
                    eff_gain = (alpha_needed - 1.0) / max(-db, 1e-6)

        self.set_deployment_shift(db, slope_gain=eff_gain, max_alpha=max_alpha)
        g_post, _ = self.forward(x_cal, h_cal)
        actual_duty = float((g_post.reshape(-1) > 0.0).float().mean().item())
        return actual_duty, db

    def logits(self, x: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        if h_prev is not None and self.norm_h is not None:
            gate_in = torch.cat([x, self.norm_h(h_prev)], dim=-1)
        else:
            gate_in = x
        h = F.silu(self.fc1(gate_in))
        h = F.silu(self.fc2(h))
        return self.fc3(h)

    @staticmethod
    def gate_from_logits(z: torch.Tensor) -> torch.Tensor:
        # Exact 0.0 for z <= 0; C^2 quintic Hermite collar on (0, ln 9); exact 1.0 for z >= ln 9
        t = (2.5 * torch.sigmoid(z) - 1.25).clamp(0.0, 1.0)
        return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

    def forward(
        self, x: torch.Tensor, h_prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          - `g`: `(..., 1)` C^2-smooth gate value in `[0, 1]` hitting exact `0.0` whenever `z <= 0.0`.
          - `z`: `(..., 1)` raw logits for a-posteriori error-indicator BCE supervision.
        """
        z = self.logits(x, h_prev)
        g = self.gate_from_logits(z)
        return g, z

    def flops_per_sample(self) -> float:
        return float(
            2 * self.total_in * self.hidden_dim
            + 2 * self.hidden_dim * self.hidden_dim
            + 2 * self.hidden_dim
        )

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

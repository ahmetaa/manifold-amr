"""
Unbiased Multiple Importance Sampling (MIS) Active Collocation Utilities
========================================================================
Resolves the Finite-Sample AMR Paradox (where zooming network capacity into a small
manifold pocket `Omega_1 = {x : g_1(x) > 0}` of measure `p_base << 1` starves local
refinement cores on fixed uniform datasets) by pairing Phase-1 uniform exploration
(`N_unif` samples) with Phase-2 gate-directed active querying (`N_act` samples) and
exact Veach-Guibas balance-heuristic Radon-Nikodym weights `w_MIS(x) = p(x) / q_mix(x)`.
"""

from __future__ import annotations

import torch


def compute_mis_weights(
    unif_in_omega: torch.Tensor,
    act_in_omega: torch.Tensor,
    p_base: float,
    n_open_act: int | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Computes exact Veach-Guibas Multiple Importance Sampling (MIS) balance-heuristic
    density-ratio weights `w*(x) = p(x) / q_mix(x)` (normalized to sample mean `1.0`)
    across `N_unif` Phase-1 uniform samples and `N_act` Phase-2 active samples:

        q_mix(x) / p(x) = (N_unif / N_tot)
                        + (N_open_act / N_tot) * I[x in Omega_1] / p_base
                        + (N_short / N_tot)    * I[x notin Omega_1] / (1 - p_base)

    where `p_base = P_unif(x in Omega_1)` is the base measure of the active gate region,
    `N_open_act` is the number of Phase-2 queries drawn uniformly from `Omega_1`, and
    `N_short = N_act - N_open_act` accounts for any fallback queries drawn from `Omega_1^c`
    when a finite candidate pool contains fewer than `N_act` active points.
    """
    in_u = unif_in_omega.detach().bool().reshape(-1)
    in_a = act_in_omega.detach().bool().reshape(-1)
    n_u = int(in_u.numel())
    n_a = int(in_a.numel())
    n_tot = n_u + n_a
    if n_tot == 0:
        return torch.empty(0, dtype=torch.float32, device=in_u.device)

    n_open = int(in_a.sum().item()) if n_open_act is None else int(n_open_act)
    if n_a == 0 or n_open <= 0 or p_base <= eps or p_base >= 1.0 - eps:
        return torch.ones(n_tot, dtype=torch.float32, device=in_u.device)

    n_short = max(0, n_a - n_open)
    p_clamped = min(max(float(p_base), 1e-4), 1.0 - 1e-4)
    in_om = torch.cat([in_u, in_a], dim=0)
    tot_f = float(n_tot)

    q_over_p = torch.full((n_tot,), n_u / tot_f, dtype=torch.float32, device=in_om.device)
    if n_open > 0:
        q_over_p = q_over_p + (n_open / tot_f) * in_om.float() / p_clamped
    if n_short > 0:
        q_over_p = q_over_p + (n_short / tot_f) * (~in_om).float() / (1.0 - p_clamped)

    w = 1.0 / q_over_p.clamp_min(eps)
    return w / w.mean().clamp_min(1e-8)

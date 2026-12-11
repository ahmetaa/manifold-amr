"""
Exact Within-Batch Per-Sample Gradient Conflict & Multi-Output Kurtosis Monitor
===============================================================================
Measures whether a module has hit a genuine localized representational bottleneck without
expensive per-sample backpropagation loops:

  1. Exact Weighted Per-Sample Gradient Directional Conflict (`conflict_ratio` in [0, 1]):
     For any per-sample feedforward linear layer `y_i = W x_i + b` evaluated on `B` samples
     under normalized sample weights `w_tilde_i >= 0` (`sum_i w_tilde_i = 1`, default `1 / B`),
     let `u_i = dL / dy_i = w_tilde_i * (dl_i / dy_i)` be the backpropagated output gradient.
     Because `(W.grad, b.grad) = sum_i w_tilde_i g_i = g_bar` is the weighted mean of individual
     unweighted sample gradients `g_i = (1 / w_tilde_i) * (u_i x_i^T, u_i)`, the exact weighted
     second moment is:
         E_{w_tilde}[||g_i||_2^2] = sum_{i: w_tilde_i > 0} (||u_i||_2^2 / w_tilde_i) * (||x_i||_2^2 + 1_{bias})
     By Jensen's inequality on the probability measure `w_tilde`, the within-batch variance satisfies:
         Var_{w_tilde}(g) = E_{w_tilde}[||g_i||_2^2] - ||g_bar||_2^2 >= 0
     with equality (`rho_conflict = 0.0`) iff `g_i == g_bar` on `supp(w_tilde)`, regardless of weight skew.

  2. Dimension-Invariant Multi-Output Residual Kurtosis (`compute_error_kurtosis`):
     Separates *localized multi-scale pockets* from *uniform homoscedastic noise* across any
     output dimension `K = out_dim >= 1`:
     - Averaging squared errors across `K > 1` outputs first would turn Gaussian residuals into
       `(sigma^2 / K) * chi_K^2`, collapsing kurtosis to `1 + 2 / K`.
     - Instead, computing MSE-weighted channel-wise fourth-to-second moment ratios
       `sum_k alpha_k * E_w[r_{i,k}^4] / (E_w[r_{i,k}^2])^2` preserves the exact universal null
       expectation `kappa = 3.0` for any `K >= 1`, per-channel noise scales, or channel correlations,
       while yielding `kappa ~ 1 / p >> 3.0` on localized pockets occupying domain fraction `p`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ConflictStats:
    mean_grad_norm_sq: float
    mean_sample_grad_norm_sq: float
    conflict_variance: float
    conflict_ratio: float
    error_kurtosis: float
    steps_recorded: int


def compute_error_kurtosis(
    per_sample_sq_error: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> float:
    """
    Computes MSE-weighted channel-wise standardized fourth moment from squared errors `r_{i,k}^2`
    of shape `(N,)` or `(..., K)`.
    - For homoscedastic Gaussian residuals in ANY output dimension `K >= 1`, expectation is `3.0`.
    - For localized pockets occupying fraction `p` of the domain, scales as `~ 1 / p >> 3.0`.
    """
    raw = per_sample_sq_error.detach().float()
    if raw.dim() <= 1:
        e2 = raw.reshape(-1, 1)
    else:
        e2 = raw.reshape(-1, raw.size(-1))

    n_samples = e2.size(0)
    if n_samples < 4:
        return 1.0

    if sample_weights is not None:
        w = sample_weights.detach().float().reshape(-1).to(device=e2.device)
        w_sum = float(w.sum().item())
        if w.numel() == n_samples and w_sum > eps:
            nw = (w / w_sum).unsqueeze(-1)
            mean_e2 = (nw * e2).sum(dim=0)
            mean_e4 = (nw * (e2 * e2)).sum(dim=0)
        else:
            mean_e2 = e2.mean(dim=0)
            mean_e4 = (e2 * e2).mean(dim=0)
    else:
        mean_e2 = e2.mean(dim=0)
        mean_e4 = (e2 * e2).mean(dim=0)

    total_mse = float(mean_e2.sum().item())
    if total_mse <= eps:
        return 1.0

    kurt_k = torch.where(
        mean_e2 > eps,
        mean_e4 / (mean_e2 * mean_e2 + eps),
        torch.ones_like(mean_e2),
    )
    alpha_k = mean_e2 / (total_mse + eps)
    return float((alpha_k * kurt_k).sum().item())


def effective_output_dim(
    per_sample_sq_error: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    residuals: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> float:
    """
    Covariance-aware, shock-robust Satterthwaite-Welch effective degrees of freedom `K_eff in [1, K]`
    for multi-output channel residuals `r_i in R^K` (`e_{i,k} = r_{i,k}^2`):

      1. Diagonal heterogeneity bound: `K_indep = (sum_k mu_k)^2 / sum_k mu_k^2`.
      2. Smooth-bulk outlier filtering (`q_i <= 5 * median(q)`): prevents localized high-kurtosis
         shock/contact pockets (`p << 1`) from blowing up 4th moments and collapsing `K_eff -> 1`.
      3. Off-diagonal physical coupling (`K_cov`):
         - When signed `residuals` `r_i` are provided (`K <= 64`), estimates the exact Marchenko-Pastur
           bias-corrected bulk covariance participation ratio `(Tr Sigma)^2 / Tr(Sigma^2)` in `O(B K^2)`
           using pure second moments (`Tr(Sigma^2)_hat = (||Sigma_hat||_F^2 - gamma (Tr Sigma_hat)^2) / (1 + gamma)`
           with `gamma = sum_i w_tilde_i^2`).
         - Otherwise falls back to the `O(B K)` bulk quadratic-form moment ratio `2 * E_B[q]^2 / Var_B(q)`.
    """
    raw = per_sample_sq_error.detach().float()
    if raw.dim() <= 1 or raw.size(-1) == 1:
        return 1.0
    k_dim = int(raw.size(-1))
    e2 = raw.reshape(-1, k_dim)
    n_samples = e2.size(0)
    if n_samples < 2:
        return 1.0

    w_valid: torch.Tensor | None = None
    if sample_weights is not None:
        w_cand = sample_weights.detach().float().reshape(-1).to(device=e2.device).clamp_min(0.0)
        w_sum = float(w_cand.sum().item())
        if w_cand.numel() == n_samples and w_sum > eps:
            w_valid = w_cand
            mean_k = ((w_valid / w_sum).unsqueeze(-1) * e2).sum(dim=0)
        else:
            mean_k = e2.mean(dim=0)
    else:
        mean_k = e2.mean(dim=0)

    sum_m = float(mean_k.sum().item())
    if sum_m <= eps:
        return 1.0
    sum_m2 = float((mean_k * mean_k).sum().item())
    k_indep = (sum_m * sum_m) / (sum_m2 + eps)
    if n_samples < 8:
        return min(max(k_indep, 1.0), float(k_dim))

    # Reject extreme localized shock/contact outliers (`q > 5 * median(q)`) while keeping >99% of Gaussian bulk
    q = e2.mean(dim=-1)
    pos_q = q[w_valid > eps] if w_valid is not None and bool((w_valid > eps).any()) else q
    med_q = float(torch.median(pos_q).item()) if pos_q.numel() > 0 else 0.0
    bulk_m = q <= (5.0 * med_q + eps)
    if w_valid is not None:
        bulk_m = bulk_m & (w_valid > eps)
    if int(bulk_m.sum().item()) < 8:
        bulk_m = (w_valid > eps) if (w_valid is not None and int((w_valid > eps).sum().item()) >= 4) else torch.ones_like(q, dtype=torch.bool)

    if w_valid is not None:
        wb = w_valid[bulk_m]
        wb_sum = float(wb.sum().item())
        nw_b = (wb / wb_sum) if wb_sum > eps else torch.full((int(bulk_m.sum().item()),), 1.0 / max(1, int(bulk_m.sum().item())), device=e2.device)
    else:
        n_b = int(bulk_m.sum().item())
        nw_b = torch.full((n_b,), 1.0 / max(1, n_b), device=e2.device, dtype=torch.float32)

    k_cov = k_indep
    if residuals is not None and k_dim <= 64:
        r_flat = residuals.detach().float().reshape(-1, k_dim)
        if r_flat.size(0) == n_samples:
            rb = r_flat[bulk_m]
            r_mean = (nw_b.unsqueeze(-1) * rb).sum(dim=0, keepdim=True)
            rc = rb - r_mean
            sig = (nw_b.unsqueeze(-1) * rc).t() @ rc
            tr_sig = float(sig.trace().item())
            if tr_sig > eps:
                frob_sq = float((sig * sig).sum().item())
                gamma = float((nw_b * nw_b).sum().item())
                min_tr2 = (tr_sig * tr_sig) / float(k_dim)
                tr_sig2 = max((frob_sq - gamma * tr_sig * tr_sig) / (1.0 + gamma), min_tr2)
                k_cov = (tr_sig * tr_sig) / (tr_sig2 + eps)
    else:
        qb = q[bulk_m]
        q_mean = float((nw_b * qb).sum().item())
        if q_mean > eps:
            q_diff = qb - q_mean
            q_var = float((nw_b * (q_diff * q_diff)).sum().item())
            if q_var > eps:
                k_cov = (2.0 * q_mean * q_mean) / (q_var + eps)

    return min(max(min(k_indep, k_cov), 1.0), float(k_dim))


def calibrated_tau_eff(tau_refine: float, k_eff: float) -> float:
    """
    Wilson-Hilferty cube-root `chi^2_{k_eff} / k_eff` quantile anchored identically to
    `tau_refine` at `k_eff = 1.0`. Preserves a dimension-invariant Gaussian exceedance probability
    (`~19.7% < 1/3` for `tau_refine = 1.65`) across all `k_eff in [1, 100]`, eliminating the
    high-dimensional threshold collapse of `1 + (tau_refine - 1) / sqrt(k_eff)`.
    """
    if k_eff <= 1.0 + 1e-9 or tau_refine <= 1.0:
        return float(tau_refine)
    c1 = 2.0 / 9.0
    z_wh = ((tau_refine ** (1.0 / 3.0)) - (1.0 - c1)) / math.sqrt(c1)
    ck = 2.0 / (9.0 * k_eff)
    cube_root = 1.0 - ck + z_wh * math.sqrt(ck)
    return float(max(1.0, cube_root * cube_root * cube_root))


class ConflictMonitor:
    """
    Lightweight forward/backward hook monitor computing exact within-batch (uniform or weighted)
    per-sample gradient conflict across all `nn.Linear` layers of a target module.
    """

    def __init__(self, module: nn.Module, ema_decay: float = 0.85):
        self.module = module
        self.ema_decay = ema_decay
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._batch_sample_energy: dict[nn.Linear, float] = {}
        self._norm_weights: torch.Tensor | None = None
        self._linear_layers: list[nn.Linear] = []
        self._num_params: int = 0

        self.ema_mean_grad_sq: float = 0.0
        self.ema_sample_grad_sq: float = 0.0
        self.ema_kurtosis: float = 1.0
        self.steps: int = 0

        self._attach()

    def _attach(self):
        h_pre = self.module.register_forward_pre_hook(self._root_pre_hook)
        self._handles.append(h_pre)
        for mod in self.module.modules():
            if isinstance(mod, nn.Linear):
                self._linear_layers.append(mod)
                self._num_params += mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)
                h_fwd = mod.register_forward_hook(self._make_fwd_hook(mod))
                self._handles.append(h_fwd)

    def _root_pre_hook(self, _mod: nn.Module, _inputs: tuple[torch.Tensor, ...]):
        if not _mod.training or not torch.is_grad_enabled():
            return
        # Reset stale energy automatically at the start of a fresh gradient pass (after zero_grad)
        if self._linear_layers:
            g0 = self._linear_layers[0].weight.grad
            if g0 is None or float(g0.detach().abs().max().item()) == 0.0:
                self._batch_sample_energy.clear()

    def prepare_batch(self, sample_weights: torch.Tensor | None = None):
        """
        Resets per-batch hook energy and registers non-uniform sample weights `w_i >= 0`
        when the monitored module's scalar loss is `(w * l).sum() / w.sum()`.
        """
        self._batch_sample_energy.clear()
        if sample_weights is None:
            self._norm_weights = None
            return
        w = sample_weights.detach().float().reshape(-1)
        w_sum = float(w.sum().item())
        self._norm_weights = (w / w_sum) if (w.numel() > 0 and w_sum > 1e-12) else None

    def _make_fwd_hook(self, layer: nn.Linear):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not _mod.training or not torch.is_grad_enabled() or not output.requires_grad:
                return
            x = inputs[0].detach()
            if x.dim() > 2:
                x = x.reshape(-1, x.size(-1))
            bias_term = 1.0 if layer.bias is not None else 0.0
            a_sq = (x * x).sum(dim=-1) + bias_term

            def _grad_hook(g_out: torch.Tensor):
                u = g_out.detach()
                if u.dim() > 2:
                    u = u.reshape(-1, u.size(-1))
                B = u.size(0)
                if B == 0 or a_sq.size(0) != B:
                    return
                u_sq = (u * u).sum(dim=-1)
                nw = self._norm_weights
                if nw is not None and nw.numel() == B:
                    nw_dev = nw.to(device=u_sq.device, dtype=u_sq.dtype)
                    inv_nw = torch.where(
                        nw_dev > 1e-12,
                        1.0 / nw_dev.clamp_min(1e-12),
                        torch.zeros_like(nw_dev),
                    )
                    mean_sample_sq = float((u_sq * a_sq * inv_nw).sum().item())
                else:
                    mean_sample_sq = float(B) * float((u_sq * a_sq).sum().item())
                self._batch_sample_energy[layer] = self._batch_sample_energy.get(layer, 0.0) + mean_sample_sq

            output.register_hook(_grad_hook)

        return _hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._batch_sample_energy.clear()
        self._norm_weights = None

    @torch.no_grad()
    def step(
        self,
        per_sample_sq_error: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> ConflictStats:
        """
        Call right after `loss.backward()` and before `optimizer.step()`.
        Aggregates exact batch conflict across all tracked linear layers and updates EMAs.
        """
        batch_mean_grad_sq = 0.0
        batch_sample_grad_sq = 0.0

        for layer in self._linear_layers:
            if layer.weight.grad is not None:
                g_sq = float((layer.weight.grad * layer.weight.grad).sum().item())
                if layer.bias is not None and layer.bias.grad is not None:
                    g_sq += float((layer.bias.grad * layer.bias.grad).sum().item())
                batch_mean_grad_sq += g_sq
                batch_sample_grad_sq += self._batch_sample_energy.get(layer, g_sq)

        self._batch_sample_energy.clear()
        self._norm_weights = None

        kurt = (
            compute_error_kurtosis(per_sample_sq_error, sample_weights=sample_weights)
            if per_sample_sq_error is not None
            else 3.0
        )

        if self.steps == 0:
            self.ema_mean_grad_sq = batch_mean_grad_sq
            self.ema_sample_grad_sq = batch_sample_grad_sq
            self.ema_kurtosis = kurt
        else:
            d = self.ema_decay
            self.ema_mean_grad_sq = d * self.ema_mean_grad_sq + (1.0 - d) * batch_mean_grad_sq
            self.ema_sample_grad_sq = d * self.ema_sample_grad_sq + (1.0 - d) * batch_sample_grad_sq
            self.ema_kurtosis = d * self.ema_kurtosis + (1.0 - d) * kurt

        self.steps += 1
        return self.stats()

    def stats(self) -> ConflictStats:
        var = max(0.0, self.ema_sample_grad_sq - self.ema_mean_grad_sq)
        ratio = (
            1.0 - (self.ema_mean_grad_sq / (self.ema_sample_grad_sq + 1e-12))
            if self.ema_sample_grad_sq > 1e-12
            else 0.0
        )
        ratio = min(max(ratio, 0.0), 1.0)
        return ConflictStats(
            mean_grad_norm_sq=self.ema_mean_grad_sq,
            mean_sample_grad_norm_sq=self.ema_sample_grad_sq,
            conflict_variance=var / max(1, self._num_params),
            conflict_ratio=ratio,
            error_kurtosis=self.ema_kurtosis,
            steps_recorded=self.steps,
        )

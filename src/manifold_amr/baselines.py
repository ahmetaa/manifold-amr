"""
Strong Baselines for Evaluating Neural Adaptive Mesh Refinement
===============================================================
  1. `ResNetMLP`: Standard pre-norm residual stream across uniform width/depth scales.
  2. `MultiScaleFourierMLP`: Global high-frequency sinusoidal + smooth residual MLP (tests what
     happens when high-frequency capacity is applied *globally everywhere* instead of locally).
  3. `FlatMoE`: Pre-norm residual top-k Mixture-of-Experts with sparse per-expert token dispatch
     and Switch load-balancing loss (ensures fair architectural normalization and real wall-clock latency).
  4. `MCDropoutResNetMLP`: Pre-norm residual MLP with stochastic MC-Dropout epistemic variance
     estimation for active uncertainty sampling.
  5. `DeepEnsembleResNet`: Independent `M`-member `ResNetMLP` Deep Ensemble providing gold-standard
     epistemic predictive variance for active simulator/PDE querying.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ResNetMLP(nn.Module):
    """Standard pre-norm residual MLP with uniform depth and width."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 48, num_blocks: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks

        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = h + block(h)
        return self.out_proj(self.norm_out(h))

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class MCDropoutResNetMLP(nn.Module):
    """
    Pre-norm residual MLP with stochastic dropout inside each residual block for single-model
    Monte-Carlo Dropout epistemic uncertainty estimation (`predict_with_uncertainty`).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 48,
        num_blocks: int = 2,
        dropout_p: float = 0.10,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks
        self.dropout_p = dropout_p

        self.in_proj = nn.Linear(in_dim, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(num_blocks)])
        self.fc1s = nn.ModuleList([nn.Linear(width, width) for _ in range(num_blocks)])
        self.fc2s = nn.ModuleList([nn.Linear(width, width) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def _forward_impl(self, x: torch.Tensor, force_dropout: bool = False) -> torch.Tensor:
        use_drop = self.training or force_dropout
        h = F.silu(self.in_proj(x))
        for norm, fc1, fc2 in zip(self.norms, self.fc1s, self.fc2s):
            z = F.silu(fc1(norm(h)))
            if use_drop and self.dropout_p > 0.0:
                z = F.dropout(z, p=self.dropout_p, training=True)
            h = h + fc2(z)
        return self.out_proj(self.norm_out(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, force_dropout=False)

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor, n_samples: int = 10
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(mean_pred, epistemic_variance)` across `n_samples` stochastic forward passes."""
        preds = torch.stack([self._forward_impl(x, force_dropout=True) for _ in range(max(2, n_samples))], dim=0)
        mean_pred = preds.mean(dim=0)
        epistemic_var = preds.var(dim=0, unbiased=False).mean(dim=-1)
        return mean_pred, epistemic_var

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class DeepEnsembleResNet(nn.Module):
    """
    Gold-standard Deep Ensemble of `num_members` independently initialized `ResNetMLP` models
    for epistemic uncertainty active learning and ensemble prediction.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_members: int = 5,
        width: int = 48,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_members = num_members
        self.width = width
        self.num_blocks = num_blocks
        self.members = nn.ModuleList(
            [ResNetMLP(in_dim, out_dim, width=width, num_blocks=num_blocks) for _ in range(num_members)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preds = torch.stack([m(x) for m in self.members], dim=0)
        return preds.mean(dim=0)

    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(ensemble_mean, epistemic_variance)` across all ensemble members."""
        preds = torch.stack([m(x) for m in self.members], dim=0)
        mean_pred = preds.mean(dim=0)
        epistemic_var = preds.var(dim=0, unbiased=False).mean(dim=-1)
        return mean_pred, epistemic_var

    def flops_per_sample(self) -> float:
        member0 = self.members[0]
        assert isinstance(member0, ResNetMLP)
        return float(self.num_members) * member0.flops_per_sample()


class MultiScaleFourierMLP(nn.Module):
    """
    Global multi-frequency baseline: gives a uniform ResNetMLP a multi-scale sinusoidal bank
    (`omega in {1.0, 2.2, 4.84}` by default, matching `NeuralAMRNet` `freq_base = 2.2`)
    *everywhere* across 100% of samples.
    Tests whether localized AMR gating beats simply adding global high-frequency features.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 36,
        num_blocks: int = 2,
        freqs: tuple[float, ...] = (1.0, 2.2, 4.84),
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks
        self.freqs = freqs

        n_per = width // (len(freqs) + 1)
        self.freq_projs = nn.ModuleList([nn.Linear(in_dim, n_per) for _ in freqs])
        rem = width - n_per * len(freqs)
        self.base_proj = nn.Linear(in_dim, rem)

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [torch.sin(w * proj(x)) for w, proj in zip(self.freqs, self.freq_projs)]
        parts.append(F.silu(self.base_proj(x)))
        h = torch.cat(parts, dim=-1)
        for block in self.blocks:
            h = h + block(h)
        return self.out_proj(self.norm_out(h))

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class _ResidualExpert(nn.Module):
    """Pre-norm residual expert matching ResNetMLP / NeuralAMRNet normalization & skip highways."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(max(0, depth - 1))
            ]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(self.norm_out(h))


class FlatMoE(nn.Module):
    """
    Pre-norm residual flat top-k Mixture-of-Experts MLP with sparse per-expert token dispatch
    (only tokens selected for expert `e` execute expert `e`) and Switch load-balancing loss.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int = 6,
        top_k: int = 2,
        expert_hidden: int = 28,
        expert_depth: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_hidden = expert_hidden
        self.expert_depth = expert_depth

        self.router = nn.Linear(in_dim, num_experts)
        self.experts = nn.ModuleList(
            [_ResidualExpert(in_dim, out_dim, expert_hidden, depth=expert_depth) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        n_tokens = x_flat.size(0)

        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)

        out = torch.zeros(n_tokens, self.out_dim, device=x_flat.device, dtype=x_flat.dtype)
        for e_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(topk_idx == e_idx)
            if token_idx.numel() == 0:
                continue
            y_e = expert(x_flat[token_idx])
            w_e = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, y_e * w_e)

        importance = probs.mean(dim=0)
        load = torch.zeros_like(importance)
        if n_tokens > 0:
            load.scatter_add_(
                0,
                topk_idx.reshape(-1),
                torch.ones(topk_idx.numel(), device=x_flat.device, dtype=x_flat.dtype),
            )
            load = load / (n_tokens * self.top_k)
        lb_loss = self.num_experts * (importance * load).sum()
        return out.reshape(*lead_shape, self.out_dim), lb_loss

    def active_flops_per_sample(self) -> float:
        router_flops = 2 * self.in_dim * self.num_experts
        per_expert = (
            2 * self.in_dim * self.expert_hidden
            + max(0, self.expert_depth - 1) * 2 * self.expert_hidden * self.expert_hidden
            + 2 * self.expert_hidden * self.out_dim
        )
        return float(router_flops + self.top_k * per_expert)

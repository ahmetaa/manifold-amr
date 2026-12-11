"""
Zero-Sync Fused Triton Inference Kernels for `NeuralAMRHead` & `NeuralAMRNet`
=============================================================================
Eliminates CPU-GPU boolean-mask stream synchronizations (`active.any()`, `torch.nonzero`),
`static_topk` `zoom_cap` ROI truncation, and 20+ per-level kernel launches during conditional
AMR inference while preserving **100% `torch.cuda.CUDAGraph` compatibility** and **exact
variable-duty active-pocket execution** (`0%` to `100%` duty, `0` dropped points):

  1. Fused `LocalizedZoomGate` + Per-CTA Active Counting (`_fused_localized_gate_kernel`):
     Evaluates `LayerNorm(h_prev) -> fc1 -> SiLU -> fc2 -> SiLU -> fc3 -> quintic_c2_gate`
     in registers with zero intermediate DRAM allocations, early-exiting CTAs beyond the
     parent level's GPU-resident active count `k_reach_gpu[0]`.
  2. Multi-CTA Parallel Prefix-Sum Stream Compaction (`_scan_cta_offsets_kernel` +
     `_scatter_active_indices_kernel`):
     Writes compacted active indices `orig_idx[0..K)`, parent rows `parent_row[0..K)`,
     cumulative gate weights `cum_g[0..K)`, and GPU-resident count `k_gpu[0] = K` with
     zero host synchronization.
  3. Two-Tier Early-Exit `RefinementCore` & Concurrent Multi-Patch `Tree-AMR` Execution:
     - **Tier A (`width <= 128`):** Register-resident fused kernel executing
       `proj_x + proj_h -> 3-way (sin, steep SiLU, SiLU) basis -> PreNormResBlocks ->
       LayerNorm -> head -> scatter-add` in a single kernel launch (`2D` concurrent grid
       across all `M` patches when `C2PrototypePatchRouter` is active).
     - **Tier B (`width > 128`):** One-pass contiguous active packing + tiled Tensor-Core
       `tl.dot` kernels that immediately early-exit all CTAs `>= cdiv(k_gpu[0], BLOCK_M)`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_amr.gates import LocalizedZoomGate
from manifold_amr.router import C2PrototypePatchRouter

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _next_pow2_min16(n: int) -> int:
    if n <= 16:
        return 16
    return 1 << (n - 1).bit_length()


def _pad_multiple(n: int, mult: int) -> int:
    return ((max(1, n) + mult - 1) // mult) * mult


def _pad_2d(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    out = torch.zeros((rows, cols), device=t.device, dtype=t.dtype)
    r = min(rows, t.size(0))
    c = min(cols, t.size(1))
    out[:r, :c] = t[:r, :c]
    return out.contiguous()


def _pad_1d(t: torch.Tensor, length: int) -> torch.Tensor:
    out = torch.zeros((length,), device=t.device, dtype=t.dtype)
    n = min(length, t.numel())
    out[:n] = t.reshape(-1)[:n]
    return out.contiguous()


@dataclass
class FastGateCache:
    """Pre-folded and padded weight layout for 1-launch `LocalizedZoomGate` evaluation."""

    w1_x_t: torch.Tensor  # (pad16(in_dim), block_g) in compute dtype
    w1_h_scaled_t: torch.Tensor  # (pad32(feat_dim), block_g) with LayerNorm gamma folded
    b1_folded: torch.Tensor  # (block_g,) float32 with LayerNorm beta @ w1_h_t folded
    w2_t: torch.Tensor  # (block_g, block_g) in compute dtype
    b2: torch.Tensor  # (block_g,) float32
    w3: torch.Tensor  # (block_g,) float32
    b3: torch.Tensor  # (1,) float32
    in_dim: int
    feat_dim: int
    gate_hidden: int
    block_g: int


@dataclass
class FastCoreCache:
    """Pre-transposed and block-padded weights for 1-patch or M-patch `RefinementCore`s."""

    w_proj_x_t: torch.Tensor  # (M, pad16(in_dim), pad_w)
    w_proj_h_t: torch.Tensor  # (M, pad16(prev_width), pad_w)
    w_proj_xh_t: torch.Tensor  # (M, in_dim + prev_width, width) for Tier B (width > 128)
    b_proj_h: torch.Tensor  # (M, pad_w) float32
    ln_w: torch.Tensor  # (M, max(1, num_blocks), pad_w) float32
    ln_b: torch.Tensor  # (M, max(1, num_blocks), pad_w) float32
    w_fc1_t: torch.Tensor  # (M, max(1, num_blocks), pad_w, pad_w)
    b_fc1: torch.Tensor  # (M, max(1, num_blocks), pad_w) float32
    w_fc2_t: torch.Tensor  # (M, max(1, num_blocks), pad_w, pad_w)
    b_fc2: torch.Tensor  # (M, max(1, num_blocks), pad_w) float32
    norm_out_w: torch.Tensor  # (M, pad_w) float32
    norm_out_b: torch.Tensor  # (M, pad_w) float32
    w_head_t: torch.Tensor  # (M, pad_w, pad16(out_dim))
    b_head: torch.Tensor  # (M, pad16(out_dim)) float32
    num_patches: int
    in_dim: int
    prev_width: int
    width: int
    out_dim: int
    pad_w: int
    pad_out: int
    num_blocks: int
    wave_dim: int
    steep_dim: int
    freq_scale: float
    inv_sqrt_freq: float


@dataclass
class FastRouterCache:
    """Pre-packed `C2PrototypePatchRouter` parameters for GPU-resident patch dispatch."""

    proto_x_t: torch.Tensor  # (in_dim, block_p) float32
    proto_h_t: torch.Tensor  # (max(1, feat_dim), block_p) float32
    num_patches: int
    block_p: int
    in_dim: int
    feat_dim: int
    temp: float
    lse_beta: float
    delta: float


@dataclass
class FastLevelCache:
    """Complete zero-sync inference cache for one AMR level (or `NeuralAMRHead`)."""

    gate: FastGateCache | None  # None when always_open=True
    core: FastCoreCache
    router: FastRouterCache | None
    device: torch.device
    dtype: torch.dtype


@torch.no_grad()
def build_fast_gate_cache(gate: LocalizedZoomGate) -> FastGateCache | None:
    if gate.hidden_dim > 64:
        return None
    dtype = gate.fc1.weight.dtype
    in_dim = gate.in_dim
    feat_dim = gate.feat_dim
    gh = gate.hidden_dim
    block_g = _next_pow2_min16(gh)

    w1 = gate.fc1.weight.detach()  # (gh, in_dim + feat_dim)
    b1 = gate.fc1.bias.detach().float()
    w1_x_t = _pad_2d(w1[:, :in_dim].t(), _pad_multiple(in_dim, 16), block_g)

    if feat_dim > 0 and gate.norm_h is not None:
        w1_h_raw_t = w1[:, in_dim:].float().t()  # (feat_dim, gh)
        gamma = gate.norm_h.weight.detach().float()
        beta = gate.norm_h.bias.detach().float()
        w1_h_sc = (gamma.unsqueeze(-1) * w1_h_raw_t).to(dtype)
        b1_fold = b1 + (beta.unsqueeze(0) @ w1_h_raw_t).squeeze(0)
        w1_h_scaled_t = _pad_2d(w1_h_sc, _pad_multiple(feat_dim, 32), block_g)
    else:
        b1_fold = b1
        w1_h_scaled_t = torch.zeros((32, block_g), device=w1.device, dtype=dtype)

    b1_folded = _pad_1d(b1_fold, block_g)
    w2_t = _pad_2d(gate.fc2.weight.detach().t(), block_g, block_g)
    b2 = _pad_1d(gate.fc2.bias.detach().float(), block_g)
    w3 = _pad_1d(gate.fc3.weight.detach().float(), block_g)
    b3 = gate.fc3.bias.detach().float().reshape(1).contiguous()

    return FastGateCache(
        w1_x_t=w1_x_t,
        w1_h_scaled_t=w1_h_scaled_t,
        b1_folded=b1_folded,
        w2_t=w2_t,
        b2=b2,
        w3=w3,
        b3=b3,
        in_dim=in_dim,
        feat_dim=feat_dim,
        gate_hidden=gh,
        block_g=block_g,
    )


@torch.no_grad()
def build_fast_core_cache(cores: Sequence[nn.Module]) -> FastCoreCache:
    c0 = cores[0]
    in_dim = int(getattr(c0, "in_dim"))
    prev_width = int(getattr(c0, "prev_width"))
    width = int(getattr(c0, "width"))
    out_dim = int(getattr(c0, "out_dim"))
    num_blocks = int(getattr(c0, "num_blocks"))
    wave_dim = int(getattr(c0, "wave_dim"))
    steep_dim = int(getattr(c0, "steep_dim"))
    freq_scale = float(getattr(c0, "freq_scale"))
    inv_sqrt_freq = float(getattr(c0, "inv_sqrt_freq"))

    proj_h0: nn.Linear = getattr(c0, "proj_h")
    device = proj_h0.weight.device
    dtype = proj_h0.weight.dtype

    pad_w = _next_pow2_min16(width) if width <= 64 else _pad_multiple(width, 32)
    pad_in = _pad_multiple(in_dim, 16)
    pad_prev = _pad_multiple(max(1, prev_width), 16)
    pad_out = _pad_multiple(out_dim, 16)
    b_slots = max(1, num_blocks)

    wx_list, wh_list, wxh_list, bh_list = [], [], [], []
    lnw_list, lnb_list, fc1w_list, fc1b_list, fc2w_list, fc2b_list = [], [], [], [], [], []
    now_list, nob_list, hdw_list, hdb_list = [], [], [], []

    for core in cores:
        px: nn.Linear = getattr(core, "proj_x")
        ph: nn.Linear = getattr(core, "proj_h")
        wx_list.append(_pad_2d(px.weight.detach().t(), pad_in, pad_w))
        wh_list.append(_pad_2d(ph.weight.detach().t(), pad_prev, pad_w))
        wxh_list.append(torch.cat([px.weight.detach(), ph.weight.detach()], dim=1).t().contiguous())
        bh_list.append(_pad_1d(ph.bias.detach().float(), pad_w))

        blks: nn.ModuleList = getattr(core, "blocks")
        c_lnw, c_lnb, c_w1, c_b1, c_w2, c_b2 = [], [], [], [], [], []
        if num_blocks == 0:
            z1 = torch.zeros((pad_w,), device=device, dtype=torch.float32)
            z2 = torch.zeros((pad_w, pad_w), device=device, dtype=dtype)
            c_lnw.append(z1)
            c_lnb.append(z1)
            c_w1.append(z2)
            c_b1.append(z1)
            c_w2.append(z2)
            c_b2.append(z1)
        else:
            for blk in blks:
                b_norm: nn.LayerNorm = getattr(blk, "norm")
                b_fc1: nn.Linear = getattr(blk, "fc1")
                b_fc2: nn.Linear = getattr(blk, "fc2")
                c_lnw.append(_pad_1d(b_norm.weight.detach().float(), pad_w))
                c_lnb.append(_pad_1d(b_norm.bias.detach().float(), pad_w))
                c_w1.append(_pad_2d(b_fc1.weight.detach().t(), pad_w, pad_w))
                c_b1.append(_pad_1d(b_fc1.bias.detach().float(), pad_w))
                c_w2.append(_pad_2d(b_fc2.weight.detach().t(), pad_w, pad_w))
                c_b2.append(_pad_1d(b_fc2.bias.detach().float(), pad_w))

        lnw_list.append(torch.stack(c_lnw, dim=0))
        lnb_list.append(torch.stack(c_lnb, dim=0))
        fc1w_list.append(torch.stack(c_w1, dim=0))
        fc1b_list.append(torch.stack(c_b1, dim=0))
        fc2w_list.append(torch.stack(c_w2, dim=0))
        fc2b_list.append(torch.stack(c_b2, dim=0))

        nout: nn.LayerNorm = getattr(core, "norm_out")
        hd: nn.Linear = getattr(core, "head")
        now_list.append(_pad_1d(nout.weight.detach().float(), pad_w))
        nob_list.append(_pad_1d(nout.bias.detach().float(), pad_w))
        hdw_list.append(_pad_2d(hd.weight.detach().t(), pad_w, pad_out))
        hdb_list.append(_pad_1d(hd.bias.detach().float(), pad_out))

    assert len(lnw_list[0]) == b_slots
    return FastCoreCache(
        w_proj_x_t=torch.stack(wx_list, dim=0).contiguous(),
        w_proj_h_t=torch.stack(wh_list, dim=0).contiguous(),
        w_proj_xh_t=torch.stack(wxh_list, dim=0).contiguous(),
        b_proj_h=torch.stack(bh_list, dim=0).contiguous(),
        ln_w=torch.stack(lnw_list, dim=0).contiguous(),
        ln_b=torch.stack(lnb_list, dim=0).contiguous(),
        w_fc1_t=torch.stack(fc1w_list, dim=0).contiguous(),
        b_fc1=torch.stack(fc1b_list, dim=0).contiguous(),
        w_fc2_t=torch.stack(fc2w_list, dim=0).contiguous(),
        b_fc2=torch.stack(fc2b_list, dim=0).contiguous(),
        norm_out_w=torch.stack(now_list, dim=0).contiguous(),
        norm_out_b=torch.stack(nob_list, dim=0).contiguous(),
        w_head_t=torch.stack(hdw_list, dim=0).contiguous(),
        b_head=torch.stack(hdb_list, dim=0).contiguous(),
        num_patches=len(cores),
        in_dim=in_dim,
        prev_width=prev_width,
        width=width,
        out_dim=out_dim,
        pad_w=pad_w,
        pad_out=pad_out,
        num_blocks=num_blocks,
        wave_dim=wave_dim,
        steep_dim=steep_dim,
        freq_scale=freq_scale,
        inv_sqrt_freq=inv_sqrt_freq,
    )


@torch.no_grad()
def build_fast_router_cache(router: C2PrototypePatchRouter) -> FastRouterCache | None:
    if router.num_patches > 16:
        return None
    p = router.prototypes.detach().float()
    p = p * torch.rsqrt((p * p).sum(dim=-1, keepdim=True) + 1e-12)
    block_p = _next_pow2_min16(router.num_patches)
    px = _pad_2d(p[:, : router.in_dim].t(), _pad_multiple(router.in_dim, 16), block_p)
    if router.feat_dim > 0:
        ph = _pad_2d(p[:, router.in_dim :].t(), _pad_multiple(router.feat_dim, 16), block_p)
    else:
        ph = torch.zeros((16, block_p), device=p.device, dtype=torch.float32)
    delta = (math.log(float(router.num_patches)) / router.lse_beta) + router.margin_extra
    return FastRouterCache(
        proto_x_t=px,
        proto_h_t=ph,
        num_patches=router.num_patches,
        block_p=block_p,
        in_dim=router.in_dim,
        feat_dim=router.feat_dim,
        temp=router.temp,
        lse_beta=router.lse_beta,
        delta=delta,
    )


@torch.no_grad()
def build_fast_level_cache(
    gate: LocalizedZoomGate | None,
    cores: Sequence[nn.Module],
    router: C2PrototypePatchRouter | None = None,
) -> FastLevelCache | None:
    gate_c: FastGateCache | None = None
    if gate is not None:
        gate_c = build_fast_gate_cache(gate)
        if gate_c is None:
            return None
    router_c: FastRouterCache | None = None
    if router is not None and len(cores) > 1:
        router_c = build_fast_router_cache(router)
        if router_c is None:
            return None
    core_c = build_fast_core_cache(cores)
    proj_h0: nn.Linear = getattr(cores[0], "proj_h")
    return FastLevelCache(
        gate=gate_c,
        core=core_c,
        router=router_c,
        device=proj_h0.weight.device,
        dtype=proj_h0.weight.dtype,
    )


@dataclass
class AMRWorkspaceBuffers:
    """Immutable tensor bundle kept alive by any `CUDAGraph` capturing a zero-sync forward pass."""

    max_n: int
    max_w: int
    max_xh: int
    max_patches: int
    max_out: int
    g_flat: torch.Tensor
    cta_counts: torch.Tensor
    cta_offsets: torch.Tensor
    orig_idx_a: torch.Tensor
    orig_idx_b: torch.Tensor
    parent_row_buf: torch.Tensor
    cum_g_a: torch.Tensor
    cum_g_b: torch.Tensor
    k_a: torch.Tensor
    k_b: torch.Tensor
    h_buf_a: torch.Tensor
    h_buf_b: torch.Tensor
    xh_packed: torch.Tensor
    tier_b_h: torch.Tensor
    tier_b_ln: torch.Tensor
    tier_b_mid: torch.Tensor
    pi_flat: torch.Tensor
    patch_cta_counts: torch.Tensor
    patch_cta_offsets: torch.Tensor
    patch_k: torch.Tensor
    patch_act_row: torch.Tensor
    patch_dy_scratch: torch.Tensor
    patch_h_scratch: torch.Tensor


class AMRInferenceWorkspace:
    """Allocates and caches GPU-resident zero-sync workspaces without invalidating live `CUDAGraph`s."""

    def __init__(self) -> None:
        self._buf: AMRWorkspaceBuffers | None = None
        self._device: torch.device | None = None
        self._dtype: torch.dtype | None = None

    def get(
        self,
        n_samples: int,
        max_w: int,
        max_xh: int,
        max_patches: int,
        max_out: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AMRWorkspaceBuffers:
        cur = self._buf
        if (
            cur is not None
            and self._device == device
            and self._dtype == dtype
            and n_samples <= cur.max_n
            and max_w <= cur.max_w
            and max_xh <= cur.max_xh
            and max_patches <= cur.max_patches
            and max_out <= cur.max_out
        ):
            return cur

        alloc_n = max(n_samples, cur.max_n if cur is not None else 0, 64)
        alloc_w = max(max_w, cur.max_w if cur is not None else 0, 32)
        alloc_xh = max(max_xh, cur.max_xh if cur is not None else 0, 32)
        alloc_p = max(max_patches, cur.max_patches if cur is not None else 0, 1)
        alloc_o = max(max_out, cur.max_out if cur is not None else 0, 16)
        max_ctas = (alloc_n + 31) // 32 + 4

        need_tier_b = alloc_w > 64
        tb_n = alloc_n if need_tier_b else 1
        tb_w = alloc_w if need_tier_b else 1
        tb_xh = alloc_xh if need_tier_b else 1

        mp_n = alloc_n if alloc_p > 1 else 1
        mp_p = alloc_p if alloc_p > 1 else 1

        buf = AMRWorkspaceBuffers(
            max_n=alloc_n,
            max_w=alloc_w,
            max_xh=alloc_xh,
            max_patches=alloc_p,
            max_out=alloc_o,
            g_flat=torch.empty(alloc_n, device=device, dtype=torch.float32),
            cta_counts=torch.empty(max_ctas, device=device, dtype=torch.int32),
            cta_offsets=torch.empty(max_ctas, device=device, dtype=torch.int32),
            orig_idx_a=torch.empty(alloc_n, device=device, dtype=torch.int32),
            orig_idx_b=torch.empty(alloc_n, device=device, dtype=torch.int32),
            parent_row_buf=torch.empty(alloc_n, device=device, dtype=torch.int32),
            cum_g_a=torch.empty(alloc_n, device=device, dtype=torch.float32),
            cum_g_b=torch.empty(alloc_n, device=device, dtype=torch.float32),
            k_a=torch.empty(1, device=device, dtype=torch.int32),
            k_b=torch.empty(1, device=device, dtype=torch.int32),
            h_buf_a=torch.empty((alloc_n, alloc_w), device=device, dtype=dtype),
            h_buf_b=torch.empty((alloc_n, alloc_w), device=device, dtype=dtype),
            xh_packed=torch.empty((tb_n, tb_xh), device=device, dtype=dtype),
            tier_b_h=torch.empty((tb_n, tb_w), device=device, dtype=dtype),
            tier_b_ln=torch.empty((tb_n, tb_w), device=device, dtype=dtype),
            tier_b_mid=torch.empty((tb_n, tb_w), device=device, dtype=dtype),
            pi_flat=torch.empty((mp_n, _next_pow2_min16(mp_p)), device=device, dtype=torch.float32),
            patch_cta_counts=torch.empty((mp_p, max_ctas), device=device, dtype=torch.int32),
            patch_cta_offsets=torch.empty((mp_p, max_ctas), device=device, dtype=torch.int32),
            patch_k=torch.empty(mp_p, device=device, dtype=torch.int32),
            patch_act_row=torch.empty((mp_p, mp_n), device=device, dtype=torch.int32),
            patch_dy_scratch=torch.empty((mp_p, mp_n, alloc_o), device=device, dtype=torch.float32),
            patch_h_scratch=torch.empty((mp_p, mp_n, alloc_w), device=device, dtype=torch.float32),
        )
        self._buf = buf
        self._device = device
        self._dtype = dtype
        return buf


# =========================================================================
# Pure-PyTorch Packed Reference Path (Validates Cache Folding on CPU/GPU)
# =========================================================================
def _eval_packed_gate_pytorch(
    x_sub: torch.Tensor,
    h_sub: torch.Tensor,
    gc: FastGateCache,
) -> torch.Tensor:
    z1 = x_sub.matmul(gc.w1_x_t[: gc.in_dim, : gc.gate_hidden]).float()
    if gc.feat_dim > 0:
        hf = h_sub.float()
        mean_h = hf.mean(dim=-1, keepdim=True)
        var_h = ((hf - mean_h) ** 2).mean(dim=-1, keepdim=True)
        h_std = ((hf - mean_h) * torch.rsqrt(var_h + 1e-5)).to(x_sub.dtype)
        z1 = z1 + h_std.matmul(gc.w1_h_scaled_t[: gc.feat_dim, : gc.gate_hidden]).float()
    z1 = z1 + gc.b1_folded[: gc.gate_hidden]
    a1 = F.silu(z1).to(x_sub.dtype)
    z2 = a1.matmul(gc.w2_t[: gc.gate_hidden, : gc.gate_hidden]).float() + gc.b2[: gc.gate_hidden]
    a2 = F.silu(z2)
    logits = a2.matmul(gc.w3[: gc.gate_hidden]) + gc.b3
    p = torch.sigmoid(logits)
    t = torch.clamp(2.5 * p - 1.25, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _eval_packed_single_core_pytorch(
    x_sub: torch.Tensor,
    h_sub: torch.Tensor,
    cc: FastCoreCache,
    p_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = cc.width
    z = (
        x_sub.matmul(cc.w_proj_x_t[p_idx, : cc.in_dim, :w]).float()
        + h_sub.matmul(cc.w_proj_h_t[p_idx, : cc.prev_width, :w]).float()
        + cc.b_proj_h[p_idx, :w]
    )
    zw = z[:, : cc.wave_dim]
    zk = z[:, cc.wave_dim : cc.steep_dim]
    zc = z[:, cc.steep_dim :]
    h = torch.cat(
        [
            torch.sin(cc.freq_scale * zw),
            F.silu(cc.freq_scale * zk) * cc.inv_sqrt_freq,
            F.silu(zc),
        ],
        dim=-1,
    )
    for b in range(cc.num_blocks):
        hm = h.mean(dim=-1, keepdim=True)
        hv = ((h - hm) ** 2).mean(dim=-1, keepdim=True)
        h_ln = ((h - hm) * torch.rsqrt(hv + 1e-5) * cc.ln_w[p_idx, b, :w] + cc.ln_b[p_idx, b, :w]).to(x_sub.dtype)
        u = h_ln.matmul(cc.w_fc1_t[p_idx, b, :w, :w]).float() + cc.b_fc1[p_idx, b, :w]
        u_act = F.silu(u).to(x_sub.dtype)
        h = h + u_act.matmul(cc.w_fc2_t[p_idx, b, :w, :w]).float() + cc.b_fc2[p_idx, b, :w]

    hm = h.mean(dim=-1, keepdim=True)
    hv = ((h - hm) ** 2).mean(dim=-1, keepdim=True)
    h_norm_f = (h - hm) * torch.rsqrt(hv + 1e-5) * cc.norm_out_w[p_idx, :w] + cc.norm_out_b[p_idx, :w]
    h_norm = h_norm_f.to(x_sub.dtype)
    dy = h_norm.matmul(cc.w_head_t[p_idx, :w, : cc.out_dim]).float() + cc.b_head[p_idx, : cc.out_dim]
    return dy.to(x_sub.dtype), h_norm


def packed_pytorch_head_forward(
    x_flat: torch.Tensor,
    h_flat: torch.Tensor,
    cache: FastLevelCache,
    mask_flat: torch.Tensor | None = None,
) -> torch.Tensor:
    n_tot = x_flat.size(0)
    corr = torch.zeros((n_tot, cache.core.out_dim), device=x_flat.device, dtype=x_flat.dtype)
    if n_tot == 0:
        return corr
    assert cache.gate is not None
    g = _eval_packed_gate_pytorch(x_flat, h_flat, cache.gate)
    if mask_flat is not None:
        g = torch.where(mask_flat.bool(), g, torch.zeros_like(g))
    act = g > 0.0
    if bool(act.any()):
        dy, _ = _eval_packed_single_core_pytorch(x_flat[act], h_flat[act], cache.core, 0)
        corr[act] = (g[act].unsqueeze(-1) * dy.float()).to(x_flat.dtype)
    return corr


def packed_pytorch_levels_forward(
    x_flat: torch.Tensor,
    y_base: torch.Tensor,
    h_base: torch.Tensor,
    level_caches: list[FastLevelCache],
) -> torch.Tensor:
    n_tot = x_flat.size(0)
    y_out = y_base.clone()
    if n_tot == 0 or not level_caches:
        return y_out
    act_idx = torch.arange(n_tot, device=x_flat.device)
    cum_g = torch.ones((n_tot,), device=x_flat.device, dtype=torch.float32)
    h_cur = h_base
    for lc in level_caches:
        if act_idx.numel() == 0:
            break
        x_sub = x_flat[act_idx]
        if lc.gate is not None:
            g = _eval_packed_gate_pytorch(x_sub, h_cur, lc.gate)
            open_m = g > 0.0
            if not bool(open_m.any()):
                break
            act_idx = act_idx[open_m]
            cum_g = cum_g[open_m] * g[open_m]
            x_sub = x_sub[open_m]
            h_cur = h_cur[open_m]

        if lc.router is None or lc.core.num_patches == 1:
            dy, h_cur = _eval_packed_single_core_pytorch(x_sub, h_cur, lc.core, 0)
        else:
            rc = lc.router
            xf = x_sub.float()
            ux = xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 0.25)
            if rc.feat_dim > 0:
                hf = h_cur.float()
                uh = hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + 0.25)
                ft = torch.cat([0.8660254 * ux, 0.5 * uh], dim=-1)
                u = ft * torch.rsqrt((ft * ft).sum(dim=-1, keepdim=True) + 1e-6)
                scores = rc.temp * (
                    u[:, : rc.in_dim].matmul(rc.proto_x_t[: rc.in_dim, : rc.num_patches])
                    + u[:, rc.in_dim :].matmul(rc.proto_h_t[: rc.feat_dim, : rc.num_patches])
                )
            else:
                scores = rc.temp * ux.matmul(rc.proto_x_t[: rc.in_dim, : rc.num_patches])
            s_lse = torch.logsumexp(rc.lse_beta * scores, dim=-1, keepdim=True) / rc.lse_beta
            t = torch.clamp((scores - s_lse + rc.delta) / rc.delta, 0.0, 1.0)
            w_raw = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
            pi = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            dy_acc = torch.zeros((x_sub.size(0), lc.core.out_dim), device=x_sub.device, dtype=torch.float32)
            h_acc = torch.zeros((x_sub.size(0), lc.core.width), device=x_sub.device, dtype=torch.float32)
            for m in range(lc.core.num_patches):
                pm = pi[:, m] > 0.0
                if bool(pm.any()):
                    dy_m, h_m = _eval_packed_single_core_pytorch(x_sub[pm], h_cur[pm], lc.core, m)
                    wm = pi[pm, m : m + 1]
                    dy_acc[pm] = dy_acc[pm] + wm * dy_m.float()
                    h_acc[pm] = h_acc[pm] + wm * h_m.float()
            dy = dy_acc.to(x_flat.dtype)
            h_cur = h_acc.to(x_flat.dtype)

        y_out[act_idx] = y_out[act_idx] + (cum_g.unsqueeze(-1) * dy.float()).to(y_out.dtype)
    return y_out


# =========================================================================
# Zero-Sync CUDA-Graph-Safe Triton Kernels
# =========================================================================
if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _fused_localized_gate_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        h_ptr,
        reach_orig_idx_ptr,
        k_reach_ptr,
        mask_ptr,
        w1_x_t_ptr,
        w1_h_t_ptr,
        b1_ptr,
        w2_t_ptr,
        b2_ptr,
        w3_ptr,
        b3_ptr,
        g_flat_ptr,
        cta_counts_ptr,
        n_max,
        in_dim,
        feat_dim,
        gate_hidden,
        stride_xm,
        stride_hm,
        stride_w1xk,
        stride_w1hk,
        stride_w2k,
        REACH_ALL: tl.constexpr,
        HAS_FEAT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        IS_FP32: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        if REACH_ALL:
            k_reach = n_max
        else:
            k_reach = tl.load(k_reach_ptr)
        if pid_m * BLOCK_M >= k_reach:
            tl.store(cta_counts_ptr + pid_m, 0)
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = offs_m < k_reach
        if REACH_ALL:
            orig_idx = offs_m
        else:
            orig_idx = tl.load(reach_orig_idx_ptr + offs_m, mask=row_mask, other=0)

        offs_g = tl.arange(0, BLOCK_G)
        g_mask = offs_g < gate_hidden
        z1 = tl.load(b1_ptr + offs_g, mask=g_mask, other=0.0).to(tl.float32)[None, :]
        z1 = tl.broadcast_to(z1, (BLOCK_M, BLOCK_G))

        offs_kx = tl.arange(0, 16)
        for k0 in range(0, in_dim, 16):
            kx_mask = (k0 + offs_kx) < in_dim
            x_tile = tl.load(
                x_ptr + orig_idx[:, None] * stride_xm + (k0 + offs_kx)[None, :],
                mask=row_mask[:, None] & kx_mask[None, :],
                other=0.0,
            )
            wx_tile = tl.load(
                w1_x_t_ptr + (k0 + offs_kx)[:, None] * stride_w1xk + offs_g[None, :],
                mask=kx_mask[:, None] & g_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                z1 = tl.dot(x_tile, wx_tile, z1, input_precision="tf32" if ALLOW_TF32 else "ieee")
            else:
                z1 = tl.dot(x_tile, wx_tile, z1)

        if HAS_FEAT:
            sum_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
            offs_kh = tl.arange(0, 32)
            for f0 in range(0, feat_dim, 32):
                fh_mask = (f0 + offs_kh) < feat_dim
                h_chunk = tl.load(
                    h_ptr + offs_m[:, None] * stride_hm + (f0 + offs_kh)[None, :],
                    mask=row_mask[:, None] & fh_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sum_h += tl.sum(h_chunk, axis=1)
            mean_h = sum_h / feat_dim

            var_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for f0 in range(0, feat_dim, 32):
                fh_mask = (f0 + offs_kh) < feat_dim
                h_chunk = tl.load(
                    h_ptr + offs_m[:, None] * stride_hm + (f0 + offs_kh)[None, :],
                    mask=row_mask[:, None] & fh_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                diff = tl.where(row_mask[:, None] & fh_mask[None, :], h_chunk - mean_h[:, None], 0.0)
                var_acc += tl.sum(diff * diff, axis=1)
            inv_std = tl.rsqrt(var_acc / feat_dim + 1e-5)

            for f0 in range(0, feat_dim, 32):
                fh_mask = (f0 + offs_kh) < feat_dim
                h_chunk = tl.load(
                    h_ptr + offs_m[:, None] * stride_hm + (f0 + offs_kh)[None, :],
                    mask=row_mask[:, None] & fh_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                h_norm = tl.where(
                    row_mask[:, None] & fh_mask[None, :],
                    (h_chunk - mean_h[:, None]) * inv_std[:, None],
                    0.0,
                ).to(w1_h_t_ptr.dtype.element_ty)
                wh_tile = tl.load(
                    w1_h_t_ptr + (f0 + offs_kh)[:, None] * stride_w1hk + offs_g[None, :],
                    mask=fh_mask[:, None] & g_mask[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    z1 = tl.dot(h_norm, wh_tile, z1, input_precision="tf32" if ALLOW_TF32 else "ieee")
                else:
                    z1 = tl.dot(h_norm, wh_tile, z1)

        a1 = tl.where(g_mask[None, :], z1 * tl.sigmoid(z1), 0.0).to(w2_t_ptr.dtype.element_ty)
        w2 = tl.load(w2_t_ptr + offs_g[:, None] * stride_w2k + offs_g[None, :])
        b2 = tl.load(b2_ptr + offs_g, mask=g_mask, other=0.0).to(tl.float32)
        if IS_FP32:
            z2 = tl.dot(a1, w2, input_precision="tf32" if ALLOW_TF32 else "ieee") + b2[None, :]
        else:
            z2 = tl.dot(a1, w2) + b2[None, :]

        a2 = tl.where(g_mask[None, :], z2 * tl.sigmoid(z2), 0.0)
        w3 = tl.load(w3_ptr + offs_g, mask=g_mask, other=0.0).to(tl.float32)
        b3 = tl.load(b3_ptr).to(tl.float32)
        logit = tl.sum(a2 * w3[None, :], axis=1) + b3

        p = tl.sigmoid(logit)
        t = tl.minimum(tl.maximum(2.5 * p - 1.25, 0.0), 1.0)
        g_val = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

        if HAS_MASK:
            m_ok = tl.load(mask_ptr + orig_idx, mask=row_mask, other=0).to(tl.int1)
            g_val = tl.where(m_ok, g_val, 0.0)

        g_val = tl.where(row_mask, g_val, 0.0)
        tl.store(g_flat_ptr + offs_m, g_val, mask=row_mask)
        act_cnt = tl.sum((g_val > 0.0).to(tl.int32), axis=0)
        tl.store(cta_counts_ptr + pid_m, act_cnt)

    @triton.jit  # type: ignore[untyped-decorator]
    def _scan_cta_offsets_kernel(  # type: ignore[no-untyped-def]
        cta_counts_ptr,
        cta_offsets_ptr,
        k_out_ptr,
        num_ctas,
        BLOCK_C: tl.constexpr,
    ):
        offs_base = tl.arange(0, BLOCK_C)
        running = 0
        for s in range(0, num_ctas, BLOCK_C):
            offs = s + offs_base
            m = offs < num_ctas
            c = tl.load(cta_counts_ptr + offs, mask=m, other=0).to(tl.int32)
            inc = tl.cumsum(c, axis=0)
            chunk_sum = tl.sum(c, axis=0)
            tl.store(cta_offsets_ptr + offs, running + inc - c, mask=m)
            running += chunk_sum
        tl.store(k_out_ptr, running)

    @triton.jit  # type: ignore[untyped-decorator]
    def _scatter_active_indices_kernel(  # type: ignore[no-untyped-def]
        g_flat_ptr,
        cta_counts_ptr,
        cta_offsets_ptr,
        reach_orig_idx_ptr,
        cum_g_in_ptr,
        k_reach_ptr,
        out_orig_idx_ptr,
        out_parent_row_ptr,
        out_cum_g_ptr,
        n_max,
        REACH_ALL: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        cnt = tl.load(cta_counts_ptr + pid_m)
        if cnt <= 0:
            return
        k_reach = n_max if REACH_ALL else tl.load(k_reach_ptr)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m = offs < k_reach
        g_val = tl.load(g_flat_ptr + offs, mask=m, other=0.0).to(tl.float32)
        act = m & (g_val > 0.0)
        act_i32 = act.to(tl.int32)
        base = tl.load(cta_offsets_ptr + pid_m)
        dst = base + tl.cumsum(act_i32, axis=0) - 1

        if REACH_ALL:
            orig_idx = offs
            eff_g = g_val
        else:
            orig_idx = tl.load(reach_orig_idx_ptr + offs, mask=act, other=0)
            prev_g = tl.load(cum_g_in_ptr + offs, mask=act, other=1.0).to(tl.float32)
            eff_g = prev_g * g_val

        tl.store(out_orig_idx_ptr + dst, orig_idx, mask=act)
        tl.store(out_parent_row_ptr + dst, offs, mask=act)
        tl.store(out_cum_g_ptr + dst, eff_g, mask=act)

    @triton.jit  # type: ignore[untyped-decorator]
    def _init_always_open_reach_kernel(  # type: ignore[no-untyped-def]
        orig_idx_ptr,
        parent_row_ptr,
        cum_g_ptr,
        k_ptr,
        n_max,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m = offs < n_max
        tl.store(orig_idx_ptr + offs, offs, mask=m)
        tl.store(parent_row_ptr + offs, offs, mask=m)
        tl.store(cum_g_ptr + offs, 1.0, mask=m)
        if pid_m == 0:
            tl.store(k_ptr, n_max)

    @triton.jit  # type: ignore[untyped-decorator]
    def _copy_parent_identity_kernel(  # type: ignore[no-untyped-def]
        k_in_ptr,
        parent_row_ptr,
        k_out_ptr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        k_tot = tl.load(k_in_ptr)
        if pid_m == 0:
            tl.store(k_out_ptr, k_tot)
        if pid_m * BLOCK_M >= k_tot:
            return
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.store(parent_row_ptr + offs, offs, mask=offs < k_tot)

    # -----------------------------------------------------------------
    # Tier A (`width <= 128`): Register-Resident Fused `RefinementCore`
    # -----------------------------------------------------------------
    @triton.jit  # type: ignore[untyped-decorator]
    def _fused_refinement_core_small_w_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        h_prev_ptr,
        orig_idx_ptr,
        parent_row_ptr,
        cum_g_ptr,
        k_ptr,
        patch_act_row_ptr,
        w_proj_x_ptr,
        w_proj_h_ptr,
        b_proj_h_ptr,
        ln_w_ptr,
        ln_b_ptr,
        w_fc1_ptr,
        b_fc1_ptr,
        w_fc2_ptr,
        b_fc2_ptr,
        norm_out_w_ptr,
        norm_out_b_ptr,
        w_head_ptr,
        b_head_ptr,
        y_out_ptr,
        h_next_ptr,
        in_dim,
        prev_width,
        width,
        out_dim,
        wave_dim,
        steep_dim,
        freq_scale,
        inv_sqrt_freq,
        stride_xm,
        stride_hpm,
        stride_par_p,
        stride_wx_p,
        stride_wx_k,
        stride_wh_p,
        stride_wh_k,
        stride_bh_p,
        stride_ln_p,
        stride_ln_b,
        stride_fc_p,
        stride_fc_b,
        stride_fc_k,
        stride_fcb_p,
        stride_fcb_b,
        stride_no_p,
        stride_hd_p,
        stride_hd_k,
        stride_hdb_p,
        stride_ym,
        stride_yp_p,
        stride_hnm,
        stride_hnp_p,
        NUM_BLOCKS: tl.constexpr,
        MULTIPATCH: tl.constexpr,
        ACCUMULATE_Y: tl.constexpr,
        WRITE_H_NEXT: tl.constexpr,
        IS_FP32: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_p = tl.program_id(axis=1) if MULTIPATCH else 0
        k_tot = tl.load(k_ptr + pid_p) if MULTIPATCH else tl.load(k_ptr)
        if pid_m * BLOCK_M >= k_tot:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = offs_m < k_tot
        if MULTIPATCH:
            act_row = tl.load(patch_act_row_ptr + pid_p * stride_par_p + offs_m, mask=row_mask, other=0)
        else:
            act_row = offs_m

        orig_idx = tl.load(orig_idx_ptr + act_row, mask=row_mask, other=0)
        p_row = tl.load(parent_row_ptr + act_row, mask=row_mask, other=0)

        offs_w = tl.arange(0, BLOCK_W)
        w_mask = offs_w < width
        z = tl.load(b_proj_h_ptr + pid_p * stride_bh_p + offs_w, mask=w_mask, other=0.0).to(tl.float32)[None, :]
        z = tl.broadcast_to(z, (BLOCK_M, BLOCK_W))

        offs_k16 = tl.arange(0, 16)
        for k0 in range(0, in_dim, 16):
            km = (k0 + offs_k16) < in_dim
            xt = tl.load(
                x_ptr + orig_idx[:, None] * stride_xm + (k0 + offs_k16)[None, :],
                mask=row_mask[:, None] & km[None, :],
                other=0.0,
            )
            wx = tl.load(
                w_proj_x_ptr + pid_p * stride_wx_p + (k0 + offs_k16)[:, None] * stride_wx_k + offs_w[None, :],
                mask=km[:, None] & w_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                z = tl.dot(xt, wx, z, input_precision="tf32" if ALLOW_TF32 else "ieee")
            else:
                z = tl.dot(xt, wx, z)

        for k0 in range(0, prev_width, 16):
            km = (k0 + offs_k16) < prev_width
            ht = tl.load(
                h_prev_ptr + p_row[:, None] * stride_hpm + (k0 + offs_k16)[None, :],
                mask=row_mask[:, None] & km[None, :],
                other=0.0,
            )
            wh = tl.load(
                w_proj_h_ptr + pid_p * stride_wh_p + (k0 + offs_k16)[:, None] * stride_wh_k + offs_w[None, :],
                mask=km[:, None] & w_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                z = tl.dot(ht, wh, z, input_precision="tf32" if ALLOW_TF32 else "ieee")
            else:
                z = tl.dot(ht, wh, z)

        zs = freq_scale * z
        hw = tl.math.sin(zs)
        hk = (zs * tl.sigmoid(zs)) * inv_sqrt_freq
        hc = z * tl.sigmoid(z)
        h = tl.where(offs_w[None, :] < wave_dim, hw, tl.where(offs_w[None, :] < steep_dim, hk, hc))
        h = tl.where(row_mask[:, None] & w_mask[None, :], h, 0.0)

        for b_idx in tl.static_range(0, NUM_BLOCKS):
            hm = tl.sum(h, axis=1) / width
            diff = tl.where(w_mask[None, :], h - hm[:, None], 0.0)
            hv = tl.sum(diff * diff, axis=1) / width
            lw = tl.load(ln_w_ptr + pid_p * stride_ln_p + b_idx * stride_ln_b + offs_w, mask=w_mask, other=0.0)
            lb = tl.load(ln_b_ptr + pid_p * stride_ln_p + b_idx * stride_ln_b + offs_w, mask=w_mask, other=0.0)
            h_ln = tl.where(
                row_mask[:, None] & w_mask[None, :],
                diff * tl.rsqrt(hv[:, None] + 1e-5) * lw[None, :] + lb[None, :],
                0.0,
            ).to(w_fc1_ptr.dtype.element_ty)

            w1 = tl.load(
                w_fc1_ptr + pid_p * stride_fc_p + b_idx * stride_fc_b + offs_w[:, None] * stride_fc_k + offs_w[None, :]
            )
            b1 = tl.load(b_fc1_ptr + pid_p * stride_fcb_p + b_idx * stride_fcb_b + offs_w, mask=w_mask, other=0.0)
            if IS_FP32:
                u = tl.dot(h_ln, w1, input_precision="tf32" if ALLOW_TF32 else "ieee") + b1[None, :]
            else:
                u = tl.dot(h_ln, w1) + b1[None, :]
            u_act = tl.where(row_mask[:, None] & w_mask[None, :], u * tl.sigmoid(u), 0.0).to(w_fc2_ptr.dtype.element_ty)

            w2 = tl.load(
                w_fc2_ptr + pid_p * stride_fc_p + b_idx * stride_fc_b + offs_w[:, None] * stride_fc_k + offs_w[None, :]
            )
            b2 = tl.load(b_fc2_ptr + pid_p * stride_fcb_p + b_idx * stride_fcb_b + offs_w, mask=w_mask, other=0.0)
            if IS_FP32:
                du = tl.dot(u_act, w2, input_precision="tf32" if ALLOW_TF32 else "ieee") + b2[None, :]
            else:
                du = tl.dot(u_act, w2) + b2[None, :]
            h = tl.where(row_mask[:, None] & w_mask[None, :], h + du, 0.0)

        hm_o = tl.sum(h, axis=1) / width
        diff_o = tl.where(w_mask[None, :], h - hm_o[:, None], 0.0)
        hv_o = tl.sum(diff_o * diff_o, axis=1) / width
        now = tl.load(norm_out_w_ptr + pid_p * stride_no_p + offs_w, mask=w_mask, other=0.0)
        nob = tl.load(norm_out_b_ptr + pid_p * stride_no_p + offs_w, mask=w_mask, other=0.0)
        h_norm_f = tl.where(
            row_mask[:, None] & w_mask[None, :],
            diff_o * tl.rsqrt(hv_o[:, None] + 1e-5) * now[None, :] + nob[None, :],
            0.0,
        )
        h_norm = h_norm_f.to(w_head_ptr.dtype.element_ty)

        if WRITE_H_NEXT:
            if MULTIPATCH:
                hn_ptrs = h_next_ptr + pid_p * stride_hnp_p + act_row[:, None] * stride_hnm + offs_w[None, :]
                tl.store(hn_ptrs, h_norm_f, mask=row_mask[:, None] & w_mask[None, :])
            else:
                hn_ptrs = h_next_ptr + act_row[:, None] * stride_hnm + offs_w[None, :]
                tl.store(hn_ptrs, h_norm, mask=row_mask[:, None] & w_mask[None, :])

        if not MULTIPATCH:
            eff_g = tl.load(cum_g_ptr + act_row, mask=row_mask, other=0.0).to(tl.float32)

        offs_o16 = tl.arange(0, 16)
        for o0 in range(0, out_dim, 16):
            om = (o0 + offs_o16) < out_dim
            whd = tl.load(
                w_head_ptr + pid_p * stride_hd_p + offs_w[:, None] * stride_hd_k + (o0 + offs_o16)[None, :],
                mask=w_mask[:, None] & om[None, :],
                other=0.0,
            )
            bhd = tl.load(b_head_ptr + pid_p * stride_hdb_p + (o0 + offs_o16), mask=om, other=0.0)
            if IS_FP32:
                dy = tl.dot(h_norm, whd, input_precision="tf32" if ALLOW_TF32 else "ieee") + bhd[None, :]
            else:
                dy = tl.dot(h_norm, whd) + bhd[None, :]

            st_mask = row_mask[:, None] & om[None, :]
            if MULTIPATCH:
                yp_ptrs = y_out_ptr + pid_p * stride_yp_p + act_row[:, None] * stride_ym + (o0 + offs_o16)[None, :]
                tl.store(yp_ptrs, dy, mask=st_mask)
            elif ACCUMULATE_Y:
                y_ptrs = y_out_ptr + orig_idx[:, None] * stride_ym + (o0 + offs_o16)[None, :]
                y_prev = tl.load(y_ptrs, mask=st_mask, other=0.0).to(tl.float32)
                tl.store(y_ptrs, (y_prev + eff_g[:, None] * dy).to(y_out_ptr.dtype.element_ty), mask=st_mask)
            else:
                y_ptrs = y_out_ptr + orig_idx[:, None] * stride_ym + (o0 + offs_o16)[None, :]
                tl.store(y_ptrs, (eff_g[:, None] * dy).to(y_out_ptr.dtype.element_ty), mask=st_mask)

    # -----------------------------------------------------------------
    # Multi-Patch `Tree-AMR` Router, Compaction & Parallel Reduction
    # -----------------------------------------------------------------
    @triton.jit  # type: ignore[untyped-decorator]
    def _fused_patch_router_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        h_prev_ptr,
        orig_idx_ptr,
        parent_row_ptr,
        k_ptr,
        proto_x_t_ptr,
        proto_h_t_ptr,
        pi_flat_ptr,
        patch_cta_counts_ptr,
        in_dim,
        feat_dim,
        num_patches,
        temp,
        lse_beta,
        delta,
        stride_xm,
        stride_hpm,
        stride_pxk,
        stride_phk,
        stride_pim,
        stride_pcc_p,
        HAS_FEAT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        k_tot = tl.load(k_ptr)
        if pid_m * BLOCK_M >= k_tot:
            for m in tl.static_range(0, BLOCK_P):
                if m < num_patches:
                    tl.store(patch_cta_counts_ptr + m * stride_pcc_p + pid_m, 0)
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = offs_m < k_tot
        orig_idx = tl.load(orig_idx_ptr + offs_m, mask=row_mask, other=0)
        p_row = tl.load(parent_row_ptr + offs_m, mask=row_mask, other=0)

        offs_p = tl.arange(0, BLOCK_P)
        p_mask = offs_p < num_patches

        norm_x_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dot_x = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
        offs_k = tl.arange(0, 16)
        for k0 in range(0, in_dim, 16):
            km = (k0 + offs_k) < in_dim
            xc = tl.load(
                x_ptr + orig_idx[:, None] * stride_xm + (k0 + offs_k)[None, :],
                mask=row_mask[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            norm_x_sq += tl.sum(xc * xc, axis=1)
            px = tl.load(
                proto_x_t_ptr + (k0 + offs_k)[:, None] * stride_pxk + offs_p[None, :],
                mask=km[:, None] & p_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dot_x = tl.dot(xc, px, dot_x, input_precision="ieee")
        inv_nx = tl.rsqrt(norm_x_sq + 0.25)

        if HAS_FEAT:
            norm_h_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
            dot_h = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
            for f0 in range(0, feat_dim, 16):
                fm = (f0 + offs_k) < feat_dim
                hc = tl.load(
                    h_prev_ptr + p_row[:, None] * stride_hpm + (f0 + offs_k)[None, :],
                    mask=row_mask[:, None] & fm[None, :],
                    other=0.0,
                ).to(tl.float32)
                norm_h_sq += tl.sum(hc * hc, axis=1)
                ph = tl.load(
                    proto_h_t_ptr + (f0 + offs_k)[:, None] * stride_phk + offs_p[None, :],
                    mask=fm[:, None] & p_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot_h = tl.dot(hc, ph, dot_h, input_precision="ieee")
            inv_nh = tl.rsqrt(norm_h_sq + 0.25)
            ux_norm_sq = norm_x_sq * (inv_nx * inv_nx)
            uh_norm_sq = norm_h_sq * (inv_nh * inv_nh)
            inv_ft = tl.rsqrt(0.75 * ux_norm_sq + 0.25 * uh_norm_sq + 1e-6)
            raw_cos = (0.8660254 * inv_nx[:, None] * dot_x + 0.5 * inv_nh[:, None] * dot_h) * inv_ft[:, None]
        else:
            raw_cos = inv_nx[:, None] * dot_x

        scores = temp * raw_cos
        bs = tl.where(p_mask[None, :], lse_beta * scores, -1.0e20)
        b_max = tl.max(bs, axis=1)
        s_lse = (b_max + tl.math.log(tl.sum(tl.math.exp(bs - b_max[:, None]), axis=1))) / lse_beta

        t = tl.minimum(tl.maximum((scores - s_lse[:, None] + delta) / delta, 0.0), 1.0)
        w_raw = tl.where(p_mask[None, :], t * t * t * (10.0 + t * (-15.0 + 6.0 * t)), 0.0)
        w_sum = tl.maximum(tl.sum(w_raw, axis=1), 1e-8)
        pi = tl.where(row_mask[:, None] & p_mask[None, :], w_raw / w_sum[:, None], 0.0)

        tl.store(
            pi_flat_ptr + offs_m[:, None] * stride_pim + offs_p[None, :],
            pi,
            mask=row_mask[:, None] & p_mask[None, :],
        )
        act_mat = (pi > 0.0).to(tl.int32)
        cnts = tl.sum(act_mat, axis=0)
        tl.store(patch_cta_counts_ptr + offs_p * stride_pcc_p + pid_m, cnts, mask=p_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _scan_multipatch_cta_offsets_kernel(  # type: ignore[no-untyped-def]
        patch_cta_counts_ptr,
        patch_cta_offsets_ptr,
        patch_k_ptr,
        num_ctas,
        stride_p,
        BLOCK_C: tl.constexpr,
    ):
        pid_p = tl.program_id(axis=0)
        offs_base = tl.arange(0, BLOCK_C)
        running = 0
        for s in range(0, num_ctas, BLOCK_C):
            offs = s + offs_base
            m = offs < num_ctas
            c = tl.load(patch_cta_counts_ptr + pid_p * stride_p + offs, mask=m, other=0).to(tl.int32)
            inc = tl.cumsum(c, axis=0)
            csum = tl.sum(c, axis=0)
            tl.store(patch_cta_offsets_ptr + pid_p * stride_p + offs, running + inc - c, mask=m)
            running += csum
        tl.store(patch_k_ptr + pid_p, running)

    @triton.jit  # type: ignore[untyped-decorator]
    def _scatter_multipatch_indices_kernel(  # type: ignore[no-untyped-def]
        pi_flat_ptr,
        patch_cta_counts_ptr,
        patch_cta_offsets_ptr,
        k_ptr,
        patch_act_row_ptr,
        stride_pim,
        stride_pcc_p,
        stride_par_p,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_p = tl.program_id(axis=1)
        cnt = tl.load(patch_cta_counts_ptr + pid_p * stride_pcc_p + pid_m)
        if cnt <= 0:
            return
        k_tot = tl.load(k_ptr)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m = offs < k_tot
        pi_val = tl.load(pi_flat_ptr + offs * stride_pim + pid_p, mask=m, other=0.0)
        act = m & (pi_val > 0.0)
        base = tl.load(patch_cta_offsets_ptr + pid_p * stride_pcc_p + pid_m)
        dst = base + tl.cumsum(act.to(tl.int32), axis=0) - 1
        tl.store(patch_act_row_ptr + pid_p * stride_par_p + dst, offs, mask=act)

    @triton.jit  # type: ignore[untyped-decorator]
    def _reduce_multipatch_epilogue_kernel(  # type: ignore[no-untyped-def]
        pi_flat_ptr,
        orig_idx_ptr,
        cum_g_ptr,
        k_ptr,
        patch_dy_ptr,
        patch_h_ptr,
        y_out_ptr,
        h_next_ptr,
        out_dim,
        width,
        stride_pim,
        stride_pd_p,
        stride_pd_m,
        stride_ph_p,
        stride_ph_m,
        stride_ym,
        stride_hnm,
        NUM_PATCHES: tl.constexpr,
        WRITE_H_NEXT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_COL: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        k_tot = tl.load(k_ptr)
        if pid_m * BLOCK_M >= k_tot:
            return
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = offs_m < k_tot
        orig_idx = tl.load(orig_idx_ptr + offs_m, mask=rm, other=0)
        eff_g = tl.load(cum_g_ptr + offs_m, mask=rm, other=0.0).to(tl.float32)

        offs_c = tl.arange(0, BLOCK_COL)
        for o0 in range(0, out_dim, BLOCK_COL):
            cm = (o0 + offs_c) < out_dim
            dy_acc = tl.zeros((BLOCK_M, BLOCK_COL), dtype=tl.float32)
            for p_idx in tl.static_range(0, NUM_PATCHES):
                wm = tl.load(pi_flat_ptr + offs_m * stride_pim + p_idx, mask=rm, other=0.0)
                pm = rm[:, None] & cm[None, :] & (wm[:, None] > 0.0)
                dy_p = tl.load(
                    patch_dy_ptr + p_idx * stride_pd_p + offs_m[:, None] * stride_pd_m + (o0 + offs_c)[None, :],
                    mask=pm,
                    other=0.0,
                )
                dy_acc += wm[:, None] * dy_p
            y_ptrs = y_out_ptr + orig_idx[:, None] * stride_ym + (o0 + offs_c)[None, :]
            y_prev = tl.load(y_ptrs, mask=rm[:, None] & cm[None, :], other=0.0).to(tl.float32)
            tl.store(
                y_ptrs,
                (y_prev + eff_g[:, None] * dy_acc).to(y_out_ptr.dtype.element_ty),
                mask=rm[:, None] & cm[None, :],
            )

        if WRITE_H_NEXT:
            for w0 in range(0, width, BLOCK_COL):
                wm_col = (w0 + offs_c) < width
                h_acc = tl.zeros((BLOCK_M, BLOCK_COL), dtype=tl.float32)
                for p_idx in tl.static_range(0, NUM_PATCHES):
                    wm = tl.load(pi_flat_ptr + offs_m * stride_pim + p_idx, mask=rm, other=0.0)
                    pm = rm[:, None] & wm_col[None, :] & (wm[:, None] > 0.0)
                    hp = tl.load(
                        patch_h_ptr + p_idx * stride_ph_p + offs_m[:, None] * stride_ph_m + (w0 + offs_c)[None, :],
                        mask=pm,
                        other=0.0,
                    )
                    h_acc += wm[:, None] * hp
                hn_ptrs = h_next_ptr + offs_m[:, None] * stride_hnm + (w0 + offs_c)[None, :]
                tl.store(hn_ptrs, h_acc.to(h_next_ptr.dtype.element_ty), mask=rm[:, None] & wm_col[None, :])

    # -----------------------------------------------------------------
    # Tier B (`width > 64`): Contiguous Pre-Pack + Early-Exit Tiled GEMMs
    # -----------------------------------------------------------------
    @triton.jit  # type: ignore[untyped-decorator]
    def _pack_active_xh_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        h_prev_ptr,
        orig_idx_ptr,
        parent_row_ptr,
        indirect_row_ptr,
        k_ptr,
        xh_out_ptr,
        in_dim,
        total_xh,
        stride_xm,
        stride_hpm,
        stride_xhm,
        HAS_INDIRECT_ROW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        k_tot = tl.load(k_ptr)
        if pid_m * BLOCK_M >= k_tot:
            return
        pid_d = tl.program_id(axis=1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = offs_m < k_tot
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dm = offs_d < total_xh
        is_x = offs_d < in_dim

        act_r = tl.load(indirect_row_ptr + offs_m, mask=rm, other=0) if HAS_INDIRECT_ROW else offs_m
        orig_idx = tl.load(orig_idx_ptr + act_r, mask=rm, other=0)
        p_row = tl.load(parent_row_ptr + act_r, mask=rm, other=0)

        vx = tl.load(
            x_ptr + orig_idx[:, None] * stride_xm + offs_d[None, :],
            mask=rm[:, None] & dm[None, :] & is_x[None, :],
            other=0.0,
        )
        vh = tl.load(
            h_prev_ptr + p_row[:, None] * stride_hpm + (offs_d - in_dim)[None, :],
            mask=rm[:, None] & dm[None, :] & (~is_x[None, :]),
            other=0.0,
        )
        tl.store(
            xh_out_ptr + offs_m[:, None] * stride_xhm + offs_d[None, :],
            tl.where(is_x[None, :], vx, vh),
            mask=rm[:, None] & dm[None, :],
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _row_layernorm_early_exit_kernel(  # type: ignore[no-untyped-def]
        in_ptr,
        w_ptr,
        b_ptr,
        indirect_row_ptr,
        k_ptr,
        out_ptr,
        width,
        stride_im,
        stride_om,
        SCATTER_INDIRECT_FP32: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        row = tl.program_id(axis=0)
        k_tot = tl.load(k_ptr)
        if row >= k_tot:
            return
        offs = tl.arange(0, BLOCK_W)
        m = offs < width
        x = tl.load(in_ptr + row * stride_im + offs, mask=m, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / width
        diff = tl.where(m, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / width
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = diff * tl.rsqrt(var + 1e-5) * w + b
        if SCATTER_INDIRECT_FP32:
            dst_r = tl.load(indirect_row_ptr + row)
            tl.store(out_ptr + dst_r * stride_om + offs, y, mask=m)
        else:
            tl.store(out_ptr + row * stride_om + offs, y.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit  # type: ignore[untyped-decorator]
    def _tiled_gemm_early_exit_kernel(  # type: ignore[no-untyped-def]
        a_ptr,
        b_ptr,
        bias_ptr,
        res_ptr,
        orig_idx_ptr,
        cum_g_ptr,
        k_ptr,
        out_ptr,
        d_in,
        n_out,
        wave_dim,
        steep_dim,
        freq_scale,
        inv_sqrt_freq,
        stride_am,
        stride_bk,
        stride_rm,
        stride_om,
        EPILOGUE: tl.constexpr,  # 0: 3-way basis, 1: SiLU, 2: res_add, 3: scatter_add, 4: indirect_patch_store
        IS_FP32: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        k_tot = tl.load(k_ptr)
        if pid_m * BLOCK_M >= k_tot:
            return
        pid_n = tl.program_id(axis=1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rm = offs_m < k_tot
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = offs_n < n_out
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]
        for k0 in range(0, d_in, BLOCK_K):
            km = (k0 + offs_k) < d_in
            a = tl.load(a_ptrs, mask=rm[:, None] & km[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=km[:, None] & nm[None, :], other=0.0)
            if IS_FP32:
                acc = tl.dot(a, b, acc, input_precision="tf32" if ALLOW_TF32 else "ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K * stride_bk

        bias = tl.load(bias_ptr + offs_n, mask=nm, other=0.0).to(tl.float32)
        val = acc + bias[None, :]
        st_m = rm[:, None] & nm[None, :]

        if EPILOGUE == 0:
            zs = freq_scale * val
            hw = tl.math.sin(zs)
            hk = (zs * tl.sigmoid(zs)) * inv_sqrt_freq
            hc = val * tl.sigmoid(val)
            out = tl.where(offs_n[None, :] < wave_dim, hw, tl.where(offs_n[None, :] < steep_dim, hk, hc))
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], out.to(out_ptr.dtype.element_ty), mask=st_m)
        elif EPILOGUE == 1:
            out = val * tl.sigmoid(val)
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], out.to(out_ptr.dtype.element_ty), mask=st_m)
        elif EPILOGUE == 2:
            res = tl.load(res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], mask=st_m, other=0.0).to(tl.float32)
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], (val + res).to(out_ptr.dtype.element_ty), mask=st_m)
        elif EPILOGUE == 3:
            orig_idx = tl.load(orig_idx_ptr + offs_m, mask=rm, other=0)
            eff_g = tl.load(cum_g_ptr + offs_m, mask=rm, other=0.0).to(tl.float32)
            y_ptrs = out_ptr + orig_idx[:, None] * stride_om + offs_n[None, :]
            y_prev = tl.load(y_ptrs, mask=st_m, other=0.0).to(tl.float32)
            tl.store(y_ptrs, (y_prev + eff_g[:, None] * val).to(out_ptr.dtype.element_ty), mask=st_m)
        else:
            act_r = tl.load(orig_idx_ptr + offs_m, mask=rm, other=0)
            tl.store(out_ptr + act_r[:, None] * stride_om + offs_n[None, :], val, mask=st_m)


def _launch_tier_b_single_core(
    x_flat: torch.Tensor,
    h_prev: torch.Tensor,
    orig_idx: torch.Tensor,
    parent_row: torch.Tensor,
    cum_g: torch.Tensor,
    k_gpu: torch.Tensor,
    y_out: torch.Tensor,
    h_next_out: torch.Tensor,
    cc: FastCoreCache,
    wb: AMRWorkspaceBuffers,
    n_max: int,
    write_h_next: bool,
    p_idx: int = 0,
    indirect_act_row: torch.Tensor | None = None,
) -> None:
    is_fp32 = x_flat.dtype == torch.float32
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    total_xh = cc.in_dim + cc.prev_width
    w = cc.width
    multipatch_mode = indirect_act_row is not None
    ind_ptr = indirect_act_row if indirect_act_row is not None else orig_idx

    pack_bm, pack_bd = 64, 128
    _pack_active_xh_kernel[(triton.cdiv(n_max, pack_bm), triton.cdiv(total_xh, pack_bd))](
        x_flat,
        h_prev,
        orig_idx,
        parent_row,
        ind_ptr,
        k_gpu,
        wb.xh_packed,
        cc.in_dim,
        total_xh,
        x_flat.stride(0),
        h_prev.stride(0),
        wb.xh_packed.stride(0),
        HAS_INDIRECT_ROW=multipatch_mode,
        BLOCK_M=pack_bm,
        BLOCK_D=pack_bd,
        num_warps=4,
    )

    bm = 64
    bn = 128 if w >= 256 else 64
    bk = 32
    grid_w = (triton.cdiv(n_max, bm), triton.cdiv(w, bn))
    _tiled_gemm_early_exit_kernel[grid_w](
        wb.xh_packed,
        cc.w_proj_xh_t[p_idx],
        cc.b_proj_h[p_idx],
        wb.tier_b_h,
        orig_idx,
        cum_g,
        k_gpu,
        wb.tier_b_h,
        total_xh,
        w,
        cc.wave_dim,
        cc.steep_dim,
        cc.freq_scale,
        cc.inv_sqrt_freq,
        wb.xh_packed.stride(0),
        cc.w_proj_xh_t[p_idx].stride(0),
        wb.tier_b_h.stride(0),
        wb.tier_b_h.stride(0),
        EPILOGUE=0,
        IS_FP32=is_fp32,
        ALLOW_TF32=allow_tf32,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=3,
    )

    block_w_ln = _next_pow2_min16(w)
    for b_i in range(cc.num_blocks):
        _row_layernorm_early_exit_kernel[(n_max,)](
            wb.tier_b_h,
            cc.ln_w[p_idx, b_i],
            cc.ln_b[p_idx, b_i],
            ind_ptr,
            k_gpu,
            wb.tier_b_ln,
            w,
            wb.tier_b_h.stride(0),
            wb.tier_b_ln.stride(0),
            SCATTER_INDIRECT_FP32=False,
            BLOCK_W=block_w_ln,
            num_warps=4,
        )
        _tiled_gemm_early_exit_kernel[grid_w](
            wb.tier_b_ln,
            cc.w_fc1_t[p_idx, b_i, :w, :w],
            cc.b_fc1[p_idx, b_i],
            wb.tier_b_h,
            orig_idx,
            cum_g,
            k_gpu,
            wb.tier_b_mid,
            w,
            w,
            0,
            0,
            1.0,
            1.0,
            wb.tier_b_ln.stride(0),
            cc.w_fc1_t[p_idx, b_i].stride(0),
            wb.tier_b_h.stride(0),
            wb.tier_b_mid.stride(0),
            EPILOGUE=1,
            IS_FP32=is_fp32,
            ALLOW_TF32=allow_tf32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=4,
            num_stages=3,
        )
        _tiled_gemm_early_exit_kernel[grid_w](
            wb.tier_b_mid,
            cc.w_fc2_t[p_idx, b_i, :w, :w],
            cc.b_fc2[p_idx, b_i],
            wb.tier_b_h,
            orig_idx,
            cum_g,
            k_gpu,
            wb.tier_b_h,
            w,
            w,
            0,
            0,
            1.0,
            1.0,
            wb.tier_b_mid.stride(0),
            cc.w_fc2_t[p_idx, b_i].stride(0),
            wb.tier_b_h.stride(0),
            wb.tier_b_h.stride(0),
            EPILOGUE=2,
            IS_FP32=is_fp32,
            ALLOW_TF32=allow_tf32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=4,
            num_stages=3,
        )

    norm_dst = h_next_out if (write_h_next and not multipatch_mode) else wb.tier_b_ln
    _row_layernorm_early_exit_kernel[(n_max,)](
        wb.tier_b_h,
        cc.norm_out_w[p_idx],
        cc.norm_out_b[p_idx],
        ind_ptr,
        k_gpu,
        norm_dst,
        w,
        wb.tier_b_h.stride(0),
        norm_dst.stride(0),
        SCATTER_INDIRECT_FP32=False,
        BLOCK_W=block_w_ln,
        num_warps=4,
    )
    if write_h_next and multipatch_mode:
        _row_layernorm_early_exit_kernel[(n_max,)](
            wb.tier_b_h,
            cc.norm_out_w[p_idx],
            cc.norm_out_b[p_idx],
            ind_ptr,
            k_gpu,
            h_next_out,
            w,
            wb.tier_b_h.stride(0),
            h_next_out.stride(0),
            SCATTER_INDIRECT_FP32=True,
            BLOCK_W=block_w_ln,
            num_warps=4,
        )

    bn_out = min(64, _next_pow2_min16(cc.out_dim))
    grid_out = (triton.cdiv(n_max, bm), triton.cdiv(cc.out_dim, bn_out))
    _tiled_gemm_early_exit_kernel[grid_out](
        norm_dst,
        cc.w_head_t[p_idx, :w, : cc.out_dim],
        cc.b_head[p_idx],
        wb.tier_b_h,
        ind_ptr if multipatch_mode else orig_idx,
        cum_g,
        k_gpu,
        y_out,
        w,
        cc.out_dim,
        0,
        0,
        1.0,
        1.0,
        norm_dst.stride(0),
        cc.w_head_t[p_idx].stride(0),
        wb.tier_b_h.stride(0),
        y_out.stride(0),
        EPILOGUE=4 if multipatch_mode else 3,
        IS_FP32=is_fp32,
        ALLOW_TF32=allow_tf32,
        BLOCK_M=bm,
        BLOCK_N=bn_out,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=2,
    )


def triton_head_forward(
    x_flat: torch.Tensor,
    h_flat: torch.Tensor,
    cache: FastLevelCache,
    workspace: AMRInferenceWorkspace,
    mask_flat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, AMRWorkspaceBuffers | None]:
    """
    Zero-sync GPU-resident `NeuralAMRHead` forward pass (3-4 Triton launches, `0` host syncs).
    Falls back to packed PyTorch reference on CPU or when Triton is unavailable.
    """
    if not (TRITON_AVAILABLE and x_flat.is_cuda):
        return packed_pytorch_head_forward(x_flat, h_flat, cache, mask_flat=mask_flat), None

    n_tot = x_flat.size(0)
    cc = cache.core
    corr = torch.zeros((n_tot, cc.out_dim), device=x_flat.device, dtype=x_flat.dtype)
    if n_tot == 0:
        return corr, None

    assert cache.gate is not None
    gc = cache.gate
    xf = x_flat.contiguous()
    hf = h_flat.contiguous()
    mf = mask_flat.contiguous() if mask_flat is not None else xf

    wb = workspace.get(
        n_samples=n_tot,
        max_w=cc.pad_w,
        max_xh=cc.in_dim + cc.prev_width,
        max_patches=1,
        max_out=cc.pad_out,
        device=xf.device,
        dtype=xf.dtype,
    )

    is_fp32 = xf.dtype == torch.float32
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    gate_bm = 64
    num_gate_ctas = triton.cdiv(n_tot, gate_bm)

    _fused_localized_gate_kernel[(num_gate_ctas,)](
        xf,
        hf,
        wb.orig_idx_a,
        wb.k_a,
        mf,
        gc.w1_x_t,
        gc.w1_h_scaled_t,
        gc.b1_folded,
        gc.w2_t,
        gc.b2,
        gc.w3,
        gc.b3,
        wb.g_flat,
        wb.cta_counts,
        n_tot,
        gc.in_dim,
        gc.feat_dim,
        gc.gate_hidden,
        xf.stride(0),
        hf.stride(0),
        gc.w1_x_t.stride(0),
        gc.w1_h_scaled_t.stride(0),
        gc.w2_t.stride(0),
        REACH_ALL=True,
        HAS_FEAT=gc.feat_dim > 0,
        HAS_MASK=mask_flat is not None,
        IS_FP32=is_fp32,
        ALLOW_TF32=allow_tf32,
        BLOCK_M=gate_bm,
        BLOCK_G=gc.block_g,
        num_warps=4,
    )
    _scan_cta_offsets_kernel[(1,)](
        wb.cta_counts,
        wb.cta_offsets,
        wb.k_a,
        num_gate_ctas,
        BLOCK_C=1024,
        num_warps=4,
    )
    _scatter_active_indices_kernel[(num_gate_ctas,)](
        wb.g_flat,
        wb.cta_counts,
        wb.cta_offsets,
        wb.orig_idx_a,
        wb.cum_g_a,
        wb.k_a,
        wb.orig_idx_a,
        wb.parent_row_buf,
        wb.cum_g_a,
        n_tot,
        REACH_ALL=True,
        BLOCK_M=gate_bm,
        num_warps=4,
    )

    if cc.width <= 64:
        core_bm = 32 if is_fp32 else 64
        _fused_refinement_core_small_w_kernel[(triton.cdiv(n_tot, core_bm),)](
            xf,
            hf,
            wb.orig_idx_a,
            wb.parent_row_buf,
            wb.cum_g_a,
            wb.k_a,
            wb.patch_act_row,
            cc.w_proj_x_t,
            cc.w_proj_h_t,
            cc.b_proj_h,
            cc.ln_w,
            cc.ln_b,
            cc.w_fc1_t,
            cc.b_fc1,
            cc.w_fc2_t,
            cc.b_fc2,
            cc.norm_out_w,
            cc.norm_out_b,
            cc.w_head_t,
            cc.b_head,
            corr,
            wb.h_buf_a,
            cc.in_dim,
            cc.prev_width,
            cc.width,
            cc.out_dim,
            cc.wave_dim,
            cc.steep_dim,
            cc.freq_scale,
            cc.inv_sqrt_freq,
            xf.stride(0),
            hf.stride(0),
            0,
            cc.w_proj_x_t.stride(0),
            cc.w_proj_x_t.stride(1),
            cc.w_proj_h_t.stride(0),
            cc.w_proj_h_t.stride(1),
            cc.b_proj_h.stride(0),
            cc.ln_w.stride(0),
            cc.ln_w.stride(1),
            cc.w_fc1_t.stride(0),
            cc.w_fc1_t.stride(1),
            cc.w_fc1_t.stride(2),
            cc.b_fc1.stride(0),
            cc.b_fc1.stride(1),
            cc.norm_out_w.stride(0),
            cc.w_head_t.stride(0),
            cc.w_head_t.stride(1),
            cc.b_head.stride(0),
            corr.stride(0),
            0,
            wb.h_buf_a.stride(0),
            0,
            NUM_BLOCKS=cc.num_blocks,
            MULTIPATCH=False,
            ACCUMULATE_Y=False,
            WRITE_H_NEXT=False,
            IS_FP32=is_fp32,
            ALLOW_TF32=allow_tf32,
            BLOCK_M=core_bm,
            BLOCK_W=cc.pad_w,
            num_warps=4,
        )
    else:
        _launch_tier_b_single_core(
            xf,
            hf,
            wb.orig_idx_a,
            wb.parent_row_buf,
            wb.cum_g_a,
            wb.k_a,
            corr,
            wb.h_buf_a,
            cc,
            wb,
            n_tot,
            write_h_next=False,
        )
    return corr, wb


def triton_levels_forward(
    x_flat: torch.Tensor,
    y_base: torch.Tensor,
    h_base: torch.Tensor,
    level_caches: list[FastLevelCache],
    workspace: AMRInferenceWorkspace,
) -> tuple[torch.Tensor, AMRWorkspaceBuffers | None]:
    """
    Zero-sync GPU-resident multi-level (& optional multi-patch `Tree-AMR`) `NeuralAMRNet`
    execution path with `0` host syncs and `0` dropped ROI points inside one static `CUDAGraph`.
    """
    if not (TRITON_AVAILABLE and x_flat.is_cuda):
        return packed_pytorch_levels_forward(x_flat, y_base, h_base, level_caches), None

    n_tot = x_flat.size(0)
    if n_tot == 0 or not level_caches:
        return y_base, None

    xf = x_flat.contiguous()
    y_out = y_base.contiguous().clone()
    h_prev = h_base.contiguous()

    max_w = max(lc.core.pad_w for lc in level_caches)
    max_xh = max(lc.core.in_dim + lc.core.prev_width for lc in level_caches)
    max_p = max(lc.core.num_patches for lc in level_caches)
    max_o = max(lc.core.pad_out for lc in level_caches)

    wb = workspace.get(
        n_samples=n_tot,
        max_w=max_w,
        max_xh=max_xh,
        max_patches=max_p,
        max_out=max_o,
        device=xf.device,
        dtype=xf.dtype,
    )

    is_fp32 = xf.dtype == torch.float32
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    gate_bm = 64
    num_gate_ctas = triton.cdiv(n_tot, gate_bm)
    num_levels = len(level_caches)

    cur_orig_idx = wb.orig_idx_a
    nxt_orig_idx = wb.orig_idx_b
    cur_cum_g = wb.cum_g_a
    nxt_cum_g = wb.cum_g_b
    cur_k = wb.k_a
    nxt_k = wb.k_b
    cur_h_buf = wb.h_buf_a
    nxt_h_buf = wb.h_buf_b

    for d_idx, lc in enumerate(level_caches):
        reach_all = d_idx == 0
        need_h_next = d_idx < (num_levels - 1)
        cc = lc.core

        if lc.gate is not None:
            gc = lc.gate
            _fused_localized_gate_kernel[(num_gate_ctas,)](
                xf,
                h_prev,
                cur_orig_idx,
                cur_k,
                xf,
                gc.w1_x_t,
                gc.w1_h_scaled_t,
                gc.b1_folded,
                gc.w2_t,
                gc.b2,
                gc.w3,
                gc.b3,
                wb.g_flat,
                wb.cta_counts,
                n_tot,
                gc.in_dim,
                gc.feat_dim,
                gc.gate_hidden,
                xf.stride(0),
                h_prev.stride(0),
                gc.w1_x_t.stride(0),
                gc.w1_h_scaled_t.stride(0),
                gc.w2_t.stride(0),
                REACH_ALL=reach_all,
                HAS_FEAT=gc.feat_dim > 0,
                HAS_MASK=False,
                IS_FP32=is_fp32,
                ALLOW_TF32=allow_tf32,
                BLOCK_M=gate_bm,
                BLOCK_G=gc.block_g,
                num_warps=4,
            )
            _scan_cta_offsets_kernel[(1,)](
                wb.cta_counts,
                wb.cta_offsets,
                nxt_k,
                num_gate_ctas,
                BLOCK_C=1024,
                num_warps=4,
            )
            _scatter_active_indices_kernel[(num_gate_ctas,)](
                wb.g_flat,
                wb.cta_counts,
                wb.cta_offsets,
                cur_orig_idx,
                cur_cum_g,
                cur_k,
                nxt_orig_idx,
                wb.parent_row_buf,
                nxt_cum_g,
                n_tot,
                REACH_ALL=reach_all,
                BLOCK_M=gate_bm,
                num_warps=4,
            )
            act_orig_idx = nxt_orig_idx
            act_cum_g = nxt_cum_g
            act_k = nxt_k
        else:
            if reach_all:
                _init_always_open_reach_kernel[(num_gate_ctas,)](
                    nxt_orig_idx,
                    wb.parent_row_buf,
                    nxt_cum_g,
                    nxt_k,
                    n_tot,
                    BLOCK_M=gate_bm,
                    num_warps=4,
                )
                act_orig_idx = nxt_orig_idx
                act_cum_g = nxt_cum_g
                act_k = nxt_k
            else:
                _copy_parent_identity_kernel[(num_gate_ctas,)](
                    cur_k,
                    wb.parent_row_buf,
                    nxt_k,
                    BLOCK_M=gate_bm,
                    num_warps=4,
                )
                act_orig_idx = cur_orig_idx
                act_cum_g = cur_cum_g
                act_k = nxt_k

        if lc.router is None or cc.num_patches == 1:
            if cc.width <= 64:
                core_bm = 32 if is_fp32 else 64
                _fused_refinement_core_small_w_kernel[(triton.cdiv(n_tot, core_bm),)](
                    xf,
                    h_prev,
                    act_orig_idx,
                    wb.parent_row_buf,
                    act_cum_g,
                    act_k,
                    wb.patch_act_row,
                    cc.w_proj_x_t,
                    cc.w_proj_h_t,
                    cc.b_proj_h,
                    cc.ln_w,
                    cc.ln_b,
                    cc.w_fc1_t,
                    cc.b_fc1,
                    cc.w_fc2_t,
                    cc.b_fc2,
                    cc.norm_out_w,
                    cc.norm_out_b,
                    cc.w_head_t,
                    cc.b_head,
                    y_out,
                    nxt_h_buf,
                    cc.in_dim,
                    cc.prev_width,
                    cc.width,
                    cc.out_dim,
                    cc.wave_dim,
                    cc.steep_dim,
                    cc.freq_scale,
                    cc.inv_sqrt_freq,
                    xf.stride(0),
                    h_prev.stride(0),
                    0,
                    cc.w_proj_x_t.stride(0),
                    cc.w_proj_x_t.stride(1),
                    cc.w_proj_h_t.stride(0),
                    cc.w_proj_h_t.stride(1),
                    cc.b_proj_h.stride(0),
                    cc.ln_w.stride(0),
                    cc.ln_w.stride(1),
                    cc.w_fc1_t.stride(0),
                    cc.w_fc1_t.stride(1),
                    cc.w_fc1_t.stride(2),
                    cc.b_fc1.stride(0),
                    cc.b_fc1.stride(1),
                    cc.norm_out_w.stride(0),
                    cc.w_head_t.stride(0),
                    cc.w_head_t.stride(1),
                    cc.b_head.stride(0),
                    y_out.stride(0),
                    0,
                    nxt_h_buf.stride(0),
                    0,
                    NUM_BLOCKS=cc.num_blocks,
                    MULTIPATCH=False,
                    ACCUMULATE_Y=True,
                    WRITE_H_NEXT=need_h_next,
                    IS_FP32=is_fp32,
                    ALLOW_TF32=allow_tf32,
                    BLOCK_M=core_bm,
                    BLOCK_W=cc.pad_w,
                    num_warps=4,
                )
            else:
                _launch_tier_b_single_core(
                    xf,
                    h_prev,
                    act_orig_idx,
                    wb.parent_row_buf,
                    act_cum_g,
                    act_k,
                    y_out,
                    nxt_h_buf,
                    cc,
                    wb,
                    n_tot,
                    write_h_next=need_h_next,
                )
        else:
            rc = lc.router
            r_bm = 64
            num_r_ctas = triton.cdiv(n_tot, r_bm)
            _fused_patch_router_kernel[(num_r_ctas,)](
                xf,
                h_prev,
                act_orig_idx,
                wb.parent_row_buf,
                act_k,
                rc.proto_x_t,
                rc.proto_h_t,
                wb.pi_flat,
                wb.patch_cta_counts,
                rc.in_dim,
                rc.feat_dim,
                rc.num_patches,
                rc.temp,
                rc.lse_beta,
                rc.delta,
                xf.stride(0),
                h_prev.stride(0),
                rc.proto_x_t.stride(0),
                rc.proto_h_t.stride(0),
                wb.pi_flat.stride(0),
                wb.patch_cta_counts.stride(0),
                HAS_FEAT=rc.feat_dim > 0,
                BLOCK_M=r_bm,
                BLOCK_P=rc.block_p,
                num_warps=4,
            )
            _scan_multipatch_cta_offsets_kernel[(rc.num_patches,)](
                wb.patch_cta_counts,
                wb.patch_cta_offsets,
                wb.patch_k,
                num_r_ctas,
                wb.patch_cta_counts.stride(0),
                BLOCK_C=1024,
                num_warps=4,
            )
            _scatter_multipatch_indices_kernel[(num_r_ctas, rc.num_patches)](
                wb.pi_flat,
                wb.patch_cta_counts,
                wb.patch_cta_offsets,
                act_k,
                wb.patch_act_row,
                wb.pi_flat.stride(0),
                wb.patch_cta_counts.stride(0),
                wb.patch_act_row.stride(0),
                BLOCK_M=r_bm,
                num_warps=4,
            )

            if cc.width <= 64:
                core_bm = 32 if is_fp32 else 64
                _fused_refinement_core_small_w_kernel[(triton.cdiv(n_tot, core_bm), rc.num_patches)](
                    xf,
                    h_prev,
                    act_orig_idx,
                    wb.parent_row_buf,
                    act_cum_g,
                    wb.patch_k,
                    wb.patch_act_row,
                    cc.w_proj_x_t,
                    cc.w_proj_h_t,
                    cc.b_proj_h,
                    cc.ln_w,
                    cc.ln_b,
                    cc.w_fc1_t,
                    cc.b_fc1,
                    cc.w_fc2_t,
                    cc.b_fc2,
                    cc.norm_out_w,
                    cc.norm_out_b,
                    cc.w_head_t,
                    cc.b_head,
                    wb.patch_dy_scratch,
                    wb.patch_h_scratch,
                    cc.in_dim,
                    cc.prev_width,
                    cc.width,
                    cc.out_dim,
                    cc.wave_dim,
                    cc.steep_dim,
                    cc.freq_scale,
                    cc.inv_sqrt_freq,
                    xf.stride(0),
                    h_prev.stride(0),
                    wb.patch_act_row.stride(0),
                    cc.w_proj_x_t.stride(0),
                    cc.w_proj_x_t.stride(1),
                    cc.w_proj_h_t.stride(0),
                    cc.w_proj_h_t.stride(1),
                    cc.b_proj_h.stride(0),
                    cc.ln_w.stride(0),
                    cc.ln_w.stride(1),
                    cc.w_fc1_t.stride(0),
                    cc.w_fc1_t.stride(1),
                    cc.w_fc1_t.stride(2),
                    cc.b_fc1.stride(0),
                    cc.b_fc1.stride(1),
                    cc.norm_out_w.stride(0),
                    cc.w_head_t.stride(0),
                    cc.w_head_t.stride(1),
                    cc.b_head.stride(0),
                    wb.patch_dy_scratch.stride(1),
                    wb.patch_dy_scratch.stride(0),
                    wb.patch_h_scratch.stride(1),
                    wb.patch_h_scratch.stride(0),
                    NUM_BLOCKS=cc.num_blocks,
                    MULTIPATCH=True,
                    ACCUMULATE_Y=False,
                    WRITE_H_NEXT=need_h_next,
                    IS_FP32=is_fp32,
                    ALLOW_TF32=allow_tf32,
                    BLOCK_M=core_bm,
                    BLOCK_W=cc.pad_w,
                    num_warps=4,
                )
            else:
                for m_idx in range(rc.num_patches):
                    _launch_tier_b_single_core(
                        xf,
                        h_prev,
                        act_orig_idx,
                        wb.parent_row_buf,
                        act_cum_g,
                        wb.patch_k[m_idx : m_idx + 1],
                        wb.patch_dy_scratch[m_idx],
                        wb.patch_h_scratch[m_idx],
                        cc,
                        wb,
                        n_tot,
                        write_h_next=need_h_next,
                        p_idx=m_idx,
                        indirect_act_row=wb.patch_act_row[m_idx],
                    )

            _reduce_multipatch_epilogue_kernel[(num_r_ctas,)](
                wb.pi_flat,
                act_orig_idx,
                act_cum_g,
                act_k,
                wb.patch_dy_scratch,
                wb.patch_h_scratch,
                y_out,
                nxt_h_buf,
                cc.out_dim,
                cc.width,
                wb.pi_flat.stride(0),
                wb.patch_dy_scratch.stride(0),
                wb.patch_dy_scratch.stride(1),
                wb.patch_h_scratch.stride(0),
                wb.patch_h_scratch.stride(1),
                y_out.stride(0),
                nxt_h_buf.stride(0),
                NUM_PATCHES=rc.num_patches,
                WRITE_H_NEXT=need_h_next,
                BLOCK_M=r_bm,
                BLOCK_COL=32,
                num_warps=4,
            )

        h_prev = nxt_h_buf
        if act_orig_idx is nxt_orig_idx:
            cur_orig_idx, nxt_orig_idx = nxt_orig_idx, cur_orig_idx
        if act_cum_g is nxt_cum_g:
            cur_cum_g, nxt_cum_g = nxt_cum_g, cur_cum_g
        cur_k, nxt_k = act_k, (cur_k if act_k is nxt_k else nxt_k)
        cur_h_buf, nxt_h_buf = nxt_h_buf, cur_h_buf

    return y_out, wb

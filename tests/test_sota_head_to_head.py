import importlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
_exp07 = importlib.import_module("07_sota_head_to_head")


def test_instant_ngp_and_simplicial_ngp_hash_grids():
    """Verify 2^d Instant-NGP (d<=12) and (d+1) Simplicial-NGP (up to d=24) run and differentiate cleanly."""
    torch.manual_seed(0)
    ngp_3d = _exp07.InstantNGPHashGrid(in_dim=3, out_dim=1, num_levels=4, log2_hashmap_size=10, mlp_width=32)
    x3 = torch.randn(16, 3, requires_grad=True)
    y3 = ngp_3d(x3)
    assert y3.shape == (16, 1)
    y3.sum().backward()
    assert x3.grad is not None and torch.isfinite(x3.grad).all()
    assert ngp_3d.flops_per_sample() > 0.0

    with pytest.raises(ValueError):
        _exp07.InstantNGPHashGrid(in_dim=16, out_dim=1)

    sngp_24d = _exp07.SimplicialNGPHashGrid(in_dim=24, out_dim=1, num_levels=4, log2_hashmap_size=10, mlp_width=32)
    x24 = torch.randn(16, 24, requires_grad=True)
    y24 = sngp_24d(x24)
    assert y24.shape == (16, 1)
    y24.sum().backward()
    assert x24.grad is not None and torch.isfinite(x24.grad).all()


def test_lcp_contactnet_exact_zero_midair_and_hybrid_function_preservation():
    """Verify LCPContactNet enforces exact 0.0 mid-air impulse in eval() and HybridLCPNeuralAMR is 0-jump at birth."""
    torch.manual_seed(1)
    dt, g_val = 1.0 / 148.0, 187.2
    lcp = _exp07.LCPContactNet(dt=dt, g_val=g_val, oracle_cad=True)
    lcp.eval()

    # High mid-air state (z = 5.0 >> cube half-width 1.0) vs penetrating impact state (z = 0.5, vz = -10.0)
    s_air = torch.tensor([[0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0, -0.5, 0.0, 0.2, -0.1, 0.3]])
    s_hit = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, -10.0, 0.0, 0.0, 0.0]])
    with torch.no_grad():
        imp_air, _ = lcp.forward_s13(s_air)
        imp_hit, _ = lcp.forward_s13(s_hit)
    assert torch.allclose(imp_air, torch.zeros_like(imp_air), atol=1e-7)
    assert float(imp_hit[0, 2].item()) > 1.0  # Strong upward normal contact impulse

    # HybridLCPNeuralAMR has zero-initialized RefinementCore readout -> exact function preservation at birth
    hyb = _exp07.HybridLCPNeuralAMR(lcp, torch.zeros(1, 15), torch.ones(1, 15), torch.ones(1, 6))
    hyb.eval()
    with torch.no_grad():
        imp_hyb_air, _ = hyb.forward_s13(s_air)
        imp_hyb_hit, _ = hyb.forward_s13(s_hit)
    assert torch.allclose(imp_hyb_air, imp_air, atol=1e-7)
    assert torch.allclose(imp_hyb_hit, imp_hit, atol=1e-6)


def test_modern_resunet1d_and_cno1d_shapes_and_gradients():
    """Verify ModernResUNet1d and anti-aliased CNO1d preserve 1D spatial resolution and finite gradients."""
    torch.manual_seed(2)
    x = torch.randn(3, 64, 6)
    for model in [_exp07.ModernResUNet1d(6, 3, base=16), _exp07.CNO1d(6, 3, base=16)]:
        y = model(x)
        assert y.shape == (3, 64, 3)
        y.pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_transolver_and_pointnet_unstructured_padding_invariance():
    """Verify masked padded unstructured airfoil batches produce identical vertex outputs to unpadded meshes."""
    torch.manual_seed(3)
    x_unpad = torch.randn(1, 73, 16)
    x_pad = torch.zeros(1, 100, 16)
    x_pad[:, :73, :] = x_unpad
    mask = torch.zeros(1, 100, dtype=torch.bool)
    mask[:, :73] = True

    for model in [
        _exp07.PointNetAirfRANS(16, 4, width=32),
        _exp07.TransolverAirfRANS(16, 4, width=32, num_layers=2, heads=4, slice_num=12, use_amr_head=False),
        _exp07.TransolverAirfRANS(16, 4, width=32, num_layers=2, heads=4, slice_num=12, use_amr_head=True),
    ]:
        model.eval()
        with torch.no_grad():
            y_u = model(x_unpad)
            y_p = model(x_pad, mask=mask)[:, :73, :]
        assert torch.allclose(y_u, y_p, atol=1e-5), f"Padding leak in {type(model).__name__}"


def test_transolver3_faster_slice_tiling_and_state_cache_exactness():
    """Verify Transolver-3 (ICML 2026) tiled slice execution, two-stage state cache decoding, and FLOP savings."""
    torch.manual_seed(4)
    t1 = _exp07.TransolverAirfRANS(16, 4, width=96, num_layers=4, heads=4, slice_num=16, use_amr_head=False)
    t3 = _exp07.Transolver3AirfRANS(16, 4, width=96, num_layers=4, heads=4, slice_num=16, use_amr_head=False)
    assert t3.flops_per_vertex() < t1.flops_per_vertex()

    x_unpad = torch.randn(2, 85, 16)
    x_pad = torch.zeros(2, 110, 16)
    x_pad[:, :85, :] = x_unpad
    mask = torch.zeros(2, 110, dtype=torch.bool)
    mask[:, :85] = True

    t3.eval()
    with torch.no_grad():
        y_single = t3(x_unpad)
        y_tiled = t3(x_unpad, tile_size=24)
        y_padded = t3(x_pad, mask=mask, tile_size=32)[:, :85, :]
        cache = t3.build_physical_state_cache(x_pad, mask=mask, tile_size=32)
        y_surf_subset = t3.decode_coordinates_from_cache(x_unpad[:, :20, :], cache)

    assert torch.allclose(y_single, y_tiled, atol=1e-5)
    assert torch.allclose(y_single, y_padded, atol=1e-5)
    assert torch.allclose(y_single[:, :20, :], y_surf_subset, atol=1e-5)


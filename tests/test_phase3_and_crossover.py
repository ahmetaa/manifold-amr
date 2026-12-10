import importlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
_exp05 = importlib.import_module("05_public_pde_shocks")
_exp06 = importlib.import_module("06_hardware_crossover")


def test_spacetime_fno1d_shapes_and_point_flops():
    """Verify SpacetimeFNO1d maps (B, X, 6) -> (B, X, 3) cleanly and reports finite per-point FLOPs."""
    torch.manual_seed(0)
    fno = _exp05.SpacetimeFNO1d(in_ch=6, out_ch=3, width=16, modes=8, num_layers=2)
    x = torch.randn(4, 64, 6)
    y = fno(x)
    assert y.shape == (4, 64, 3)
    assert torch.isfinite(y).all()
    assert fno.flops_per_point(64) > 0.0


def test_cns_point_features_stencil_and_shock_mask():
    """Verify PDEBench CNS feature builder produces 48D CFL-cone features, 3D targets, and ~10% shock front mask."""
    rng = np.random.default_rng(7)
    x_c = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    t_c = np.linspace(0.0, 0.4, 9, dtype=np.float32)
    u = np.tanh(12.0 * (x_c[None, None, :, None] - 0.5 * t_c[None, :, None, None])) + 0.01 * rng.standard_normal(
        (3, 9, 64, 3)
    ).astype(np.float32)
    eta = np.array([-8.0, -8.0, -2.0], dtype=np.float32)

    X_f, Y_d, sh = _exp05.build_cns_point_features(u, eta, x_c, t_c)
    expected_n = 3 * 8 * 64
    assert X_f.shape == (expected_n, 48)
    assert Y_d.shape == (expected_n, 3)
    assert sh.shape == (expected_n,)
    shock_frac = float(sh.float().mean().item())
    assert 0.08 <= shock_frac <= 0.12

    pos = np.column_stack([np.linspace(0.0, 1.0, 40), np.sin(np.linspace(0.0, 6.28, 40)) * 0.08]).astype(np.float32)
    xf = np.zeros((40, 5), dtype=np.float32)
    xf[:, 3] = 1.0
    wall = np.ones(40, dtype=bool)
    sh6 = _exp05.extract_airfoil_shape_6d(pos, xf, wall)
    assert sh6.shape == (1, 6)


def test_calibrated_amr_duty_cycles_match_target_open_rates():
    """Verify Experiment 06 gate quantile calibration hits requested (p1, p2) open rates within 2%."""
    torch.manual_seed(42)
    x_cal = torch.randn(4000, 16)
    amr, r1, r2 = _exp06.build_calibrated_amr(
        in_dim=16, out_dim=8, width=32, p1=0.12, p2_cond=0.25, x_sample=x_cal, forward_mode="dynamic", cuda_graph_eval=False
    )
    assert abs(r1 - 0.12) < 0.015
    assert abs(r2 - 0.03) < 0.012
    with torch.no_grad():
        y, st = amr(x_cal[:512], return_stats=True)
    assert y.shape == (512, 8)
    assert st.active_flops < st.max_flops

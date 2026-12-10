import importlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

from manifold_amr import NeuralAMRNet

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
_exp04 = importlib.import_module("04_real_robotics_contact")


def test_se3_rot6d_antipodal_invariance_and_geodesic_angle():
    """Verify q and -q map to identical 15D state encodings and 0.0 rad geodesic angle."""
    torch.manual_seed(0)
    pos = torch.randn(16, 3)
    q = torch.randn(16, 4)
    q = q / q.norm(dim=-1, keepdim=True)
    vel = torch.randn(16, 6)

    s_pos = torch.cat([pos, q, vel], dim=-1)
    s_neg = torch.cat([pos, -q, vel], dim=-1)

    enc_pos = _exp04.encode_cube_state_15d(s_pos)
    enc_neg = _exp04.encode_cube_state_15d(s_neg)
    assert enc_pos.shape == (16, 15)
    assert torch.allclose(enc_pos, enc_neg, atol=1e-6)

    ang_same = _exp04.quat_geodesic_angle_rad(q, -q)
    assert (ang_same.abs() < 1e-3).all()

    # 90-degree rotation around z-axis: q1=(1,0,0,0), q2=(cos 45°, 0, 0, sin 45°)
    q1 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q2 = torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]])
    ang_90 = float(_exp04.quat_geodesic_angle_rad(q1, q2).item())
    assert abs(ang_90 - (math.pi / 2.0)) < 1e-5


def test_se3_semi_implicit_step_preserves_unit_quaternions_and_resting_cube_vertices():
    """Verify ContactNets SE(3) step preserves ||q|| == 1 and resting cube sits at min_z == 0.0."""
    s0 = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, -2.0, 0.8]])
    verts = torch.tensor(
        [
            [-1.0, -1.0, 1.0],
            [-1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    assert abs(float(_exp04.min_cube_vertex_z(s0, verts).item())) < 1e-6

    dt = 1.0 / 148.0
    g_val = 187.21374
    # Resting normal impulse exactly cancels gravity g * dt
    imp = torch.tensor([[0.0, 0.0, g_val * dt, 0.0, 0.0, 0.0]])
    s1 = _exp04.step_cube_se3_kinematics(s0, imp, dt, g_val)
    assert abs(float(s1[0, 3:7].norm().item()) - 1.0) < 1e-6
    assert abs(float(s1[0, 2].item()) - 1.0) < 1e-6


def test_finite_pool_horvitz_thompson_mis_unbiasedness():
    """Verify two-phase without-replacement pool active selection + MIS weights is unbiased."""
    gen = torch.Generator().manual_seed(123)
    N_pool = 20_000
    x = torch.randn(N_pool, generator=gen)
    # Pocket Omega_1 is |x| > 1.2 (~23% of pool), where f(x) spikes
    in_omega = x.abs() > 1.2
    f_val = 0.5 * (x ** 2) + 8.0 * in_omega.float()
    true_mean = float(f_val.mean().item())

    n_p1 = 2_000
    n_p2 = 3_000
    ests = []
    for trial in range(40):
        t_gen = torch.Generator().manual_seed(1000 + trial)
        perm = torch.randperm(N_pool, generator=t_gen)
        idx1 = perm[:n_p1]
        rem = perm[n_p1:]
        rem_om = in_omega[rem]
        p_base = float(rem_om.float().mean().item())
        open_pos = torch.where(rem_om)[0]
        open_pos = open_pos[torch.randperm(open_pos.numel(), generator=t_gen)[:n_p2]]
        idx2 = rem[open_pos]

        w_mis = _exp04.compute_mis_balance_weights(
            in_omega[idx1], torch.ones(n_p2, dtype=torch.bool), p_base, n_p2
        )
        y_sel = torch.cat([f_val[idx1], f_val[idx2]], dim=0)
        est = float(((w_mis * y_sel).sum() / w_mis.sum()).item())
        ests.append(est)

    emp_mean = float(np.mean(ests))
    assert abs(emp_mean - true_mean) / true_mean < 0.015, f"MIS biased: {emp_mean:.4f} vs {true_mean:.4f}"


def test_mppi_planner_shapes_on_hopper_and_halfcheetah_models():
    """Verify batched B=64 x H=10 MPPI planner executes cleanly with grown NeuralAMRNet."""
    for env_id, obs_d, act_d in [("Hopper-v5", 11, 3), ("HalfCheetah-v5", 17, 6)]:
        torch.manual_seed(7)
        in_d = obs_d + act_d
        out_d = obs_d + 1
        amr = NeuralAMRNet(in_d, out_d, coarse_width=24, refine_width=24, max_levels=2)
        amr.subdivide()
        amr.eval()

        obs = np.zeros(obs_d, dtype=np.float32)
        if env_id == "Hopper-v5":
            obs[0] = 1.25
        mean_seq = torch.zeros(10, act_d)
        xm, xs = torch.zeros(1, in_d), torch.ones(1, in_d)
        ym, ys = torch.zeros(1, out_d), torch.ones(1, out_d)
        gen = torch.Generator().manual_seed(99)

        act_exec, next_seq = _exp04.mppi_plan_action(
            amr, obs, mean_seq, xm, xs, ym, ys, env_id, gen, num_samples=64, horizon=10
        )
        assert act_exec.shape == (act_d,)
        assert next_seq.shape == (10, act_d)
        assert np.all(np.abs(act_exec) <= 1.0 + 1e-6)

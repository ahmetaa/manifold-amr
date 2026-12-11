import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_amr import (
    C2PrototypePatchRouter,
    ConflictMonitor,
    DeepEnsembleResNet,
    FlatMoE,
    LocalizedZoomGate,
    MCDropoutResNetMLP,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    RefinementLevel,
    ResNetMLP,
    calibrated_tau_eff,
    compute_error_kurtosis,
    count_parameters,
    update_amr_cosine_lr,
)


def test_exact_within_batch_conflict_matches_per_sample_backprop():
    """
    Verify ConflictMonitor's O(B*(D_in+D_out)) hook identity matches brute-force
    sample-by-sample backpropagation to numerical precision across a multi-layer MLP.
    """
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(6, 12),
        nn.LayerNorm(12),
        nn.SiLU(),
        nn.Linear(12, 8),
        nn.SiLU(),
        nn.Linear(8, 2),
    )
    B = 16
    x = torch.randn(B, 6)
    y = torch.randn(B, 2)

    per_sample_grads = []
    for i in range(B):
        net.zero_grad()
        li = F.mse_loss(net(x[i : i + 1]), y[i : i + 1])
        li.backward()
        gi = torch.cat(
            [
                p.grad.reshape(-1)
                for m in net.modules()
                if isinstance(m, nn.Linear)
                for p in (m.weight, m.bias)
                if p is not None and p.grad is not None
            ]
        )
        per_sample_grads.append(gi)

    G = torch.stack(per_sample_grads, dim=0)
    expected_sample_sq = float((G * G).sum(dim=1).mean().item())
    g_mean = G.mean(dim=0)
    expected_mean_sq = float((g_mean * g_mean).sum().item())
    expected_ratio = 1.0 - expected_mean_sq / (expected_sample_sq + 1e-12)

    net.zero_grad()
    mon = ConflictMonitor(net, ema_decay=0.0)
    pred = net(x)
    err_sq = ((pred - y) ** 2).mean(dim=-1)
    err_sq.mean().backward()
    stats = mon.step(err_sq)
    mon.remove()

    assert abs(stats.mean_grad_norm_sq - expected_mean_sq) / (expected_mean_sq + 1e-8) < 1e-4
    assert abs(stats.mean_sample_grad_norm_sq - expected_sample_sq) / (expected_sample_sq + 1e-8) < 1e-4
    assert abs(stats.conflict_ratio - expected_ratio) < 1e-4


def test_weighted_conflict_eliminates_false_conflict_and_matches_jensen_variance():
    """
    Verify Issue 4.1 fix:
      1. 32 identical samples with skewed weights [1.0 x 2, 0.05 x 30] produce exact 0.0 conflict.
      2. Arbitrary heterogeneous samples with skewed weights match exact weighted second moment
         sum_i w_tilde_i ||g_i||^2 >= ||sum_i w_tilde_i g_i||^2.
      3. Skipped step() calls do not leak stale hook energy into subsequent batches.
    """
    torch.manual_seed(101)
    net = nn.Sequential(nn.Linear(4, 10), nn.SiLU(), nn.Linear(10, 2))
    mon = ConflictMonitor(net, ema_decay=0.0)

    # 1. Zero-conflict identical samples under 20x weight skew
    x_ident = torch.ones(32, 4)
    y_ident = torch.full((32, 2), 1.5)
    w_skew = torch.tensor([1.0] * 2 + [0.05] * 30)

    net.zero_grad()
    mon.prepare_batch(w_skew)
    err = ((net(x_ident) - y_ident) ** 2).mean(dim=-1)
    loss = (w_skew * err).sum() / w_skew.sum()
    loss.backward()
    stats_ident = mon.step((net(x_ident).detach() - y_ident) ** 2, sample_weights=w_skew)
    assert stats_ident.conflict_ratio < 1e-5, f"Expected 0.0 conflict on identical samples, got {stats_ident.conflict_ratio}"

    # 2. Skipped mon.step() pass followed by zero_grad() must NOT leak stale energy
    x_rand = torch.randn(16, 4)
    y_rand = torch.randn(16, 2)
    w_rand = torch.rand(16) ** 3 + 0.02  # skewed random weights
    nw = w_rand / w_rand.sum()

    net.zero_grad()
    (((net(x_rand) - y_rand) ** 2).mean()).backward()  # intentionally skip mon.step()!

    # Brute-force weighted expectations
    per_sample_grads = []
    for i in range(16):
        net.zero_grad()
        li = F.mse_loss(net(x_rand[i : i + 1]), y_rand[i : i + 1])
        li.backward()
        gi = torch.cat(
            [
                p.grad.reshape(-1)
                for m in net.modules()
                if isinstance(m, nn.Linear)
                for p in (m.weight, m.bias)
                if p is not None and p.grad is not None
            ]
        )
        per_sample_grads.append(gi)
    G = torch.stack(per_sample_grads, dim=0)
    exp_mean_g = (nw.unsqueeze(-1) * G).sum(dim=0)
    exp_mean_sq = float((exp_mean_g * exp_mean_g).sum().item())
    exp_sample_sq = float((nw * (G * G).sum(dim=1)).sum().item())
    exp_ratio = 1.0 - exp_mean_sq / (exp_sample_sq + 1e-12)

    net.zero_grad()
    mon.prepare_batch(w_rand)
    err_r = ((net(x_rand) - y_rand) ** 2).mean(dim=-1)
    ((w_rand * err_r).sum() / w_rand.sum()).backward()
    st_r = mon.step((net(x_rand).detach() - y_rand) ** 2, sample_weights=w_rand)
    mon.remove()

    assert abs(st_r.mean_grad_norm_sq - exp_mean_sq) / (exp_mean_sq + 1e-8) < 1e-4
    assert abs(st_r.mean_sample_grad_norm_sq - exp_sample_sq) / (exp_sample_sq + 1e-8) < 1e-4
    assert abs(st_r.conflict_ratio - exp_ratio) < 1e-4


def test_multi_output_error_kurtosis_stays_dimension_invariant():
    """
    Verify Issue 4.2 fix:
      - Homoscedastic Gaussian noise in K=1, K=6, and K=24 outputs all retain kurtosis ~3.0 (no 1 + 2/K collapse).
      - A localized 10% contact pocket spiking even 2 out of 6 output channels yields kurtosis >> 4.5.
    """
    torch.manual_seed(0)
    for k_dim in (1, 6, 24):
        scales = torch.linspace(0.2, 2.0, k_dim)
        noise = torch.randn(20_000, k_dim) * scales
        k_gauss = compute_error_kurtosis(noise ** 2)
        assert 2.75 < k_gauss < 3.25, f"Expected K={k_dim} Gaussian kurtosis ~3.0, got {k_gauss:.3f}"

    # 6D rigid-body output where only 2 channels (vy, omega) spike on 10% contact frames
    res_6d = torch.randn(20_000, 6) * 0.03
    res_6d[:2_000, 3:5] = torch.randn(2_000, 2) * 1.0
    k_contact = compute_error_kurtosis(res_6d ** 2)
    assert k_contact > 8.0, f"Expected multi-output localized pocket kurtosis > 8.0, got {k_contact:.2f}"


def test_c2_quintic_gate_has_continuous_second_derivatives_across_knots():
    """
    Verify C^2 quintic Hermite gate collar preserves exact 0.0 (z <= 0) and exact 1.0 (z >= ln 9)
    while producing zero-kink 1st and 2nd derivatives across z = 0 and z = ln(9).
    """
    z_closed = torch.tensor([-5.0, -0.001, 0.0])
    z_full = torch.tensor([math.log(9.0), 2.5, 6.0])
    assert (LocalizedZoomGate.gate_from_logits(z_closed) == 0.0).all()
    assert torch.allclose(LocalizedZoomGate.gate_from_logits(z_full), torch.ones_like(z_full), atol=1e-6)

    # Differentiate twice near both knots z = 0 and z = ln(9)
    for knot in (0.0, math.log(9.0)):
        zs = torch.linspace(knot - 0.02, knot + 0.02, 41, dtype=torch.float64, requires_grad=True)
        g = LocalizedZoomGate.gate_from_logits(zs)
        dg = torch.autograd.grad(g.sum(), zs, create_graph=True)[0]
        d2g = torch.autograd.grad(dg.sum(), zs, create_graph=False)[0]
        assert torch.isfinite(d2g).all()
        max_jump = float((d2g[1:] - d2g[:-1]).abs().max().item())
        assert max_jump < 0.15, f"Discontinuous 2nd derivative jump {max_jump:.4f} near knot z={knot:.3f}"


def test_function_preserving_recursive_subdivision():
    """Subdividing d=0 -> d=1 -> d=2 must preserve model outputs identically (0.0 jump)."""
    torch.manual_seed(1)
    model = NeuralAMRNet(in_dim=5, out_dim=2, coarse_width=16, refine_width=16, max_levels=2)
    model.eval()
    x = torch.randn(24, 5)

    with torch.no_grad():
        y0 = model(x)

    model.subdivide()
    model.eval()
    with torch.no_grad():
        y1 = model(x)
    assert torch.allclose(y0, y1, atol=1e-7), f"Max diff after d=1: {(y0 - y1).abs().max()}"

    model.subdivide()
    model.eval()
    with torch.no_grad():
        y2 = model(x)
    assert torch.allclose(y0, y2, atol=1e-7), f"Max diff after d=2: {(y0 - y2).abs().max()}"
    assert model.num_refinement_levels == 2


def test_state_dict_serialization_scheduler_and_3d_sequence_inputs():
    """
    Verify Issue 4.4 fixes:
      1. Saving state_dict() of a dynamically grown 2-level model and loading into a fresh 0-level
         NeuralAMRNet restores all levels, weights, and registered EMA buffers with strict=True.
      2. Standard PyTorch CosineAnnealingLR steps cleanly across dynamic subdivisions.
      3. 3D (B, T, D) trajectory batches work across compute_training_loss, forward, and inspect_gates.
    """
    torch.manual_seed(11)
    model_a = NeuralAMRNet(in_dim=4, out_dim=3, coarse_width=16, refine_width=16, max_levels=2)
    opt = torch.optim.AdamW(model_a.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    x_seq = torch.randn(6, 5, 4)  # (B=6, T=5, D=4)
    y_seq = torch.randn(6, 5, 3)

    # Step prior to subdivision, then subdivide twice with standard PyTorch scheduler attached
    opt.zero_grad()
    loss0, pred0 = model_a.compute_training_loss(x_seq, y_seq)
    assert pred0.shape == (6, 5, 3)
    loss0.backward()
    opt.step()
    sched.step()

    model_a.subdivide(optimizer=opt, scheduler=sched, birth_epoch=2)
    model_a.subdivide(optimizer=opt, scheduler=sched, birth_epoch=3)

    for ep in range(2, 6):
        opt.zero_grad()
        loss, _ = model_a.compute_training_loss(x_seq, y_seq)
        loss.backward()
        model_a.update_conflict_stats()
        opt.step()
        sched.step()
        update_amr_cosine_lr(opt, ep, total_epochs=10)
        model_a.step_epoch()

    model_a.eval()
    diag_3d = model_a.inspect_gates(x_seq)
    assert diag_3d["active_depth"].shape == (6, 5)  # type: ignore[union-attr]
    with torch.no_grad():
        y_a, st_a = model_a(x_seq, return_stats=True)
    assert y_a.shape == (6, 5, 3)

    # Round-trip through state_dict into a fresh 0-level instance
    sd = model_a.state_dict()
    model_b = NeuralAMRNet(in_dim=4, out_dim=3, coarse_width=16, refine_width=16, max_levels=2)
    assert model_b.num_refinement_levels == 0
    model_b.load_state_dict(sd, strict=True)
    assert model_b.num_refinement_levels == 2
    assert model_b.levels[0].ema_parent_mse == model_a.levels[0].ema_parent_mse
    assert model_b.levels[0].epochs_trained == model_a.levels[0].epochs_trained

    model_b.eval()
    with torch.no_grad():
        y_b, st_b = model_b(x_seq, return_stats=True)
    assert torch.allclose(y_a, y_b, atol=1e-6)
    assert abs(st_a.active_flops - st_b.active_flops) < 1e-4


def test_decoupled_training_matches_nested_conditional_inference_and_skips_flops():
    """
    Verify:
      1. Coarse parameters receive zero gradient from child refinement branches when detach_coarse=True.
      2. Nested conditional early-exit inference matches training prediction identically.
      3. Closing a parent gate g_1 == 0 skips BOTH refine_1 AND gate_2 / refine_2 FLOPs.
    """
    torch.manual_seed(2)
    model = NeuralAMRNet(in_dim=4, out_dim=1, coarse_width=16, refine_width=16, max_levels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.subdivide(opt)
    model.subdivide(opt)

    x = torch.randn(32, 4)
    y = torch.sin(x[:, :1] * 3.0)

    for _ in range(3):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        model.update_conflict_stats()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, y_train_path = model.compute_training_loss(x, y)
        y_infer_path, stats_open = model(x, return_stats=True)
    assert torch.allclose(y_train_path, y_infer_path, atol=1e-6)

    model.train()
    opt.zero_grad()
    loss_a, _ = model.compute_training_loss(x, y)
    loss_a.backward()
    assert model.coarse.in_proj.weight.grad is not None
    g_coarse_a = model.coarse.in_proj.weight.grad.detach().clone()

    lvl0 = model.levels[0]
    assert isinstance(lvl0, RefinementLevel)
    with torch.no_grad():
        lvl0.core.head.weight.mul_(5.0)
    opt.zero_grad()
    loss_b, _ = model.compute_training_loss(x, y)
    loss_b.backward()
    assert model.coarse.in_proj.weight.grad is not None
    g_coarse_b = model.coarse.in_proj.weight.grad.detach().clone()
    assert torch.allclose(g_coarse_a, g_coarse_b, atol=1e-7), "Coarse trunk leaked gradients from child!"

    with torch.no_grad():
        assert lvl0.gate is not None
        lvl0.gate.fc3.weight.zero_()
        lvl0.gate.fc3.bias.fill_(-10.0)

    model.eval()
    with torch.no_grad():
        _, stats_closed = model(x, return_stats=True)

    assert lvl0.gate is not None
    expected_min_flops = model.coarse.flops_per_sample() + lvl0.gate.flops_per_sample()
    assert stats_closed.level_zoom_rates == [0.0, 0.0]
    assert abs(stats_closed.active_flops - expected_min_flops) < 1e-4
    assert stats_closed.active_flops < 0.45 * stats_open.max_flops


def test_null_control_refuses_subdivision_on_pure_homoscedastic_noise():
    """On an already-fit constant + IID Gaussian noise target (both 1D and 6D), kurtosis ~3.0 blocks subdivision."""
    for out_d in (1, 6):
        torch.manual_seed(7 + out_d)
        model = NeuralAMRNet(in_dim=4, out_dim=out_d, coarse_width=16, max_levels=2)
        with torch.no_grad():
            model.coarse.head.weight.zero_()
            model.coarse.head.bias.zero_()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        for _ in range(30):
            x = torch.randn(512, 4)
            y = torch.randn(512, out_d) * 0.25
            opt.zero_grad()
            loss, _ = model.compute_training_loss(x, y)
            loss.backward()
            model.update_conflict_stats()
            model.step_epoch()

        did_split = model.maybe_subdivide(
            epoch=30,
            optimizer=opt,
            min_epochs_before_split=20,
            min_conflict_ratio=0.75,
            min_error_kurtosis=4.2,
        )
        assert model.conflict_monitor is not None
        assert not did_split, f"Should NOT subdivide on {out_d}D Gaussian noise! Stats: {model.conflict_monitor.stats()}"


def test_gates_and_baselines_shapes_and_flops():
    x = torch.randn(10, 8)
    h = torch.randn(10, 16)
    gate = LocalizedZoomGate(in_dim=8, feat_dim=16, hidden_dim=12, init_bias=-5.0)
    g, z = gate(x, h)
    assert (g == 0.0).all() and (z < 0.0).all()

    res = ResNetMLP(8, 1, width=24, num_blocks=2)
    fmlp = MultiScaleFourierMLP(8, 1, width=24, num_blocks=2)
    moe = FlatMoE(8, 1, num_experts=4, top_k=2, expert_hidden=16)
    mcd = MCDropoutResNetMLP(8, 3, width=24, num_blocks=2, dropout_p=0.15)
    ens = DeepEnsembleResNet(8, 3, num_members=5, width=24, num_blocks=2)

    assert res(x).shape == (10, 1) and res.flops_per_sample() > 0
    assert fmlp(x).shape == (10, 1) and fmlp.flops_per_sample() > 0
    m_out, m_lb = moe(x)
    assert m_out.shape == (10, 1) and m_lb.item() > 0 and moe.active_flops_per_sample() > 0

    mcd.eval()
    mc_mean, mc_var = mcd.predict_with_uncertainty(x, n_samples=8)
    assert mc_mean.shape == (10, 3) and mc_var.shape == (10,) and (mc_var > 0.0).any()

    ens.eval()
    en_mean, en_var = ens.predict_with_uncertainty(x)
    assert en_mean.shape == (10, 3) and en_var.shape == (10,) and (en_var > 0.0).any()
    assert abs(ens.flops_per_sample() - 5.0 * mcd.flops_per_sample()) < 1e-4
    assert count_parameters(res) > 0


def test_importance_weighted_active_amr_loss():
    """Verify sample_weights in compute_training_loss preserves exact equivalence when uniform and scales coarse/gate loss cleanly."""
    torch.manual_seed(19)
    model = NeuralAMRNet(in_dim=6, out_dim=2, coarse_width=16, refine_width=16, max_levels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.subdivide(opt)

    x = torch.randn(32, 6)
    y = torch.randn(32, 2)
    w_uni = torch.ones(32)

    loss_no_w, pred_a = model.compute_training_loss(x, y)
    loss_uni_w, pred_b = model.compute_training_loss(x, y, sample_weights=w_uni)
    assert torch.allclose(loss_no_w, loss_uni_w, atol=1e-5)
    assert torch.allclose(pred_a, pred_b, atol=1e-6)

    w_is = torch.cat([torch.ones(16), torch.full((16,), 0.15)])
    opt.zero_grad()
    loss_is, _ = model.compute_training_loss(x, y, sample_weights=w_is)
    loss_is.backward()
    model.update_conflict_stats()
    model.clip_gradients(2.0)
    lvl0 = model.levels[0]
    assert isinstance(lvl0, RefinementLevel)
    assert model.coarse.in_proj.weight.grad is not None
    assert lvl0.core.head.weight.grad is not None


def test_wilson_hilferty_calibrated_tau_eff_preserves_chi2_tail_across_dimensions():
    """Verify calibrated_tau_eff matches tau_refine at K=1 and locks Gaussian tail rate ~20% (< 1/3) up to K=32."""
    assert abs(calibrated_tau_eff(1.65, 1.0) - 1.65) < 1e-12
    torch.manual_seed(42)
    for k_dim in (1, 6, 18, 32):
        tau_k = calibrated_tau_eff(1.65, float(k_dim))
        noise_sq = (torch.randn(60_000, k_dim) ** 2).mean(dim=-1)
        exceed_rate = float((noise_sq > tau_k).float().mean().item())
        assert 0.17 < exceed_rate < 0.23, f"K={k_dim}: tau_eff={tau_k:.4f} gave tail {exceed_rate:.4f} (expected ~0.20)"


def test_lateral_multipatch_tree_amr_zero_jump_c2_smoothness_and_state_dict():
    """
    Verify Lateral Multi-Patch Tree-AMR invariants:
      1. Exact 0.0 function jump at 1 -> 4 lateral patch split even after level-1 training.
      2. C^2 continuous 2nd spatial derivatives across prototype patch seams.
      3. Scheduler extension, sparse patch FLOP skipping, and strict state_dict round-trip.
    """
    torch.manual_seed(33)
    model = NeuralAMRNet(in_dim=4, out_dim=3, coarse_width=16, refine_width=16, max_levels=2, max_patches_per_level=4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)

    x = torch.randn(48, 4)
    y = torch.sin(x[:, :3] * 2.5) + 0.5 * (x[:, 3:4] > 0.0).float()

    model.subdivide(optimizer=opt, scheduler=sched, birth_epoch=1)
    for _ in range(4):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        model.update_conflict_stats()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        y_before = model(x)

    added = model.branch_frontier_laterally(num_patches=4, optimizer=opt, scheduler=sched, birth_epoch=5)
    assert added == 3
    lvl0 = model.levels[0]
    assert isinstance(lvl0, RefinementLevel) and lvl0.num_patches == 4

    model.eval()
    with torch.no_grad():
        y_after_split = model(x)
    assert torch.allclose(y_before, y_after_split, atol=1e-6), f"Lateral split jump: {(y_before - y_after_split).abs().max()}"

    # Train specialized patches across clusters
    model.train()
    for _ in range(5):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        model.update_conflict_stats()
        model.clip_gradients(2.0)
        opt.step()
        sched.step()

    # Check C^2 smoothness & exact 0.0 sparse skip of C2PrototypePatchRouter along a 1D line crossing patch seams
    router = C2PrototypePatchRouter(in_dim=2, feat_dim=0, num_patches=4).double()
    with torch.no_grad():
        angles = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], dtype=torch.float64)
        router.prototypes.copy_(torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1))

    max_jumps_by_grid: list[float] = []
    for n_pts in (121, 1201, 12001):
        ts = torch.linspace(-2.0, 2.0, n_pts, dtype=torch.float64, requires_grad=True)
        pts = torch.stack([ts, torch.full_like(ts, 0.75)], dim=-1)
        pi = router(pts)
        assert torch.allclose(pi.sum(dim=-1), torch.ones_like(ts), atol=1e-7)
        assert (pi == 0.0).any(), "Expected exact 0.0 sparse skip on opposite prototype patches"
        worst_jump = 0.0
        for m in range(4):
            dpi = torch.autograd.grad(pi[:, m].sum(), ts, create_graph=True)[0]
            d2pi = torch.autograd.grad(dpi.sum(), ts, retain_graph=(m < 3), create_graph=False)[0]
            assert torch.isfinite(d2pi).all()
            worst_jump = max(worst_jump, float((d2pi[1:] - d2pi[:-1]).abs().max().item()))
        max_jumps_by_grid.append(worst_jump)

    # For a true C^2 function (Lipschitz 2nd derivative), 10x grid refinement shrinks adjacent d2 jumps O(h) -> 0
    assert max_jumps_by_grid[1] < 0.22 * max_jumps_by_grid[0]
    assert max_jumps_by_grid[2] < 0.12 * max_jumps_by_grid[1]
    assert max_jumps_by_grid[2] < 0.50, f"Discontinuous 2nd derivative jump {max_jumps_by_grid[2]:.3f}"

    # Strict state_dict round-trip into a fresh 0-level, 1-patch instance
    model.eval()
    with torch.no_grad():
        y_ref, st_ref = model(x, return_stats=True)
    assert st_ref.level_patch_counts == [4]
    assert st_ref.active_flops < st_ref.max_flops

    fresh = NeuralAMRNet(in_dim=4, out_dim=3, coarse_width=16, refine_width=16, max_levels=2, max_patches_per_level=1)
    fresh.load_state_dict(model.state_dict(), strict=True)
    assert fresh.num_refinement_levels == 1
    assert isinstance(fresh.levels[0], RefinementLevel) and fresh.levels[0].num_patches == 4
    fresh.eval()
    with torch.no_grad():
        y_loaded, st_loaded = fresh(x, return_stats=True)
    assert torch.allclose(y_ref, y_loaded, atol=1e-6)
    assert abs(st_ref.active_flops - st_loaded.active_flops) < 1e-4


def test_zero_sync_forward_modes_match_dynamic_on_cpu_and_cuda():
    """Verify 'dynamic', 'masked_dense', 'static_topk', and 'auto' match to numerical precision."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        torch.manual_seed(77)
        model = NeuralAMRNet(
            in_dim=6, out_dim=4, coarse_width=20, refine_width=20, max_levels=2, max_patches_per_level=4
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.subdivide(opt)
        model.branch_frontier_laterally(4, opt)
        model.subdivide(opt)

        x_tr = torch.randn(256, 6, device=dev)
        y_tr = torch.randn(256, 4, device=dev)
        for _ in range(4):
            opt.zero_grad()
            loss, _ = model.compute_training_loss(x_tr, y_tr)
            loss.backward()
            opt.step()

        model.eval()
        x_te = torch.randn(128, 6, device=dev)
        outs = {}
        with torch.no_grad():
            for mode in ("dynamic", "masked_dense", "static_topk", "auto"):
                model.forward_mode = mode
                outs[mode] = model(x_te)

        for mode in ("masked_dense", "static_topk", "auto"):
            assert torch.allclose(outs["dynamic"], outs[mode], atol=1e-5), (
                f"[{dev_str}] Mode {mode} diverged from dynamic: {(outs['dynamic'] - outs[mode]).abs().max()}"
            )


def test_roi_query_and_cudagraph_warmup_prevent_silent_topk_token_dropping():
    """
    Regression test for static_topk ROI truncation:
    When a model's stationary zoom_cap is ~11% (trained on uniform data) and a user queries a
    B=2048 batch of 100%-active shock/contact ROI points (B * W = 131,072 > 65,536), both
    `query_roi(x)` (`exact=True`) and fresh CUDA Graph warmup must preserve 100% accuracy.
    """
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        torch.manual_seed(91)
        model = NeuralAMRNet(in_dim=16, out_dim=8, coarse_width=64, refine_width=64, max_levels=2).to(dev)
        model.subdivide()
        model.subdivide()
        model.eval()

        with torch.no_grad():
            for lvl in model.levels:
                assert isinstance(lvl, RefinementLevel) and lvl.gate is not None
                nn.init.normal_(lvl.core.head.weight, std=0.5)
                lvl.set_zoom_cap(0.11)
                lvl.gate.fc3.bias.fill_(2.5)  # 100% active ROI points!

            x_roi = torch.randn(2048, 16, device=dev)
            model.forward_mode = "dynamic"
            y_exact = model(x_roi)

            model.forward_mode = "auto"
            model.invalidate_cuda_graphs()
            y_roi = model.query_roi(x_roi)
            assert torch.allclose(y_exact, y_roi, atol=1e-5), (
                f"[{dev_str}] query_roi dropped active tokens! Max diff: {(y_exact - y_roi).abs().max()}"
            )

            # Fresh auto/CUDAGraph capture on ROI batch must also auto-expand zoom_cap during warmup
            model.invalidate_cuda_graphs()
            for lvl in model.levels:
                assert isinstance(lvl, RefinementLevel)
                lvl.set_zoom_cap(0.11)
            y_auto_fresh = model(x_roi)
            assert torch.allclose(y_exact, y_auto_fresh, atol=1e-5), (
                f"[{dev_str}] Fresh auto forward dropped ROI tokens! Max diff: {(y_exact - y_auto_fresh).abs().max()}"
            )


def test_fixed_depth_init_levels_trains_without_hooks_or_subdivide_calls():
    """
    Verify simplified Fixed-Depth AMR (`init_levels = max_levels`) attaches zero ConflictMonitor
    hooks and trains cleanly in a standard 4-line PyTorch optimizer loop + state_dict round-trip.
    """
    torch.manual_seed(123)
    model = NeuralAMRNet(in_dim=4, out_dim=2, coarse_width=16, refine_width=16, max_levels=2, init_levels=2)
    assert model.num_refinement_levels == 2
    assert model.conflict_monitor is None

    x = torch.randn(64, 4)
    y = torch.sin(3.0 * x[:, :2])
    with torch.no_grad():
        y0_coarse, _ = model.coarse(x)
        y0_full = model(x)
    assert torch.allclose(y0_coarse, y0_full, atol=1e-7)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(8):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(x)
    assert F.mse_loss(y_pred, y).item() < F.mse_loss(y0_full, y).item()

    fresh = NeuralAMRNet(in_dim=4, out_dim=2, coarse_width=16, refine_width=16, max_levels=2, init_levels=0)
    fresh.load_state_dict(model.state_dict(), strict=True)
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(y_pred, fresh(x), atol=1e-6)


def test_neural_amr_head_plugin_and_unified_mis_weights():
    """Verify NeuralAMRHead 0-jump initialization, unified loss training, sparse skip, and compute_mis_weights."""
    from manifold_amr import NeuralAMRHead, compute_mis_weights

    torch.manual_seed(55)
    head = NeuralAMRHead(in_dim=6, feat_dim=24, out_dim=3, width=32, num_blocks=1, gate_hidden=16)
    x = torch.randn(4, 20, 6)
    h = torch.randn(4, 20, 24, requires_grad=True)
    y_base = torch.randn(4, 20, 3, requires_grad=True)
    y_tgt = y_base.detach() + 0.8 * torch.sin(4.0 * x[:, :, :3])

    head.eval()
    with torch.no_grad():
        corr0 = head(x, h)
    assert torch.allclose(corr0, torch.zeros_like(corr0), atol=1e-7)

    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    for _ in range(6):
        opt.zero_grad()
        h_loss, y_ref = head.compute_loss(x, h, y_base, y_tgt)
        h_loss.backward()
        assert h.grad is None and y_base.grad is None, "NeuralAMRHead leaked gradients into backbone!"
        opt.step()

    head.eval()
    zr = head.zoom_rate(x, h)
    assert 0.0 <= zr <= 1.0
    assert head.flops_per_sample(zoom_rate=zr) <= head.flops_per_sample(zoom_rate=1.0)

    w_mis = compute_mis_weights(
        torch.tensor([True, False, False, False]),
        torch.tensor([True, True]),
        p_base=0.25,
        n_open_act=2,
    )
    assert w_mis.shape == (6,)
    assert abs(float(w_mis.mean().item()) - 1.0) < 1e-5
    assert float(w_mis[0].item()) < float(w_mis[1].item())


def test_covariance_aware_effective_output_dim_handles_correlation_and_shocks():
    """
    Verify covariance-aware Satterthwaite-Welch `effective_output_dim`:
      1. Recovers `~18` on isotropic independent `K=18` Gaussian residuals.
      2. Recovers `~3` (instead of diagonal `18`) on rank-3 coupled `K=18` residuals with equal marginal variances.
      3. Preserves `~18` on isotropic `K=18` bulk noise with a `15%` localized high-amplitude shock pocket
         (avoiding the 4th-moment kurtosis blow-up that collapses naive `2 E[q]^2 / Var(q)` to `1.0`).
      4. Supports non-uniform MIS `sample_weights`.
    """
    from manifold_amr import calibrated_tau_eff, effective_output_dim

    torch.manual_seed(2026)
    b, k = 512, 18

    r_iso = torch.randn(b, k)
    assert 15.5 <= effective_output_dim(r_iso ** 2, residuals=r_iso) <= 18.0
    assert 15.0 <= effective_output_dim(r_iso ** 2) <= 18.0

    z3 = torch.randn(b, 3)
    mix = torch.randn(3, k)
    mix = mix / mix.norm(dim=0, keepdim=True)
    r_corr3 = z3 @ mix
    k_corr_gram = effective_output_dim(r_corr3 ** 2, residuals=r_corr3)
    k_corr_e2 = effective_output_dim(r_corr3 ** 2)
    assert 2.2 <= k_corr_gram <= 3.8, f"Expected ~3.0 for rank-3 coupled residuals, got {k_corr_gram}"
    assert 2.2 <= k_corr_e2 <= 4.0, f"Expected ~3.0 for e2-only rank-3 coupled residuals, got {k_corr_e2}"
    assert calibrated_tau_eff(1.65, k_corr_gram) > calibrated_tau_eff(1.65, 18.0) + 0.12

    # Localized 15% shock pocket of amplitude 15x on top of independent 18D bulk noise
    r_shock = torch.randn(b, k)
    n_sh = int(0.15 * b)
    r_shock[:n_sh] = r_shock[:n_sh] + 15.0
    k_shock_gram = effective_output_dim(r_shock ** 2, residuals=r_shock)
    k_shock_e2 = effective_output_dim(r_shock ** 2)
    assert 15.5 <= k_shock_gram <= 18.0, f"Shock pocket collapsed bulk Gram K_eff to {k_shock_gram}"
    assert 15.0 <= k_shock_e2 <= 18.0, f"Shock pocket collapsed bulk SW K_eff to {k_shock_e2}"

    # MIS sample weights (downweighting oversampled shock points by 0.15x)
    w_mis = torch.ones(b)
    w_mis[:n_sh] = 0.15
    w_mis = w_mis / w_mis.mean()
    k_corr_mis = effective_output_dim(r_corr3 ** 2, sample_weights=w_mis, residuals=r_corr3)
    assert 2.1 <= k_corr_mis <= 4.0


def test_amplitude_preserving_deployment_budget_calibration():
    """
    Verify P3 `LocalizedZoomGate` deployment budget knob (`z_deploy = alpha * (z + delta_b)`):
      - Preserves exact active set `{z_deploy > 0} == {z + delta_b > 0}`.
      - Restores `g > 0.95` shock amplitude where naive bias shift (`slope_gain=0.0`) traps states in the collar.
      - Idempotent & bit-exact reversible via `reset_deployment_shift()` and `train(True)`.
      - Preserves C^2 smoothness and works end-to-end on `NeuralAMRHead` and `NeuralAMRNet`.
    """
    from manifold_amr import LocalizedZoomGate, NeuralAMRHead

    torch.manual_seed(303)
    gate = LocalizedZoomGate(in_dim=8, feat_dim=16, hidden_dim=20, init_bias=1.8)
    with torch.no_grad():
        gate.fc3.weight.mul_(12.0)  # Realistic post-BCE logit dynamic range (`z in [-3, +5]`)
    gate.eval()
    w_orig = gate.fc3.weight.detach().clone()
    b_orig = gate.fc3.bias.detach().clone()

    x = torch.randn(1024, 8)
    h = torch.randn(1024, 16)
    with torch.no_grad():
        _, z0 = gate(x, h)
        delta_b = -float(torch.quantile(z0.reshape(-1), 0.85).item())

        # Naive shift without slope compensation traps surviving interior states inside the quintic collar
        gate.set_deployment_shift(delta_b, slope_gain=0.0)
        g_naive, z_naive = gate(x, h)
        act_naive = z_naive.reshape(-1) > 0.0

        # Amplitude-preserving shift (`slope_gain=3.0`)
        alpha = gate.set_deployment_shift(delta_b, slope_gain=3.0)
        assert alpha > 1.0
        g_amp, z_amp = gate(x, h)
        act_amp = z_amp.reshape(-1) > 0.0

    assert torch.equal(act_naive, act_amp), "Slope compensation altered active support set!"
    assert float(g_amp.reshape(-1)[act_amp].mean().item()) > float(g_naive.reshape(-1)[act_naive].mean().item()) + 0.35

    # Idempotence & bit-exact reversibility
    gate.set_deployment_shift(-0.7)
    gate.reset_deployment_shift()
    assert torch.allclose(gate.fc3.weight, w_orig, atol=1e-7)
    assert torch.allclose(gate.fc3.bias, b_orig, atol=1e-7)

    duty_achieved, _ = gate.calibrate_target_duty(x, h, target_duty=0.12)
    assert abs(duty_achieved - 0.12) < 0.02
    gate.train(True)
    assert torch.allclose(gate.fc3.weight, w_orig, atol=1e-7)

    # NeuralAMRHead & NeuralAMRNet wrappers (even at raw small-norm init, calibrate_target_duty saturates active states!)
    head = NeuralAMRHead(in_dim=8, feat_dim=16, out_dim=4, width=32).eval()
    mask = torch.ones(1024, dtype=torch.bool)
    mask[800:] = False
    hd_duty, _ = head.calibrate_target_duty(x, h, target_duty=0.08, mask=mask)
    assert abs(hd_duty - 0.08) < 0.025
    assert abs(head.zoom_rate(x, h, mask=mask) - hd_duty) < 1e-5
    with torch.no_grad():
        gh_post, _ = head.gate(x[mask], h[mask])
        assert float(gh_post[gh_post > 0.0].mean().item()) > 0.50

    net = NeuralAMRNet(in_dim=8, out_dim=4, coarse_width=24, refine_width=24, max_levels=2, init_levels=2).eval()
    rates = net.calibrate_target_duties(x, [0.20, 0.50], conditional=True)
    assert len(rates) == 2 and abs(rates[0] - 0.20) < 0.025 and abs(rates[1] - 0.10) < 0.025


def test_zero_sync_triton_and_packed_backends_match_eager_across_tiers_and_patches():
    """
    Verify Zero-Sync Triton / packed inference matches eager dynamic execution across:
      - `NeuralAMRHead` (Tier A `width=32` & Tier B `width=96`, masked & unmasked, `0%`, `20%`, `100%` duty),
      - `NeuralAMRNet` (Tier A `width=32`, Tier B `width=96`, `always_open_gates=True`, and 4-patch `Tree-AMR`
        at both Tier A `width=36` and Tier B `width=96`, including `100%` ROI shock duty & `CUDAGraph`).
    """
    from manifold_amr import NeuralAMRHead, RefinementCore

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        torch.manual_seed(404)

        # 1. NeuralAMRHead: Tier A (width=32 <= 64) and Tier B (width=96 > 64)
        for h_width in (32, 96):
            head = NeuralAMRHead(in_dim=7, feat_dim=24, out_dim=5, width=h_width, num_blocks=2, gate_hidden=20).to(dev)
            nn.init.normal_(head.core.head.weight, std=0.4)
            nn.init.normal_(head.core.head.bias, std=0.1)
            head.eval()

            xh = torch.randn(3, 65, 7, device=dev)
            hh = torch.randn(3, 65, 24, device=dev)
            mh = torch.rand(3, 65, device=dev) > 0.2

            for duty in (0.0, 0.25, 1.0):
                head.calibrate_target_duty(xh, hh, target_duty=duty, mask=mh)
                with torch.no_grad():
                    head.backend = "eager"
                    y_eager = head(xh, hh, mask=mh)
                    head.backend = "triton"
                    y_triton = head(xh, hh, mask=mh)
                assert torch.allclose(y_eager, y_triton, atol=1e-5), (
                    f"[{dev_str}] Head w={h_width} duty={duty} max diff: {(y_eager - y_triton).abs().max()}"
                )

        # 2. NeuralAMRNet: Tier A (w=32, p=1 & p=4) and Tier B (w=96, p=1 & p=4) + always_open
        configs = [
            (32, 1, False),
            (36, 4, False),
            (96, 1, False),
            (96, 4, False),
            (32, 1, True),
        ]
        for r_width, n_patches, always_open in configs:
            net = NeuralAMRNet(
                in_dim=9,
                out_dim=5,
                coarse_width=24,
                refine_width=r_width,
                refine_blocks=2,
                gate_hidden=20,
                max_levels=2,
                max_patches_per_level=n_patches,
                always_open_gates=always_open,
            ).to(dev)
            net.subdivide()
            if n_patches > 1:
                u_seed = torch.randn(128, 9 + 24, device=dev)
                assert isinstance(net.levels[0], RefinementLevel)
                net.levels[0].branch_laterally(n_patches, active_unit_features=u_seed)
            net.subdivide()
            with torch.no_grad():
                for lvl in net.levels:
                    assert isinstance(lvl, RefinementLevel)
                    if lvl.patches is not None:
                        for p_core in lvl.patches:
                            assert isinstance(p_core, RefinementCore)
                            nn.init.normal_(p_core.head.weight, std=0.35)
                            nn.init.normal_(p_core.head.bias, std=0.1)
                    else:
                        nn.init.normal_(lvl.core.head.weight, std=0.35)
                        nn.init.normal_(lvl.core.head.bias, std=0.1)
            net.eval()

            x_eval = torch.randn(192, 9, device=dev)
            duties_to_test = [(1.0, 1.0)] if always_open else [(0.0, 0.0), (0.28, 0.40), (1.0, 1.0)]
            for d1, d2 in duties_to_test:
                if not always_open:
                    net.calibrate_target_duties(x_eval, [d1, d2], conditional=True)
                with torch.no_grad():
                    net.forward_mode = "dynamic"
                    y_dyn = net(x_eval)
                    net.forward_mode = "triton"
                    net.invalidate_cuda_graphs()
                    y_tri = net(x_eval)
                    y_roi = net.query_roi(x_eval)
                assert torch.allclose(y_dyn, y_tri, atol=1e-5), (
                    f"[{dev_str}] Net w={r_width} p={n_patches} d=({d1},{d2}) diff: {(y_dyn - y_tri).abs().max()}"
                )
                assert torch.allclose(y_dyn, y_roi, atol=1e-5)




# -*- coding: utf-8 -*-
"""Pure mathematical & statistical unit tests for Work Package C diffusion analysis."""
from __future__ import annotations

import numpy as np

from protocols.diffusion_analysis.diffusion_math import (
    aggregate_hierarchical_curves,
    axial_center_and_resultant,
    axial_unwrap_deg,
    compute_time_lag_msd,
    dax_deg,
    fit_linear_diffusion,
    paired_cluster_bootstrap_diffusion,
    sliding_spike_pav_on_grid,
)


def test_axial_unwrap_crosses_180_boundary_smoothly():
    # True continuous trajectory moving from 170 deg across 180->0 boundary up to 215 deg (+45 deg total)
    true_disp = np.linspace(0.0, 45.0, 10)
    wrapped = (170.0 + true_disp) % 180.0
    unwrapped = axial_unwrap_deg(wrapped, zero_origin=True)
    np.testing.assert_allclose(unwrapped, true_disp, atol=1e-10)

    # Reverse crossing across 0->180 boundary (-50 deg total)
    true_neg = np.linspace(0.0, -50.0, 11)
    wrapped_neg = (15.0 + true_neg) % 180.0
    unwrapped_neg = axial_unwrap_deg(wrapped_neg, zero_origin=True)
    np.testing.assert_allclose(unwrapped_neg, true_neg, atol=1e-10)


def test_centered_variance_removes_constant_ensemble_drift():
    t = np.linspace(0.0, 10.0, 501)
    v_drift = 2.5  # deg/s systematic drift
    d_true = 4.0   # deg^2/s pure diffusion
    rng = np.random.default_rng(42)
    dt = t[1] - t[0]

    seed_to_draws = {}
    for s in range(32):
        steps = rng.normal(0.0, np.sqrt(2.0 * d_true * dt), size=(2, t.size - 1))
        paths = np.concatenate([np.zeros((2, 1)), np.cumsum(steps, axis=1)], axis=1)
        paths = paths + v_drift * t[None, :]
        seed_to_draws[s] = paths

    agg = aggregate_hierarchical_curves(seed_to_draws)
    fit_unc = fit_linear_diffusion(t, agg["msd_uncentered_deg2"], (2.0, 8.0))
    fit_cnt = fit_linear_diffusion(t, agg["var_centered_deg2"], (2.0, 8.0))

    # Uncentered MSD grows quadratically (~ v^2 t^2 + 2 D t), so apparent linear slope >> 2 D
    assert fit_unc.d_eff_deg2_per_s > d_true + 10.0
    # Centered V(t) cleanly removes the drift and recovers D_true
    assert abs(fit_cnt.d_eff_deg2_per_s - d_true) < 1.2


def test_two_variable_coupled_ou_short_vs_long_diffusion_reduction():
    """Verify reduced-model physics: dphi = -a(phi-psi)dt + sqrt(2D)dW, dpsi = b(phi-psi)dt
    gives D_long / D_short -> (b / (a + b))^2 = (1 - F_inf)^2 while relative coordinate delta = phi - psi saturates.
    """
    a, b, d0 = 2.1, 4.9, 9.0  # F_inf = 0.30, (1 - F_inf)^2 = 0.49, lambda = 7.0 s^-1
    dt = 0.005
    n_steps = 2000  # 10.0 s
    n_paths = 600
    rng = np.random.default_rng(2026)

    phi = np.zeros(n_paths)
    psi = np.zeros(n_paths)
    msd_phi = np.zeros(n_steps + 1)
    var_delta = np.zeros(n_steps + 1)
    t = np.arange(n_steps + 1) * dt

    for k in range(1, n_steps + 1):
        delta = phi - psi
        dW = rng.normal(0.0, np.sqrt(dt), size=n_paths)
        phi = phi - a * delta * dt + np.sqrt(2.0 * d0) * dW
        psi = psi + b * delta * dt
        msd_phi[k] = np.mean(phi * phi)
        var_delta[k] = np.var(phi - psi)

    d_long = fit_linear_diffusion(t, msd_phi, (2.0, 8.0)).d_eff_deg2_per_s
    expected_long = d0 * ((b / (a + b)) ** 2)
    assert abs(d_long - expected_long) / expected_long < 0.12
    # Relative variance saturates near D / (a + b) = 9 / 7 ~= 1.286 with near-zero late slope
    late_rel_slope = fit_linear_diffusion(t, var_delta, (2.0, 8.0)).slope_deg2_per_s
    assert abs(late_rel_slope) < 0.15


def test_paired_cluster_bootstrap_and_time_lag_msd():
    t = np.arange(0.0, 10.01, 0.02)
    d_full_true = 3.0
    d_stat_true = 6.5
    full_map, stat_map = {}, {}
    for s in range(16):
        # Construct deterministic-slope synthetic curves with seed heterogeneity cancelled in paired diff
        base = (1.0 + 0.05 * (s - 7.5)) * t
        # Shape (2, T): two draws whose squared mean equals 2 * D * t
        f_sd = np.sqrt(2.0 * d_full_true * np.maximum(base, 0.0))
        s_sd = np.sqrt(2.0 * d_stat_true * np.maximum(base, 0.0))
        full_map[s] = np.stack([f_sd, -f_sd], axis=0)
        stat_map[s] = np.stack([s_sd, -s_sd], axis=0)

    res = paired_cluster_bootstrap_diffusion(full_map, stat_map, t, (2.0, 8.0), n_boot=1000, rng_seed=99)
    assert abs(res["D_full"]["point_estimate"] - d_full_true) < 0.05
    assert abs(res["D_static"]["point_estimate"] - d_stat_true) < 0.05
    assert abs(res["Delta_D_static_minus_full"]["point_estimate"] - (d_stat_true - d_full_true)) < 0.05
    assert res["Delta_D_static_minus_full"]["ci_low"] > 2.5

    # Time-lag MSD on Brownian path recovers 2 * D * tau
    rng = np.random.default_rng(11)
    dt = 0.02
    steps = rng.normal(0.0, np.sqrt(2.0 * 5.0 * dt), size=(200, 500))
    paths = np.concatenate([np.zeros((200, 1)), np.cumsum(steps, axis=1)], axis=1)
    tau_s, lag_msd = compute_time_lag_msd(paths, dt, max_lag_s=3.0)
    fit_lag = fit_linear_diffusion(tau_s, np.mean(lag_msd, axis=0), (0.5, 2.5))
    assert abs(fit_lag.d_eff_deg2_per_s - 5.0) < 0.6


def test_sliding_spike_pav_matches_known_bump_angle():
    theta_true = 62.5
    spike_t = np.linspace(10.0, 1000.0, 200)
    # Mix symmetric bumps at 62.5 deg and 242.5 deg (62.5 + 180)
    spike_a = np.where(np.arange(200) % 2 == 0, theta_true, theta_true + 180.0)
    grid = np.array([400.0, 600.0, 900.0])
    axis, length = sliding_spike_pav_on_grid(spike_t, spike_a, grid, window_ms=400.0)
    np.testing.assert_allclose(dax_deg(axis, theta_true), 0.0, atol=1e-10)
    np.testing.assert_allclose(length, 1.0, atol=1e-10)

    # Check axial_center_and_resultant
    theta_ring = np.arange(64) * 360.0 / 64.0
    w = np.exp(-(dax_deg(theta_ring, 135.0) ** 2) / (2.0 * 12.0 ** 2))
    c, r = axial_center_and_resultant(w, theta_ring)
    assert abs(float(dax_deg(c, 135.0))) < 1e-10
    assert 0.5 < float(r) <= 1.0

# -*- coding: utf-8 -*-
"""Fast deterministic unit & invariant tests for V2.1 Batch 2 (WPA, WPB, WPD).
Runs exclusively on `smoke.toml` and analytic kernels (< 15 s total, zero formal experiments).
"""
from __future__ import annotations

import numpy as np

from config import load_config
from protocols.common.env_guard import get_repo_root, pin_single_thread_blas

pin_single_thread_blas()

from experiment.phase11_pilot import mode_kwargs  # noqa: E402
from model.simulator import run_segment  # noqa: E402
from model.state import aligned_roll_bins  # noqa: E402
from protocols.graded_routes.simulator_routes import run_segment_routes  # noqa: E402
from protocols.target_dependent_stp.run_target_dependent_stp import REGIMES  # noqa: E402
from protocols.target_dependent_stp.simulator_target_het import (  # noqa: E402
    apply_target_het_shift,
    build_target_group_connectivity,
    run_b_pre_single_synapse_protocols,
    run_segment_target_het,
)
from protocols.driven_motion.simulator_velocity import (  # noqa: E402
    build_shifted_ie_connectivity,
    run_segment_velocity,
    verify_velocity_kernel_invariants,
)


def test_wpA_four_endpoints_bitwise_and_bounds():
    repo = get_repo_root()
    cfg = load_config(repo / "config" / "smoke.toml")
    for lo, lr, cond, k_val in [
        (1.0, 1.0, "dynamic", 1.0),
        (1.0, 0.0, "u_output_only", 0.8721143384065277),
        (0.0, 1.0, "u_release_only", 2.1329119922475366),
        (0.0, 0.0, "depletion_only", 1.4),
    ]:
        r_ref, s_ref = run_segment(cfg, condition=cond, seed=3, noise_pa=15.0, temporal_gain_scale=k_val)
        r_new, s_new, _ = run_segment_routes(
            cfg, lambda_o=lo, lambda_r=lr, seed=3, noise_pa=15.0, temporal_gain_scale=k_val
        )
        assert np.array_equal(r_ref.spike_times_e_ms, r_new.spike_times_e_ms)
        assert np.array_equal(r_ref.plfp_gaba_e, r_new.plfp_gaba_e)
        assert np.array_equal(s_ref.ve, s_new.ve)
        assert np.array_equal(s_ref.u, s_new.u)
        assert np.array_equal(s_ref.resources, s_new.resources)

    # Intermediate point (0.5, 0.5) bounds & mechanism diagnostic execution
    r_mid, s_mid, ex_mid = run_segment_routes(
        cfg,
        lambda_o=0.5,
        lambda_r=0.5,
        seed=1,
        noise_pa=0.0,
        temporal_gain_scale=1.25,
        record_gj_200hz=True,
        post_shift_diag={"t0_ms": 100.0, "duration_ms": 100.0, "shift_sign": 1.0},
    )
    assert s_mid.u is not None and s_mid.resources is not None
    assert np.all((s_mid.u >= 0.0) & (s_mid.u <= 1.0))
    assert np.all((s_mid.resources >= 0.0) & (s_mid.resources <= 1.0))
    assert ex_mid["gj_200hz_mean"].size == r_mid.plfp_gaba_e.size
    assert ex_mid["post_shift_diag_matrix"].shape[1] == 7


def test_wpB_b0_bitwise_bpre_and_label_preserving_coshift():
    repo = get_repo_root()
    cfg = load_config(repo / "config" / "smoke.toml")
    tgc = build_target_group_connectivity(cfg.network)
    assert np.allclose(tgc.w_out_A + tgc.w_out_B, tgc.base.ei_presynaptic_weight_sum, atol=1e-11, rtol=0.0)

    # B-pre single-synapse facilitating vs depressing distinction at 6.45 Hz
    df_bpre, _ = run_b_pre_single_synapse_protocols(REGIMES)
    b2a = df_bpre[(df_bpre.group == "B2_A") & (df_bpre.protocol == "Train10_6.45Hz")].iloc[0]
    b2b = df_bpre[(df_bpre.group == "B2_B") & (df_bpre.protocol == "Train10_6.45Hz")].iloc[0]
    assert float(b2a.Q2_over_Q1) > 1.25 and float(b2a.C10_over_C1) > 1.8
    assert abs(float(b2b.Q2_over_Q1) - 0.698) < 0.01 and float(b2b.C10_over_C1) < 1.0

    # B0 bitwise equivalence
    sa0, sb0 = REGIMES["B0"]
    for cond in ("dynamic", "u_output_only", "u_release_only", "static_gain"):
        kw = mode_kwargs(cond)
        r_ref, s_ref = run_segment(cfg, condition=cond, seed=2, noise_pa=10.0, **kw)
        r_het, s_het, _ = run_segment_target_het(
            cfg, condition=cond, stf_A=sa0, stf_B=sb0, seed=2, noise_pa=10.0,
            k_A=kw["temporal_gain_scale"], k_B=kw["temporal_gain_scale"],
            static_p_A=kw["static_gain"], static_p_B=kw["static_gain"], tg_connectivity=tgc,
        )
        assert np.array_equal(r_ref.spike_times_e_ms, r_het.spike_times_e_ms)
        assert np.array_equal(r_ref.plfp_gaba_e, r_het.plfp_gaba_e)
        assert np.array_equal(s_ref.ve, s_het.ve)

    # B2 label-preserving all-state co_shift rotational invariance (0 pA noise, after cue ends)
    sa2, sb2 = REGIMES["B2"]
    _r_pre, st_pre, _ = run_segment_target_het(
        cfg, condition="dynamic", stf_A=sa2, stf_B=sb2, seed=1, noise_pa=0.0, end_ms=80.0, tg_connectivity=tgc
    )
    assert aligned_roll_bins(11.25, 1024, 256) == (32, 8)  # full network: 8 I-bins (even)
    delta_even = 2.0 * (360.0 / cfg.network.ni)  # 2 I-bins (even) on smoke.toml
    eb, ib = aligned_roll_bins(delta_even, cfg.network.ne, cfg.network.ni)
    st_co = apply_target_het_shift(st_pre, "co_shift", eb, ib)
    _r0, st_end0, _ = run_segment_target_het(
        cfg, condition="dynamic", stf_A=sa2, stf_B=sb2, seed=1, noise_pa=0.0,
        start_state=st_pre, end_ms=cfg.simulation.duration_ms, tg_connectivity=tgc,
    )
    _rc, st_endc, _ = run_segment_target_het(
        cfg, condition="dynamic", stf_A=sa2, stf_B=sb2, seed=1, noise_pa=0.0,
        start_state=st_co, end_ms=cfg.simulation.duration_ms, tg_connectivity=tgc,
    )
    assert np.allclose(np.roll(st_end0.ve, eb), st_endc.ve, atol=1e-11, rtol=0.0)
    assert np.allclose(np.roll(st_end0.vi, ib), st_endc.vi, atol=1e-11, rtol=0.0)


def test_wpD_signed_kernel_and_checkpoint_continuation():
    repo = get_repo_root()
    cfg = load_config(repo / "config" / "smoke.toml")
    res_k = verify_velocity_kernel_invariants(cfg.network)
    assert res_k["pass"] is True and res_k["max_fft_vs_dense_error"] < 1e-10

    # Zero-shift bitwise identity
    r_ref, s_ref = run_segment(cfg, condition="dynamic", seed=5, noise_pa=10.0)
    r_v0, s_v0, _ = run_segment_velocity(cfg, condition="dynamic", seed=5, delta_shift_deg=0.0, noise_pa=10.0)
    assert np.array_equal(r_ref.spike_times_e_ms, r_v0.spike_times_e_ms)
    assert np.array_equal(r_ref.plfp_gaba_e, r_v0.plfp_gaba_e)
    assert np.array_equal(s_ref.ve, s_v0.ve)

    # Checkpoint continuation bitwise identity under nonzero shift
    sc = build_shifted_ie_connectivity(cfg.network, 2.0)
    r_full, s_full, _ = run_segment_velocity(
        cfg, condition="dynamic", seed=5, delta_shift_deg=2.0, drive_start_ms=80.0, noise_pa=0.0, shifted_connectivity=sc
    )
    _r_a, st_a, _ = run_segment_velocity(
        cfg, condition="dynamic", seed=5, delta_shift_deg=0.0, drive_start_ms=80.0, noise_pa=0.0, end_ms=80.0
    )
    r_b, s_b, _ = run_segment_velocity(
        cfg, condition="dynamic", seed=5, delta_shift_deg=2.0, drive_start_ms=80.0,
        noise_pa=0.0, shifted_connectivity=sc, start_state=st_a, end_ms=cfg.simulation.duration_ms,
    )
    assert np.array_equal(r_full.spike_times_e_ms, r_b.spike_times_e_ms)
    assert np.array_equal(r_full.plfp_gaba_e, r_b.plfp_gaba_e)
    assert np.array_equal(s_full.ve, s_b.ve)

# -*- coding: utf-8 -*-
"""Continuous Route Modulation Simulator (V2.1 Sec. 4 A2).

Equations:
  du_i/dt = (U - u_i)/tau_f,   dR_i/dt = (1 - R_i)/tau_r
  At E spike:
    u_i^+ = u_i^- + U * (1 - u_i^-)             (updated first)
    f_rel,i = U + lambda_r * (u_i^+ - U)
    R_i^+ = (1 - f_rel,i) * R_i^-
  Instantaneous efficacy:
    p_i(t) = k * [U + lambda_o * (u_i(t) - U)] * R_i(t)
    c_i(t) = s_i^NMDA(t) * p_i(t)

Endpoints (verified for exact bitwise equivalence to frozen `model.simulator.run_segment`):
  (lambda_o, lambda_r) = (1, 1) -> Full ("dynamic")
  (lambda_o, lambda_r) = (1, 0) -> Output-only ("u_output_only")
  (lambda_o, lambda_r) = (0, 1) -> Release-only ("u_release_only")
  (lambda_o, lambda_r) = (0, 0) -> Neither ("depletion_only")
"""
from __future__ import annotations

import numpy as np

from config.schema import ProjectConfig, STFConfig
from model.connectivity import Connectivity, build_connectivity
from model.result import SimulationResult
from model.simulator import (
    _cue_vector,
    _ei_sum_nmda,
    _ie_sum_gaba,
    _rng_streams,
    axial_profile_summary,
    paired_post_checkpoint_rng,
)
from model.state import RingNetworkState
from model.stp import DynamicSTFState


def _dax_scalar_or_arr(a_deg: np.ndarray | float, b_deg: float) -> np.ndarray | float:
    return ((np.asarray(a_deg, dtype=float) - float(b_deg) + 90.0) % 180.0) - 90.0


def route_efficacy_from_components(
    lambda_o: float,
    u: np.ndarray,
    resources: np.ndarray,
    stf_cfg: STFConfig,
) -> np.ndarray:
    u0 = float(stf_cfg.u_baseline)
    if lambda_o == 1.0:
        return u * resources
    if lambda_o == 0.0:
        return u0 * resources
    return (u0 + float(lambda_o) * (u - u0)) * resources


def apply_route_spikes(
    stf_state: DynamicSTFState,
    spikes: np.ndarray,
    stf_cfg: STFConfig,
    lambda_o: float,
    lambda_r: float,
) -> tuple[float, int]:
    """Update u first, then deplete R using U + lambda_r * (u^+ - U). Bitwise matches frozen endpoints."""
    if not np.any(spikes):
        return 0.0, 0
    u0 = float(stf_cfg.u_baseline)
    # Note: in frozen stp.py, "depletion_only" (0, 0) skips updating u because u is unused in (0, 0),
    # whereas dynamic / u_output_only / u_release_only update u first. Keeping u updated whenever
    # (lambda_o > 0 or lambda_r > 0) preserves exact bitwise identity across all 4 frozen modes!
    if lambda_o != 0.0 or lambda_r != 0.0:
        stf_state.u += spikes * u0 * (1.0 - stf_state.u)

    if lambda_r == 1.0:
        release_u: np.ndarray | float = stf_state.u
    elif lambda_r == 0.0:
        release_u = u0
    else:
        release_u = u0 + float(lambda_r) * (stf_state.u - u0)

    if np.isscalar(release_u):
        p = float(release_u)
        stf_state.resources -= spikes * stf_state.resources * p
        release_count = int(np.count_nonzero(spikes))
        release_sum = p * release_count
    else:
        rel_arr = np.asarray(release_u, dtype=float)
        stf_state.resources -= spikes * stf_state.resources * rel_arr
        used = rel_arr[spikes]
        release_count = int(used.size)
        release_sum = float(np.sum(used))

    np.clip(stf_state.u, 0.0, 1.0, out=stf_state.u)
    np.clip(stf_state.resources, 0.0, 1.0, out=stf_state.resources)
    return release_sum, release_count


def run_segment_routes(
    cfg: ProjectConfig,
    *,
    lambda_o: float,
    lambda_r: float,
    seed: int,
    noise_pa: float = 0.0,
    temporal_gain_scale: float = 1.0,
    condition_label: str | None = None,
    connectivity: Connectivity | None = None,
    start_state: RingNetworkState | None = None,
    end_ms: float | None = None,
    noise_draw: int | None = None,
    record_stp_trace: bool = False,
    record_gj_200hz: bool = False,
    post_shift_diag: dict | None = None,
) -> tuple[SimulationResult, RingNetworkState, dict]:
    """Run one trial with continuous route parameters (lambda_o, lambda_r) in [0, 1]^2.

    Optional `post_shift_diag`:
      dict(t0_ms=float, duration_ms=320.0, pre_shift_axis_deg=float, shift_sign=float)
      Records 1-ms resolution mechanism time series over [t0_ms, t0_ms + duration_ms]:
        - phi_s_deg, psi_eff_deg, psi_u_deg, delta_eff_deg
        - far_minus_near_gaba_current_pa, far_minus_near_gaba_conductance_ns (within +-10 deg of phi_s, SI Sec. S6)
    """
    cfg.validate()
    lo = float(lambda_o)
    lr = float(lambda_r)
    if not (0.0 - 1e-12 <= lo <= 1.0 + 1e-12 and 0.0 - 1e-12 <= lr <= 1.0 + 1e-12):
        raise ValueError(f"(lambda_o, lambda_r) must lie in [0, 1]^2, got ({lo}, {lr})")
    if not np.isfinite(temporal_gain_scale) or temporal_gain_scale <= 0.0:
        raise ValueError("temporal_gain_scale must be finite and > 0")

    if condition_label is None:
        if lo == 1.0 and lr == 1.0:
            condition_label = "dynamic"
        elif lo == 1.0 and lr == 0.0:
            condition_label = "u_output_only"
        elif lo == 0.0 and lr == 1.0:
            condition_label = "u_release_only"
        elif lo == 0.0 and lr == 0.0:
            condition_label = "depletion_only"
        else:
            condition_label = f"route_lo{lo:.2f}_lr{lr:.2f}"

    net, stf, sim, ana = cfg.network, cfg.stf, cfg.simulation, cfg.analysis
    conn = connectivity or build_connectivity(net)
    ne, ni = net.ne, net.ni

    if end_ms is None:
        end_ms = sim.duration_ms
    if end_ms < -1e-12 or end_ms - sim.duration_ms > 1e-9:
        raise ValueError(f'end_ms={end_ms} must lie in [0, duration_ms={sim.duration_ms}]')
    end_step = int(round(end_ms / sim.dt_ms))
    dt = sim.dt_ms
    steps = int(round(sim.duration_ms / dt))
    sample_every = int(round((1000.0 / sim.sampling_rate_hz) / dt))
    n_samples = steps // sample_every
    one_ms_every = max(1, int(round(1.0 / dt)))

    rng_init, rng_noise_e, rng_noise_i = _rng_streams(seed)
    max_ref_e = int(round(net.tau_ref_e_ms / dt))
    max_ref_i = int(round(net.tau_ref_i_ms / dt))
    cue = _cue_vector(conn.theta_e_deg, cfg)

    if start_state is None:
        start_step = 0
        ve = rng_init.uniform(-60.0, -50.0, ne)
        vi = rng_init.uniform(-60.0, -50.0, ni)
        ref_e = np.full(ne, max_ref_e, dtype=np.int32)
        ref_i = np.full(ni, max_ref_i, dtype=np.int32)
        x_nmda = np.zeros(ne)
        s_nmda = np.zeros(ne)
        s_gaba = np.zeros(ni)
        noise_e = np.zeros(ne)
        noise_i = np.zeros(ni)
        stf_state = DynamicSTFState.initialize(ne, stf)
        spike_t_e: list[float] = []
        spike_a_e: list[float] = []
        spike_t_i: list[float] = []
        spike_a_i: list[float] = []
        sample_times = np.empty(n_samples, dtype=float)
        plfp = np.empty(n_samples, dtype=float)
        sample_idx = 0
        efficacy_sum = np.zeros(ne)
        efficacy_count = 0
        match_num = 0.0
        match_den = 0.0
        release_u_sum = 0.0
        release_u_count = 0
        if noise_draw is not None:
            rng_noise_e, rng_noise_i = paired_post_checkpoint_rng(seed, noise_draw)
    else:
        start_step = int(start_state.step)
        ve = start_state.ve.copy()
        vi = start_state.vi.copy()
        ref_e = start_state.ref_e.copy()
        ref_i = start_state.ref_i.copy()
        x_nmda = start_state.x_nmda.copy()
        s_nmda = start_state.s_nmda.copy()
        s_gaba = start_state.s_gaba.copy()
        noise_e = start_state.noise_e.copy()
        noise_i = start_state.noise_i.copy()
        assert start_state.u is not None and start_state.resources is not None
        stf_state = DynamicSTFState(u=start_state.u.copy(), resources=start_state.resources.copy())
        if noise_draw is None:
            rng_noise_e.bit_generator.state = start_state.rng_noise_e_state
            rng_noise_i.bit_generator.state = start_state.rng_noise_i_state
        else:
            rng_noise_e, rng_noise_i = paired_post_checkpoint_rng(seed, noise_draw)
            noise_e = np.zeros_like(noise_e)
            noise_i = np.zeros_like(noise_i)
        spike_t_e = list(start_state.spike_times_e_ms)
        spike_a_e = list(start_state.spike_angles_e_deg)
        spike_t_i = list(start_state.spike_times_i_ms)
        spike_a_i = list(start_state.spike_angles_i_deg)
        sample_times = start_state.sample_times_ms.copy()
        plfp = start_state.plfp_gaba_e.copy()
        sample_idx = int(start_state.sample_idx)
        efficacy_sum = start_state.efficacy_sum.copy()
        efficacy_count = int(start_state.efficacy_count)
        match_num = float(start_state.match_num)
        match_den = float(start_state.match_den)
        release_u_sum = float(start_state.release_u_sum)
        release_u_count = int(start_state.release_u_count)

    trace_times: list[float] = []
    trace_u_axis: list[float] = []
    trace_u_resultant: list[float] = []
    trace_u_mass: list[float] = []
    trace_r_axis: list[float] = []
    trace_r_resultant: list[float] = []
    trace_r_mass: list[float] = []

    gj_200hz_t: list[float] = []
    gj_200hz_mean: list[float] = []
    drive_steps_in_window = 0

    diag_active = post_shift_diag is not None
    diag_t0 = float(post_shift_diag["t0_ms"]) if diag_active else -1.0
    diag_t1 = diag_t0 + float(post_shift_diag.get("duration_ms", 320.0)) if diag_active else -1.0
    diag_shift_sign = float(post_shift_diag.get("shift_sign", 1.0)) if diag_active else 1.0
    diag_rows: list[tuple[float, float, float, float, float, float, float]] = []

    dec_x_half = np.exp(-dt / (2.0 * net.tau_x_ms))
    dec_x = np.exp(-dt / net.tau_x_ms)
    dec_g_half = np.exp(-dt / (2.0 * net.tau_gaba_ms))
    dec_g = np.exp(-dt / net.tau_gaba_ms)

    noise_scale = float(noise_pa) * np.sqrt(dt) / np.sqrt(net.tau_noise_ms)
    mg = net.magnesium_mm
    theta_e_ax = conn.theta_e_deg % 180.0

    for step in range(start_step, end_step):
        t_ms = step * dt
        stim_e: np.ndarray | float = cue if (sim.cue_start_ms < t_ms < sim.cue_end_ms) else 0.0

        out_ref_e = ref_e == max_ref_e
        out_ref_i = ref_i == max_ref_i

        # ----- K1: pyramidal cells -----
        sum_gie = _ie_sum_gaba(s_gaba, conn, ne)
        i_gaba_e = (ve - net.e_inh_mv) * net.g_gaba_ie_ns * sum_gie
        i_leak_e = net.g_leak_e_ns * (ve - net.e_leak_mv)
        k1_e = (stim_e - i_gaba_e - i_leak_e + net.background_e_pa - noise_e) / net.cm_e_pf
        ve_half = ve + (dt / 2.0) * k1_e

        # ----- K1: interneurons -----
        eff_now = route_efficacy_from_components(lo, stf_state.u, stf_state.resources, stf)
        if temporal_gain_scale != 1.0:
            eff_now = eff_now * temporal_gain_scale
        effective_nmda = s_nmda * eff_now
        sum_nei = _ei_sum_nmda(effective_nmda, conn)
        i_nmda_i = (
            (vi - net.e_exc_mv)
            * net.g_nmda_ei_ns
            * sum_nei
            / (1.0 + mg * np.exp(-0.062 * vi) / 3.57)
        )
        i_gaba_i = (vi - net.e_inh_mv) * net.g_gaba_ii_ns * np.sum(s_gaba)
        i_leak_i = net.g_leak_i_ns * (vi - net.e_leak_mv)
        k1_i = (-i_nmda_i - i_gaba_i - i_leak_i + net.background_i_pa - noise_i + net.ms_current_i_pa) / net.cm_i_pf
        vi_half = vi + (dt / 2.0) * k1_i

        # ----- midpoint synaptic/noise/STF states -----
        k1_s = -s_nmda / net.tau_nmda_ms + net.alpha_nmda_khz * x_nmda * (1.0 - s_nmda)
        s_nmda_half = s_nmda + (dt / 2.0) * k1_s
        x_nmda_half = x_nmda * dec_x_half
        s_gaba_half = s_gaba * dec_g_half
        noise_e_half = noise_e - (dt / 2.0) * noise_e / net.tau_noise_ms
        noise_i_half = noise_i - (dt / 2.0) * noise_i / net.tau_noise_ms

        u_half, r_half = stf_state.half_step_recovery(dt, stf)
        eff_half = route_efficacy_from_components(lo, u_half, r_half, stf) * temporal_gain_scale

        # ----- K2: pyramidal cells -----
        sum_gie_half = _ie_sum_gaba(s_gaba_half, conn, ne)
        i_gaba_e_half = (ve_half - net.e_inh_mv) * net.g_gaba_ie_ns * sum_gie_half
        i_leak_e_half = net.g_leak_e_ns * (ve_half - net.e_leak_mv)
        k2_e = (stim_e - i_gaba_e_half - i_leak_e_half + net.background_e_pa - noise_e_half) / net.cm_e_pf
        ve = ve + dt * k2_e * out_ref_e

        # ----- K2: interneurons -----
        sum_nei_half = _ei_sum_nmda(s_nmda_half * eff_half, conn)
        i_nmda_i_half = (
            (vi_half - net.e_exc_mv)
            * net.g_nmda_ei_ns
            * sum_nei_half
            / (1.0 + mg * np.exp(-0.062 * vi_half) / 3.57)
        )
        i_gaba_i_half = (vi_half - net.e_inh_mv) * net.g_gaba_ii_ns * np.sum(s_gaba_half)
        i_leak_i_half = net.g_leak_i_ns * (vi_half - net.e_leak_mv)
        k2_i = (
            -i_nmda_i_half
            - i_gaba_i_half
            - i_leak_i_half
            + net.background_i_pa
            - noise_i_half
            + net.ms_current_i_pa
        ) / net.cm_i_pf
        vi = vi + dt * k2_i * out_ref_i

        # ----- advance synapses and exogenous OU noise -----
        k2_s = -s_nmda_half / net.tau_nmda_ms + net.alpha_nmda_khz * x_nmda_half * (1.0 - s_nmda_half)
        x_nmda *= dec_x
        s_nmda += dt * k2_s
        s_gaba *= dec_g

        noise_e = noise_e - dt * noise_e_half / net.tau_noise_ms + rng_noise_e.normal(size=ne) * noise_scale
        noise_i = noise_i - dt * noise_i_half / net.tau_noise_ms + rng_noise_i.normal(size=ni) * noise_scale

        stf_state.recover_full_step(dt, stf)

        # ----- threshold, refractory state, synaptic spike updates -----
        ve = np.where(out_ref_e, ve, net.reset_mv)
        spikes_e = ve >= net.threshold_mv
        ve = np.where(spikes_e, net.reset_mv, ve)
        ref_e = (~spikes_e) * out_ref_e * ref_e + (~out_ref_e) * (ref_e + 1)
        ref_e = ref_e.astype(np.int32, copy=False)
        x_nmda += spikes_e

        step_release_sum, step_release_count = apply_route_spikes(stf_state, spikes_e, stf, lo, lr)
        if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
            release_u_sum += float(step_release_sum)
            release_u_count += int(step_release_count)

        vi = np.where(out_ref_i, vi, net.reset_mv)
        spikes_i = vi >= net.threshold_mv
        vi = np.where(spikes_i, net.reset_mv, vi)
        ref_i = (~spikes_i) * out_ref_i * ref_i + (~out_ref_i) * (ref_i + 1)
        ref_i = ref_i.astype(np.int32, copy=False)
        s_gaba += spikes_i

        if np.any(spikes_e):
            idx = np.flatnonzero(spikes_e)
            spike_t_e.extend([t_ms] * idx.size)
            spike_a_e.extend(conn.theta_e_deg[idx].tolist())
        if np.any(spikes_i):
            idx = np.flatnonzero(spikes_i)
            spike_t_i.extend([t_ms] * idx.size)
            spike_a_i.extend(conn.theta_i_deg[idx].tolist())

        eff_post = route_efficacy_from_components(lo, stf_state.u, stf_state.resources, stf) * temporal_gain_scale
        if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
            weighted_gate = conn.ei_presynaptic_weight_sum * s_nmda
            match_num += float(np.dot(weighted_gate, eff_post))
            match_den += float(np.sum(weighted_gate))
            drive_steps_in_window += 1

        if (step + 1) % sample_every == 0 and sample_idx < n_samples:
            t_next = (step + 1) * dt
            sample_times[sample_idx] = t_next
            plfp[sample_idx] = float(np.mean(i_gaba_e_half))
            if record_gj_200hz:
                gj_200hz_t.append(t_next)
                gj_200hz_mean.append(float(np.mean(sum_nei_half)))
            if record_stp_trace:
                ua, ur, um = axial_profile_summary(
                    np.maximum(stf_state.u - stf.u_baseline, 0.0),
                    conn.theta_e_deg,
                )
                ra, rr, rm = axial_profile_summary(
                    np.maximum(1.0 - stf_state.resources, 0.0),
                    conn.theta_e_deg,
                )
                trace_times.append(t_next)
                trace_u_axis.append(ua)
                trace_u_resultant.append(ur)
                trace_u_mass.append(um)
                trace_r_axis.append(ra)
                trace_r_resultant.append(rr)
                trace_r_mass.append(rm)
            if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
                efficacy_sum += eff_post
                efficacy_count += 1
            sample_idx += 1

        # Optional 1-ms post-shift spatial feedback readout (SI Sec. S6 [P41])
        if diag_active and ((step + 1) % one_ms_every == 0):
            t_now = (step + 1) * dt
            if diag_t0 <= t_now <= diag_t1 + 1e-9:
                phi_s, _, _ = axial_profile_summary(s_nmda, conn.theta_e_deg)
                c_vec = s_nmda * eff_post
                psi_eff, _, _ = axial_profile_summary(c_vec, conn.theta_e_deg)
                psi_u, _, _ = axial_profile_summary(np.maximum(stf_state.u - stf.u_baseline, 0.0), conn.theta_e_deg)
                if np.isfinite(phi_s) and np.isfinite(psi_eff):
                    # Sign-aligned toward pre-shift position: positive means psi_eff lags behind shift toward old pos
                    delta_eff = float(diag_shift_sign * _dax_scalar_or_arr(phi_s, psi_eff))
                else:
                    delta_eff = float("nan")

                # Far-minus-near GABAergic current (pA) and conductance (nS) within +-10 deg of phi_s
                if np.isfinite(phi_s):
                    rel_ax = np.asarray(_dax_scalar_or_arr(theta_e_ax, phi_s), dtype=float)
                    # If shift_sign > 0 (shifted toward +theta), far side is rel_ax in (0, +10], near side is [-10, 0)
                    aligned_side = diag_shift_sign * rel_ax
                    far_mask = (aligned_side > 0.0) & (aligned_side <= 10.0)
                    near_mask = (aligned_side < 0.0) & (aligned_side >= -10.0)
                    g_cond_e = net.g_gaba_ie_ns * sum_gie_half
                    if np.any(far_mask) and np.any(near_mask):
                        i_far_minus_near = float(np.mean(i_gaba_e_half[far_mask]) - np.mean(i_gaba_e_half[near_mask]))
                        g_far_minus_near = float(np.mean(g_cond_e[far_mask]) - np.mean(g_cond_e[near_mask]))
                    else:
                        i_far_minus_near = float("nan")
                        g_far_minus_near = float("nan")
                else:
                    i_far_minus_near = float("nan")
                    g_far_minus_near = float("nan")
                diag_rows.append(
                    (t_now - diag_t0, phi_s, psi_eff, psi_u, delta_eff, i_far_minus_near, g_far_minus_near)
                )

        # Sampled efficacy profile accumulation inside sample_every block (matching frozen simulator.py line 413)

    mean_profile = efficacy_sum / efficacy_count if efficacy_count else np.full(ne, float(stf.u_baseline))
    result = SimulationResult(
        condition=condition_label,
        seed=int(seed),
        noise_pa=float(noise_pa),
        static_gain=None,
        temporal_gain_scale=float(temporal_gain_scale),
        resource_release_u_override=None,
        theta_e_deg=conn.theta_e_deg.copy(),
        spike_times_e_ms=np.asarray(spike_t_e, dtype=float),
        spike_angles_e_deg=np.asarray(spike_a_e, dtype=float),
        spike_times_i_ms=np.asarray(spike_t_i, dtype=float),
        spike_angles_i_deg=np.asarray(spike_a_i, dtype=float),
        sample_times_ms=sample_times[:sample_idx].copy(),
        plfp_gaba_e=plfp[:sample_idx].copy(),
        mean_efficacy_by_e=mean_profile,
        gain_match_numerator=match_num,
        gain_match_denominator=match_den,
        resource_release_u_sum=float(release_u_sum),
        resource_release_u_count=int(release_u_count),
        stp_trace_times_ms=np.asarray(trace_times, dtype=float),
        stp_u_axis_deg=np.asarray(trace_u_axis, dtype=float),
        stp_u_resultant=np.asarray(trace_u_resultant, dtype=float),
        stp_u_mass=np.asarray(trace_u_mass, dtype=float),
        stp_r_axis_deg=np.asarray(trace_r_axis, dtype=float),
        stp_r_resultant=np.asarray(trace_r_resultant, dtype=float),
        stp_r_mass=np.asarray(trace_r_mass, dtype=float),
    )
    state = RingNetworkState(
        step=end_step,
        ve=ve.copy(),
        vi=vi.copy(),
        ref_e=ref_e.copy(),
        ref_i=ref_i.copy(),
        x_nmda=x_nmda.copy(),
        s_nmda=s_nmda.copy(),
        s_gaba=s_gaba.copy(),
        noise_e=noise_e.copy(),
        noise_i=noise_i.copy(),
        u=stf_state.u.copy(),
        resources=stf_state.resources.copy(),
        rng_noise_e_state=rng_noise_e.bit_generator.state,
        rng_noise_i_state=rng_noise_i.bit_generator.state,
        spike_times_e_ms=list(spike_t_e),
        spike_angles_e_deg=list(spike_a_e),
        spike_times_i_ms=list(spike_t_i),
        spike_angles_i_deg=list(spike_a_i),
        sample_times_ms=sample_times.copy(),
        plfp_gaba_e=plfp.copy(),
        sample_idx=sample_idx,
        efficacy_sum=efficacy_sum.copy(),
        efficacy_count=efficacy_count,
        match_num=match_num,
        match_den=match_den,
        release_u_sum=release_u_sum,
        release_u_count=release_u_count,
    )
    mean_drive_D = match_num / (float(drive_steps_in_window) * float(ni)) if drive_steps_in_window > 0 else float("nan")
    extras = {
        "lambda_o": lo,
        "lambda_r": lr,
        "drive_steps": int(drive_steps_in_window),
        "ni": int(ni),
        "mean_drive_D": float(mean_drive_D),
        "gj_200hz_t_ms": np.asarray(gj_200hz_t, dtype=np.float32) if record_gj_200hz else np.empty(0, dtype=np.float32),
        "gj_200hz_mean": np.asarray(gj_200hz_mean, dtype=np.float32) if record_gj_200hz else np.empty(0, dtype=np.float32),
        "post_shift_diag_matrix": np.asarray(diag_rows, dtype=np.float64) if diag_rows else np.empty((0, 7), dtype=np.float64),
    }
    return result, state, extras

# -*- coding: utf-8 -*-
"""Signed Inhibitory-Kernel-Shift Ring Simulator (V2.1 Sec. 7 D-Implementation).

Primary V2.1 Kernel Definition (Sec. 7 lines 392-408):
  Signed angular difference: Delta_ij = theta_i^E - theta_j^I
  Circular unsigned distance: d_circ(x) = |((x + 180) mod 360) - 180|
  Shifted I->E kernel:
      W_delta^IE(Delta_ij) = W_0^IE( d_circ(Delta_ij - delta) )
  Because W_0^IE(180 - d) == W_0^IE(d) (since ie_offset_deg == 90 deg), W_delta^IE is:
    1. Strictly 360-deg AND 180-deg periodic for every real shift delta.
    2. Bitwise identical to frozen `build_connectivity` at delta == 0 (and short-circuits to `_ie_sum_gaba`).
    3. Co-translates both +90 deg and -90 deg inhibitory peaks by +delta, breaking mirror symmetry for
       0 < |delta| < 90 deg while obeying W_{-delta}(Delta) == W_{+delta}(-Delta).
    4. Normalized per residue class so mean inhibitory weight matches baseline `conn.wie_kernels[r].mean()`
       with zero discrete-sampling intensity bias across residues 0..3.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from config.schema import NetworkConfig, ProjectConfig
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
from model.stp import (
    DynamicSTFState,
    TEMPORAL_CONDITIONS,
    efficacy_for_condition,
    temporal_efficacy_from_components,
)


def d_circ_deg(x_deg: np.ndarray | float) -> np.ndarray | float:
    return np.abs(((np.asarray(x_deg, dtype=float) + 180.0) % 360.0) - 180.0)


def w0_ie_analytic(d_unsigned_deg: np.ndarray | float, net_cfg: NetworkConfig, g_ie: float) -> np.ndarray:
    d = np.asarray(d_unsigned_deg, dtype=float)
    return g_ie * np.exp(-((d - net_cfg.ie_offset_deg) ** 2) / (2.0 * net_cfg.sigma_ie_deg ** 2))


def compute_g_ie_norm(net_cfg: NetworkConfig) -> float:
    integrate = np.linspace(0.0, 180.0, 10_000)
    exp_ie = np.exp(-((integrate - net_cfg.ie_offset_deg) ** 2) / (2.0 * net_cfg.sigma_ie_deg ** 2))
    return float(10_000.0 / exp_ie.sum())


@dataclass(frozen=True)
class ShiftedIEConnectivity:
    base: Connectivity
    delta_shift_deg: float
    wie_shifted_kernels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    fwie_shifted_matrix: np.ndarray


def build_shifted_ie_connectivity(
    net_cfg: NetworkConfig,
    delta_shift_deg: float,
    base_conn: Connectivity | None = None,
) -> ShiftedIEConnectivity:
    base = base_conn or build_connectivity(net_cfg)
    delta = float(delta_shift_deg)
    if delta == 0.0:
        return ShiftedIEConnectivity(
            base=base,
            delta_shift_deg=0.0,
            wie_shifted_kernels=base.wie_kernels,
            fwie_shifted_matrix=base.fwie_matrix,
        )
    g_ie = compute_g_ie_norm(net_cfg)
    kernels = []
    fkernels = []
    for residue in range(4):
        signed_delta = base.theta_e_deg[residue::4] - base.theta_i_deg[0]
        d_shifted = d_circ_deg(signed_delta - delta)
        k_raw = w0_ie_analytic(d_shifted, net_cfg, g_ie)
        # Preserve exact residue mean weight (V2.1 Sec. 7 D-Implementation Req. 2)
        base_mean = float(np.mean(base.wie_kernels[residue]))
        raw_mean = float(np.mean(k_raw))
        k_norm = k_raw * (base_mean / raw_mean) if raw_mean > 0 else k_raw
        kernels.append(k_norm)
        fkernels.append(np.fft.fft(k_norm))
    return ShiftedIEConnectivity(
        base=base,
        delta_shift_deg=delta,
        wie_shifted_kernels=tuple(kernels),  # type: ignore[arg-type]
        fwie_shifted_matrix=np.stack(fkernels, axis=0),
    )


def build_dense_wie_matrix(net_cfg: NetworkConfig, delta_shift_deg: float, base_conn: Connectivity | None = None) -> np.ndarray:
    """Explicit N_E x N_I matrix W_ij^IE for unit-test verification against 4-residue FFT convolution."""
    sc = build_shifted_ie_connectivity(net_cfg, delta_shift_deg, base_conn=base_conn)
    ne, ni = net_cfg.ne, net_cfg.ni
    mat = np.empty((ne, ni), dtype=float)
    for r in range(4):
        kr = sc.wie_shifted_kernels[r]
        for m in range(ni):
            for j in range(ni):
                mat[4 * m + r, j] = kr[(m - j) % ni]
    return mat


def _ie_sum_gaba_shifted(sgaba: np.ndarray, sh_conn: ShiftedIEConnectivity, ne: int, active: bool) -> np.ndarray:
    if (not active) or sh_conn.delta_shift_deg == 0.0:
        return _ie_sum_gaba(sgaba, sh_conn.base, ne)
    fsgaba = np.fft.fft(sgaba)
    conv = np.real(np.fft.ifft(sh_conn.fwie_shifted_matrix * fsgaba[None, :], axis=1))
    out = np.empty(ne, dtype=float)
    out[0::4] = conv[0]
    out[1::4] = conv[1]
    out[2::4] = conv[2]
    out[3::4] = conv[3]
    return out


def ensure_state_buffer_capacity(state: RingNetworkState, cfg: ProjectConfig) -> RingNetworkState:
    dt = float(cfg.simulation.dt_ms)
    sample_every = int(round((1000.0 / cfg.simulation.sampling_rate_hz) / dt))
    steps = int(round(cfg.simulation.duration_ms / dt))
    needed = steps // sample_every
    have = len(state.sample_times_ms)
    if have >= needed:
        return state
    out = state.copy()
    t = np.full(needed, np.nan, dtype=float)
    p = np.full(needed, np.nan, dtype=float)
    t[:have] = out.sample_times_ms
    p[:have] = out.plfp_gaba_e
    out.sample_times_ms = t
    out.plfp_gaba_e = p
    return out


def verify_velocity_kernel_invariants(net_cfg: NetworkConfig) -> dict:
    """Execute all V2.1 Sec. 7 D-Implementation kernel-level checks (Reqs. 1-4)."""
    base = build_connectivity(net_cfg)
    g_ie = compute_g_ie_norm(net_cfg)

    # 1. Continuous 360-deg & 180-deg periodicity, mirror reflection W_{-d}(Delta) == W_{+d}(-Delta), odd component
    grid = np.linspace(-180.0, 180.0, 3601)
    for dlt in (0.5, 1.37, 4.0):
        w_p = w0_ie_analytic(d_circ_deg(grid - dlt), net_cfg, g_ie)
        w_p_180 = w0_ie_analytic(d_circ_deg((grid + 180.0) - dlt), net_cfg, g_ie)
        w_p_360 = w0_ie_analytic(d_circ_deg((grid + 360.0) - dlt), net_cfg, g_ie)
        w_m_neg = w0_ie_analytic(d_circ_deg((-grid) - (-dlt)), net_cfg, g_ie)
        w_p_neg_arg = w0_ie_analytic(d_circ_deg((-grid) - dlt), net_cfg, g_ie)
        w_m = w0_ie_analytic(d_circ_deg(grid - (-dlt)), net_cfg, g_ie)
        assert np.allclose(w_p, w_p_180, atol=1e-12, rtol=0.0), "180-deg periodicity failed"
        assert np.allclose(w_p, w_p_360, atol=1e-12, rtol=0.0), "360-deg periodicity failed"
        assert np.allclose(w_p, w_m_neg, atol=1e-12, rtol=0.0), "W_{-delta}(-Delta) == W_{delta}(Delta) failed"

        odd_p = 0.5 * (w_p - w_p_neg_arg)
        odd_m = 0.5 * (w_m - w0_ie_analytic(d_circ_deg((-grid) - (-dlt)), net_cfg, g_ie))
        assert float(np.max(np.abs(odd_p))) > 1e-3, "Odd component vanished for nonzero shift"
        assert np.allclose(odd_p, -odd_m, atol=1e-12, rtol=0.0), "Odd component sign reversal failed"

        # Check both peaks shifted co-directionally to -90 + dlt and +90 + dlt
        neg_half = grid < 0.0
        pos_half = grid >= 0.0
        pk_neg = float(grid[neg_half][int(np.argmax(w_p[neg_half]))])
        pk_pos = float(grid[pos_half][int(np.argmax(w_p[pos_half]))])
        assert abs(pk_neg - (-90.0 + dlt)) <= 0.15 and abs(pk_pos - (90.0 + dlt)) <= 0.15, "Dual-peak shift failed"

    # 2. Zero-offset exact bitwise identity
    sc0 = build_shifted_ie_connectivity(net_cfg, 0.0, base_conn=base)
    for r in range(4):
        assert np.array_equal(sc0.wie_shifted_kernels[r], base.wie_kernels[r]), "Zero-shift kernel not bitwise identical"

    # 3. 4-residue FFT convolution vs explicit N_E x N_I matrix product (random GABA + single-cell impulse)
    rng = np.random.default_rng(20261220)
    rand_gaba = rng.uniform(0.0, 2.5, size=net_cfg.ni)
    imp_gaba = np.zeros(net_cfg.ni, dtype=float)
    imp_gaba[min(17, net_cfg.ni // 3)] = 1.0
    max_mat_err = 0.0
    for dlt in (0.0, 0.5, -1.0, 1.73, -4.0):
        sc = build_shifted_ie_connectivity(net_cfg, dlt, base_conn=base)
        mat = build_dense_wie_matrix(net_cfg, dlt, base_conn=base)
        for vec in (rand_gaba, imp_gaba):
            fft_out = _ie_sum_gaba_shifted(vec, sc, net_cfg.ne, active=(dlt != 0.0))
            dense_out = mat @ vec
            err = float(np.max(np.abs(fft_out - dense_out)))
            max_mat_err = max(max_mat_err, err)
            assert err < 1e-10, f"4-residue FFT differed from dense matrix at delta={dlt}: err={err}"

    return {"pass": True, "max_fft_vs_dense_error": max_mat_err}


def run_segment_velocity(
    cfg: ProjectConfig,
    *,
    condition: str,
    seed: int,
    delta_shift_deg: float = 0.0,
    drive_start_ms: float = 3000.0,
    noise_pa: float = 0.0,
    static_gain: float | None = None,
    temporal_gain_scale: float = 1.0,
    resource_release_u_override: float | None = None,
    shifted_connectivity: ShiftedIEConnectivity | None = None,
    start_state: RingNetworkState | None = None,
    end_ms: float | None = None,
    steady_window_ms: tuple[float, float] = (5000.0, 10000.0),
    snap_every_ms: float = 20.0,
) -> tuple[SimulationResult, RingNetworkState, dict]:
    """Run velocity-driven segment with constant shift `delta_shift_deg` active for `t_ms >= drive_start_ms`.

    When `delta_shift_deg == 0.0` (or `t_ms < drive_start_ms`), calls frozen `_ie_sum_gaba` directly so
    trajectories are 100% BITWISE IDENTICAL to `model.simulator.run_segment`.
    """
    cfg.validate()
    net, stf, sim, ana = cfg.network, cfg.stf, cfg.simulation, cfg.analysis
    sh_conn = shifted_connectivity or build_shifted_ie_connectivity(net, delta_shift_deg)
    conn = sh_conn.base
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
    snap_every_steps = max(1, int(round(snap_every_ms / dt)))

    rng_init, rng_noise_e, rng_noise_i = _rng_streams(seed)
    max_ref_e = int(round(net.tau_ref_e_ms / dt))
    max_ref_i = int(round(net.tau_ref_i_ms / dt))
    temporal_condition = condition in TEMPORAL_CONDITIONS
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
        stf_state = DynamicSTFState.initialize(ne, stf) if temporal_condition else None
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
    else:
        st0 = ensure_state_buffer_capacity(start_state, cfg)
        start_step = int(st0.step)
        ve = st0.ve.copy()
        vi = st0.vi.copy()
        ref_e = st0.ref_e.copy()
        ref_i = st0.ref_i.copy()
        x_nmda = st0.x_nmda.copy()
        s_nmda = st0.s_nmda.copy()
        s_gaba = st0.s_gaba.copy()
        noise_e = st0.noise_e.copy()
        noise_i = st0.noise_i.copy()
        if temporal_condition:
            assert st0.u is not None and st0.resources is not None
            stf_state = DynamicSTFState(u=st0.u.copy(), resources=st0.resources.copy())
        else:
            stf_state = None
        rng_noise_e.bit_generator.state = st0.rng_noise_e_state
        rng_noise_i.bit_generator.state = st0.rng_noise_i_state
        spike_t_e = list(st0.spike_times_e_ms)
        spike_a_e = list(st0.spike_angles_e_deg)
        spike_t_i = list(st0.spike_times_i_ms)
        spike_a_i = list(st0.spike_angles_i_deg)
        sample_times = st0.sample_times_ms.copy()
        plfp = st0.plfp_gaba_e.copy()
        sample_idx = int(st0.sample_idx)
        efficacy_sum = st0.efficacy_sum.copy()
        efficacy_count = int(st0.efficacy_count)
        match_num = float(st0.match_num)
        match_den = float(st0.match_den)
        release_u_sum = float(st0.release_u_sum)
        release_u_count = int(st0.release_u_count)

    dec_x_half = np.exp(-dt / (2.0 * net.tau_x_ms))
    dec_x = np.exp(-dt / net.tau_x_ms)
    dec_g_half = np.exp(-dt / (2.0 * net.tau_gaba_ms))
    dec_g = np.exp(-dt / net.tau_gaba_ms)
    noise_scale = float(noise_pa) * np.sqrt(dt) / np.sqrt(net.tau_noise_ms)
    mg = net.magnesium_mm

    sw_start, sw_end = float(steady_window_ms[0]), float(steady_window_ms[1])
    steady_num = 0.0
    steady_den = 0.0
    steady_steps = 0

    snap_t: list[float] = []
    snap_phi_s: list[float] = []
    snap_res_s: list[float] = []
    snap_psi_eff: list[float] = []

    for step in range(start_step, end_step):
        t_ms = step * dt
        drv_on = (t_ms >= drive_start_ms) and (sh_conn.delta_shift_deg != 0.0)
        drv_on_half = ((t_ms + 0.5 * dt) >= drive_start_ms) and (sh_conn.delta_shift_deg != 0.0)
        stim_e: np.ndarray | float = cue if (sim.cue_start_ms < t_ms < sim.cue_end_ms) else 0.0

        out_ref_e = ref_e == max_ref_e
        out_ref_i = ref_i == max_ref_i

        # ----- K1: pyramidal cells -----
        sum_gie = _ie_sum_gaba_shifted(s_gaba, sh_conn, ne, drv_on)
        i_gaba_e = (ve - net.e_inh_mv) * net.g_gaba_ie_ns * sum_gie
        i_leak_e = net.g_leak_e_ns * (ve - net.e_leak_mv)
        k1_e = (stim_e - i_gaba_e - i_leak_e + net.background_e_pa - noise_e) / net.cm_e_pf
        ve_half = ve + (dt / 2.0) * k1_e

        # ----- K1: interneurons -----
        eff_now = efficacy_for_condition(condition, stf_state, stf, static_gain, None)
        if temporal_condition:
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

        if temporal_condition:
            assert stf_state is not None
            u_half, r_half = stf_state.half_step_recovery(dt, stf)
            eff_half: np.ndarray | float = temporal_efficacy_from_components(condition, u_half, r_half, stf) * temporal_gain_scale
        else:
            eff_half = eff_now

        # ----- K2: pyramidal cells -----
        sum_gie_half = _ie_sum_gaba_shifted(s_gaba_half, sh_conn, ne, drv_on_half)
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

        if temporal_condition:
            assert stf_state is not None
            stf_state.recover_full_step(dt, stf)

        # ----- threshold, refractory state, synaptic spike updates -----
        ve = np.where(out_ref_e, ve, net.reset_mv)
        spikes_e = ve >= net.threshold_mv
        ve = np.where(spikes_e, net.reset_mv, ve)
        ref_e = (~spikes_e) * out_ref_e * ref_e + (~out_ref_e) * (ref_e + 1)
        ref_e = ref_e.astype(np.int32, copy=False)
        x_nmda += spikes_e

        if temporal_condition:
            assert stf_state is not None
            step_release_sum, step_release_count = stf_state.on_spikes(
                spikes_e,
                stf,
                condition,
                release_u_override=resource_release_u_override,
            )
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

        if temporal_condition:
            assert stf_state is not None
            eff_post: np.ndarray | float = stf_state.efficacy_for_mode(condition, stf) * temporal_gain_scale
        else:
            eff_post = float(static_gain) if static_gain is not None else float(stf.u_baseline)

        if temporal_condition and ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
            weighted_gate = conn.ei_presynaptic_weight_sum * s_nmda
            match_num += float(np.dot(weighted_gate, eff_post))
            match_den += float(np.sum(weighted_gate))

        if sw_start <= t_ms <= sw_end:
            wg = conn.ei_presynaptic_weight_sum * s_nmda
            if np.isscalar(eff_post):
                sg = float(np.sum(wg))
                steady_num += sg * float(eff_post)
                steady_den += sg
            else:
                steady_num += float(np.dot(wg, eff_post))
                steady_den += float(np.sum(wg))
            steady_steps += 1

        if (step + 1) % sample_every == 0 and sample_idx < n_samples:
            sample_times[sample_idx] = (step + 1) * dt
            plfp[sample_idx] = float(np.mean(i_gaba_e_half))
            sample_idx += 1

        if (step + 1) % snap_every_steps == 0:
            t_now = (step + 1) * dt
            phis, ress, _ = axial_profile_summary(s_nmda, conn.theta_e_deg)
            psie, _, _ = axial_profile_summary(s_nmda * eff_post, conn.theta_e_deg)
            snap_t.append(t_now)
            snap_phi_s.append(phis)
            snap_res_s.append(ress)
            snap_psi_eff.append(psie)

    result = SimulationResult(
        condition=condition,
        seed=int(seed),
        noise_pa=float(noise_pa),
        static_gain=float(static_gain) if condition == "static_gain" and static_gain is not None else None,
        temporal_gain_scale=float(temporal_gain_scale),
        resource_release_u_override=(
            float(resource_release_u_override) if condition == "mean_u_release" and resource_release_u_override is not None else None
        ),
        theta_e_deg=conn.theta_e_deg.copy(),
        spike_times_e_ms=np.asarray(spike_t_e, dtype=float),
        spike_angles_e_deg=np.asarray(spike_a_e, dtype=float),
        spike_times_i_ms=np.asarray(spike_t_i, dtype=float),
        spike_angles_i_deg=np.asarray(spike_a_i, dtype=float),
        sample_times_ms=sample_times[:sample_idx].copy(),
        plfp_gaba_e=plfp[:sample_idx].copy(),
        mean_efficacy_by_e=np.full(ne, np.nan),
        gain_match_numerator=match_num,
        gain_match_denominator=match_den,
        resource_release_u_sum=float(release_u_sum),
        resource_release_u_count=int(release_u_count),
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
        u=None if stf_state is None else stf_state.u.copy(),
        resources=None if stf_state is None else stf_state.resources.copy(),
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
    extras = {
        "delta_shift_deg": float(sh_conn.delta_shift_deg),
        "steady_p_bar": steady_num / steady_den if steady_den > 0 else float("nan"),
        "steady_D": steady_num / (float(steady_steps) * float(ni)) if steady_steps > 0 else float("nan"),
        "snap_t_ms": np.asarray(snap_t, dtype=np.float32),
        "snap_phi_s_deg": np.asarray(snap_phi_s, dtype=np.float32),
        "snap_res_s": np.asarray(snap_res_s, dtype=np.float32),
        "snap_psi_eff_deg": np.asarray(snap_psi_eff, dtype=np.float32),
    }
    return result, state, extras

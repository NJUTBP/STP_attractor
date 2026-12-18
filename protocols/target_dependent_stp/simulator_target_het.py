# -*- coding: utf-8 -*-
"""Two-Target-Population STP Simulator & B-pre Single-Synapse Validator (V2.1 Sec. 5 B2-B5).

Model Extension (Sec. 5 B2):
  - 256 interneurons split into I_A (even indices 0, 2, ..., 254; 128 cells) and
    I_B (odd indices 1, 3, ..., 255; 128 cells).
  - Each E neuron i in 0..1023 maintains two independent STP state pairs (u_i^A, R_i^A) and (u_i^B, R_i^B)
    driven by the same E spike train, sharing the single NMDA gating variable s_i^NMDA.
  - p_i^g = k_g * u_i^g * R_i^g (or route-isolated / static per Sec. 5 B2), c_i^g = s_i^NMDA * p_i^g.
  - G_j = sum_i W_ij^EI c_i^{g(j)} computed via exact FFT convolution on c^A and c^B without an N_E x N_I matrix.
  - When params_A == params_B and k_A == k_B (B0 Homogeneous), output is 100% BITWISE IDENTICAL to
    frozen `model.simulator.run_segment`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from config.schema import NetworkConfig, ProjectConfig, STFConfig
from model.connectivity import Connectivity, build_connectivity
from model.result import SimulationResult
from model.simulator import (
    _cue_vector,
    _ei_sum_nmda,
    _ie_sum_gaba,
    _rng_streams,
    paired_post_checkpoint_rng,
)
from model.state import FAST_E_FIELDS, FAST_I_FIELDS, _copy_rng_state
from model.stp import DynamicSTFState, TEMPORAL_CONDITIONS, efficacy_for_condition, temporal_efficacy_from_components


@dataclass(frozen=True)
class TargetGroupConnectivity:
    base: Connectivity
    w_out_A: np.ndarray  # shape (ne,), sum_{j in I_A} W_ij^EI
    w_out_B: np.ndarray  # shape (ne,), sum_{j in I_B} W_ij^EI


def build_target_group_connectivity(net_cfg: NetworkConfig) -> TargetGroupConnectivity:
    base = build_connectivity(net_cfg)
    ne, ni = net_cfg.ne, net_cfg.ni
    pre_idx = np.arange(ne)
    post_A = 4 * np.arange(0, ni, 2)
    post_B = 4 * np.arange(1, ni, 2)
    w_A = base.wei_kernel[(post_A[:, None] - pre_idx[None, :]) % ne].sum(axis=0)
    w_B = base.wei_kernel[(post_B[:, None] - pre_idx[None, :]) % ne].sum(axis=0)
    return TargetGroupConnectivity(base=base, w_out_A=w_A, w_out_B=w_B)


@dataclass
class TargetHetState:
    step: int
    ve: np.ndarray
    vi: np.ndarray
    ref_e: np.ndarray
    ref_i: np.ndarray
    x_nmda: np.ndarray
    s_nmda: np.ndarray
    s_gaba: np.ndarray
    noise_e: np.ndarray
    noise_i: np.ndarray
    u_A: np.ndarray | None
    r_A: np.ndarray | None
    u_B: np.ndarray | None
    r_B: np.ndarray | None
    rng_noise_e_state: dict
    rng_noise_i_state: dict
    spike_times_e_ms: list[float]
    spike_angles_e_deg: list[float]
    spike_times_i_ms: list[float]
    spike_angles_i_deg: list[float]
    sample_times_ms: np.ndarray
    plfp_gaba_e: np.ndarray
    sample_idx: int

    def copy(self) -> "TargetHetState":
        return TargetHetState(
            step=int(self.step),
            ve=self.ve.copy(),
            vi=self.vi.copy(),
            ref_e=self.ref_e.copy(),
            ref_i=self.ref_i.copy(),
            x_nmda=self.x_nmda.copy(),
            s_nmda=self.s_nmda.copy(),
            s_gaba=self.s_gaba.copy(),
            noise_e=self.noise_e.copy(),
            noise_i=self.noise_i.copy(),
            u_A=None if self.u_A is None else self.u_A.copy(),
            r_A=None if self.r_A is None else self.r_A.copy(),
            u_B=None if self.u_B is None else self.u_B.copy(),
            r_B=None if self.r_B is None else self.r_B.copy(),
            rng_noise_e_state=_copy_rng_state(self.rng_noise_e_state),
            rng_noise_i_state=_copy_rng_state(self.rng_noise_i_state),
            spike_times_e_ms=list(self.spike_times_e_ms),
            spike_angles_e_deg=list(self.spike_angles_e_deg),
            spike_times_i_ms=list(self.spike_times_i_ms),
            spike_angles_i_deg=list(self.spike_angles_i_deg),
            sample_times_ms=self.sample_times_ms.copy(),
            plfp_gaba_e=self.plfp_gaba_e.copy(),
            sample_idx=int(self.sample_idx),
        )


def apply_target_het_shift(state: TargetHetState, kind: str, e_bins: int, i_bins: int) -> TargetHetState:
    """Apply label-preserving shift (i_bins must be even so even I_A and odd I_B preserve subpopulation identity)."""
    if kind in {"none", "no_shift"}:
        return state.copy()
    if i_bins % 2 != 0:
        raise ValueError(f"i_bins={i_bins} must be even to preserve odd/even I_A/I_B population labels (V2.1 Sec. 5 B7.2)")
    out = state.copy()
    for fn in FAST_E_FIELDS:
        setattr(out, fn, np.roll(getattr(out, fn), e_bins))
    for fn in FAST_I_FIELDS:
        setattr(out, fn, np.roll(getattr(out, fn), i_bins))
    if kind == "activity_shift":
        return out
    if kind == "co_shift":
        for fn in ("u_A", "r_A", "u_B", "r_B"):
            arr = getattr(out, fn)
            if arr is not None:
                setattr(out, fn, np.roll(arr, e_bins))
        return out
    raise ValueError(f"Unknown shift kind: {kind}")


def save_het_checkpoint(state: TargetHetState, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    with tmp.open("wb") as fh:
        pickle.dump(state.copy(), fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)
    return p


def load_het_checkpoint(path: str | Path) -> TargetHetState:
    with Path(path).open("rb") as fh:
        st = pickle.load(fh)
    if not isinstance(st, TargetHetState):
        raise TypeError(f"{path} is not a TargetHetState")
    return st


def run_b_pre_single_synapse_protocols(
    regimes: dict[str, tuple[STFConfig, STFConfig]],
    dt_ms: float = 0.02,
    tau_x_ms: float = 2.0,
    alpha_khz: float = 0.5,
    tau_nmda_ms: float = 100.0,
) -> tuple[pd.DataFrame, dict]:
    """V2.1 Sec. 5 B4: Exact single-synapse pre-validation from resting state u=U, R=1, s=0."""
    rows: list[dict] = []
    waveforms: dict = {}

    def _simulate_spike_times(stf: STFConfig, spike_times_ms: list[float], total_ms: float, window_ms: float):
        u, R = float(stf.u_baseline), 1.0
        x, s = 0.0, 0.0
        # Also simulate static NMDA without STP (p = U) and isolated 1-spike NMDA to separate slow NMDA accumulation
        x_iso, s_iso = 0.0, 0.0
        steps = int(round(total_ms / dt_ms))
        sp_steps = {int(round(ts / dt_ms)): idx for idx, ts in enumerate(spike_times_ms)}

        q_list: list[float] = []
        u_plus_list: list[float] = []
        r_minus_list: list[float] = []
        c_trace = np.empty(steps, dtype=float)
        s_trace = np.empty(steps, dtype=float)
        p_trace = np.empty(steps, dtype=float)
        c_iso_trace = np.empty(steps, dtype=float)

        dec_x_h = np.exp(-dt_ms / (2.0 * tau_x_ms))
        dec_x = np.exp(-dt_ms / tau_x_ms)
        fac = np.exp(-dt_ms / stf.tau_facilitation_ms)
        rec = np.exp(-dt_ms / stf.tau_recovery_ms)

        for step in range(steps):
            # Advance continuous dynamics (same RK2 midpoint for s_nmda as network simulator)
            k1 = -s / tau_nmda_ms + alpha_khz * x * (1.0 - s)
            sh = s + 0.5 * dt_ms * k1
            xh = x * dec_x_h
            k2 = -sh / tau_nmda_ms + alpha_khz * xh * (1.0 - sh)
            x *= dec_x
            s += dt_ms * k2

            k1_i = -s_iso / tau_nmda_ms + alpha_khz * x_iso * (1.0 - s_iso)
            sh_i = s_iso + 0.5 * dt_ms * k1_i
            xh_i = x_iso * dec_x_h
            k2_i = -sh_i / tau_nmda_ms + alpha_khz * xh_i * (1.0 - sh_i)
            x_iso *= dec_x
            s_iso += dt_ms * k2_i

            u = stf.u_baseline + (u - stf.u_baseline) * fac
            R = 1.0 + (R - 1.0) * rec

            if step in sp_steps:
                p_idx = sp_steps[step]
                # Original TM update order: u first, then R
                u = float(np.clip(u + stf.u_baseline * (1.0 - u), 0.0, 1.0))
                r_minus = R
                q_n = u * r_minus
                R = float(np.clip(R - R * u, 0.0, 1.0))
                x += 1.0
                if p_idx == 0:
                    x_iso += 1.0
                q_list.append(q_n)
                u_plus_list.append(u)
                r_minus_list.append(r_minus)

            p_now = u * R
            s_trace[step] = s
            p_trace[step] = p_now
            c_trace[step] = s * p_now
            c_iso_trace[step] = s_iso * stf.u_baseline

        # Per-pulse continuous window integrals of length `window_ms`
        w_steps = int(round(window_ms / dt_ms))
        c_ints = []
        s_ints = []
        c_inc_over_iso = []
        for ts in spike_times_ms:
            st0 = int(round(ts / dt_ms))
            st1 = min(steps, st0 + w_steps)
            ci = float(np.sum(c_trace[st0:st1]) * dt_ms)
            si = float(np.sum(s_trace[st0:st1]) * dt_ms)
            c_ints.append(ci)
            s_ints.append(si)
        c1_iso = float(np.sum(c_iso_trace[int(round(spike_times_ms[0] / dt_ms)) : int(round(spike_times_ms[0] / dt_ms)) + w_steps]) * dt_ms)
        for ci in c_ints:
            c_inc_over_iso.append(ci / max(c1_iso, 1e-12))

        return {
            "q": q_list,
            "u_plus": u_plus_list,
            "r_minus": r_minus_list,
            "c_int": c_ints,
            "s_int": s_ints,
            "c_over_iso1": c_inc_over_iso,
            "t_ms": np.arange(steps) * dt_ms,
            "c_trace": c_trace,
            "p_trace": p_trace,
            "s_trace": s_trace,
        }

    seen_groups = {}
    for rname, (stf_a, stf_b) in regimes.items():
        for g_lbl, stf in [("A", stf_a), ("B", stf_b)]:
            gkey = f"{rname}_{g_lbl}"
            sig = (stf.u_baseline, stf.tau_facilitation_ms, stf.tau_recovery_ms)
            if rname == "B0" and g_lbl == "B":
                continue
            seen_groups[gkey] = stf

            # 1) Paired-pulse ISI 20, 50, 100, 200 ms
            for isi in (20.0, 50.0, 100.0, 200.0):
                out = _simulate_spike_times(stf, [10.0, 10.0 + isi], 10.0 + 2.0 * isi + 250.0, isi)
                rows.append({
                    "group": gkey, "U": sig[0], "tau_f_ms": sig[1], "tau_r_ms": sig[2],
                    "protocol": f"PPR_ISI_{int(isi)}ms",
                    "Q1": out["q"][0], "Q2_over_Q1": out["q"][1] / out["q"][0],
                    "Q10_over_Q1": np.nan,
                    "C1_window_ms": isi,
                    "C2_over_C1": out["c_int"][1] / out["c_int"][0],
                    "C10_over_C1": np.nan,
                    "S2_over_S1_nmda_only": out["s_int"][1] / out["s_int"][0],
                })

            # 2) 10-spike trains at 5, 10, 20 Hz + operating frequency 6.45 Hz + post-train recovery
            for freq in (5.0, 6.45, 10.0, 20.0):
                period = 1000.0 / freq
                sp_t = [20.0 + k * period for k in range(10)]
                total_t = sp_t[-1] + period + 1200.0
                out = _simulate_spike_times(stf, sp_t, total_t, period)
                # Post-train recovery 500 ms after last spike
                idx_rec500 = min(len(out["p_trace"]) - 1, int(round((sp_t[-1] + 500.0) / dt_ms)))
                rows.append({
                    "group": gkey, "U": sig[0], "tau_f_ms": sig[1], "tau_r_ms": sig[2],
                    "protocol": f"Train10_{freq:g}Hz",
                    "Q1": out["q"][0],
                    "Q2_over_Q1": out["q"][1] / out["q"][0],
                    "Q10_over_Q1": out["q"][-1] / out["q"][0],
                    "C1_window_ms": period,
                    "C2_over_C1": out["c_int"][1] / out["c_int"][0],
                    "C10_over_C1": out["c_int"][-1] / out["c_int"][0],
                    "S2_over_S1_nmda_only": out["s_int"][1] / out["s_int"][0],
                    "p_recovery_500ms_over_U": float(out["p_trace"][idx_rec500] / stf.u_baseline),
                })
                if abs(freq - 6.45) < 1e-6:
                    # Downsample to 0.5 ms for compact plotting
                    waveforms[gkey] = {
                        "t_ms": out["t_ms"][::25],
                        "c_trace": out["c_trace"][::25],
                        "p_trace": out["p_trace"][::25],
                        "q_norm": np.asarray(out["q"]) / out["q"][0],
                        "c_norm": np.asarray(out["c_int"]) / out["c_int"][0],
                    }

    return pd.DataFrame(rows), waveforms


def run_segment_target_het(
    cfg: ProjectConfig,
    *,
    condition: str,
    stf_A: STFConfig,
    stf_B: STFConfig,
    seed: int,
    noise_pa: float = 0.0,
    k_A: float = 1.0,
    k_B: float = 1.0,
    static_p_A: float | None = None,
    static_p_B: float | None = None,
    tg_connectivity: TargetGroupConnectivity | None = None,
    start_state: TargetHetState | None = None,
    end_ms: float | None = None,
    cue_offset_deg: float = 0.0,
) -> tuple[SimulationResult, TargetHetState, dict]:
    """Run one two-target-population trial. Bitwise identical to frozen simulator when stf_A == stf_B and k_A == k_B."""
    cfg.validate()
    if condition not in {"dynamic", "u_output_only", "u_release_only", "static_gain"}:
        raise ValueError(f"Unsupported condition for WPB: {condition}")
    if condition == "static_gain" and (static_p_A is None or static_p_B is None):
        raise ValueError("static_gain requires static_p_A and static_p_B")

    net, sim, ana = cfg.network, cfg.simulation, cfg.analysis
    tgc = tg_connectivity or build_target_group_connectivity(net)
    conn = tgc.base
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

    rng_init, rng_noise_e, rng_noise_i = _rng_streams(seed)
    max_ref_e = int(round(net.tau_ref_e_ms / dt))
    max_ref_i = int(round(net.tau_ref_i_ms / dt))
    temporal = condition in TEMPORAL_CONDITIONS

    if abs(cue_offset_deg) < 1e-12:
        cue = _cue_vector(conn.theta_e_deg, cfg)
    else:
        from dataclasses import replace as dc_replace
        shifted_centers = tuple((c + cue_offset_deg) % 360.0 for c in sim.cue_centers_deg)
        cue = _cue_vector(conn.theta_e_deg, dc_replace(cfg, simulation=dc_replace(sim, cue_centers_deg=shifted_centers)))

    homogeneous_fastpath = (
        stf_A == stf_B
        and abs(float(k_A) - float(k_B)) == 0.0
        and (static_p_A == static_p_B)
    )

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
        stf_state_A = DynamicSTFState.initialize(ne, stf_A) if temporal else None
        stf_state_B = DynamicSTFState.initialize(ne, stf_B) if temporal else None
        spike_t_e: list[float] = []
        spike_a_e: list[float] = []
        spike_t_i: list[float] = []
        spike_a_i: list[float] = []
        sample_times = np.empty(n_samples, dtype=float)
        plfp = np.empty(n_samples, dtype=float)
        sample_idx = 0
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
        if temporal:
            assert start_state.u_A is not None and start_state.r_A is not None
            assert start_state.u_B is not None and start_state.r_B is not None
            stf_state_A = DynamicSTFState(u=start_state.u_A.copy(), resources=start_state.r_A.copy())
            stf_state_B = DynamicSTFState(u=start_state.u_B.copy(), resources=start_state.r_B.copy())
        else:
            stf_state_A = None
            stf_state_B = None
        rng_noise_e.bit_generator.state = start_state.rng_noise_e_state
        rng_noise_i.bit_generator.state = start_state.rng_noise_i_state
        spike_t_e = list(start_state.spike_times_e_ms)
        spike_a_e = list(start_state.spike_angles_e_deg)
        spike_t_i = list(start_state.spike_times_i_ms)
        spike_a_i = list(start_state.spike_angles_i_deg)
        sample_times = start_state.sample_times_ms.copy()
        plfp = start_state.plfp_gaba_e.copy()
        sample_idx = int(start_state.sample_idx)

    dec_x_half = np.exp(-dt / (2.0 * net.tau_x_ms))
    dec_x = np.exp(-dt / net.tau_x_ms)
    dec_g_half = np.exp(-dt / (2.0 * net.tau_gaba_ms))
    dec_g = np.exp(-dt / net.tau_gaba_ms)
    noise_scale = float(noise_pa) * np.sqrt(dt) / np.sqrt(net.tau_noise_ms)
    mg = net.magnesium_mm

    match_num_A = 0.0
    match_den_A = 0.0
    match_num_B = 0.0
    match_den_B = 0.0
    drive_steps = 0
    gaba_cond_A_acc = 0.0
    gaba_cond_B_acc = 0.0
    gaba_curr_A_acc = 0.0
    gaba_curr_B_acc = 0.0
    gaba_sample_count = 0
    spikes_iA_window = 0
    spikes_iB_window = 0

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
        eff_A = efficacy_for_condition(condition, stf_state_A, stf_A, static_p_A, None)
        if temporal:
            eff_A = eff_A * float(k_A)
        if homogeneous_fastpath:
            sum_nei = _ei_sum_nmda(s_nmda * eff_A, conn)
            eff_B = eff_A
        else:
            eff_B = efficacy_for_condition(condition, stf_state_B, stf_B, static_p_B, None)
            if temporal:
                eff_B = eff_B * float(k_B)
            conv_A = _ei_sum_nmda(s_nmda * eff_A, conn)
            conv_B = _ei_sum_nmda(s_nmda * eff_B, conn)
            sum_nei = np.empty(ni, dtype=float)
            sum_nei[0::2] = conv_A[0::2]
            sum_nei[1::2] = conv_B[1::2]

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

        if temporal:
            assert stf_state_A is not None and stf_state_B is not None
            uA_h, rA_h = stf_state_A.half_step_recovery(dt, stf_A)
            eff_A_half: np.ndarray | float = temporal_efficacy_from_components(condition, uA_h, rA_h, stf_A) * float(k_A)
            if homogeneous_fastpath:
                eff_B_half = eff_A_half
            else:
                uB_h, rB_h = stf_state_B.half_step_recovery(dt, stf_B)
                eff_B_half = temporal_efficacy_from_components(condition, uB_h, rB_h, stf_B) * float(k_B)
        else:
            eff_A_half = eff_A
            eff_B_half = eff_B

        # ----- K2: pyramidal cells -----
        sum_gie_half = _ie_sum_gaba(s_gaba_half, conn, ne)
        i_gaba_e_half = (ve_half - net.e_inh_mv) * net.g_gaba_ie_ns * sum_gie_half
        i_leak_e_half = net.g_leak_e_ns * (ve_half - net.e_leak_mv)
        k2_e = (stim_e - i_gaba_e_half - i_leak_e_half + net.background_e_pa - noise_e_half) / net.cm_e_pf
        ve = ve + dt * k2_e * out_ref_e

        # ----- K2: interneurons -----
        if homogeneous_fastpath:
            sum_nei_half = _ei_sum_nmda(s_nmda_half * eff_A_half, conn)
        else:
            cA_h = _ei_sum_nmda(s_nmda_half * eff_A_half, conn)
            cB_h = _ei_sum_nmda(s_nmda_half * eff_B_half, conn)
            sum_nei_half = np.empty(ni, dtype=float)
            sum_nei_half[0::2] = cA_h[0::2]
            sum_nei_half[1::2] = cB_h[1::2]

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

        if temporal:
            assert stf_state_A is not None and stf_state_B is not None
            stf_state_A.recover_full_step(dt, stf_A)
            stf_state_B.recover_full_step(dt, stf_B)

        # ----- threshold, refractory state, synaptic spike updates -----
        ve = np.where(out_ref_e, ve, net.reset_mv)
        spikes_e = ve >= net.threshold_mv
        ve = np.where(spikes_e, net.reset_mv, ve)
        ref_e = (~spikes_e) * out_ref_e * ref_e + (~out_ref_e) * (ref_e + 1)
        ref_e = ref_e.astype(np.int32, copy=False)
        x_nmda += spikes_e

        if temporal:
            assert stf_state_A is not None and stf_state_B is not None
            stf_state_A.on_spikes(spikes_e, stf_A, condition)
            stf_state_B.on_spikes(spikes_e, stf_B, condition)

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
            if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
                spikes_iA_window += int(np.count_nonzero((idx % 2) == 0))
                spikes_iB_window += int(np.count_nonzero((idx % 2) == 1))

        # Population-specific p_bar_g and D_g accumulators over 1-7 s (V2.1 Sec. 5 B5)
        if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
            if temporal:
                assert stf_state_A is not None and stf_state_B is not None
                pA_post = stf_state_A.efficacy_for_mode(condition, stf_A) * float(k_A)
                pB_post = stf_state_B.efficacy_for_mode(condition, stf_B) * float(k_B)
            else:
                pA_post = float(static_p_A)  # type: ignore[arg-type]
                pB_post = float(static_p_B)  # type: ignore[arg-type]
            wgA = tgc.w_out_A * s_nmda
            wgB = tgc.w_out_B * s_nmda
            if np.isscalar(pA_post):
                sA = float(np.sum(wgA))
                match_num_A += sA * float(pA_post)
                match_den_A += sA
            else:
                match_num_A += float(np.dot(wgA, pA_post))
                match_den_A += float(np.sum(wgA))
            if np.isscalar(pB_post):
                sB = float(np.sum(wgB))
                match_num_B += sB * float(pB_post)
                match_den_B += sB
            else:
                match_num_B += float(np.dot(wgB, pB_post))
                match_den_B += float(np.sum(wgB))
            drive_steps += 1

        if (step + 1) % sample_every == 0 and sample_idx < n_samples:
            t_next = (step + 1) * dt
            sample_times[sample_idx] = t_next
            plfp[sample_idx] = float(np.mean(i_gaba_e_half))
            if ana.gain_match_start_ms <= t_ms <= ana.gain_match_end_ms:
                # Decompose GABA conductance and current onto E from I_A (even) vs I_B (odd) (V2.1 Sec. 5 B7.4)
                sgA = np.zeros_like(s_gaba_half)
                sgB = np.zeros_like(s_gaba_half)
                sgA[0::2] = s_gaba_half[0::2]
                sgB[1::2] = s_gaba_half[1::2]
                gie_A = _ie_sum_gaba(sgA, conn, ne)
                gie_B = _ie_sum_gaba(sgB, conn, ne)
                gaba_cond_A_acc += float(np.mean(net.g_gaba_ie_ns * gie_A))
                gaba_cond_B_acc += float(np.mean(net.g_gaba_ie_ns * gie_B))
                gaba_curr_A_acc += float(np.mean((ve_half - net.e_inh_mv) * net.g_gaba_ie_ns * gie_A))
                gaba_curr_B_acc += float(np.mean((ve_half - net.e_inh_mv) * net.g_gaba_ie_ns * gie_B))
                gaba_sample_count += 1
            sample_idx += 1

    half_ni = float(ni // 2)
    win_dur_s = float(drive_steps) * dt / 1000.0 if drive_steps > 0 else float("nan")
    p_bar_A = match_num_A / match_den_A if match_den_A > 0 else float("nan")
    p_bar_B = match_num_B / match_den_B if match_den_B > 0 else float("nan")
    D_A = match_num_A / (float(drive_steps) * half_ni) if drive_steps > 0 else float("nan")
    D_B = match_num_B / (float(drive_steps) * half_ni) if drive_steps > 0 else float("nan")

    result = SimulationResult(
        condition=condition,
        seed=int(seed),
        noise_pa=float(noise_pa),
        static_gain=float(static_p_A) if (static_p_A is not None and static_p_A == static_p_B) else None,
        temporal_gain_scale=float(k_A),
        resource_release_u_override=None,
        theta_e_deg=conn.theta_e_deg.copy(),
        spike_times_e_ms=np.asarray(spike_t_e, dtype=float),
        spike_angles_e_deg=np.asarray(spike_a_e, dtype=float),
        spike_times_i_ms=np.asarray(spike_t_i, dtype=float),
        spike_angles_i_deg=np.asarray(spike_a_i, dtype=float),
        sample_times_ms=sample_times[:sample_idx].copy(),
        plfp_gaba_e=plfp[:sample_idx].copy(),
        mean_efficacy_by_e=np.full(ne, np.nan),
        gain_match_numerator=match_num_A + match_num_B,
        gain_match_denominator=match_den_A + match_den_B,
    )
    state = TargetHetState(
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
        u_A=None if stf_state_A is None else stf_state_A.u.copy(),
        r_A=None if stf_state_A is None else stf_state_A.resources.copy(),
        u_B=None if stf_state_B is None else stf_state_B.u.copy(),
        r_B=None if stf_state_B is None else stf_state_B.resources.copy(),
        rng_noise_e_state=rng_noise_e.bit_generator.state,
        rng_noise_i_state=rng_noise_i.bit_generator.state,
        spike_times_e_ms=list(spike_t_e),
        spike_angles_e_deg=list(spike_a_e),
        spike_times_i_ms=list(spike_t_i),
        spike_angles_i_deg=list(spike_a_i),
        sample_times_ms=sample_times.copy(),
        plfp_gaba_e=plfp.copy(),
        sample_idx=sample_idx,
    )
    extras = {
        "match_num_A": match_num_A,
        "match_den_A": match_den_A,
        "match_num_B": match_num_B,
        "match_den_B": match_den_B,
        "drive_steps": int(drive_steps),
        "half_ni": int(ni // 2),
        "p_bar_A": p_bar_A,
        "p_bar_B": p_bar_B,
        "D_A": D_A,
        "D_B": D_B,
        "rate_iA_hz": float(spikes_iA_window) / (win_dur_s * half_ni) if win_dur_s > 0 else float("nan"),
        "rate_iB_hz": float(spikes_iB_window) / (win_dur_s * half_ni) if win_dur_s > 0 else float("nan"),
        "gaba_cond_A_ns": gaba_cond_A_acc / max(gaba_sample_count, 1),
        "gaba_cond_B_ns": gaba_cond_B_acc / max(gaba_sample_count, 1),
        "gaba_curr_A_pa": gaba_curr_A_acc / max(gaba_sample_count, 1),
        "gaba_curr_B_pa": gaba_curr_B_acc / max(gaba_sample_count, 1),
    }
    return result, state, extras

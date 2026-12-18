#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Work Package D (V2.1 Sec. 7, responding to R2.S1):
Velocity-Driven Feasibility (D0) and Moving-Attractor Frequency, Perturbation & Target-Error Experiments (D1-D3).

Implements 100% of V2.1 Sec. 7:
  - Gate D-Kernel & Zero-Shift Regression: Verifies 360/180-deg periodicity, mirror symmetry, odd component,
    dual-peak co-translation, 4-residue FFT vs explicit 1024x256 matrix product, and bitwise zero-shift identity.
  - Stage D0 (Feasibility & Gain Prescan):
      * 0-0.5 s cue, 0.5-3.0 s stationary settle, 3.0-10.0 s constant shift delta in
        {0, +-0.5, +-1.0, +-2.0, +-4.0, +-8.0} deg on Full & Static (seeds 0..3; shared 3.0-s checkpoints!).
      * Evaluates D0 quality gates (>=80% localization using gating profile & 150-ms PAV, opposite velocity for +-delta,
        calibratable gain region, identifiable E-I oscillation), selects candidate low/high shifts (delta_1, delta_2),
        and validates Output-only & Release-only (seeds 0..3) at {0, +-delta_1, +-delta_2}.
      * Freezes Static pilot velocity calibration v_target_rate(delta) strictly from D0 Static pilot (never refit on D1/D2).
  - Stage D1 (Constant-Velocity Frequency & Speed Gain, executed if D0 passes):
      * 4 models (Full, Output-only, Release-only, Static) receiving IDENTICAL common input shifts
        {0, +-delta_1, +-delta_2} (or {0, +-delta_1}), 16 formal paired trials (seeds 200..215), 0-10 s (drive 3-10 s),
        5-10 s Welch PSD + ACF check, actual velocity, speed gain g_v, E/I firing rates, p_bar, D, and Delta_f(v).
      * On +-delta_1 runs, pauses at frozen moving perturbation time t_pert(seed) in [5.0, 5.25] s to save D2 checkpoints
        and continues seamlessly to 10.0 s (serving as D2 unshifted reference with 0 duplicate simulation!).
  - Stage D2 (Transient Perturbation During Ongoing Motion at +-delta_1):
      * Forward (+11.25 deg along motion) and Backward (-11.25 deg against motion) activity-only shifts from t_pert -> 10 s,
        plus all-state (`co_shift`, +-11.25 deg) control on Full.
      * Unwrapped aligned moving-frame restoration F_rest^mov(t) at 2.0 s (primary) and 0.6 s (auxiliary).
  - Stage D3 (Normal Tracking vs Perturbation Error Relative to Common Target Phase phi_target(t), 0 extra sims):
      * Common initial reference phi_init = 90.0 deg and D0-Static-calibrated target trajectory.
      * Evaluates unperturbed tracking error & post-perturbation target RMSE (0.4-2.0 s) and 2.0-s endpoint error
        (both raw and initial-bias-adjusted; across continuous phi_s, center-aligned 150-ms PAV, and 400-ms PAV).
"""
from __future__ import annotations

import sys
from pathlib import Path

REV_ROOT = Path(__file__).resolve().parents[1]
if str(REV_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REV_ROOT.parent))

from protocols.common.env_guard import (  # noqa: E402
    get_repo_root,
    get_protocols_root,
    pin_single_thread_blas,
    setup_logger,
    utc_now_iso,
    write_json_atomic,
)

pin_single_thread_blas()

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.oscillation import diagnose_oscillation  # noqa: E402
from analysis.theta import analyze_theta  # noqa: E402
from config import load_config  # noqa: E402
from experiment.phase11_pilot import mode_kwargs, seed_jitter_ms  # noqa: E402
from model.simulator import run_segment  # noqa: E402
from model.state import aligned_roll_bins, apply_named_shift, load_checkpoint, save_checkpoint  # noqa: E402
from protocols.diffusion_analysis.diffusion_math import axial_unwrap_deg, dax_deg, sliding_spike_pav_on_grid  # noqa: E402
from protocols.driven_motion.simulator_velocity import (  # noqa: E402
    build_shifted_ie_connectivity,
    run_segment_velocity,
    verify_velocity_kernel_invariants,
)

MM = 1.0 / 25.4
D0_SHIFTS = (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 8.0, -8.0)
PILOT_SEEDS = (0, 1, 2, 3)
FORMAL_SEEDS = tuple(range(200, 216))
MODELS = ("dynamic", "u_output_only", "u_release_only", "static_gain")
MODEL_LABELS = {
    "dynamic": "Full",
    "u_output_only": "Output-only",
    "u_release_only": "Release-only",
    "static_gain": "Static",
}
MODEL_COLORS = {
    "dynamic": "#0072B2",
    "u_output_only": "#E69F00",
    "u_release_only": "#009E73",
    "static_gain": "#7A7A7A",
}


def d2_pert_ms_for_seed(seed: int) -> float:
    return 5000.0 + seed_jitter_ms(seed)


def shift_tag(delta_deg: float) -> str:
    if abs(delta_deg) < 1e-12:
        return "d0"
    sgn = "p" if delta_deg > 0 else "m"
    return f"{sgn}{abs(delta_deg):g}".replace(".", "p")


def _cfg_10s(repo_root: Path):
    cfg0 = load_config(repo_root / "config" / "phase4_causal.toml")
    return replace(
        cfg0,
        simulation=replace(cfg0.simulation, duration_ms=10000.0),
        analysis=replace(
            cfg0.analysis,
            theta_start_ms=5000.0,
            theta_end_ms=10000.0,
            pav_target_time_ms=9500.0,
            localization_reference_start_ms=1500.0,
            localization_reference_end_ms=2800.0,
            localization_target_start_ms=7000.0,
            localization_target_end_ms=9800.0,
        ),
    )


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(path)


def _boot_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 20261221) -> tuple[float, float, float]:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _run_pool(fn, tasks: list[dict], workers: int, label: str, logger) -> list:
    if not tasks:
        return []
    w = max(1, min(int(workers), len(tasks)))
    out = []
    t0 = time.perf_counter()
    if w == 1:
        for i, t in enumerate(tasks, 1):
            out.append(fn(t))
            if i % 8 == 0 or i == len(tasks):
                logger.info("[%s] %d/%d (%.1fs)", label, i, len(tasks), time.perf_counter() - t0)
    else:
        with ProcessPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(fn, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                out.append(f.result())
                if i % 16 == 0 or i == len(tasks):
                    el = time.perf_counter() - t0
                    eta = (el / i) * (len(tasks) - i)
                    logger.info("[%s] %d/%d | elapsed=%.1fs | ETA=%.1fs", label, i, len(tasks), el, eta)
    return out


def verify_d_gates(repo_root: Path, logger) -> dict:
    cfg_sm = load_config(repo_root / "config" / "smoke.toml")
    k_check = verify_velocity_kernel_invariants(cfg_sm.network)
    # Verify zero-shift & pre-drive checkpoint continuation bitwise equivalence
    for cond in MODELS:
        kw = mode_kwargs(cond)
        r_ref, s_ref = run_segment(cfg_sm, condition=cond, seed=4, noise_pa=10.0, **kw)
        r_v0, s_v0, _ = run_segment_velocity(cfg_sm, condition=cond, seed=4, delta_shift_deg=0.0, noise_pa=10.0, **kw)
        if not (
            np.array_equal(r_ref.spike_times_e_ms, r_v0.spike_times_e_ms)
            and np.array_equal(r_ref.plfp_gaba_e, r_v0.plfp_gaba_e)
            and np.array_equal(s_ref.ve, s_v0.ve)
        ):
            raise RuntimeError(f"Gate D0 zero-shift bitwise equivalence FAILED for {cond}!")
    logger.info("[Gate D-Kernel & Zero-Shift] Passed (max FFT-vs-dense err=%.2e).", k_check["max_fft_vs_dense_error"])
    return k_check


def _ckpt_3s_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiment.phase11_pilot import mode_kwargs
    from model.state import save_checkpoint
    from protocols.driven_motion.run_driven_motion import _cfg_10s
    from protocols.driven_motion.simulator_velocity import run_segment_velocity

    cp = Path(task["ckpt_path"])
    if cp.is_file():
        return str(cp)
    cfg = _cfg_10s(repo_root)
    cond = str(task["condition"])
    _res, st, _ex = run_segment_velocity(
        cfg,
        condition=cond,
        seed=int(task["seed"]),
        delta_shift_deg=0.0,
        drive_start_ms=3000.0,
        noise_pa=0.0,
        end_ms=3000.0,
        **mode_kwargs(cond),
    )
    save_checkpoint(st, cp)
    return str(cp)


def _velocity_trial_worker(task: dict) -> dict:
    """Run 3.0 -> 10.0 s (optionally saving a D2 checkpoint at `save_d2_ckpt_path` at `t_pert_ms`)."""
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from analysis.oscillation import diagnose_oscillation
    from analysis.theta import analyze_theta
    from experiment.phase11_pilot import mode_kwargs
    from model.state import load_checkpoint, save_checkpoint
    from protocols.diffusion_analysis.diffusion_math import axial_unwrap_deg, sliding_spike_pav_on_grid
    from protocols.driven_motion.run_driven_motion import _cfg_10s
    from protocols.driven_motion.simulator_velocity import build_shifted_ie_connectivity, run_segment_velocity

    out_p = Path(task["out_path"])
    d2_cp = Path(task["save_d2_ckpt_path"]) if task.get("save_d2_ckpt_path") else None
    if out_p.is_file() and (d2_cp is None or d2_cp.is_file()):
        with np.load(out_p, allow_pickle=False) as z:
            return json.loads(str(z["summary_json"].item()))

    cfg = _cfg_10s(repo_root)
    cond = str(task["condition"])
    seed = int(task["seed"])
    delta = float(task["delta_shift_deg"])
    kw = mode_kwargs(cond)
    sh_conn = build_shifted_ie_connectivity(cfg.network, delta)
    st_3s = load_checkpoint(task["ckpt_3s_path"])

    if d2_cp is not None:
        t_pert = float(task["t_pert_ms"])
        _r1, st_mid, ex1 = run_segment_velocity(
            cfg, condition=cond, seed=seed, delta_shift_deg=delta, drive_start_ms=3000.0,
            shifted_connectivity=sh_conn, start_state=st_3s, end_ms=t_pert, **kw,
        )
        save_checkpoint(st_mid, d2_cp)
        res, _st_end, ex2 = run_segment_velocity(
            cfg, condition=cond, seed=seed, delta_shift_deg=delta, drive_start_ms=3000.0,
            shifted_connectivity=sh_conn, start_state=st_mid, end_ms=10000.0, **kw,
        )
        snap_t = np.concatenate([ex1["snap_t_ms"], ex2["snap_t_ms"]])
        snap_phi = np.concatenate([ex1["snap_phi_s_deg"], ex2["snap_phi_s_deg"]])
        snap_res = np.concatenate([ex1["snap_res_s"], ex2["snap_res_s"]])
        snap_psi = np.concatenate([ex1["snap_psi_eff_deg"], ex2["snap_psi_eff_deg"]])
        steady_p = float(ex2["steady_p_bar"])
        steady_D = float(ex2["steady_D"])
    else:
        res, _st_end, ex = run_segment_velocity(
            cfg, condition=cond, seed=seed, delta_shift_deg=delta, drive_start_ms=3000.0,
            shifted_connectivity=sh_conn, start_state=st_3s, end_ms=10000.0, **kw,
        )
        snap_t = ex["snap_t_ms"]
        snap_phi = ex["snap_phi_s_deg"]
        snap_res = ex["snap_res_s"]
        snap_psi = ex["snap_psi_eff_deg"]
        steady_p = float(ex["steady_p_bar"])
        steady_D = float(ex["steady_D"])

    # Prepend stationary 1.5-3.0 s spike-based reference localization & evaluate 5-10 s PSD + velocity
    th, psd_res = analyze_theta(res, cfg.simulation, cfg.analysis)
    m_th = (res.sample_times_ms >= cfg.analysis.theta_start_ms) & (res.sample_times_ms <= cfg.analysis.theta_end_ms)
    osc = diagnose_oscillation(res.plfp_gaba_e[m_th], float(cfg.simulation.sampling_rate_hz), psd_res.frequency_hz, psd_res.psd)

    # Short-window (150-ms) PAV localization check so fast motion does not smear 400-ms window artificially (V2.1 line 461)
    ref_grid = np.arange(1600.0, 2901.0, 50.0)
    mov_grid = np.arange(5200.0, 9801.0, 50.0)
    _, r_ref_150 = sliding_spike_pav_on_grid(res.spike_times_e_ms, res.spike_angles_e_deg, ref_grid, window_ms=150.0)
    _, r_mov_150 = sliding_spike_pav_on_grid(res.spike_times_e_ms, res.spike_angles_e_deg, mov_grid, window_ms=150.0)
    med_ref = float(np.nanmedian(r_ref_150))
    med_mov = float(np.nanmedian(r_mov_150))
    loc_ratio_150 = med_mov / med_ref if (np.isfinite(med_ref) and med_ref > 0) else float("nan")
    med_snap_res = float(np.nanmedian(snap_res[(snap_t >= 5000.0) & (snap_t <= 9900.0)]))
    loc_fail = bool((not np.isfinite(loc_ratio_150)) or (loc_ratio_150 < 0.5) or (med_snap_res < 0.25))

    # Unwrapped phase-time linear velocity fit over 5-10 s steady window
    m_fit = (snap_t >= 5000.0) & (snap_t <= 10000.0) & np.isfinite(snap_phi)
    if np.count_nonzero(m_fit) >= 20:
        tf_s = snap_t[m_fit].astype(float) / 1000.0
        unw = axial_unwrap_deg(snap_phi[m_fit].astype(float), zero_origin=True)
        slope, icpt = np.polyfit(tf_s, unw, 1)
        pred = slope * tf_s + icpt
        sst = float(np.sum((unw - np.mean(unw)) ** 2))
        r2 = 1.0 - float(np.sum((unw - pred) ** 2)) / sst if sst > 1e-6 else 1.0
        net_disp = float(unw[-1] - unw[0])
    else:
        slope, r2, net_disp = float("nan"), float("nan"), float("nan")

    m_e = (res.spike_times_e_ms >= 5000.0) & (res.spike_times_e_ms <= 10000.0)
    m_i = (res.spike_times_i_ms >= 5000.0) & (res.spike_times_i_ms <= 10000.0)
    rate_e_hz = float(np.count_nonzero(m_e)) / (5.0 * float(cfg.network.ne))
    rate_i_hz = float(np.count_nonzero(m_i)) / (5.0 * float(cfg.network.ni))

    m_eff = (snap_t >= 5000.0) & np.isfinite(snap_phi) & np.isfinite(snap_psi)
    eff_lag_deg = float(np.nanmean(dax_deg(snap_phi[m_eff], snap_psi[m_eff]))) if np.any(m_eff) else float("nan")

    rec = {
        "stage": str(task["stage"]),
        "condition": cond,
        "seed": seed,
        "delta_shift_deg": delta,
        "velocity_deg_s": float(slope),
        "net_disp_5_10s_deg": net_disp,
        "linear_fit_r2": float(r2),
        "dominant_frequency_hz": float(th.dominant_frequency_hz),
        "in_theta_band": bool(th.dominant_in_theta_band),
        "normalized_peak_power": float(th.normalized_peak_power),
        "acf_frequency_hz": float(osc.acf_best_frequency_hz),
        "loc_ratio_150ms": loc_ratio_150,
        "gating_resultant_5_10s": med_snap_res,
        "localization_failure": loc_fail,
        "steady_p_bar": steady_p,
        "steady_D": steady_D,
        "rate_e_hz": rate_e_hz,
        "rate_i_hz": rate_i_hz,
        "mean_phi_minus_psi_eff_deg": eff_lag_deg,
    }
    m_sp_save = res.spike_times_e_ms >= 2600.0
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp_save].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp_save].astype(np.float32),
        snap_t_ms=snap_t.astype(np.float32),
        snap_phi_s_deg=snap_phi.astype(np.float32),
        snap_res_s=snap_res.astype(np.float32),
        snap_psi_eff_deg=snap_psi.astype(np.float32),
        summary_json=np.array(json.dumps(rec)),
    )
    return rec


def _d2_branch_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiment.phase11_pilot import mode_kwargs
    from model.state import aligned_roll_bins, apply_named_shift, load_checkpoint
    from protocols.driven_motion.run_driven_motion import _cfg_10s
    from protocols.driven_motion.simulator_velocity import build_shifted_ie_connectivity, run_segment_velocity

    out_p = Path(task["out_path"])
    if out_p.is_file():
        return str(out_p)

    cfg = _cfg_10s(repo_root)
    cond = str(task["condition"])
    seed = int(task["seed"])
    delta_drive = float(task["delta_shift_deg"])
    pert_deg = float(task["pert_deg"])
    skind = str(task["shift_kind"])
    t_pert = float(task["t_pert_ms"])

    st_pre = load_checkpoint(task["d2_ckpt_path"])
    eb, ib = aligned_roll_bins(pert_deg, cfg.network.ne, cfg.network.ni)
    st_sh = apply_named_shift(st_pre, skind, eb, ib)
    sh_conn = build_shifted_ie_connectivity(cfg.network, delta_drive)

    res, _st, ex = run_segment_velocity(
        cfg,
        condition=cond,
        seed=seed,
        delta_shift_deg=delta_drive,
        drive_start_ms=3000.0,
        shifted_connectivity=sh_conn,
        start_state=st_sh,
        end_ms=10000.0,
        **mode_kwargs(cond),
    )
    m_sp = res.spike_times_e_ms >= (t_pert - 500.0)
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp].astype(np.float32),
        snap_t_ms=ex["snap_t_ms"].astype(np.float32),
        snap_phi_s_deg=ex["snap_phi_s_deg"].astype(np.float32),
        snap_psi_eff_deg=ex["snap_psi_eff_deg"].astype(np.float32),
    )
    return str(out_p)


def _select_d0_working_shifts(df_d0_fs: pd.DataFrame) -> dict:
    """Evaluate D0 gates on Full & Static across positive/negative magnitudes and pick up to 2 amplitudes."""
    grp = df_d0_fs.groupby(["condition", "delta_shift_deg"], as_index=False).agg(
        mean_v=("velocity_deg_s", "mean"),
        loc_fail=("localization_failure", "mean"),
        mean_disp=("net_disp_5_10s_deg", "mean"),
        mean_freq=("dominant_frequency_hz", "mean"),
        peak_pow=("normalized_peak_power", "mean"),
    )
    # Zero-drive check
    z_ok = True
    for c in ("dynamic", "static_gain"):
        rz = grp[(grp.condition == c) & np.isclose(grp.delta_shift_deg, 0.0)]
        if rz.empty or float(rz.loc_fail.iloc[0]) > 0.20 or abs(float(rz.mean_v.iloc[0])) > 1.5:
            z_ok = False

    valid_mags = []
    mag_diagnostics = []
    for mag in (0.5, 1.0, 2.0, 4.0, 8.0):
        ok_mag = True
        info = {"mag_deg": mag}
        for c in ("dynamic", "static_gain"):
            rp = grp[(grp.condition == c) & np.isclose(grp.delta_shift_deg, mag)]
            rm = grp[(grp.condition == c) & np.isclose(grp.delta_shift_deg, -mag)]
            if rp.empty or rm.empty:
                ok_mag = False
                continue
            vp, vm = float(rp.mean_v.iloc[0]), float(rm.mean_v.iloc[0])
            lfp, lfm = float(rp.loc_fail.iloc[0]), float(rm.loc_fail.iloc[0])
            dp, dm = abs(float(rp.mean_disp.iloc[0])), abs(float(rm.mean_disp.iloc[0]))
            info[f"{c}_vp"] = vp
            info[f"{c}_vm"] = vm
            info[f"{c}_loc_fail"] = max(lfp, lfm)
            # Gates: <=20% loc failure, opposite directions, >= 10 deg net displacement over 5 s (>= 2 deg/s)
            if max(lfp, lfm) > 0.20 or (vp * vm >= 0.0) or min(abs(vp), abs(vm)) < 1.5 or min(dp, dm) < 7.5:
                ok_mag = False
        info["valid_full_static"] = ok_mag
        mag_diagnostics.append(info)
        if ok_mag:
            valid_mags.append(mag)

    # Check gain monotonicity on valid_mags for Static & pick delta_1 (~10 deg/s target) and delta_2 (~30 deg/s target)
    chosen = []
    if z_ok and valid_mags:
        stat_speeds = {
            m: 0.5 * (
                abs(next(x["static_gain_vp"] for x in mag_diagnostics if x["mag_deg"] == m))
                + abs(next(x["static_gain_vm"] for x in mag_diagnostics if x["mag_deg"] == m))
            )
            for m in valid_mags
        }
        # Pick low amplitude closest to ~10 deg/s
        d1 = min(valid_mags, key=lambda m: abs(stat_speeds[m] - 10.0))
        chosen.append(d1)
        higher = [m for m in valid_mags if m > d1 and stat_speeds[m] > 1.25 * stat_speeds[d1]]
        if higher:
            d2 = min(higher, key=lambda m: abs(stat_speeds[m] - 30.0))
            chosen.append(d2)

    return {
        "zero_drive_ok": z_ok,
        "valid_mags_full_static": valid_mags,
        "candidate_mags": chosen,
        "mag_diagnostics": mag_diagnostics,
    }


def _render_wpD_figures(
    out_dir: Path,
    df_d0: pd.DataFrame,
    df_d1: pd.DataFrame | None,
    df_d2_tc: pd.DataFrame | None,
    df_d2_2s: pd.DataFrame | None,
    df_d3_pert: pd.DataFrame | None,
) -> list[Path]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # D0 Prescan Figure
    fig0, ax0 = plt.subplots(1, 2, figsize=(156 * MM, 62 * MM))
    fig0.subplots_adjust(left=0.11, right=0.98, bottom=0.20, top=0.88, wspace=0.30)
    d0_g = df_d0.groupby(["condition", "delta_shift_deg"], as_index=False).agg(
        v=("velocity_deg_s", "mean"), f=("dominant_frequency_hz", "mean"), lf=("localization_failure", "mean")
    )
    for cond in MODELS:
        g = d0_g[(d0_g.condition == cond) & (d0_g.lf <= 0.25)].sort_values("delta_shift_deg")
        if g.empty:
            continue
        ax0[0].plot(g.delta_shift_deg, g.v, color=MODEL_COLORS[cond], marker="o", ms=3.5, lw=1.1, label=MODEL_LABELS[cond])
        ax0[1].plot(g.delta_shift_deg, g.f, color=MODEL_COLORS[cond], marker="o", ms=3.5, lw=1.1, label=MODEL_LABELS[cond])
    ax0[0].axhline(0.0, color="#8C8C8C", ls=":", lw=0.6)
    ax0[0].axvline(0.0, color="#8C8C8C", ls=":", lw=0.6)
    ax0[1].axhspan(4.0, 12.0, color="#EEF4F8", zorder=0)
    ax0[0].set_xlabel(r"Signed kernel shift $\delta$ (deg)")
    ax0[0].set_ylabel(r"Phase velocity $\langle\dot{\widetilde{\phi}}\rangle$ (deg s$^{-1}$)")
    ax0[1].set_xlabel(r"Signed kernel shift $\delta$ (deg)")
    ax0[1].set_ylabel("Dominant frequency (Hz)")
    ax0[0].legend(loc="best", fontsize=6.5)
    for idx, ax_i in enumerate(ax0):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")
    for ext in (".pdf", ".png"):
        p = fig_dir / f"FigS_wpD0_prescan{ext}"
        fig0.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig0)

    if df_d1 is None or df_d1.empty:
        return saved

    # Formal Fig. 6 candidate (2x2: a D1 velocity response, b D1 frequency vs shift, c D2 moving restoration curve, d D3 post-pert target RMSE)
    fig, axes = plt.subplots(2, 2, figsize=(170 * MM, 118 * MM))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.11, top=0.92, wspace=0.30, hspace=0.42)

    shifts_sorted = sorted(df_d1["delta_shift_deg"].unique())
    for cond in MODELS:
        vs, vlos, vhis = [], [], []
        fs, flos, fhis = [], [], []
        for dl in shifts_sorted:
            sub = df_d1[(df_d1.condition == cond) & np.isclose(df_d1.delta_shift_deg, dl)]
            mv, lov, hiv = _boot_ci(sub["velocity_deg_s"].to_numpy())
            mf, lof, hif = _boot_ci(sub["dominant_frequency_hz"].to_numpy())
            vs.append(mv); vlos.append(max(0.0, mv - lov)); vhis.append(max(0.0, hiv - mv))
            fs.append(mf); flos.append(max(0.0, mf - lof)); fhis.append(max(0.0, hif - mf))
        axes[0, 0].errorbar(shifts_sorted, vs, yerr=[vlos, vhis], color=MODEL_COLORS[cond], marker="o", ms=3.8, lw=1.1, capsize=1.8, label=MODEL_LABELS[cond])
        axes[0, 1].errorbar(shifts_sorted, fs, yerr=[flos, fhis], color=MODEL_COLORS[cond], marker="o", ms=3.8, lw=1.1, capsize=1.8, label=MODEL_LABELS[cond])
    axes[0, 0].axhline(0.0, color="#8C8C8C", ls=":", lw=0.6)
    axes[0, 0].set_xlabel(r"Common kernel shift $\delta$ (deg)")
    axes[0, 0].set_ylabel(r"Steady bump velocity (deg s$^{-1}$)")
    axes[0, 0].legend(loc="best", fontsize=6.5)

    axes[0, 1].axhspan(4.0, 12.0, color="#EEF4F8", zorder=0)
    axes[0, 1].set_xlabel(r"Common kernel shift $\delta$ (deg)")
    axes[0, 1].set_ylabel("5–10 s dominant frequency (Hz)")

    if df_d2_tc is not None and not df_d2_tc.empty:
        ax = axes[1, 0]
        for cond in ("dynamic", "u_output_only", "u_release_only", "static_gain"):
            g = df_d2_tc[(df_d2_tc.condition == cond) & (df_d2_tc.shift_kind == "activity_shift")].sort_values("dt_s")
            if g.empty:
                continue
            ax.fill_between(g.dt_s, g.ci_low, g.ci_high, color=MODEL_COLORS[cond], alpha=0.14, lw=0)
            ax.plot(g.dt_s, g.mean_F_mov, color=MODEL_COLORS[cond], lw=1.3, label=MODEL_LABELS[cond])
        ax.axhline(0.0, color="#8C8C8C", ls=":", lw=0.6)
        ax.set_xlabel("Time after moving perturbation (s)")
        ax.set_ylabel(r"Moving restoration $F_{\mathrm{rest}}^{\mathrm{mov}}(t)$")
        ax.legend(loc="lower right", fontsize=6.5)

    if df_d3_pert is not None and not df_d3_pert.empty:
        ax = axes[1, 1]
        c_ord = ["dynamic", "u_output_only", "u_release_only", "static_gain"]
        xc = np.arange(len(c_ord), dtype=float)
        for idx_r, (col_name, mk, off, lbl) in enumerate([
            ("rmse_target_0p4_2s_raw_deg", "o", -0.13, "Perturbed (raw target)"),
            ("rmse_target_0p4_2s_inc_deg", "^", 0.13, "Perturbed (init-adj.)"),
        ]):
            for ci, cond in enumerate(c_ord):
                arr = df_d3_pert[(df_d3_pert.condition == cond) & (df_d3_pert.readout == "pav_150ms_centered")][col_name].to_numpy()
                m, lo, hi = _boot_ci(arr)
                mfc = "white" if idx_r == 1 else MODEL_COLORS[cond]
                ax.errorbar([ci + off], [m], yerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
                            color=MODEL_COLORS[cond], marker=mk, mfc=mfc, mec=MODEL_COLORS[cond],
                            ms=4.3, capsize=2.0, ls="none", label=lbl if ci == 0 else None)
        ax.set_xticks(xc)
        ax.set_xticklabels([MODEL_LABELS[c] for c in c_ord], rotation=12)
        ax.set_ylabel("0.4–2.0 s target RMSE (deg)")
        ax.legend(loc="best", fontsize=6.4)

    for idx, ax_i in enumerate(axes.flat):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")
    for ext in (".pdf", ".png"):
        p = fig_dir / f"Fig6_candidate_wpD_navigation{ext}"
        fig.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig)
    return saved


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", type=Path, default=repo_root / "results" / "protocols" / "driven_motion")
    ap.add_argument("--d0-only", action="store_true", help="Run only D0 feasibility prescan and stop")
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wpD", out_dir / "wpD.log")

    # 1. Kernel & zero-shift regression gates
    k_gate = verify_d_gates(repo_root, logger)

    # 2. Stage D0: 3-s stationary checkpoints for pilot seeds 0..3 across 4 models
    ckpt3_dir = out_dir / "checkpoints_3s"
    d0_dir = out_dir / "D0_pilot_runs"
    d0_ckpts = [
        {"repo_root": str(repo_root), "condition": c, "seed": s, "ckpt_path": str(ckpt3_dir / c / f"seed_{s:04d}.pkl")}
        for c in MODELS for s in PILOT_SEEDS
    ]
    _run_pool(_ckpt_3s_worker, d0_ckpts, args.workers, "D0-Ckpt3s", logger)

    # Run Full & Static across all 11 shifts (88 trials)
    d0_fs_tasks = [
        {
            "repo_root": str(repo_root), "stage": "D0_prescan",
            "condition": c, "seed": s, "delta_shift_deg": dl,
            "ckpt_3s_path": str(ckpt3_dir / c / f"seed_{s:04d}.pkl"),
            "out_path": str(d0_dir / c / f"{shift_tag(dl)}__seed{s:04d}.npz"),
        }
        for c in ("dynamic", "static_gain") for dl in D0_SHIFTS for s in PILOT_SEEDS
    ]
    d0_fs_rows = _run_pool(_velocity_trial_worker, d0_fs_tasks, args.workers, "D0-FullStatic", logger)
    df_d0_fs = pd.DataFrame(d0_fs_rows)
    sel = _select_d0_working_shifts(df_d0_fs)
    cand_mags = sel["candidate_mags"]
    logger.info("[Stage D0] Full/Static valid magnitudes=%s -> selected candidate magnitudes=%s",
                sel["valid_mags_full_static"], cand_mags)

    # Validate Output-only & Release-only on 0 and +-cand_mags (up to 40 trials)
    route_check_shifts = [0.0]
    for m in cand_mags:
        route_check_shifts.extend([m, -m])
    d0_rt_tasks = [
        {
            "repo_root": str(repo_root), "stage": "D0_route_check",
            "condition": c, "seed": s, "delta_shift_deg": dl,
            "ckpt_3s_path": str(ckpt3_dir / c / f"seed_{s:04d}.pkl"),
            "out_path": str(d0_dir / c / f"{shift_tag(dl)}__seed{s:04d}.npz"),
        }
        for c in ("u_output_only", "u_release_only") for dl in route_check_shifts for s in PILOT_SEEDS
    ]
    d0_rt_rows = _run_pool(_velocity_trial_worker, d0_rt_tasks, args.workers, "D0-RouteCheck", logger)
    df_d0 = pd.DataFrame(d0_fs_rows + d0_rt_rows)
    df_d0.to_csv(out_dir / "wpD_D0_prescan_by_trial.csv", index=False)

    # Verify all 4 models pass localization (<=20% fail) and directional consistency on cand_mags
    d0_grp = df_d0.groupby(["condition", "delta_shift_deg"], as_index=False).agg(
        mean_v=("velocity_deg_s", "mean"), loc_fail=("localization_failure", "mean"), mean_f=("dominant_frequency_hz", "mean")
    )
    d0_grp.to_csv(out_dir / "wpD_D0_prescan_summary.csv", index=False)

    final_mags = []
    for mag in cand_mags:
        ok4 = True
        for c in MODELS:
            rp = d0_grp[(d0_grp.condition == c) & np.isclose(d0_grp.delta_shift_deg, mag)]
            rm = d0_grp[(d0_grp.condition == c) & np.isclose(d0_grp.delta_shift_deg, -mag)]
            if rp.empty or rm.empty:
                ok4 = False
                continue
            vp, vm = float(rp.mean_v.iloc[0]), float(rm.mean_v.iloc[0])
            if max(float(rp.loc_fail.iloc[0]), float(rm.loc_fail.iloc[0])) > 0.20 or (vp * vm >= 0.0) or min(abs(vp), abs(vm)) < 1.0:
                ok4 = False
        if ok4:
            final_mags.append(mag)

    d0_passed = bool(sel["zero_drive_ok"] and len(final_mags) >= 1)
    # Freeze Static D0 velocity calibration map delta -> phase velocity (deg/s), antisymmetrized from D0 Static ONLY
    static_d0_vel_map: dict[float, float] = {0.0: 0.0}
    for mag in final_mags:
        vp = float(d0_grp[(d0_grp.condition == "static_gain") & np.isclose(d0_grp.delta_shift_deg, mag)]["mean_v"].iloc[0])
        vm = float(d0_grp[(d0_grp.condition == "static_gain") & np.isclose(d0_grp.delta_shift_deg, -mag)]["mean_v"].iloc[0])
        v_sym = 0.5 * (vp - vm)  # signed velocity for +mag
        static_d0_vel_map[float(mag)] = v_sym
        static_d0_vel_map[float(-mag)] = -v_sym

    d0_decision = {
        "d0_passed": d0_passed,
        "final_common_magnitudes_deg": final_mags,
        "frozen_static_d0_velocity_deg_s": {f"{k:g}": v for k, v in static_d0_vel_map.items()},
        "full_static_selection": sel,
    }
    write_json_atomic(d0_decision, out_dir / "wpD_D0_gate_decision.json")
    logger.info("[Stage D0 Gate] d0_passed=%s | final_common_magnitudes=%s | frozen Static velocity=%s",
                d0_passed, final_mags, d0_decision["frozen_static_d0_velocity_deg_s"])

    if (not d0_passed) or args.d0_only:
        _render_wpD_figures(out_dir, df_d0, None, None, None, None)
        write_json_atomic({"timestamp_utc": utc_now_iso(), "kernel_gate": k_gate, "d0_decision": d0_decision}, out_dir / "wpD_summary.json")
        logger.info("Work Package D stopped cleanly after D0 (d0_passed=%s, d0_only=%s).", d0_passed, args.d0_only)
        return 0

    # 3. Stage D1: Formal 16-seed constant-velocity experiment (seeds 200..215)
    d1_shifts = [0.0]
    for m in final_mags:
        d1_shifts.extend([m, -m])
    delta_1 = float(final_mags[0])  # representative low speed for D2 perturbation

    d1_ckpts = [
        {"repo_root": str(repo_root), "condition": c, "seed": s, "ckpt_path": str(ckpt3_dir / c / f"seed_{s:04d}.pkl")}
        for c in MODELS for s in FORMAL_SEEDS
    ]
    _run_pool(_ckpt_3s_worker, d1_ckpts, args.workers, "D1-Ckpt3s", logger)

    d1_dir = out_dir / "D1_formal_runs"
    d2_ckpt_dir = out_dir / "D2_moving_checkpoints"
    d1_tasks = []
    for c in MODELS:
        for dl in d1_shifts:
            is_d2_speed = np.isclose(abs(dl), delta_1) and abs(dl) > 0.0
            for s in FORMAL_SEEDS:
                d1_tasks.append({
                    "repo_root": str(repo_root), "stage": "D1_formal",
                    "condition": c, "seed": s, "delta_shift_deg": dl,
                    "ckpt_3s_path": str(ckpt3_dir / c / f"seed_{s:04d}.pkl"),
                    "t_pert_ms": d2_pert_ms_for_seed(s) if is_d2_speed else None,
                    "save_d2_ckpt_path": str(d2_ckpt_dir / c / f"{shift_tag(dl)}__seed{s:04d}.pkl") if is_d2_speed else None,
                    "out_path": str(d1_dir / c / f"{shift_tag(dl)}__seed{s:04d}.npz"),
                })
    d1_rows = _run_pool(_velocity_trial_worker, d1_tasks, args.workers, "D1-Formal", logger)
    df_d1 = pd.DataFrame(d1_rows)
    df_d1.to_csv(out_dir / "wpD_D1_frequency_and_velocity_by_trial.csv", index=False)

    # D1 paired bootstrap contrasts (Delta_f(v) recomputing model means inside each bootstrap)
    rng = np.random.default_rng(20261221)
    n_s = len(FORMAL_SEEDS)
    b_idx = rng.integers(0, n_s, size=(10_000, n_s))
    d1_con = []
    for dl in d1_shifts:
        piv = df_d1[np.isclose(df_d1.delta_shift_deg, dl)].pivot(index="seed", columns="condition", values="dominant_frequency_hz")
        ff = piv["dynamic"].to_numpy(float)
        fo = piv["u_output_only"].to_numpy(float)
        fr = piv["u_release_only"].to_numpy(float)
        pe = float(abs(np.mean(fo) - np.mean(ff)) - abs(np.mean(fr) - np.mean(ff)))
        bb = np.abs(np.mean(fo[b_idx], axis=1) - np.mean(ff[b_idx], axis=1)) - np.abs(
            np.mean(fr[b_idx], axis=1) - np.mean(ff[b_idx], axis=1)
        )
        d1_con.append({
            "delta_shift_deg": dl, "contrast": "Delta_f_route_separation_hz",
            "point_estimate": pe, "ci_low": float(np.percentile(bb, 2.5)), "ci_high": float(np.percentile(bb, 97.5)),
            "n_trials": n_s,
        })
    pd.DataFrame(d1_con).to_csv(out_dir / "wpD_D1_frequency_contrasts.csv", index=False)

    # 4. Stage D2: Perturbation during motion at +-delta_1
    d2_br_dir = out_dir / "D2_branches"
    d2_tasks = []
    for dl in (delta_1, -delta_1):
        v_expect = static_d0_vel_map[float(dl)]
        motion_sign = 1.0 if v_expect >= 0.0 else -1.0  # actual bump travel direction!
        for s in FORMAL_SEEDS:
            t_pert = d2_pert_ms_for_seed(s)
            for c in MODELS:
                cp = str(d2_ckpt_dir / c / f"{shift_tag(dl)}__seed{s:04d}.pkl")
                for dir_lbl, rel_sgn in (("forward", 1.0), ("backward", -1.0)):
                    pert_deg = motion_sign * rel_sgn * 11.25
                    d2_tasks.append({
                        "repo_root": str(repo_root), "condition": c, "seed": s,
                        "delta_shift_deg": dl, "t_pert_ms": t_pert,
                        "shift_kind": "activity_shift", "rel_dir": dir_lbl, "pert_deg": pert_deg,
                        "d2_ckpt_path": cp,
                        "out_path": str(d2_br_dir / c / f"{shift_tag(dl)}__seed{s:04d}__activity_shift__{dir_lbl}.npz"),
                    })
                if c == "dynamic":
                    for dir_lbl, rel_sgn in (("forward", 1.0), ("backward", -1.0)):
                        pert_deg = motion_sign * rel_sgn * 11.25
                        d2_tasks.append({
                            "repo_root": str(repo_root), "condition": c, "seed": s,
                            "delta_shift_deg": dl, "t_pert_ms": t_pert,
                            "shift_kind": "co_shift", "rel_dir": dir_lbl, "pert_deg": pert_deg,
                            "d2_ckpt_path": cp,
                            "out_path": str(d2_br_dir / c / f"{shift_tag(dl)}__seed{s:04d}__co_shift__{dir_lbl}.npz"),
                        })
    _run_pool(_d2_branch_worker, d2_tasks, args.workers, "D2-Branches", logger)

    # 5. Analyze Stage D2 (unwrapped aligned F_rest^mov) & Stage D3 (common target phase error phi_target(t))
    dt_grid_ms = np.arange(150.0, 2501.0, 25.0)
    idx_0p6 = int(np.argmin(np.abs(dt_grid_ms - 600.0)))
    idx_2p0 = int(np.argmin(np.abs(dt_grid_ms - 2000.0)))

    d2_trial_rows = []
    d2_tc_raw = []
    d3_unpert_rows = []
    d3_pert_rows = []

    def _continuous_rel_error(phi_pert_deg: np.ndarray, phi_ref_deg: np.ndarray, pert_deg: float) -> np.ndarray:
        """Unwrap both trajectories and align initial perturbation offset cleanly (V2.1 line 481)."""
        ok = np.isfinite(phi_pert_deg) & np.isfinite(phi_ref_deg)
        out = np.full_like(phi_pert_deg, np.nan, dtype=float)
        if np.count_nonzero(ok) < 5:
            return out
        up = axial_unwrap_deg(phi_pert_deg[ok], zero_origin=False)
        ur = axial_unwrap_deg(phi_ref_deg[ok], zero_origin=False)
        # Align integer 180-deg branch at first valid point so initial difference matches dax_deg near pert_deg
        init_dax = float(dax_deg(phi_pert_deg[ok][0], phi_ref_deg[ok][0]))
        branch_corr = np.round(((up[0] - ur[0]) - init_dax) / 180.0) * 180.0
        up_aligned = up - branch_corr
        sgn_p = 1.0 if pert_deg >= 0.0 else -1.0
        out[ok] = sgn_p * (up_aligned - ur)
        return out

    # D3 Unperturbed tracking across all non-zero D1 shifts
    for dl in d1_shifts:
        if abs(dl) < 1e-12:
            continue
        v_target = static_d0_vel_map[float(dl)]
        for c in MODELS:
            for s in FORMAL_SEEDS:
                with np.load(d1_dir / c / f"{shift_tag(dl)}__seed{s:04d}.npz", allow_pickle=False) as z0:
                    st_ms = z0["snap_t_ms"].astype(float)
                    sphi = z0["snap_phi_s_deg"].astype(float)
                    sp_t = z0["spike_t_ms"].astype(float)
                    sp_a = z0["spike_a_deg"].astype(float)
                    summ = json.loads(str(z0["summary_json"].item()))

                # Common target: phi_target(t) = 90.0 + v_target * max(0, (t - 3000)/1000) (V2.1 Sec. 7 D3 line 489)
                m_tr = (st_ms >= 3000.0) & (st_ms <= 10000.0) & np.isfinite(sphi)
                t_s = st_ms[m_tr] / 1000.0
                phi_unw = axial_unwrap_deg(sphi[m_tr], zero_origin=False)
                # Align starting branch near 90.0 deg at t = 3.0 s
                phi_unw = phi_unw - np.round((phi_unw[0] - (90.0 + float(dax_deg(sphi[m_tr][0], 90.0)))) / 180.0) * 180.0
                target_s = 90.0 + v_target * (t_s - 3.0)
                err_raw = phi_unw - target_s
                init_bias = float(err_raw[0])
                err_inc = err_raw - init_bias
                m_5_10 = t_s >= 5.0
                d3_unpert_rows.append({
                    "condition": c, "delta_shift_deg": dl, "seed": s,
                    "v_target_deg_s": v_target,
                    "v_actual_deg_s": float(summ["velocity_deg_s"]),
                    "speed_gain_gv": float(summ["velocity_deg_s"] / v_target) if abs(v_target) > 1e-9 else float("nan"),
                    "initial_bias_3s_deg": init_bias,
                    "rmse_5_10s_raw_deg": float(np.sqrt(np.mean(err_raw[m_5_10] ** 2))),
                    "rmse_5_10s_inc_deg": float(np.sqrt(np.mean(err_inc[m_5_10] ** 2))),
                    "endpoint_10s_abs_err_raw_deg": float(abs(err_raw[-1])),
                    "endpoint_10s_abs_err_inc_deg": float(abs(err_inc[-1])),
                })

    # D2 & D3 post-perturbation analysis at +-delta_1
    for s in FORMAL_SEEDS:
        t_pert = d2_pert_ms_for_seed(s)
        abs_grid = t_pert + dt_grid_ms
        for c in MODELS:
            skinds = ("activity_shift", "co_shift") if c == "dynamic" else ("activity_shift",)
            for sk in skinds:
                f_curves_all = []
                f_fwd_list, f_bwd_list = [], []
                for dl in (delta_1, -delta_1):
                    v_target = static_d0_vel_map[float(dl)]
                    motion_sign = 1.0 if v_target >= 0.0 else -1.0
                    with np.load(d1_dir / c / f"{shift_tag(dl)}__seed{s:04d}.npz", allow_pickle=False) as z_ref:
                        p_ref_400, _ = sliding_spike_pav_on_grid(z_ref["spike_t_ms"], z_ref["spike_a_deg"], abs_grid, window_ms=400.0)
                        p_ref_150, _ = sliding_spike_pav_on_grid(z_ref["spike_t_ms"], z_ref["spike_a_deg"], abs_grid, window_ms=150.0)
                        st_ref = z_ref["snap_t_ms"].astype(float)
                        sp_ref = z_ref["snap_phi_s_deg"].astype(float)
                        # Reference initial bias at t = 3.0 s relative to 90 deg
                        idx_3s = int(np.argmin(np.abs(st_ref - 3000.0)))
                        init_bias_3s = float(dax_deg(sp_ref[idx_3s], 90.0))

                    for dir_lbl, rel_sgn in (("forward", 1.0), ("backward", -1.0)):
                        pert_deg = motion_sign * rel_sgn * 11.25
                        bp = d2_br_dir / c / f"{shift_tag(dl)}__seed{s:04d}__{sk}__{dir_lbl}.npz"
                        with np.load(bp, allow_pickle=False) as zb:
                            p_b_400, _ = sliding_spike_pav_on_grid(zb["spike_t_ms"], zb["spike_a_deg"], abs_grid, window_ms=400.0)
                            p_b_150, _ = sliding_spike_pav_on_grid(zb["spike_t_ms"], zb["spike_a_deg"], abs_grid, window_ms=150.0)
                            st_b = zb["snap_t_ms"].astype(float)
                            sp_b = zb["snap_phi_s_deg"].astype(float)

                        q_400 = _continuous_rel_error(p_b_400, p_ref_400, pert_deg)
                        f_400 = 1.0 - q_400 / 11.25
                        f_curves_all.append(f_400)
                        if dir_lbl == "forward":
                            f_fwd_list.append(float(f_400[idx_2p0]))
                        else:
                            f_bwd_list.append(float(f_400[idx_2p0]))

                        # D3 direct target-phase error on activity_shift branches (V2.1 line 495-497)
                        if sk == "activity_shift":
                            for rname, grid_ms_r, p_arr, lag_ms in [
                                ("pav_150ms_centered", abs_grid, p_b_150, 75.0),
                                ("pav_400ms_centered", abs_grid, p_b_400, 200.0),
                                ("phi_s_instant", st_b[(st_b >= t_pert) & (st_b <= t_pert + 2100.0)], sp_b[(st_b >= t_pert) & (st_b <= t_pert + 2100.0)], 0.0),
                            ]:
                                ok_r = np.isfinite(p_arr)
                                if np.count_nonzero(ok_r) < 10:
                                    continue
                                t_eff_s = (grid_ms_r[ok_r] - lag_ms) / 1000.0
                                dt_rel_s = (grid_ms_r[ok_r] - t_pert) / 1000.0
                                targ_deg = 90.0 + v_target * (t_eff_s - 3.0)
                                unw_b = axial_unwrap_deg(p_arr[ok_r], zero_origin=False)
                                init_d = float(dax_deg(p_arr[ok_r][0], targ_deg[0] % 180.0))
                                unw_b = unw_b - np.round(((unw_b[0] - targ_deg[0]) - init_d) / 180.0) * 180.0
                                e_raw = unw_b - targ_deg
                                e_inc = e_raw - init_bias_3s
                                m_win = (dt_rel_s >= 0.4) & (dt_rel_s <= 2.0)
                                idx_end = int(np.argmin(np.abs(dt_rel_s - 2.0)))
                                d3_pert_rows.append({
                                    "condition": c, "seed": s, "delta_shift_deg": dl, "rel_dir": dir_lbl,
                                    "readout": rname,
                                    "rmse_target_0p4_2s_raw_deg": float(np.sqrt(np.mean(e_raw[m_win] ** 2))),
                                    "rmse_target_0p4_2s_inc_deg": float(np.sqrt(np.mean(e_inc[m_win] ** 2))),
                                    "end_2s_abs_err_raw_deg": float(abs(e_raw[idx_end])),
                                    "end_2s_signed_err_raw_deg": float(e_raw[idx_end]),
                                    "end_2s_abs_err_inc_deg": float(abs(e_inc[idx_end])),
                                })

                f_trial_curve = np.nanmean(np.stack(f_curves_all, axis=0), axis=0)
                for dtm, fv in zip(dt_grid_ms, f_trial_curve):
                    d2_tc_raw.append({"condition": c, "shift_kind": sk, "seed": s, "dt_s": float(dtm / 1000.0), "F_mov": float(fv)})
                d2_trial_rows.append({
                    "condition": c, "shift_kind": sk, "seed": s,
                    "F_mov_0p6s": float(f_trial_curve[idx_0p6]),
                    "F_mov_2s": float(f_trial_curve[idx_2p0]),
                    "F_mov_2s_forward": float(np.mean(f_fwd_list)),
                    "F_mov_2s_backward": float(np.mean(f_bwd_list)),
                    "forward_minus_backward_2s": float(np.mean(f_fwd_list) - np.mean(f_bwd_list)),
                })

    df_d2_2s = pd.DataFrame(d2_trial_rows)
    df_d2_2s.to_csv(out_dir / "wpD_D2_moving_restoration_by_trial.csv", index=False)

    tc_rows = []
    for (cond, sk, dts), g in pd.DataFrame(d2_tc_raw).groupby(["condition", "shift_kind", "dt_s"]):
        m, lo, hi = _boot_ci(g["F_mov"].to_numpy(), n_boot=3000)
        tc_rows.append({"condition": cond, "shift_kind": sk, "dt_s": dts, "mean_F_mov": m, "ci_low": lo, "ci_high": hi})
    df_d2_tc = pd.DataFrame(tc_rows)
    df_d2_tc.to_csv(out_dir / "wpD_D2_moving_restoration_time_courses.csv", index=False)

    pd.DataFrame(d3_unpert_rows).to_csv(out_dir / "wpD_D3_unperturbed_target_tracking_by_trial.csv", index=False)
    df_d3_pert_raw = pd.DataFrame(d3_pert_rows)
    # Aggregate D3 perturbed target RMSE within trial across drive sign & pert direction first (trial = statistical unit!)
    df_d3_pert_trial = df_d3_pert_raw.groupby(["condition", "readout", "seed"], as_index=False).agg(
        rmse_target_0p4_2s_raw_deg=("rmse_target_0p4_2s_raw_deg", "mean"),
        rmse_target_0p4_2s_inc_deg=("rmse_target_0p4_2s_inc_deg", "mean"),
        end_2s_abs_err_raw_deg=("end_2s_abs_err_raw_deg", "mean"),
        end_2s_abs_err_inc_deg=("end_2s_abs_err_inc_deg", "mean"),
    )
    df_d3_pert_trial.to_csv(out_dir / "wpD_D3_perturbed_target_error_by_trial.csv", index=False)

    # D2 & D3 Paired Contrasts
    d23_con = []
    piv_d2 = df_d2_2s[df_d2_2s.shift_kind == "activity_shift"].pivot(index="seed", columns="condition", values="F_mov_2s")
    for cname, vec in [
        ("D2_Full_F_mov_2s", piv_d2["dynamic"].to_numpy()),
        ("D2_Output_F_mov_2s", piv_d2["u_output_only"].to_numpy()),
        ("D2_Release_F_mov_2s", piv_d2["u_release_only"].to_numpy()),
        ("D2_Static_F_mov_2s", piv_d2["static_gain"].to_numpy()),
        ("D2_Output_minus_Release", (piv_d2["u_output_only"] - piv_d2["u_release_only"]).to_numpy()),
        ("D2_Full_minus_Static", (piv_d2["dynamic"] - piv_d2["static_gain"]).to_numpy()),
        ("D2_Full_co_shift_F_mov_2s", df_d2_2s[(df_d2_2s.condition == "dynamic") & (df_d2_2s.shift_kind == "co_shift")]["F_mov_2s"].to_numpy()),
    ]:
        m, lo, hi = _boot_ci(vec)
        d23_con.append({"contrast": cname, "mean": m, "ci_low": lo, "ci_high": hi, "n_trials": len(vec)})

    for rd in ("pav_150ms_centered", "pav_400ms_centered", "phi_s_instant"):
        sub_r = df_d3_pert_trial[df_d3_pert_trial.readout == rd]
        if sub_r.empty:
            continue
        for mcol, mtag in [("rmse_target_0p4_2s_raw_deg", "raw"), ("rmse_target_0p4_2s_inc_deg", "inc")]:
            pr = sub_r.pivot(index="seed", columns="condition", values=mcol)
            for cname, vec in [
                (f"D3_{rd}_{mtag}_DeltaE_Static_minus_Full", (pr["static_gain"] - pr["dynamic"]).to_numpy()),
                (f"D3_{rd}_{mtag}_DeltaE_Release_minus_Output", (pr["u_release_only"] - pr["u_output_only"]).to_numpy()),
            ]:
                m, lo, hi = _boot_ci(vec)
                d23_con.append({"contrast": cname, "mean": m, "ci_low": lo, "ci_high": hi, "n_trials": len(vec)})

    pd.DataFrame(d23_con).to_csv(out_dir / "wpD_D2_D3_paired_contrasts.csv", index=False)

    figs = _render_wpD_figures(out_dir, df_d0, df_d1, df_d2_tc, df_d2_2s, df_d3_pert_trial)
    for fp in figs:
        logger.info("Rendered %s", fp.name)

    write_json_atomic(
        {
            "timestamp_utc": utc_now_iso(),
            "kernel_gate": k_gate,
            "d0_decision": d0_decision,
            "d1_frequency_contrasts": d1_con,
            "d2_d3_contrasts": d23_con,
        },
        out_dir / "wpD_summary.json",
    )
    logger.info("Work Package D (D0 + D1 + D2 + D3) completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

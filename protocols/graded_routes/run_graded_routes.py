#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Work Package A (V2.1 Sec. 4, responding to R2.C1 & R2.C3):
Continuous Modulation of STP Output and Release Routes (lambda_o, lambda_r in [0, 1]).

Implements 100% of V2.1 Sec. 4 (A1-A7):
  1. Gate A0: Exact bitwise equivalence at all 4 endpoints ((1,1) Full, (1,0) Output-only,
     (0,1) Release-only, (0,0) Neither) against frozen `model.simulator.run_segment`.
  2. A3/A4 Calibration:
     - 9 deduplicated settings across A1 (lambda_r=1, lambda_o in {0,0.25,0.5,0.75,1}) and
       A2 (lambda_o=1, lambda_r in {0,0.25,0.5,0.75,1}).
     - 4 calibration trials (seeds 0..3, 1-7 s) matching weighted mean efficacy p_bar to
       Full reference p_bar = 0.7042313040351903 (residual <= 2%, target <= 0.5%), freezing k.
     - D-matched frequency calibration (seeds 0..3, 1-7 s, target D_full = 57.680158) at
       half-strength points (0.5, 1) and (1, 0.5).
  3. A5 Formal Paired Protocol (16 formal paired trials, seeds 200..215):
     - Shared checkpoint at t0(seed) in [3.0, 3.25] s -> unshifted branch to 8.0 s (1-8 s Welch PSD +
       ACF harmonic check + firing rates + D + mean release fraction + 200-Hz within-cycle G_j waveform)
       and +-11.25-deg activity-only shift branches to t0 + 2.5 s (400-ms trailing spike-count PAV
       F_rest(2 s) + 1-ms 0-300 ms psi_eff, delta_eff, far-minus-near GABA asymmetry).
     - All-state (`co_shift`) symmetry controls on representative points (1,1), (0.5,1), (1,0.5).
     - Conditional A3 center point (0.5, 0.5) if nonlinearity exceeds 15% of endpoint span, and
       conditional fixed k=1 auxiliary check at 0.75 neighborhood points if |k-1| >= 0.05.
  4. A6/A7 Prespecified Paired Bootstrap Contrasts & Figures:
     - Primary half-strength contrasts Delta_S_f(0.5) & Delta_S_F(0.5) and 0.75 neighborhood contrasts
       Delta_S_f(0.75) & Delta_S_F(0.75) (recomputing model means inside every 16-trial bootstrap).
     - Renders `Fig5ABC_wpA_continuous_routes.{pdf,png}` and `FigS_wpA_mechanisms_and_controls.{pdf,png}`.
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
from scipy import signal  # noqa: E402

from analysis.oscillation import diagnose_oscillation  # noqa: E402
from analysis.pav import summarize_attractor  # noqa: E402
from analysis.theta import analyze_theta  # noqa: E402
from config import load_config  # noqa: E402
from experiment.phase11_pilot import ANCHOR_FULL_P_MATCH, ANCHOR_SCALES, checkpoint_ms_for_seed  # noqa: E402
from model.simulator import run_segment  # noqa: E402
from model.state import aligned_roll_bins, apply_named_shift, load_checkpoint, save_checkpoint  # noqa: E402
from protocols.graded_routes.simulator_routes import run_segment_routes  # noqa: E402
from protocols.diffusion_analysis.diffusion_math import dax_deg, sliding_spike_pav_on_grid  # noqa: E402

MM = 1.0 / 25.4
TRAPZ = getattr(np, "trapezoid", np.trapz)

CAL_SEEDS = (0, 1, 2, 3)
FORMAL_SEEDS = tuple(range(200, 216))

# 9 deduplicated settings from A1 (lambda_r=1) and A2 (lambda_o=1)
BASE_SETTINGS: tuple[tuple[float, float], ...] = (
    (1.0, 1.0),
    (0.75, 1.0),
    (0.50, 1.0),
    (0.25, 1.0),
    (0.0, 1.0),
    (1.0, 0.75),
    (1.0, 0.50),
    (1.0, 0.25),
    (1.0, 0.0),
)
REP_DIAG_SETTINGS = {(1.0, 1.0), (0.50, 1.0), (1.0, 0.50), (0.0, 1.0), (1.0, 0.0)}
CO_SHIFT_SETTINGS = {(1.0, 1.0), (0.50, 1.0), (1.0, 0.50)}


def setting_tag(lo: float, lr: float) -> str:
    return f"lo{lo:.2f}_lr{lr:.2f}".replace(".", "p")


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(path)


def _boot_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 20261217) -> tuple[float, float, float]:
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


def verify_four_endpoints_gate(repo_root: Path, logger) -> None:
    cfg = load_config(repo_root / "config" / "smoke.toml")
    endpoints = [
        (1.0, 1.0, "dynamic", 1.0),
        (1.0, 0.0, "u_output_only", 0.8721143384065277),
        (0.0, 1.0, "u_release_only", 2.1329119922475366),
        (0.0, 0.0, "depletion_only", 1.5),
    ]
    for lo, lr, cond, k_val in endpoints:
        r_ref, s_ref = run_segment(cfg, condition=cond, seed=3, noise_pa=15.0, temporal_gain_scale=k_val)
        r_new, s_new, _ = run_segment_routes(
            cfg, lambda_o=lo, lambda_r=lr, seed=3, noise_pa=15.0, temporal_gain_scale=k_val
        )
        assert s_new.u is not None and s_new.resources is not None
        if not (
            np.array_equal(r_ref.spike_times_e_ms, r_new.spike_times_e_ms)
            and np.array_equal(r_ref.plfp_gaba_e, r_new.plfp_gaba_e)
            and np.array_equal(s_ref.ve, s_new.ve)
            and np.array_equal(s_ref.u, s_new.u)
            and np.array_equal(s_ref.resources, s_new.resources)
        ):
            raise RuntimeError(f"Gate A0 FAILED at endpoint ({lo}, {lr}) vs {cond}!")
        if np.any(s_new.u < 0.0) or np.any(s_new.u > 1.0) or np.any(s_new.resources < 0.0) or np.any(s_new.resources > 1.0):
            raise RuntimeError(f"Gate A0 bounds FAILED at ({lo}, {lr})!")
    logger.info("[Gate A0] All 4 endpoints ((1,1), (1,0), (0,1), (0,0)) bitwise identical to frozen simulator.")


def _cal_trial_worker(task: dict) -> dict:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from protocols.graded_routes.simulator_routes import run_segment_routes

    out_p = Path(task["out_path"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return json.loads(str(z["summary_json"].item()))

    cfg0 = load_config(repo_root / "config" / "phase4_causal.toml")
    # Calibration window is 1000..7000 ms; running to 7100 ms gives exact 1-7 s accumulators
    cfg = replace(
        cfg0,
        simulation=replace(cfg0.simulation, duration_ms=7100.0),
        analysis=replace(
            cfg0.analysis,
            pav_target_time_ms=7000.0,
            localization_target_start_ms=6100.0,
            localization_target_end_ms=7000.0,
            theta_end_ms=7100.0,
        ),
    )
    res, _st, ex = run_segment_routes(
        cfg,
        lambda_o=float(task["lambda_o"]),
        lambda_r=float(task["lambda_r"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        temporal_gain_scale=float(task["k"]),
    )
    rec = {
        "lambda_o": float(task["lambda_o"]),
        "lambda_r": float(task["lambda_r"]),
        "seed": int(task["seed"]),
        "k": float(task["k"]),
        "match_num": float(res.gain_match_numerator),
        "match_den": float(res.gain_match_denominator),
        "drive_steps": int(ex["drive_steps"]),
        "ni": int(ex["ni"]),
    }
    _save_npz_atomic(out_p, summary_json=np.array(json.dumps(rec)))
    return rec


def _next_secant_k(history: list[tuple[float, float]], target: float, max_factor: float = 1.6) -> float:
    k_last, y_last = history[-1]
    if len(history) == 1 or abs(y_last - history[-2][1]) < 1e-12:
        k_raw = k_last * (target / max(y_last, 1e-9))
    else:
        k_prev, y_prev = history[-2]
        # Log-log secant for positive monotone power-like scale response
        if y_last > 0 and y_prev > 0 and abs(np.log(y_last) - np.log(y_prev)) > 1e-9:
            slope = (np.log(y_last) - np.log(y_prev)) / (np.log(k_last) - np.log(k_prev))
            if slope <= 0.05:
                k_raw = k_last * (target / y_last)
            else:
                k_raw = k_last * ((target / y_last) ** (1.0 / slope))
        else:
            k_raw = k_last * (target / max(y_last, 1e-9))
    return float(np.clip(k_raw, k_last / max_factor, k_last * max_factor))


def calibrate_setting_1d(
    repo_root: Path,
    cal_dir: Path,
    lo: float,
    lr: float,
    mode: str,  # "p_bar" or "D"
    target_val: float,
    k_init: float,
    workers: int,
    logger,
    tol: float = 0.005,
    max_waves: int = 6,
) -> dict:
    tag = f"{setting_tag(lo, lr)}__{mode}"
    state_json = cal_dir / f"{tag}_calibration.json"
    if state_json.is_file():
        saved = json.loads(state_json.read_text(encoding="utf-8"))
        if saved.get("converged", False):
            return saved

    history: list[dict] = []
    k_curr = float(k_init)
    converged = False
    for wave in range(1, max_waves + 1):
        k_tag = f"{k_curr:.8f}".replace(".", "p")
        tasks = [
            {
                "repo_root": str(repo_root),
                "lambda_o": lo,
                "lambda_r": lr,
                "seed": s,
                "k": k_curr,
                "out_path": str(cal_dir / tag / f"w{wave:02d}_k{k_tag}_seed{s:04d}.npz"),
            }
            for s in CAL_SEEDS
        ]
        rows = _run_pool(_cal_trial_worker, tasks, workers, f"Cal-{tag}-w{wave}", logger)
        num = sum(r["match_num"] for r in rows)
        if mode == "p_bar":
            den = sum(r["match_den"] for r in rows)
        else:
            den = sum(float(r["drive_steps"]) * float(r["ni"]) for r in rows)
        val = num / den if den > 0 else float("nan")
        rel_err = abs(val - target_val) / target_val
        history.append({"wave": wave, "k": k_curr, "measured": val, "target": target_val, "rel_error": rel_err})
        logger.info("[Cal %s w%d] k=%.6f -> %s=%.6f (target=%.6f, rel_err=%.4f%%)",
                    tag, wave, k_curr, mode, val, target_val, 100.0 * rel_err)
        if rel_err <= tol:
            converged = True
            break
        pts = [(h["k"], h["measured"]) for h in history]
        k_curr = _next_secant_k(pts, target_val)

    best = min(history, key=lambda h: h["rel_error"])
    out = {
        "lambda_o": lo,
        "lambda_r": lr,
        "mode": mode,
        "target": target_val,
        "k_frozen": float(best["k"]),
        "measured_at_frozen": float(best["measured"]),
        "rel_error": float(best["rel_error"]),
        "within_2pct_gate": bool(best["rel_error"] <= 0.02),
        "converged": bool(converged or best["rel_error"] <= 0.02),
        "history": history,
    }
    write_json_atomic(out, state_json)
    return out


def _ckpt_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from model.state import save_checkpoint
    from protocols.graded_routes.simulator_routes import run_segment_routes

    cp = Path(task["ckpt_path"])
    if cp.is_file():
        return str(cp)
    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    _res, st, _ex = run_segment_routes(
        cfg,
        lambda_o=float(task["lambda_o"]),
        lambda_r=float(task["lambda_r"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        temporal_gain_scale=float(task["k"]),
        end_ms=float(task["t0_ms"]),
    )
    save_checkpoint(st, cp)
    return str(cp)


def _cycle_waveform_summary(t_ms: np.ndarray, plfp_inh: np.ndarray, gj_mean: np.ndarray) -> dict:
    """Extract cycle-delimited G_j(t) waveform metrics over 2-7 s (delimited by successive I_inh peaks)."""
    if t_ms.size < 200 or gj_mean.size != t_ms.size:
        return {}
    mask = (t_ms >= 2000.0) & (t_ms <= 7000.0)
    tt = t_ms[mask]
    ii = plfp_inh[mask]
    gg = gj_mean[mask]
    # Smooth lightly (15 ms = 3 samples at 200 Hz) to locate true oscillation peaks cleanly
    ii_sm = np.convolve(ii - np.mean(ii), np.ones(3) / 3.0, mode="same")
    std_i = float(np.std(ii_sm))
    if std_i < 1e-6:
        return {}
    peaks, _ = signal.find_peaks(ii_sm, distance=10, prominence=0.35 * std_i)
    if peaks.size < 5:
        return {}
    phase_grid = np.linspace(0.0, 1.0, 41)
    cyc_curves = []
    periods_ms = []
    peak_times_ms = []
    early_abs_means = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        dt_cyc = float(tt[b] - tt[a])
        if not (40.0 <= dt_cyc <= 350.0):
            continue
        periods_ms.append(dt_cyc)
        seg_t = tt[a : b + 1] - tt[a]
        seg_g = gg[a : b + 1]
        peak_times_ms.append(float(seg_t[int(np.argmax(seg_g))]))
        m_early = seg_t <= min(45.0, 0.5 * dt_cyc)
        if np.any(m_early):
            early_abs_means.append(float(np.mean(seg_g[m_early])))
        cyc_curves.append(np.interp(phase_grid, seg_t / dt_cyc, seg_g))
    if not cyc_curves:
        return {}
    mean_curve = np.mean(np.stack(cyc_curves, axis=0), axis=0)
    g_min, g_max = float(np.min(mean_curve)), float(np.max(mean_curve))
    g_avg = float(np.mean(mean_curve))
    return {
        "n_cycles": len(cyc_curves),
        "mean_period_ms": float(np.mean(periods_ms)),
        "gj_peak_time_ms": float(np.mean(peak_times_ms)),
        "gj_peak_phase": float(phase_grid[int(np.argmax(mean_curve))]),
        "gj_early_phase_0_0p3_mean": float(np.mean(mean_curve[phase_grid <= 0.30])),
        "gj_early_abs_0_45ms_mean": float(np.mean(early_abs_means)) if early_abs_means else float("nan"),
        "gj_modulation_depth": (g_max - g_min) / max(g_avg, 1e-9),
        "phase_grid": phase_grid.tolist(),
        "mean_gj_curve": mean_curve.tolist(),
    }


def _unshifted_or_freq_worker(task: dict) -> dict:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from analysis.oscillation import diagnose_oscillation
    from analysis.pav import summarize_attractor
    from analysis.theta import analyze_theta
    from config import load_config
    from model.state import load_checkpoint
    from protocols.graded_routes.simulator_routes import run_segment_routes

    out_p = Path(task["out_path"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return json.loads(str(z["summary_json"].item()))

    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    st_pre = load_checkpoint(task["ckpt_path"]) if task.get("ckpt_path") else None
    rec_gj = bool(task.get("record_gj", False))
    diag_cfg = None
    if task.get("record_post_diag", False) and task.get("t0_ms") is not None:
        diag_cfg = {"t0_ms": float(task["t0_ms"]), "duration_ms": 300.0, "shift_sign": 1.0}

    res, _st, ex = run_segment_routes(
        cfg,
        lambda_o=float(task["lambda_o"]),
        lambda_r=float(task["lambda_r"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        temporal_gain_scale=float(task["k"]),
        start_state=st_pre,
        end_ms=8000.0,
        record_gj_200hz=rec_gj,
        post_shift_diag=diag_cfg,
    )
    th, psd_res = analyze_theta(res, cfg.simulation, cfg.analysis)
    m_th = (res.sample_times_ms >= cfg.analysis.theta_start_ms) & (res.sample_times_ms <= cfg.analysis.theta_end_ms)
    osc = diagnose_oscillation(res.plfp_gaba_e[m_th], float(cfg.simulation.sampling_rate_hz), psd_res.frequency_hz, psd_res.psd)
    att, _ = summarize_attractor(res, cfg.simulation, cfg.analysis)

    # Firing rates over 1-8 s
    m_e = (res.spike_times_e_ms >= 1000.0) & (res.spike_times_e_ms <= 8000.0)
    m_i = (res.spike_times_i_ms >= 1000.0) & (res.spike_times_i_ms <= 8000.0)
    rate_e_hz = float(np.count_nonzero(m_e)) / (7.0 * float(cfg.network.ne))
    rate_i_hz = float(np.count_nonzero(m_i)) / (7.0 * float(cfg.network.ni))
    p_bar_val = float(res.gain_match_numerator / res.gain_match_denominator) if res.gain_match_denominator > 0 else float("nan")

    cyc_info = _cycle_waveform_summary(res.sample_times_ms, res.plfp_gaba_e, ex["gj_200hz_mean"]) if rec_gj else {}
    t0_ms = float(task.get("t0_ms", 3000.0))
    m_sp_save = res.spike_times_e_ms >= (t0_ms - 500.0)

    rec = {
        "regime": str(task["regime"]),
        "lambda_o": float(task["lambda_o"]),
        "lambda_r": float(task["lambda_r"]),
        "setting_tag": setting_tag(float(task["lambda_o"]), float(task["lambda_r"])),
        "seed": int(task["seed"]),
        "k": float(task["k"]),
        "dominant_frequency_hz": float(th.dominant_frequency_hz),
        "in_theta_band": bool(th.dominant_in_theta_band),
        "normalized_peak_power": float(th.normalized_peak_power),
        "acf_frequency_hz": float(osc.acf_best_frequency_hz),
        "psd_acf_ratio": (
            float(th.dominant_frequency_hz / osc.acf_best_frequency_hz)
            if (np.isfinite(osc.acf_best_frequency_hz) and osc.acf_best_frequency_hz > 0)
            else float("nan")
        ),
        "p_bar_measured": p_bar_val,
        "mean_drive_D": float(ex["mean_drive_D"]),
        "mean_spike_release_u": float(res.mean_resource_release_u),
        "rate_e_hz": rate_e_hz,
        "rate_i_hz": rate_i_hz,
        "localization_ratio": float(att.localization_ratio),
        "localization_failure": bool(att.localization_failure),
        "cycle_summary": cyc_info,
    }
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp_save].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp_save].astype(np.float32),
        post_shift_diag=ex["post_shift_diag_matrix"],
        summary_json=np.array(json.dumps(rec)),
    )
    return rec


def _shift_branch_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from model.state import aligned_roll_bins, apply_named_shift, load_checkpoint
    from protocols.graded_routes.simulator_routes import run_segment_routes

    out_p = Path(task["out_path"])
    if out_p.is_file():
        return str(out_p)

    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    st_pre = load_checkpoint(task["ckpt_path"])
    delta = float(task["delta_deg"])
    skind = str(task["shift_kind"])
    eb, ib = aligned_roll_bins(delta, cfg.network.ne, cfg.network.ni)
    st_sh = apply_named_shift(st_pre, skind, eb, ib)
    t0_ms = float(task["t0_ms"])
    end_ms = float(task["end_ms"])

    diag_cfg = None
    if task.get("record_post_diag", False):
        diag_cfg = {"t0_ms": t0_ms, "duration_ms": 300.0, "shift_sign": 1.0 if delta >= 0 else -1.0}

    res, _st, ex = run_segment_routes(
        cfg,
        lambda_o=float(task["lambda_o"]),
        lambda_r=float(task["lambda_r"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        temporal_gain_scale=float(task["k"]),
        start_state=st_sh,
        end_ms=end_ms,
        post_shift_diag=diag_cfg,
    )
    m_sp = res.spike_times_e_ms >= (t0_ms - 500.0)
    meta = {k: task[k] for k in ("lambda_o", "lambda_r", "seed", "k", "shift_kind", "delta_deg", "t0_ms", "end_ms")}
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp].astype(np.float32),
        post_shift_diag=ex["post_shift_diag_matrix"],
        meta_json=np.array(json.dumps(meta)),
    )
    return str(out_p)


def _paired_sensitivity_bootstrap(
    piv_freq: pd.DataFrame,
    piv_rest: pd.DataFrame,
    a: float,
    n_boot: int = 10_000,
    seed: int = 20261218,
) -> list[dict]:
    """V2.1 Sec. 4 A6: Recompute model means inside each paired trial bootstrap before taking abs()."""
    t_full = setting_tag(1.0, 1.0)
    t_rel_mod = setting_tag(1.0, a)  # lambda_o = 1, lambda_r = a (attenuating release route)
    t_out_mod = setting_tag(a, 1.0)  # lambda_o = a, lambda_r = 1 (attenuating output route)

    f_full = piv_freq[t_full].to_numpy(float)
    f_rmod = piv_freq[t_rel_mod].to_numpy(float)
    f_omod = piv_freq[t_out_mod].to_numpy(float)

    F_full = piv_rest[t_full].to_numpy(float)
    F_rmod = piv_rest[t_rel_mod].to_numpy(float)
    F_omod = piv_rest[t_out_mod].to_numpy(float)

    n = len(f_full)
    rng = np.random.default_rng(seed + int(round(a * 100)))
    idx = rng.integers(0, n, size=(n_boot, n))

    # Point estimates
    pe_dSf = float(abs(np.mean(f_rmod) - np.mean(f_full)) - abs(np.mean(f_omod) - np.mean(f_full)))
    pe_dSF = float((np.mean(F_full) - np.mean(F_omod)) - (np.mean(F_full) - np.mean(F_rmod)))

    b_f_full = np.mean(f_full[idx], axis=1)
    b_f_rmod = np.mean(f_rmod[idx], axis=1)
    b_f_omod = np.mean(f_omod[idx], axis=1)
    boot_dSf = np.abs(b_f_rmod - b_f_full) - np.abs(b_f_omod - b_f_full)

    b_F_full = np.mean(F_full[idx], axis=1)
    b_F_rmod = np.mean(F_rmod[idx], axis=1)
    b_F_omod = np.mean(F_omod[idx], axis=1)
    boot_dSF = (b_F_full - b_F_omod) - (b_F_full - b_F_rmod)

    rows = [
        {
            "level_a": a,
            "contrast": f"Delta_S_f(a={a:g})",
            "point_estimate": pe_dSf,
            "ci_low": float(np.percentile(boot_dSf, 2.5)),
            "ci_high": float(np.percentile(boot_dSf, 97.5)),
            "n_trials": n,
        },
        {
            "level_a": a,
            "contrast": f"Delta_S_F(a={a:g})",
            "point_estimate": pe_dSF,
            "ci_low": float(np.percentile(boot_dSF, 2.5)),
            "ci_high": float(np.percentile(boot_dSF, 97.5)),
            "n_trials": n,
        },
        {
            "level_a": a,
            "contrast": f"signed_df_lambda_r={a:g}_minus_full",
            "point_estimate": float(np.mean(f_rmod - f_full)),
            "ci_low": float(np.percentile(b_f_rmod - b_f_full, 2.5)),
            "ci_high": float(np.percentile(b_f_rmod - b_f_full, 97.5)),
            "n_trials": n,
        },
        {
            "level_a": a,
            "contrast": f"signed_df_lambda_o={a:g}_minus_full",
            "point_estimate": float(np.mean(f_omod - f_full)),
            "ci_low": float(np.percentile(b_f_omod - b_f_full, 2.5)),
            "ci_high": float(np.percentile(b_f_omod - b_f_full, 97.5)),
            "n_trials": n,
        },
        {
            "level_a": a,
            "contrast": f"signed_dF_lambda_o={a:g}_minus_full",
            "point_estimate": float(np.mean(F_omod - F_full)),
            "ci_low": float(np.percentile(b_F_omod - b_F_full, 2.5)),
            "ci_high": float(np.percentile(b_F_omod - b_F_full, 97.5)),
            "n_trials": n,
        },
        {
            "level_a": a,
            "contrast": f"signed_dF_lambda_r={a:g}_minus_full",
            "point_estimate": float(np.mean(F_rmod - F_full)),
            "ci_low": float(np.percentile(b_F_rmod - b_F_full, 2.5)),
            "ci_high": float(np.percentile(b_F_rmod - b_F_full, 97.5)),
            "n_trials": n,
        },
    ]
    return rows


def _render_wpA_figures(
    out_dir: Path,
    df_sum: pd.DataFrame,
    df_dmatch_sum: pd.DataFrame,
    cyc_curves_by_tag: dict[str, tuple[np.ndarray, np.ndarray]],
    df_mech_sum: pd.DataFrame,
) -> list[Path]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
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

    # Figure 1: Main candidate panels (f_osc & F_rest vs modulation strength lambda)
    fig, axes = plt.subplots(1, 2, figsize=(154 * MM, 64 * MM))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.20, top=0.88, wspace=0.30)

    a1 = df_sum[np.isclose(df_sum.lambda_r, 1.0)].sort_values("lambda_o")  # vary lambda_o (output modulation)
    a2 = df_sum[np.isclose(df_sum.lambda_o, 1.0)].sort_values("lambda_r")  # vary lambda_r (release modulation)

    # Panel (a): Dominant frequency vs modulation strength
    ax = axes[0]
    ax.axhspan(4.0, 12.0, color="#EEF4F8", zorder=0)
    ax.errorbar(
        a1.lambda_o, a1.mean_freq_hz,
        yerr=[np.maximum(0.0, a1.mean_freq_hz - a1.freq_ci_low), np.maximum(0.0, a1.freq_ci_high - a1.mean_freq_hz)],
        color="#E69F00", marker="^", ms=4.6, lw=1.3, capsize=2.2,
        label=r"Vary $\lambda_o$ ($\lambda_r=1$, output mod.)",
    )
    ax.errorbar(
        a2.lambda_r, a2.mean_freq_hz,
        yerr=[np.maximum(0.0, a2.mean_freq_hz - a2.freq_ci_low), np.maximum(0.0, a2.freq_ci_high - a2.mean_freq_hz)],
        color="#009E73", marker="s", ms=4.4, lw=1.3, capsize=2.2,
        label=r"Vary $\lambda_r$ ($\lambda_o=1$, release mod.)",
    )
    if not df_dmatch_sum.empty:
        for _, r in df_dmatch_sum.iterrows():
            x_pos = float(r.lambda_o) if np.isclose(r.lambda_r, 1.0) else float(r.lambda_r)
            col = "#E69F00" if np.isclose(r.lambda_r, 1.0) else "#009E73"
            mk = "^" if np.isclose(r.lambda_r, 1.0) else "s"
            ax.scatter([x_pos], [r.mean_freq_hz], marker=mk, s=34, facecolors="white", edgecolors=col, linewidths=1.1, zorder=5)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"Route modulation strength $\lambda_o$ or $\lambda_r$")
    ax.set_ylabel("Dominant frequency (Hz)")
    ax.legend(loc="upper right", fontsize=6.8)

    # Panel (b): Restoration fraction F_rest(2 s) vs modulation strength
    ax = axes[1]
    ax.axhline(0.0, color="#8C8C8C", ls=":", lw=0.65)
    ax.errorbar(
        a1.lambda_o, a1.mean_F_2s,
        yerr=[np.maximum(0.0, a1.mean_F_2s - a1.F_ci_low), np.maximum(0.0, a1.F_ci_high - a1.mean_F_2s)],
        color="#E69F00", marker="^", ms=4.6, lw=1.3, capsize=2.2,
        label=r"Vary $\lambda_o$ ($\lambda_r=1$)",
    )
    ax.errorbar(
        a2.lambda_r, a2.mean_F_2s,
        yerr=[np.maximum(0.0, a2.mean_F_2s - a2.F_ci_low), np.maximum(0.0, a2.F_ci_high - a2.mean_F_2s)],
        color="#009E73", marker="s", ms=4.4, lw=1.3, capsize=2.2,
        label=r"Vary $\lambda_r$ ($\lambda_o=1$)",
    )
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"Route modulation strength $\lambda_o$ or $\lambda_r$")
    ax.set_ylabel(r"Restoration fraction $F_{\mathrm{rest}}(2\ \mathrm{s})$")
    ax.legend(loc="lower right", fontsize=6.8)

    for idx, ax_i in enumerate(axes):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")

    for ext in (".pdf", ".png"):
        p = fig_dir / f"Fig5AB_wpA_continuous_routes{ext}"
        fig.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig)

    # Figure 2: SI Mechanism & Calibration Diagnostics (4 panels)
    fig2, ax2 = plt.subplots(2, 2, figsize=(172 * MM, 114 * MM))
    fig2.subplots_adjust(left=0.11, right=0.97, bottom=0.11, top=0.92, wspace=0.30, hspace=0.42)

    # (a) Calibrated gain scale k and mean drive D
    ax = ax2[0, 0]
    ax.plot(a1.lambda_o, a1.mean_drive_D, color="#E69F00", marker="^", lw=1.2, label=r"Vary $\lambda_o$ ($\lambda_r=1$)")
    ax.plot(a2.lambda_r, a2.mean_drive_D, color="#009E73", marker="s", lw=1.2, label=r"Vary $\lambda_r$ ($\lambda_o=1$)")
    ax.set_xlabel(r"Modulation strength $\lambda$")
    ax.set_ylabel(r"Mean E$\rightarrow$I contribution $\mathcal{D}$")
    ax.legend(loc="lower right", fontsize=6.8)

    # (b) Within-cycle E->I contribution G_j(phase) across representative points
    ax = ax2[0, 1]
    c_styles = [
        (setting_tag(1.0, 1.0), "#0072B2", "-", "Full (1, 1)"),
        (setting_tag(0.5, 1.0), "#E69F00", "--", "(0.5, 1) half output"),
        (setting_tag(0.0, 1.0), "#E69F00", ":", "(0, 1) Release-only"),
        (setting_tag(1.0, 0.5), "#009E73", "--", "(1, 0.5) half release"),
        (setting_tag(1.0, 0.0), "#009E73", ":", "(1, 0) Output-only"),
    ]
    for stag, col, ls, lbl in c_styles:
        if stag in cyc_curves_by_tag:
            ph, gc = cyc_curves_by_tag[stag]
            ax.plot(ph, gc / max(np.mean(gc), 1e-9), color=col, ls=ls, lw=1.2, label=lbl)
    ax.set_xlabel(r"Normalized oscillation cycle phase")
    ax.set_ylabel(r"Normalized cycle drive $G(\phi)/\langle G\rangle$")
    ax.legend(loc="upper right", fontsize=6.3)

    # (c) Post-shift 0-300 ms effective mismatch delta_eff (deg)
    ax = ax2[1, 0]
    if not df_mech_sum.empty:
        sub_m = df_mech_sum[df_mech_sum.shift_kind == "activity_shift"]
        tags_m = [setting_tag(1.0, 1.0), setting_tag(1.0, 0.5), setting_tag(1.0, 0.0), setting_tag(0.5, 1.0), setting_tag(0.0, 1.0)]
        lbls_m = ["(1,1)", "(1,0.5)", "(1,0)", "(0.5,1)", "(0,1)"]
        xm = np.arange(len(tags_m))
        vals, elos, ehis = [], [], []
        for tg in tags_m:
            r = sub_m[sub_m.setting_tag == tg]
            if not r.empty:
                m, lo, hi = float(r.delta_eff_mean.iloc[0]), float(r.delta_eff_ci_low.iloc[0]), float(r.delta_eff_ci_high.iloc[0])
            else:
                m = lo = hi = np.nan
            vals.append(m); elos.append(max(0.0, m - lo)); ehis.append(max(0.0, hi - m))
        ax.errorbar(xm, vals, yerr=[elos, ehis], fmt="o", color="#0072B2", capsize=2.4)
        ax.axhline(0.0, color="#8C8C8C", ls=":", lw=0.65)
        ax.set_xticks(xm)
        ax.set_xticklabels(lbls_m)
    ax.set_xlabel(r"Setting $(\lambda_o, \lambda_r)$")
    ax.set_ylabel(r"0–300 ms $\langle\delta_{\mathrm{eff}}\rangle$ (deg)")

    # (d) Post-shift 0-300 ms Far-minus-Near GABAergic current asymmetry (pA)
    ax = ax2[1, 1]
    if not df_mech_sum.empty:
        for sk, mk, off, col, lbl in [
            ("activity_shift", "o", -0.12, "#D55E00", "Activity-only shift"),
            ("co_shift", "s", 0.12, "#555555", "All-state shift"),
        ]:
            sub_s = df_mech_sum[df_mech_sum.shift_kind == sk]
            xs, ys, ylos, yhis = [], [], [], []
            for idx_t, tg in enumerate(tags_m):
                r = sub_s[sub_s.setting_tag == tg]
                if not r.empty:
                    m = float(r.gaba_asym_pa_mean.iloc[0])
                    lo = float(r.gaba_asym_pa_ci_low.iloc[0])
                    hi = float(r.gaba_asym_pa_ci_high.iloc[0])
                    xs.append(idx_t + off); ys.append(m)
                    ylos.append(max(0.0, m - lo)); yhis.append(max(0.0, hi - m))
            if xs:
                ax.errorbar(xs, ys, yerr=[ylos, yhis], fmt=mk, color=col, capsize=2.2, label=lbl)
        ax.axhline(0.0, color="#8C8C8C", ls=":", lw=0.65)
        ax.set_xticks(np.arange(len(tags_m)))
        ax.set_xticklabels(lbls_m)
        ax.legend(loc="upper right", fontsize=6.6)
    ax.set_xlabel(r"Setting $(\lambda_o, \lambda_r)$")
    ax.set_ylabel("Far - near GABA current (pA)")

    for idx, ax_i in enumerate(ax2.flat):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")

    for ext in (".pdf", ".png"):
        p = fig_dir / f"FigS_wpA_mechanisms_and_controls{ext}"
        fig2.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig2)
    return saved


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", type=Path, default=repo_root / "results" / "protocols" / "graded_routes")
    ap.add_argument("--force-a3-center", action="store_true", help="Always include optional A3 (0.5, 0.5) point")
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wpA", out_dir / "wpA.log")

    # 1. Gate A0
    verify_four_endpoints_gate(repo_root, logger)

    # 2. Calibrate 9 primary settings (p_bar matched to Full seeds 0..3)
    cal_dir = out_dir / "calibration"
    full_cal = calibrate_setting_1d(
        repo_root, cal_dir, 1.0, 1.0, "p_bar", ANCHOR_FULL_P_MATCH, 1.0, args.workers, logger, max_waves=1
    )
    p_target = float(full_cal["measured_at_frozen"])  # exact Full reference p_bar (~0.704231304)
    full_d_cal = calibrate_setting_1d(
        repo_root, cal_dir, 1.0, 1.0, "D", 57.680158, 1.0, args.workers, logger, max_waves=1
    )
    d_target = float(full_d_cal["measured_at_frozen"])  # exact Full reference D (~57.680158)
    logger.info("[Stage A4] Verified Full calibration targets on seeds 0..3: p_bar=%.9f | D=%.6f", p_target, d_target)

    init_guesses = {
        (1.0, 1.0): 1.0,
        (1.0, 0.0): float(ANCHOR_SCALES["u_output_only"]["temporal_gain_scale"]),
        (0.0, 1.0): float(ANCHOR_SCALES["u_release_only"]["temporal_gain_scale"]),
        (0.75, 1.0): 1.15,
        (0.50, 1.0): 1.38,
        (0.25, 1.0): 1.70,
        (1.0, 0.75): 0.96,
        (1.0, 0.50): 0.93,
        (1.0, 0.25): 0.90,
        (0.50, 0.50): 1.28,
    }
    cal_records = {}
    for lo, lr in BASE_SETTINGS:
        mx = 1 if (lo, lr) in {(1.0, 1.0), (1.0, 0.0), (0.0, 1.0)} else 6
        cal_records[(lo, lr)] = calibrate_setting_1d(
            repo_root, cal_dir, lo, lr, "p_bar", p_target, init_guesses[(lo, lr)], args.workers, logger, max_waves=mx
        )

    # D-matched calibrations for (0.5, 1) and (1, 0.5) (V2.1 Sec. 4 A4)
    dmatch_cal = {}
    for (lo, lr), k0 in [((0.50, 1.0), 1.42), ((1.0, 0.50), 1.35)]:
        dmatch_cal[(lo, lr)] = calibrate_setting_1d(
            repo_root, cal_dir, lo, lr, "D", d_target, k0, args.workers, logger, max_waves=6
        )

    # 3. Formal 16-trial paired simulations (seeds 200..215)
    def _execute_formal_settings(settings_list: list[tuple[float, float]]) -> tuple[list[dict], list[dict]]:
        ckpt_dir = out_dir / "checkpoints"
        unsh_dir = out_dir / "unshifted_8s"
        br_dir = out_dir / "shift_branches"

        ckpt_tasks = []
        for lo, lr in settings_list:
            k_frz = cal_records[(lo, lr)]["k_frozen"]
            stag = setting_tag(lo, lr)
            for s in FORMAL_SEEDS:
                ckpt_tasks.append({
                    "repo_root": str(repo_root),
                    "lambda_o": lo, "lambda_r": lr, "seed": s, "k": k_frz,
                    "t0_ms": checkpoint_ms_for_seed(s),
                    "ckpt_path": str(ckpt_dir / stag / f"seed_{s:04d}.pkl"),
                })
        _run_pool(_ckpt_worker, ckpt_tasks, args.workers, "A5-Ckpt", logger)

        unsh_tasks = []
        sh_tasks = []
        for lo, lr in settings_list:
            k_frz = cal_records[(lo, lr)]["k_frozen"]
            stag = setting_tag(lo, lr)
            is_rep = (lo, lr) in REP_DIAG_SETTINGS
            for s in FORMAL_SEEDS:
                t0_ms = checkpoint_ms_for_seed(s)
                cp = str(ckpt_dir / stag / f"seed_{s:04d}.pkl")
                unsh_tasks.append({
                    "repo_root": str(repo_root),
                    "regime": "efficacy_matched",
                    "lambda_o": lo, "lambda_r": lr, "seed": s, "k": k_frz,
                    "t0_ms": t0_ms, "ckpt_path": cp,
                    "record_gj": is_rep,
                    "record_post_diag": is_rep,
                    "out_path": str(unsh_dir / stag / f"seed_{s:04d}.npz"),
                })
                for sgn, dtag in ((1.0, "p11p25"), (-1.0, "m11p25")):
                    sh_tasks.append({
                        "repo_root": str(repo_root),
                        "lambda_o": lo, "lambda_r": lr, "seed": s, "k": k_frz,
                        "shift_kind": "activity_shift", "delta_deg": sgn * 11.25,
                        "t0_ms": t0_ms, "end_ms": t0_ms + 2500.0,
                        "ckpt_path": cp, "record_post_diag": is_rep,
                        "out_path": str(br_dir / stag / f"seed_{s:04d}__activity_shift__{dtag}.npz"),
                    })
                if (lo, lr) in CO_SHIFT_SETTINGS:
                    for sgn, dtag in ((1.0, "p11p25"), (-1.0, "m11p25")):
                        sh_tasks.append({
                            "repo_root": str(repo_root),
                            "lambda_o": lo, "lambda_r": lr, "seed": s, "k": k_frz,
                            "shift_kind": "co_shift", "delta_deg": sgn * 11.25,
                            "t0_ms": t0_ms, "end_ms": t0_ms + 2500.0,
                            "ckpt_path": cp, "record_post_diag": True,
                            "out_path": str(br_dir / stag / f"seed_{s:04d}__co_shift__{dtag}.npz"),
                        })

        u_rows = _run_pool(_unshifted_or_freq_worker, unsh_tasks, args.workers, "A5-Unshifted8s", logger)
        _run_pool(_shift_branch_worker, sh_tasks, args.workers, "A5-ShiftBranches", logger)
        return u_rows, []

    unsh_rows, _ = _execute_formal_settings(list(BASE_SETTINGS))

    # Compute restoration F_rest(2 s) using standard 400-ms trailing spike-count window (V2.1 Sec. 4 A5)
    def _compute_restoration_for_settings(settings_list: list[tuple[float, float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        unsh_dir = out_dir / "unshifted_8s"
        br_dir = out_dir / "shift_branches"
        dt_eval = np.array([600.0, 1000.0, 2000.0])
        rest_rows = []
        mech_rows = []
        for lo, lr in settings_list:
            stag = setting_tag(lo, lr)
            skinds = ("activity_shift", "co_shift") if (lo, lr) in CO_SHIFT_SETTINGS else ("activity_shift",)
            for s in FORMAL_SEEDS:
                t0_ms = checkpoint_ms_for_seed(s)
                grid_ms = t0_ms + dt_eval
                with np.load(unsh_dir / stag / f"seed_{s:04d}.npz", allow_pickle=False) as z0:
                    phi0, _ = sliding_spike_pav_on_grid(z0["spike_t_ms"], z0["spike_a_deg"], grid_ms, window_ms=400.0)
                    phi0_150, _ = sliding_spike_pav_on_grid(z0["spike_t_ms"], z0["spike_a_deg"], grid_ms, window_ms=150.0)
                for sk in skinds:
                    fp = br_dir / stag / f"seed_{s:04d}__{sk}__p11p25.npz"
                    fm = br_dir / stag / f"seed_{s:04d}__{sk}__m11p25.npz"
                    with np.load(fp, allow_pickle=False) as zp, np.load(fm, allow_pickle=False) as zm:
                        phip, _ = sliding_spike_pav_on_grid(zp["spike_t_ms"], zp["spike_a_deg"], grid_ms, window_ms=400.0)
                        phim, _ = sliding_spike_pav_on_grid(zm["spike_t_ms"], zm["spike_a_deg"], grid_ms, window_ms=400.0)
                        phip150, _ = sliding_spike_pav_on_grid(zp["spike_t_ms"], zp["spike_a_deg"], grid_ms, window_ms=150.0)
                        phim150, _ = sliding_spike_pav_on_grid(zm["spike_t_ms"], zm["spike_a_deg"], grid_ms, window_ms=150.0)
                        dp_mat = zp["post_shift_diag"]
                        dm_mat = zm["post_shift_diag"]

                    qp = dax_deg(phip, phi0)
                    qm = -dax_deg(phim, phi0)
                    q_bi = 0.5 * (qp + qm)
                    f_bi = 1.0 - q_bi / 11.25
                    f_150 = 1.0 - 0.5 * (dax_deg(phip150, phi0_150) - dax_deg(phim150, phi0_150)) / 11.25
                    rest_rows.append({
                        "lambda_o": lo, "lambda_r": lr, "setting_tag": stag, "shift_kind": sk, "seed": s,
                        "F_0p6s": float(f_bi[0]), "F_1s": float(f_bi[1]), "F_2s": float(f_bi[2]),
                        "F_2s_150ms_aux": float(f_150[2]),
                        "F_2s_pos": float(1.0 - qp[2] / 11.25),
                        "F_2s_neg": float(1.0 - qm[2] / 11.25),
                    })
                    if dp_mat.size > 0 and dm_mat.size > 0:
                        # Columns: dt_ms, phi_s, psi_eff, psi_u, delta_eff, i_far_minus_near, g_far_minus_near
                        de_0_300 = 0.5 * (float(np.nanmean(dp_mat[:, 4])) + float(np.nanmean(dm_mat[:, 4])))
                        ia_0_300 = 0.5 * (float(np.nanmean(dp_mat[:, 5])) + float(np.nanmean(dm_mat[:, 5])))
                        ga_0_300 = 0.5 * (float(np.nanmean(dp_mat[:, 6])) + float(np.nanmean(dm_mat[:, 6])))
                        mech_rows.append({
                            "lambda_o": lo, "lambda_r": lr, "setting_tag": stag, "shift_kind": sk, "seed": s,
                            "delta_eff_0_300ms_deg": de_0_300,
                            "gaba_far_minus_near_pa": ia_0_300,
                            "gaba_far_minus_near_ns": ga_0_300,
                        })
        return pd.DataFrame(rest_rows), pd.DataFrame(mech_rows)

    df_rest_base, df_mech = _compute_restoration_for_settings(list(BASE_SETTINGS))
    df_unsh_base = pd.DataFrame(unsh_rows)

    # Check A3 (0.5, 0.5) nonlinearity trigger (V2.1 Sec. 4 A3)
    f_means = df_unsh_base.groupby("setting_tag")["dominant_frequency_hz"].mean().to_dict()
    F_means = df_rest_base[df_rest_base.shift_kind == "activity_shift"].groupby("setting_tag")["F_2s"].mean().to_dict()
    nl_f = abs(f_means[setting_tag(1.0, 0.5)] - 0.5 * (f_means[setting_tag(1.0, 1.0)] + f_means[setting_tag(1.0, 0.0)])) / max(
        abs(f_means[setting_tag(1.0, 0.0)] - f_means[setting_tag(1.0, 1.0)]), 1e-6
    )
    nl_F = abs(F_means[setting_tag(0.5, 1.0)] - 0.5 * (F_means[setting_tag(1.0, 1.0)] + F_means[setting_tag(0.0, 1.0)])) / max(
        abs(F_means[setting_tag(1.0, 1.0)] - F_means[setting_tag(0.0, 1.0)]), 1e-6
    )
    run_a3 = bool(args.force_a3_center or nl_f > 0.15 or nl_F > 0.15)
    logger.info("[Stage A3 check] Nonlinearity ratios: nl_f=%.3f, nl_F=%.3f -> run (0.5,0.5)=%s", nl_f, nl_F, run_a3)
    active_settings = list(BASE_SETTINGS)
    if run_a3:
        cal_records[(0.50, 0.50)] = calibrate_setting_1d(
            repo_root, cal_dir, 0.50, 0.50, "p_bar", p_target, init_guesses[(0.50, 0.50)], args.workers, logger
        )
        u_a3, _ = _execute_formal_settings([(0.50, 0.50)])
        r_a3, m_a3 = _compute_restoration_for_settings([(0.50, 0.50)])
        df_unsh_base = pd.concat([df_unsh_base, pd.DataFrame(u_a3)], ignore_index=True)
        df_rest_base = pd.concat([df_rest_base, r_a3], ignore_index=True)
        if not m_a3.empty:
            df_mech = pd.concat([df_mech, m_a3], ignore_index=True)
        active_settings.append((0.50, 0.50))

    # 4. D-matched 16-trial frequency controls for (0.5, 1) and (1, 0.5) (V2.1 Sec. 4 A4)
    dm_dir = out_dir / "d_matched_8s"
    dm_tasks = []
    for lo, lr in ((0.50, 1.0), (1.0, 0.50)):
        kd = dmatch_cal[(lo, lr)]["k_frozen"]
        stag = setting_tag(lo, lr)
        for s in FORMAL_SEEDS:
            dm_tasks.append({
                "repo_root": str(repo_root), "regime": "D_matched",
                "lambda_o": lo, "lambda_r": lr, "seed": s, "k": kd,
                "t0_ms": 3000.0, "ckpt_path": None, "record_gj": False, "record_post_diag": False,
                "out_path": str(dm_dir / stag / f"seed_{s:04d}.npz"),
            })
    # Conditional fixed k=1 check at 0.75 neighborhood if |k-1| >= 0.05 (V2.1 Sec. 4 A6 line 222)
    k1_tasks = []
    for lo, lr in ((0.75, 1.0), (1.0, 0.75)):
        if abs(cal_records[(lo, lr)]["k_frozen"] - 1.0) >= 0.05:
            stag = setting_tag(lo, lr)
            for s in FORMAL_SEEDS:
                k1_tasks.append({
                    "repo_root": str(repo_root), "regime": "unrescaled_k1_aux",
                    "lambda_o": lo, "lambda_r": lr, "seed": s, "k": 1.0,
                    "t0_ms": 3000.0, "ckpt_path": None, "record_gj": False, "record_post_diag": False,
                    "out_path": str(out_dir / "k1_aux_8s" / stag / f"seed_{s:04d}.npz"),
                })

    dm_rows = _run_pool(_unshifted_or_freq_worker, dm_tasks, args.workers, "A4-DMatched", logger)
    k1_rows = _run_pool(_unshifted_or_freq_worker, k1_tasks, args.workers, "A6-k1Aux", logger) if k1_tasks else []

    # Save calibration table
    cal_df = pd.DataFrame(
        [{k: v for k, v in rec.items() if k != "history"} for rec in list(cal_records.values()) + list(dmatch_cal.values())]
    )
    cal_df.to_csv(out_dir / "wpA_calibration_summary.csv", index=False)

    # Save trial-level tables
    df_unsh_no_cyc = df_unsh_base.drop(columns=["cycle_summary"])
    df_unsh_no_cyc.to_csv(out_dir / "wpA_frequency_by_trial.csv", index=False)
    df_rest_base.to_csv(out_dir / "wpA_restoration_by_trial.csv", index=False)
    if not df_mech.empty:
        df_mech.to_csv(out_dir / "wpA_post_shift_mechanisms_by_trial.csv", index=False)

    # Aggregate cycle waveform summaries
    cyc_rows = []
    cyc_curves_by_tag: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for stag, g in df_unsh_base.groupby("setting_tag"):
        cs = [c for c in g["cycle_summary"].tolist() if isinstance(c, dict) and "mean_gj_curve" in c]
        if not cs:
            continue
        ph = np.asarray(cs[0]["phase_grid"], dtype=float)
        mat = np.stack([np.asarray(c["mean_gj_curve"], dtype=float) for c in cs], axis=0)
        cyc_curves_by_tag[stag] = (ph, np.mean(mat, axis=0))
        for key_m in ("mean_period_ms", "gj_peak_time_ms", "gj_peak_phase", "gj_early_phase_0_0p3_mean", "gj_early_abs_0_45ms_mean", "gj_modulation_depth"):
            m, lo_ci, hi_ci = _boot_ci(np.asarray([c[key_m] for c in cs], dtype=float))
            cyc_rows.append({"setting_tag": stag, "metric": key_m, "mean": m, "ci_low": lo_ci, "ci_high": hi_ci, "n_trials": len(cs)})
    pd.DataFrame(cyc_rows).to_csv(out_dir / "wpA_cycle_drive_mechanism_summary.csv", index=False)

    # Aggregate post-shift mechanism summary
    mech_sum_rows = []
    if not df_mech.empty:
        for (stag, sk), g in df_mech.groupby(["setting_tag", "shift_kind"]):
            m_de, lo_de, hi_de = _boot_ci(g["delta_eff_0_300ms_deg"].to_numpy())
            m_ia, lo_ia, hi_ia = _boot_ci(g["gaba_far_minus_near_pa"].to_numpy())
            m_ga, lo_ga, hi_ga = _boot_ci(g["gaba_far_minus_near_ns"].to_numpy())
            mech_sum_rows.append({
                "setting_tag": stag, "shift_kind": sk, "n_trials": len(g),
                "delta_eff_mean": m_de, "delta_eff_ci_low": lo_de, "delta_eff_ci_high": hi_de,
                "gaba_asym_pa_mean": m_ia, "gaba_asym_pa_ci_low": lo_ia, "gaba_asym_pa_ci_high": hi_ia,
                "gaba_asym_ns_mean": m_ga, "gaba_asym_ns_ci_low": lo_ga, "gaba_asym_ns_ci_high": hi_ga,
            })
    df_mech_sum = pd.DataFrame(mech_sum_rows)
    df_mech_sum.to_csv(out_dir / "wpA_post_shift_mechanisms_summary.csv", index=False)

    # Summary per setting
    sum_rows = []
    for lo, lr in active_settings:
        stag = setting_tag(lo, lr)
        gu = df_unsh_base[df_unsh_base.setting_tag == stag]
        gr = df_rest_base[(df_rest_base.setting_tag == stag) & (df_rest_base.shift_kind == "activity_shift")]
        mf, lof, hif = _boot_ci(gu["dominant_frequency_hz"].to_numpy())
        mF, loF, hiF = _boot_ci(gr["F_2s"].to_numpy())
        sum_rows.append({
            "lambda_o": lo, "lambda_r": lr, "setting_tag": stag,
            "k_frozen": cal_records[(lo, lr)]["k_frozen"],
            "cal_rel_error": cal_records[(lo, lr)]["rel_error"],
            "n_trials": len(gu),
            "mean_freq_hz": mf, "freq_ci_low": lof, "freq_ci_high": hif,
            "theta_fraction": float(gu["in_theta_band"].mean()),
            "mean_F_2s": mF, "F_ci_low": loF, "F_ci_high": hiF,
            "mean_drive_D": float(gu["mean_drive_D"].mean()),
            "mean_p_bar": float(gu["p_bar_measured"].mean()),
            "mean_release_u": float(gu["mean_spike_release_u"].mean()),
            "rate_e_hz": float(gu["rate_e_hz"].mean()),
            "rate_i_hz": float(gu["rate_i_hz"].mean()),
            "loc_fail_frac": float(gu["localization_failure"].mean()),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "wpA_setting_summary.csv", index=False)

    # D-matched & k=1 auxiliary summary
    df_dm = pd.DataFrame([ {k: v for k, v in r.items() if k != "cycle_summary"} for r in dm_rows + k1_rows ])
    dm_sum_rows = []
    if not df_dm.empty:
        df_dm.to_csv(out_dir / "wpA_auxiliary_controls_by_trial.csv", index=False)
        full_piv = df_unsh_base[df_unsh_base.setting_tag == setting_tag(1.0, 1.0)].set_index("seed")["dominant_frequency_hz"]
        for (reg, lo, lr), g in df_dm.groupby(["regime", "lambda_o", "lambda_r"]):
            g_idx = g.set_index("seed")
            mf, lof, hif = _boot_ci(g_idx["dominant_frequency_hz"].to_numpy())
            df_diff = (g_idx["dominant_frequency_hz"] - full_piv).dropna().to_numpy()
            md, lod, hid = _boot_ci(df_diff)
            dm_sum_rows.append({
                "regime": reg, "lambda_o": lo, "lambda_r": lr, "k": float(g["k"].iloc[0]),
                "mean_freq_hz": mf, "freq_ci_low": lof, "freq_ci_high": hif,
                "diff_from_full_hz": md, "diff_ci_low": lod, "diff_ci_high": hid,
                "mean_drive_D": float(g["mean_drive_D"].mean()),
                "mean_p_bar": float(g["p_bar_measured"].mean()),
            })
    df_dmatch_sum = pd.DataFrame(dm_sum_rows)
    df_dmatch_sum.to_csv(out_dir / "wpA_auxiliary_controls_summary.csv", index=False)

    # Prespecified contrasts Delta_S_f and Delta_S_F at a = 0.5 (primary) and a = 0.75 (neighborhood)
    piv_freq = df_unsh_base.pivot(index="seed", columns="setting_tag", values="dominant_frequency_hz")
    piv_rest = df_rest_base[df_rest_base.shift_kind == "activity_shift"].pivot(index="seed", columns="setting_tag", values="F_2s")
    contrasts = _paired_sensitivity_bootstrap(piv_freq, piv_rest, 0.50) + _paired_sensitivity_bootstrap(piv_freq, piv_rest, 0.75)
    if run_a3 and setting_tag(0.50, 0.50) in piv_freq.columns:
        # 4-corner interaction check: I = Y(1,1) - Y(1,0.5) - Y(0.5,1) + Y(0.5,0.5)
        for yname, piv_y in [("freq_hz", piv_freq), ("F_2s", piv_rest)]:
            ivec = (
                piv_y[setting_tag(1.0, 1.0)]
                - piv_y[setting_tag(1.0, 0.5)]
                - piv_y[setting_tag(0.5, 1.0)]
                + piv_y[setting_tag(0.5, 0.5)]
            ).to_numpy(float)
            m, lo_i, hi_i = _boot_ci(ivec)
            contrasts.append({
                "level_a": 0.5, "contrast": f"interaction_A3_0p5_0p5_{yname}",
                "point_estimate": m, "ci_low": lo_i, "ci_high": hi_i, "n_trials": len(ivec),
            })
    df_con = pd.DataFrame(contrasts)
    df_con.to_csv(out_dir / "wpA_prespecified_contrasts.csv", index=False)

    figs = _render_wpA_figures(out_dir, df_sum[df_sum.setting_tag != setting_tag(0.50, 0.50)], df_dmatch_sum[df_dmatch_sum.regime == "D_matched"] if not df_dmatch_sum.empty else df_dmatch_sum, cyc_curves_by_tag, df_mech_sum)
    for fp in figs:
        logger.info("Rendered %s", fp.name)

    write_json_atomic(
        {
            "timestamp_utc": utc_now_iso(),
            "gate_a0_four_endpoints_bitwise_pass": True,
            "p_bar_target": p_target,
            "D_target": d_target,
            "a3_center_triggered": run_a3,
            "nonlinearity_ratios": {"nl_f": nl_f, "nl_F": nl_F},
            "prespecified_contrasts": contrasts,
            "setting_summary": sum_rows,
            "auxiliary_controls_summary": dm_sum_rows,
        },
        out_dir / "wpA_summary.json",
    )
    logger.info("Work Package A completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

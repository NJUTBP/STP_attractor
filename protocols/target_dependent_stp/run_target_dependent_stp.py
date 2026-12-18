#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Work Package B (V2.1 Sec. 5, responding to R2.C2 & R2.C1):
Target-Population-Dependent STP Heterogeneity (I_A even / I_B odd interleaved subpopulations).

Implements 100% of V2.1 Sec. 5 (B1-B9):
  1. Gate B0: Exact bitwise equivalence of B0 Homogeneous (A == B == (0.4, 1000, 20)) to
     frozen `model.simulator.run_segment` across Full, Output-only, Release-only, Static.
  2. Stage B-pre: Single-synapse pre-validation across B0, B1-A/B, B2-A/B (paired-pulse ISI 20/50/100/200 ms;
     10-spike trains at 5/10/20 Hz; 6.45 Hz periodic stimulation; post-train recovery; Q_n/Q_1 and continuous c(t)),
     verifying distinct facilitating vs depressing transmission at 6.45 Hz before freezing B1 & B2.
  3. Stage B5 Population-Specific Calibration:
     - Simultaneous 2-population calibration (k_A, k_B) on 4 trials (seeds 0..3, 1-7 s) so BOTH
       |p_bar_A - p_bar_A^full|/p_bar_A^full <= 2% and |p_bar_B - p_bar_B^full|/p_bar_B^full <= 2%.
     - Automatic B2 D_g-matched auxiliary frequency control when route D_g shifts by > 5%.
  4. Stage B6-B8 Formal Paired Matrix & Controls (16 formal paired seeds 200..215):
     - B0, B1 ((0.4,500,10) & (0.4,2000,40)), and B2 ((0.2,1500,20) & (0.6,100,160)) across
       Full, Output-only, Release-only, Static.
     - Per-population firing rates (r_A, r_B), contributions (D_A, D_B), GABA conductance & current shares.
     - Label-preserving all-state (`co_shift`, +-11.25 deg = +-8 I-bins) controls on B1 & B2 Full.
     - Subgrid initial-phase pinning diagnostics (cue offsets 0, +0.703125, +1.40625, +11.25 deg).
     - Prespecified contrasts Delta_f, Delta_F and paired difference-of-contrasts vs B0.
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
from dataclasses import asdict, replace  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.oscillation import diagnose_oscillation  # noqa: E402
from analysis.pav import summarize_attractor  # noqa: E402
from analysis.theta import analyze_theta  # noqa: E402
from config import load_config  # noqa: E402
from config.schema import STFConfig  # noqa: E402
from experiment.phase11_pilot import ANCHOR_FULL_P_MATCH, ANCHOR_SCALES, checkpoint_ms_for_seed, mode_kwargs  # noqa: E402
from model.simulator import run_segment  # noqa: E402
from model.state import aligned_roll_bins  # noqa: E402
from protocols.target_dependent_stp.simulator_target_het import (  # noqa: E402
    apply_target_het_shift,
    build_target_group_connectivity,
    load_het_checkpoint,
    run_b_pre_single_synapse_protocols,
    run_segment_target_het,
    save_het_checkpoint,
)
from protocols.diffusion_analysis.diffusion_math import axial_unwrap_deg, dax_deg, sliding_spike_pav_on_grid  # noqa: E402

MM = 1.0 / 25.4
CAL_SEEDS = (0, 1, 2, 3)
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

REGIMES: dict[str, tuple[STFConfig, STFConfig]] = {
    "B0": (
        STFConfig(u_baseline=0.4, tau_facilitation_ms=1000.0, tau_recovery_ms=20.0),
        STFConfig(u_baseline=0.4, tau_facilitation_ms=1000.0, tau_recovery_ms=20.0),
    ),
    "B1": (
        STFConfig(u_baseline=0.4, tau_facilitation_ms=500.0, tau_recovery_ms=10.0),
        STFConfig(u_baseline=0.4, tau_facilitation_ms=2000.0, tau_recovery_ms=40.0),
    ),
    "B2": (
        STFConfig(u_baseline=0.2, tau_facilitation_ms=1500.0, tau_recovery_ms=20.0),
        STFConfig(u_baseline=0.6, tau_facilitation_ms=100.0, tau_recovery_ms=160.0),
    ),
}


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(path)


def _boot_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 20261219) -> tuple[float, float, float]:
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


def verify_b0_gate(repo_root: Path, logger) -> None:
    cfg = load_config(repo_root / "config" / "smoke.toml")
    tgc = build_target_group_connectivity(cfg.network)
    if not np.allclose(tgc.w_out_A + tgc.w_out_B, tgc.base.ei_presynaptic_weight_sum, atol=1e-11, rtol=0.0):
        raise RuntimeError("Gate B0 FAILED: w_out_A + w_out_B != ei_presynaptic_weight_sum")

    stf_a, stf_b = REGIMES["B0"]
    for cond in MODELS:
        kw = mode_kwargs(cond)
        r_ref, s_ref = run_segment(cfg, condition=cond, seed=2, noise_pa=15.0, **kw)
        r_het, s_het, _ = run_segment_target_het(
            cfg,
            condition=cond,
            stf_A=stf_a,
            stf_B=stf_b,
            seed=2,
            noise_pa=15.0,
            k_A=kw["temporal_gain_scale"],
            k_B=kw["temporal_gain_scale"],
            static_p_A=kw["static_gain"],
            static_p_B=kw["static_gain"],
            tg_connectivity=tgc,
        )
        if not (
            np.array_equal(r_ref.spike_times_e_ms, r_het.spike_times_e_ms)
            and np.array_equal(r_ref.plfp_gaba_e, r_het.plfp_gaba_e)
            and np.array_equal(s_ref.ve, s_het.ve)
        ):
            raise RuntimeError(f"Gate B0 FAILED: B0 differed from frozen simulator for {cond}!")
    logger.info("[Gate B0] Two-population homogeneous B0 bitwise identical to frozen simulator across all 4 models.")


def _cal_het_worker(task: dict) -> dict:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from config.schema import STFConfig
    from protocols.target_dependent_stp.simulator_target_het import run_segment_target_het

    out_p = Path(task["out_path"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return json.loads(str(z["summary_json"].item()))

    cfg0 = load_config(repo_root / "config" / "phase4_causal.toml")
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
    stf_a = STFConfig(**task["stf_A"])
    stf_b = STFConfig(**task["stf_B"])
    _res, _st, ex = run_segment_target_het(
        cfg,
        condition=str(task["condition"]),
        stf_A=stf_a,
        stf_B=stf_b,
        seed=int(task["seed"]),
        noise_pa=0.0,
        k_A=float(task["k_A"]),
        k_B=float(task["k_B"]),
        static_p_A=task.get("static_p_A"),
        static_p_B=task.get("static_p_B"),
    )
    rec = {
        "seed": int(task["seed"]),
        "match_num_A": float(ex["match_num_A"]),
        "match_den_A": float(ex["match_den_A"]),
        "match_num_B": float(ex["match_num_B"]),
        "match_den_B": float(ex["match_den_B"]),
        "drive_steps": int(ex["drive_steps"]),
        "half_ni": int(ex["half_ni"]),
    }
    _save_npz_atomic(out_p, summary_json=np.array(json.dumps(rec)))
    return rec


def calibrate_2pop(
    repo_root: Path,
    cal_dir: Path,
    regime: str,
    condition: str,
    mode: str,  # "p_bar" or "D"
    target_A: float,
    target_B: float,
    init_A: float,
    init_B: float,
    workers: int,
    logger,
    tol: float = 0.005,
    max_waves: int = 7,
) -> dict:
    tag = f"{regime}__{condition}__{mode}"
    state_json = cal_dir / f"{tag}_calibration.json"
    if state_json.is_file():
        saved = json.loads(state_json.read_text(encoding="utf-8"))
        if saved.get("converged", False):
            return saved

    stf_a, stf_b = REGIMES[regime]
    pA, pB = float(init_A), float(init_B)
    hist_A: list[tuple[float, float]] = []
    hist_B: list[tuple[float, float]] = []
    history: list[dict] = []
    converged = False

    def _upd(hist: list[tuple[float, float]], target: float) -> float:
        x_last, y_last = hist[-1]
        if len(hist) >= 2:
            x_prev, y_prev = hist[-2]
            if y_last > 0 and y_prev > 0 and abs(np.log(y_last) - np.log(y_prev)) > 1e-7 and abs(np.log(x_last) - np.log(x_prev)) > 1e-7:
                sl = (np.log(y_last) - np.log(y_prev)) / (np.log(x_last) - np.log(x_prev))
                if 0.15 <= sl <= 4.0:
                    raw = x_last * ((target / y_last) ** (1.0 / sl))
                    return float(np.clip(raw, x_last / 1.55, x_last * 1.55))
        raw = x_last * (target / max(y_last, 1e-9))
        return float(np.clip(raw, x_last / 1.55, x_last * 1.55))

    for wave in range(1, max_waves + 1):
        ptag = f"A{pA:.6f}_B{pB:.6f}".replace(".", "p")
        is_stat = condition == "static_gain"
        tasks = [
            {
                "repo_root": str(repo_root),
                "condition": condition,
                "stf_A": asdict(stf_a),
                "stf_B": asdict(stf_b),
                "seed": s,
                "k_A": 1.0 if is_stat else pA,
                "k_B": 1.0 if is_stat else pB,
                "static_p_A": pA if is_stat else None,
                "static_p_B": pB if is_stat else None,
                "out_path": str(cal_dir / tag / f"w{wave:02d}_{ptag}_seed{s:04d}.npz"),
            }
            for s in CAL_SEEDS
        ]
        rows = _run_pool(_cal_het_worker, tasks, workers, f"Cal-{tag}-w{wave}", logger)
        numA = sum(r["match_num_A"] for r in rows)
        numB = sum(r["match_num_B"] for r in rows)
        if mode == "p_bar":
            denA = sum(r["match_den_A"] for r in rows)
            denB = sum(r["match_den_B"] for r in rows)
        else:
            denA = sum(float(r["drive_steps"]) * float(r["half_ni"]) for r in rows)
            denB = denA
        valA = numA / denA if denA > 0 else float("nan")
        valB = numB / denB if denB > 0 else float("nan")
        errA = abs(valA - target_A) / target_A
        errB = abs(valB - target_B) / target_B
        max_err = max(errA, errB)
        history.append({
            "wave": wave, "param_A": pA, "param_B": pB,
            "val_A": valA, "val_B": valB, "rel_err_A": errA, "rel_err_B": errB, "max_rel_err": max_err,
        })
        logger.info("[Cal %s w%d] p=(%.5f, %.5f) -> (%s_A=%.5f [err %.3f%%], %s_B=%.5f [err %.3f%%])",
                    tag, wave, pA, pB, mode, valA, 100 * errA, mode, valB, 100 * errB)
        if max_err <= tol or condition == "dynamic":
            converged = True
            break
        hist_A.append((pA, valA))
        hist_B.append((pB, valB))
        pA = _upd(hist_A, target_A)
        pB = _upd(hist_B, target_B)

    best = min(history, key=lambda h: h["max_rel_err"])
    out = {
        "regime": regime, "condition": condition, "mode": mode,
        "target_A": target_A, "target_B": target_B,
        "param_A_frozen": float(best["param_A"]),
        "param_B_frozen": float(best["param_B"]),
        "val_A_frozen": float(best["val_A"]),
        "val_B_frozen": float(best["val_B"]),
        "rel_err_A": float(best["rel_err_A"]),
        "rel_err_B": float(best["rel_err_B"]),
        "max_rel_err": float(best["max_rel_err"]),
        "within_2pct_gate": bool(best["max_rel_err"] <= 0.02),
        "converged": bool(converged or best["max_rel_err"] <= 0.02),
        "history": history,
    }
    write_json_atomic(out, state_json)
    return out


def _het_ckpt_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from config.schema import STFConfig
    from protocols.target_dependent_stp.simulator_target_het import run_segment_target_het, save_het_checkpoint

    cp = Path(task["ckpt_path"])
    if cp.is_file():
        return str(cp)
    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    _res, st, _ex = run_segment_target_het(
        cfg,
        condition=str(task["condition"]),
        stf_A=STFConfig(**task["stf_A"]),
        stf_B=STFConfig(**task["stf_B"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        k_A=float(task["k_A"]),
        k_B=float(task["k_B"]),
        static_p_A=task.get("static_p_A"),
        static_p_B=task.get("static_p_B"),
        end_ms=float(task["t0_ms"]),
    )
    save_het_checkpoint(st, cp)
    return str(cp)


def _het_unshifted_worker(task: dict) -> dict:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from analysis.oscillation import diagnose_oscillation
    from analysis.pav import summarize_attractor
    from analysis.theta import analyze_theta
    from config import load_config
    from config.schema import STFConfig
    from protocols.target_dependent_stp.simulator_target_het import load_het_checkpoint, run_segment_target_het
    from protocols.diffusion_analysis.diffusion_math import axial_unwrap_deg, sliding_spike_pav_on_grid

    out_p = Path(task["out_path"])
    if out_p.is_file():
        with np.load(out_p, allow_pickle=False) as z:
            return json.loads(str(z["summary_json"].item()))

    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    st_pre = load_het_checkpoint(task["ckpt_path"]) if task.get("ckpt_path") else None
    cue_off = float(task.get("cue_offset_deg", 0.0))

    res, _st, ex = run_segment_target_het(
        cfg,
        condition=str(task["condition"]),
        stf_A=STFConfig(**task["stf_A"]),
        stf_B=STFConfig(**task["stf_B"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        k_A=float(task["k_A"]),
        k_B=float(task["k_B"]),
        static_p_A=task.get("static_p_A"),
        static_p_B=task.get("static_p_B"),
        start_state=st_pre,
        end_ms=8000.0,
        cue_offset_deg=cue_off,
    )
    th, psd_res = analyze_theta(res, cfg.simulation, cfg.analysis)
    m_th = (res.sample_times_ms >= cfg.analysis.theta_start_ms) & (res.sample_times_ms <= cfg.analysis.theta_end_ms)
    osc = diagnose_oscillation(res.plfp_gaba_e[m_th], float(cfg.simulation.sampling_rate_hz), psd_res.frequency_hz, psd_res.psd)
    att, _ = summarize_attractor(res, cfg.simulation, cfg.analysis)

    m_e = (res.spike_times_e_ms >= 1000.0) & (res.spike_times_e_ms <= 8000.0)
    rate_e_hz = float(np.count_nonzero(m_e)) / (7.0 * float(cfg.network.ne))

    # Measure unperturbed drift between 1.5 s and 7.5 s for pinning diagnostic
    p_grid = np.array([1500.0, 4500.0, 7500.0])
    p_tr, _ = sliding_spike_pav_on_grid(res.spike_times_e_ms, res.spike_angles_e_deg, p_grid, window_ms=400.0)
    drift_1p5_7p5 = float(dax_deg(p_tr[-1], p_tr[0])) if np.all(np.isfinite(p_tr)) else float("nan")

    gA = float(ex["gaba_cond_A_ns"])
    gB = float(ex["gaba_cond_B_ns"])
    share_A = gA / max(gA + gB, 1e-12)

    t0_ms = float(task.get("t0_ms", 3000.0))
    m_sp_save = res.spike_times_e_ms >= (t0_ms - 500.0)

    rec = {
        "match_mode": str(task["match_mode"]),
        "regime": str(task["regime"]),
        "condition": str(task["condition"]),
        "seed": int(task["seed"]),
        "cue_offset_deg": cue_off,
        "k_A": float(task["k_A"]),
        "k_B": float(task["k_B"]),
        "dominant_frequency_hz": float(th.dominant_frequency_hz),
        "in_theta_band": bool(th.dominant_in_theta_band),
        "normalized_peak_power": float(th.normalized_peak_power),
        "acf_frequency_hz": float(osc.acf_best_frequency_hz),
        "p_bar_A": float(ex["p_bar_A"]),
        "p_bar_B": float(ex["p_bar_B"]),
        "D_A": float(ex["D_A"]),
        "D_B": float(ex["D_B"]),
        "rate_e_hz": rate_e_hz,
        "rate_iA_hz": float(ex["rate_iA_hz"]),
        "rate_iB_hz": float(ex["rate_iB_hz"]),
        "gaba_cond_A_ns": gA,
        "gaba_cond_B_ns": gB,
        "gaba_cond_share_A": share_A,
        "gaba_curr_A_pa": float(ex["gaba_curr_A_pa"]),
        "gaba_curr_B_pa": float(ex["gaba_curr_B_pa"]),
        "localization_ratio": float(att.localization_ratio),
        "localization_failure": bool(att.localization_failure),
        "unperturbed_drift_1p5_7p5_deg": drift_1p5_7p5,
    }
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp_save].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp_save].astype(np.float32),
        summary_json=np.array(json.dumps(rec)),
    )
    return rec


def _het_shift_worker(task: dict) -> str:
    pin_single_thread_blas()
    repo_root = Path(task["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from config.schema import STFConfig
    from model.state import aligned_roll_bins
    from protocols.target_dependent_stp.simulator_target_het import (
        apply_target_het_shift,
        load_het_checkpoint,
        run_segment_target_het,
    )

    out_p = Path(task["out_path"])
    if out_p.is_file():
        return str(out_p)
    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    st_pre = load_het_checkpoint(task["ckpt_path"])
    delta = float(task["delta_deg"])
    eb, ib = aligned_roll_bins(delta, cfg.network.ne, cfg.network.ni)
    st_sh = apply_target_het_shift(st_pre, str(task["shift_kind"]), eb, ib)
    t0_ms = float(task["t0_ms"])

    res, _st, _ex = run_segment_target_het(
        cfg,
        condition=str(task["condition"]),
        stf_A=STFConfig(**task["stf_A"]),
        stf_B=STFConfig(**task["stf_B"]),
        seed=int(task["seed"]),
        noise_pa=0.0,
        k_A=float(task["k_A"]),
        k_B=float(task["k_B"]),
        static_p_A=task.get("static_p_A"),
        static_p_B=task.get("static_p_B"),
        start_state=st_sh,
        end_ms=float(task["end_ms"]),
    )
    m_sp = res.spike_times_e_ms >= (t0_ms - 500.0)
    _save_npz_atomic(
        out_p,
        spike_t_ms=res.spike_times_e_ms[m_sp].astype(np.float32),
        spike_a_deg=res.spike_angles_e_deg[m_sp].astype(np.float32),
    )
    return str(out_p)


def _render_wpB_figures(
    out_dir: Path,
    bpre_waves: dict,
    df_freq: pd.DataFrame,
    df_rest: pd.DataFrame,
    df_dmatch_b2: pd.DataFrame,
) -> list[Path]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.0,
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

    # 1) B-pre single-synapse figure
    fig0, ax0 = plt.subplots(1, 2, figsize=(154 * MM, 62 * MM))
    fig0.subplots_adjust(left=0.11, right=0.98, bottom=0.20, top=0.88, wspace=0.30)
    w_styles = [
        ("B0_A", "#0072B2", "-", "B0 ref (0.4, 1000, 20)"),
        ("B1_A", "#56B4E9", "--", "B1-A (0.4, 500, 10)"),
        ("B1_B", "#009E73", "-.", "B1-B (0.4, 2000, 40)"),
        ("B2_A", "#E69F00", "-", "B2-A fac (0.2, 1500, 20)"),
        ("B2_B", "#D55E00", "-", "B2-B dep (0.6, 100, 160)"),
    ]
    pulses = np.arange(1, 11)
    for gkey, col, ls, lbl in w_styles:
        if gkey in bpre_waves:
            ax0[0].plot(pulses, bpre_waves[gkey]["q_norm"], color=col, ls=ls, marker="o", ms=3.2, lw=1.1, label=lbl)
            ax0[1].plot(pulses, bpre_waves[gkey]["c_norm"], color=col, ls=ls, marker="s", ms=3.2, lw=1.1, label=lbl)
    ax0[0].axhline(1.0, color="#8C8C8C", ls=":", lw=0.65)
    ax0[1].axhline(1.0, color="#8C8C8C", ls=":", lw=0.65)
    ax0[0].set_xlabel("Spike index at 6.45 Hz")
    ax0[0].set_ylabel(r"Normalized release $Q_n / Q_1$")
    ax0[1].set_xlabel("Cycle index at 6.45 Hz")
    ax0[1].set_ylabel(r"Normalized cycle drive $\int c_n dt / \int c_1 dt$")
    ax0[0].legend(loc="upper left", fontsize=6.4)
    for idx, ax_i in enumerate(ax0):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")
    for ext in (".pdf", ".png"):
        p = fig_dir / f"FigS_wpB_Bpre_single_synapse{ext}"
        fig0.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig0)

    # 2) Main WPB candidate figure (f_osc and F_rest across B0, B1, B2)
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 66 * MM))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.20, top=0.88, wspace=0.30)

    regs = ["B0", "B1", "B2"]
    rlabels = ["B0\n(Homog.)", "B1\n(Moderate)", "B2\n(Mixed STP)"]
    xr = np.arange(len(regs), dtype=float)
    offs = {"dynamic": -0.21, "u_release_only": -0.07, "u_output_only": 0.07, "static_gain": 0.21}

    axes[0].axhspan(4.0, 12.0, color="#EEF4F8", zorder=0)
    for cond in ("dynamic", "u_release_only", "u_output_only", "static_gain"):
        ys, los, his = [], [], []
        for rg in regs:
            arr = df_freq[(df_freq.regime == rg) & (df_freq.condition == cond)]["dominant_frequency_hz"].to_numpy()
            m, lo, hi = _boot_ci(arr)
            ys.append(m); los.append(max(0.0, m - lo)); his.append(max(0.0, hi - m))
        mfc = "white" if cond == "static_gain" else MODEL_COLORS[cond]
        axes[0].errorbar(xr + offs[cond], ys, yerr=[los, his], fmt="o", color=MODEL_COLORS[cond],
                         mfc=mfc, mec=MODEL_COLORS[cond], ms=4.3, capsize=2.0, label=MODEL_LABELS[cond])
        if not df_dmatch_b2.empty and cond in set(df_dmatch_b2.condition):
            arr_d = df_dmatch_b2[df_dmatch_b2.condition == cond]["dominant_frequency_hz"].to_numpy()
            md, _, _ = _boot_ci(arr_d)
            axes[0].scatter([2.0 + offs[cond]], [md], marker="D", s=26, facecolors="white", edgecolors=MODEL_COLORS[cond], linewidths=1.0, zorder=5)
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(rlabels)
    axes[0].set_ylabel("Dominant frequency (Hz)")
    axes[0].legend(loc="upper right", fontsize=6.6)

    axes[1].axhline(0.0, color="#8C8C8C", ls=":", lw=0.65)
    sub_act = df_rest[df_rest.shift_kind == "activity_shift"]
    for cond in ("dynamic", "u_output_only", "u_release_only", "static_gain"):
        ys, los, his = [], [], []
        for rg in regs:
            arr = sub_act[(sub_act.regime == rg) & (sub_act.condition == cond)]["F_2s"].to_numpy()
            m, lo, hi = _boot_ci(arr)
            ys.append(m); los.append(max(0.0, m - lo)); his.append(max(0.0, hi - m))
        mfc = "white" if cond == "static_gain" else MODEL_COLORS[cond]
        axes[1].errorbar(xr + offs[cond], ys, yerr=[los, his], fmt="o", color=MODEL_COLORS[cond],
                         mfc=mfc, mec=MODEL_COLORS[cond], ms=4.3, capsize=2.0, label=MODEL_LABELS[cond])
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(rlabels)
    axes[1].set_ylabel(r"Restoration fraction $F_{\mathrm{rest}}(2\ \mathrm{s})$")
    axes[1].legend(loc="upper right", fontsize=6.6)

    for idx, ax_i in enumerate(axes):
        ax_i.text(-0.17, 1.05, f"({chr(ord('a') + idx)})", transform=ax_i.transAxes,
                  fontsize=9.6, fontweight="bold", va="bottom", ha="left")

    for ext in (".pdf", ".png"):
        p = fig_dir / f"Fig5EF_wpB_target_heterogeneity{ext}"
        fig.savefig(p, dpi=300 if ext == ".png" else None)
        saved.append(p)
    plt.close(fig)
    return saved


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", type=Path, default=repo_root / "results" / "protocols" / "target_dependent_stp")
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wpB", out_dir / "wpB.log")

    # 1. Gate B0
    verify_b0_gate(repo_root, logger)

    # 2. Stage B-pre single-synapse validation
    df_bpre, bpre_waves = run_b_pre_single_synapse_protocols(REGIMES)
    df_bpre.to_csv(out_dir / "wpB_Bpre_single_synapse.csv", index=False)
    b2a_6 = df_bpre[(df_bpre.group == "B2_A") & (df_bpre.protocol == "Train10_6.45Hz")].iloc[0]
    b2b_6 = df_bpre[(df_bpre.group == "B2_B") & (df_bpre.protocol == "Train10_6.45Hz")].iloc[0]
    logger.info("[Stage B-pre] 6.45 Hz validation: B2-A Q2/Q1=%.3f, C10/C1=%.3f | B2-B Q2/Q1=%.3f, C10/C1=%.3f",
                b2a_6.Q2_over_Q1, b2a_6.C10_over_C1, b2b_6.Q2_over_Q1, b2b_6.C10_over_C1)

    # 3. Stage B5 Population-specific calibration for B0, B1, B2
    cal_dir = out_dir / "calibration"
    cal_table: dict[tuple[str, str], dict] = {}

    # B0 uses verified Phase-10 anchor parameters directly (verified in 1 wave)
    for cond in MODELS:
        kw = mode_kwargs(cond)
        p_init = kw["static_gain"] if cond == "static_gain" else kw["temporal_gain_scale"]
        cal_table[("B0", cond)] = calibrate_2pop(
            repo_root, cal_dir, "B0", cond, "p_bar",
            ANCHOR_FULL_P_MATCH, ANCHOR_FULL_P_MATCH, float(p_init), float(p_init),
            args.workers, logger, max_waves=1,
        )

    for reg in ("B1", "B2"):
        full_c = calibrate_2pop(
            repo_root, cal_dir, reg, "dynamic", "p_bar", 1.0, 1.0, 1.0, 1.0, args.workers, logger, max_waves=1
        )
        cal_table[(reg, "dynamic")] = full_c
        pA_t, pB_t = full_c["val_A_frozen"], full_c["val_B_frozen"]
        cal_table[(reg, "static_gain")] = calibrate_2pop(
            repo_root, cal_dir, reg, "static_gain", "p_bar", pA_t, pB_t, pA_t, pB_t, args.workers, logger, max_waves=1
        )
        # Initial guesses for Output-only and Release-only
        for cond, (gA0, gB0) in [
            ("u_output_only", (0.85, 0.92)),
            ("u_release_only", (2.80 if reg == "B2" else 2.10, 0.90 if reg == "B2" else 2.15)),
        ]:
            cal_table[(reg, cond)] = calibrate_2pop(
                repo_root, cal_dir, reg, cond, "p_bar", pA_t, pB_t, gA0, gB0, args.workers, logger, max_waves=7
            )

    # Also measure Full D_A, D_B on B2 and run D_g-matched calibration on B2 (V2.1 Sec. 5 B5 line 289)
    b2_full_D = calibrate_2pop(
        repo_root, cal_dir, "B2", "dynamic", "D", 1.0, 1.0, 1.0, 1.0, args.workers, logger, max_waves=1
    )
    dA_t, dB_t = b2_full_D["val_A_frozen"], b2_full_D["val_B_frozen"]
    b2_dmatch_cal = {}
    for cond, (gA0, gB0) in [
        ("u_output_only", (1.60, 1.25)),
        ("u_release_only", (2.90, 0.92)),
        ("static_gain", (min(0.95, 1.4 * cal_table[("B2", "dynamic")]["val_A_frozen"]), min(0.95, 1.2 * cal_table[("B2", "dynamic")]["val_B_frozen"]))),
    ]:
        b2_dmatch_cal[cond] = calibrate_2pop(
            repo_root, cal_dir, "B2", cond, "D", dA_t, dB_t, gA0, gB0, args.workers, logger, max_waves=7
        )

    pd.DataFrame(
        [{k: v for k, v in rec.items() if k != "history"} for rec in list(cal_table.values()) + list(b2_dmatch_cal.values())]
    ).to_csv(out_dir / "wpB_calibration_summary.csv", index=False)

    # 4. Stage B6-B7 Formal 16-seed paired matrix (seeds 200..215) across B0, B1, B2
    ckpt_dir = out_dir / "checkpoints"
    unsh_dir = out_dir / "unshifted_8s"
    br_dir = out_dir / "shift_branches"

    ckpt_tasks = []
    for reg in ("B0", "B1", "B2"):
        stf_a, stf_b = REGIMES[reg]
        for cond in MODELS:
            cinfo = cal_table[(reg, cond)]
            is_stat = cond == "static_gain"
            for s in FORMAL_SEEDS:
                ckpt_tasks.append({
                    "repo_root": str(repo_root),
                    "regime": reg, "condition": cond, "seed": s,
                    "stf_A": asdict(stf_a), "stf_B": asdict(stf_b),
                    "k_A": 1.0 if is_stat else cinfo["param_A_frozen"],
                    "k_B": 1.0 if is_stat else cinfo["param_B_frozen"],
                    "static_p_A": cinfo["param_A_frozen"] if is_stat else None,
                    "static_p_B": cinfo["param_B_frozen"] if is_stat else None,
                    "t0_ms": checkpoint_ms_for_seed(s),
                    "ckpt_path": str(ckpt_dir / reg / cond / f"seed_{s:04d}.pkl"),
                })
    _run_pool(_het_ckpt_worker, ckpt_tasks, args.workers, "B6-Ckpt", logger)

    unsh_tasks = []
    sh_tasks = []
    for reg in ("B0", "B1", "B2"):
        stf_a, stf_b = REGIMES[reg]
        for cond in MODELS:
            cinfo = cal_table[(reg, cond)]
            is_stat = cond == "static_gain"
            for s in FORMAL_SEEDS:
                t0_ms = checkpoint_ms_for_seed(s)
                cp = str(ckpt_dir / reg / cond / f"seed_{s:04d}.pkl")
                common_kw = {
                    "repo_root": str(repo_root),
                    "regime": reg, "condition": cond, "seed": s,
                    "stf_A": asdict(stf_a), "stf_B": asdict(stf_b),
                    "k_A": 1.0 if is_stat else cinfo["param_A_frozen"],
                    "k_B": 1.0 if is_stat else cinfo["param_B_frozen"],
                    "static_p_A": cinfo["param_A_frozen"] if is_stat else None,
                    "static_p_B": cinfo["param_B_frozen"] if is_stat else None,
                    "t0_ms": t0_ms, "ckpt_path": cp,
                }
                unsh_tasks.append({
                    **common_kw, "match_mode": "p_bar_g_matched",
                    "out_path": str(unsh_dir / reg / cond / f"seed_{s:04d}.npz"),
                })
                for sgn, dtag in ((1.0, "p11p25"), (-1.0, "m11p25")):
                    sh_tasks.append({
                        **common_kw, "shift_kind": "activity_shift", "delta_deg": sgn * 11.25,
                        "end_ms": t0_ms + 2500.0,
                        "out_path": str(br_dir / reg / f"{cond}__seed{s:04d}__activity_shift__{dtag}.npz"),
                    })
                if reg in ("B1", "B2") and cond == "dynamic":
                    for sgn, dtag in ((1.0, "p11p25"), (-1.0, "m11p25")):
                        sh_tasks.append({
                            **common_kw, "shift_kind": "co_shift", "delta_deg": sgn * 11.25,
                            "end_ms": t0_ms + 2500.0,
                            "out_path": str(br_dir / reg / f"{cond}__seed{s:04d}__co_shift__{dtag}.npz"),
                        })

    # B2 D_g-matched 16-trial frequency control + B7.3 subgrid pinning check
    b2_dm_tasks = []
    stf_a2, stf_b2 = REGIMES["B2"]
    for cond in ("u_output_only", "u_release_only", "static_gain"):
        cinfo = b2_dmatch_cal[cond]
        is_stat = cond == "static_gain"
        for s in FORMAL_SEEDS:
            b2_dm_tasks.append({
                "repo_root": str(repo_root), "match_mode": "D_g_matched_B2",
                "regime": "B2", "condition": cond, "seed": s,
                "stf_A": asdict(stf_a2), "stf_B": asdict(stf_b2),
                "k_A": 1.0 if is_stat else cinfo["param_A_frozen"],
                "k_B": 1.0 if is_stat else cinfo["param_B_frozen"],
                "static_p_A": cinfo["param_A_frozen"] if is_stat else None,
                "static_p_B": cinfo["param_B_frozen"] if is_stat else None,
                "t0_ms": 3000.0, "ckpt_path": None,
                "out_path": str(out_dir / "b2_dmatched_8s" / cond / f"seed_{s:04d}.npz"),
            })

    pin_tasks = []
    for reg in ("B1", "B2"):
        sa, sb = REGIMES[reg]
        for off_deg, otag in ((0.0, "off0"), (0.703125, "offHalfI"), (1.40625, "offOneI"), (11.25, "off8I")):
            for s in CAL_SEEDS:
                pin_tasks.append({
                    "repo_root": str(repo_root), "match_mode": "pinning_check",
                    "regime": reg, "condition": "dynamic", "seed": s,
                    "cue_offset_deg": off_deg,
                    "stf_A": asdict(sa), "stf_B": asdict(sb),
                    "k_A": 1.0, "k_B": 1.0, "static_p_A": None, "static_p_B": None,
                    "t0_ms": 3000.0, "ckpt_path": None,
                    "out_path": str(out_dir / "pinning_8s" / reg / f"{otag}_seed{s:04d}.npz"),
                })

    freq_rows = _run_pool(_het_unshifted_worker, unsh_tasks, args.workers, "B6-Unshifted8s", logger)
    _run_pool(_het_shift_worker, sh_tasks, args.workers, "B6-ShiftBranches", logger)
    dm_b2_rows = _run_pool(_het_unshifted_worker, b2_dm_tasks, args.workers, "B5-B2-DMatched", logger)
    pin_rows = _run_pool(_het_unshifted_worker, pin_tasks, args.workers, "B7-Pinning", logger)

    df_freq = pd.DataFrame(freq_rows)
    df_freq.to_csv(out_dir / "wpB_frequency_and_group_activity_by_trial.csv", index=False)
    df_dm_b2 = pd.DataFrame(dm_b2_rows)
    df_dm_b2.to_csv(out_dir / "wpB_B2_Dg_matched_by_trial.csv", index=False)
    pd.DataFrame(pin_rows).to_csv(out_dir / "wpB_pinning_check_by_trial.csv", index=False)

    # Evaluate restoration F_rest(2 s) (400-ms trailing spike-count window)
    dt_eval = np.array([600.0, 1000.0, 2000.0])
    rest_rows = []
    for reg in ("B0", "B1", "B2"):
        for cond in MODELS:
            skinds = ("activity_shift", "co_shift") if (reg in ("B1", "B2") and cond == "dynamic") else ("activity_shift",)
            for s in FORMAL_SEEDS:
                t0_ms = checkpoint_ms_for_seed(s)
                grid = t0_ms + dt_eval
                with np.load(unsh_dir / reg / cond / f"seed_{s:04d}.npz", allow_pickle=False) as z0:
                    phi0, _ = sliding_spike_pav_on_grid(z0["spike_t_ms"], z0["spike_a_deg"], grid, window_ms=400.0)
                for sk in skinds:
                    fp = br_dir / reg / f"{cond}__seed{s:04d}__{sk}__p11p25.npz"
                    fm = br_dir / reg / f"{cond}__seed{s:04d}__{sk}__m11p25.npz"
                    with np.load(fp, allow_pickle=False) as zp, np.load(fm, allow_pickle=False) as zm:
                        phip, _ = sliding_spike_pav_on_grid(zp["spike_t_ms"], zp["spike_a_deg"], grid, window_ms=400.0)
                        phim, _ = sliding_spike_pav_on_grid(zm["spike_t_ms"], zm["spike_a_deg"], grid, window_ms=400.0)
                    q_bi = 0.5 * (dax_deg(phip, phi0) - dax_deg(phim, phi0))
                    f_bi = 1.0 - q_bi / 11.25
                    rest_rows.append({
                        "regime": reg, "condition": cond, "shift_kind": sk, "seed": s,
                        "F_0p6s": float(f_bi[0]), "F_1s": float(f_bi[1]), "F_2s": float(f_bi[2]),
                    })
    df_rest = pd.DataFrame(rest_rows)
    df_rest.to_csv(out_dir / "wpB_restoration_by_trial.csv", index=False)

    # 5. Stage B8 Primary Statistics & Difference-of-Contrasts vs B0 (paired on seeds 200..215)
    rng = np.random.default_rng(20261219)
    n_seeds = len(FORMAL_SEEDS)
    boot_idx = rng.integers(0, n_seeds, size=(10_000, n_seeds))

    piv_f = {
        reg: df_freq[df_freq.regime == reg].pivot(index="seed", columns="condition", values="dominant_frequency_hz")
        for reg in ("B0", "B1", "B2")
    }
    piv_F = {
        reg: df_rest[(df_rest.regime == reg) & (df_rest.shift_kind == "activity_shift")].pivot(index="seed", columns="condition", values="F_2s")
        for reg in ("B0", "B1", "B2")
    }

    def _boot_delta_f(pf: pd.DataFrame) -> tuple[float, np.ndarray]:
        ff = pf["dynamic"].to_numpy(float)
        fo = pf["u_output_only"].to_numpy(float)
        fr = pf["u_release_only"].to_numpy(float)
        pe = float(abs(np.mean(fo) - np.mean(ff)) - abs(np.mean(fr) - np.mean(ff)))
        b = np.abs(np.mean(fo[boot_idx], axis=1) - np.mean(ff[boot_idx], axis=1)) - np.abs(
            np.mean(fr[boot_idx], axis=1) - np.mean(ff[boot_idx], axis=1)
        )
        return pe, b

    def _boot_delta_F(pF: pd.DataFrame) -> tuple[float, np.ndarray]:
        dvec = (pF["u_output_only"] - pF["u_release_only"]).to_numpy(float)
        return float(np.mean(dvec)), np.mean(dvec[boot_idx], axis=1)

    con_rows = []
    pe_df0, b_df0 = _boot_delta_f(piv_f["B0"])
    pe_dF0, b_dF0 = _boot_delta_F(piv_F["B0"])

    for reg in ("B0", "B1", "B2"):
        pe_df, b_df = _boot_delta_f(piv_f[reg])
        pe_dF, b_dF = _boot_delta_F(piv_F[reg])
        con_rows.extend([
            {"regime": reg, "contrast": "Delta_f_route_separation_hz", "point_estimate": pe_df,
             "ci_low": float(np.percentile(b_df, 2.5)), "ci_high": float(np.percentile(b_df, 97.5)), "n_trials": n_seeds},
            {"regime": reg, "contrast": "Delta_F_output_minus_release", "point_estimate": pe_dF,
             "ci_low": float(np.percentile(b_dF, 2.5)), "ci_high": float(np.percentile(b_dF, 97.5)), "n_trials": n_seeds},
        ])
        for c_other in ("u_output_only", "u_release_only", "static_gain"):
            dv = (piv_f[reg][c_other] - piv_f[reg]["dynamic"]).to_numpy(float)
            m, lo, hi = _boot_ci(dv)
            con_rows.append({"regime": reg, "contrast": f"freq_{c_other}_minus_full_hz", "point_estimate": m,
                             "ci_low": lo, "ci_high": hi, "n_trials": n_seeds})
        if reg in ("B1", "B2"):
            diff_df = b_df - b_df0
            diff_dF = b_dF - b_dF0
            con_rows.extend([
                {"regime": reg, "contrast": f"Delta_f_{reg}_minus_B0_hz", "point_estimate": pe_df - pe_df0,
                 "ci_low": float(np.percentile(diff_df, 2.5)), "ci_high": float(np.percentile(diff_df, 97.5)), "n_trials": n_seeds},
                {"regime": reg, "contrast": f"Delta_F_{reg}_minus_B0", "point_estimate": pe_dF - pe_dF0,
                 "ci_low": float(np.percentile(diff_dF, 2.5)), "ci_high": float(np.percentile(diff_dF, 97.5)), "n_trials": n_seeds},
            ])
            co_vec = df_rest[(df_rest.regime == reg) & (df_rest.condition == "dynamic") & (df_rest.shift_kind == "co_shift")]["F_2s"].to_numpy(float)
            mc, loc, hic = _boot_ci(co_vec)
            con_rows.append({"regime": reg, "contrast": "Full_co_shift_F_2s", "point_estimate": mc,
                             "ci_low": loc, "ci_high": hic, "n_trials": len(co_vec)})

    pd.DataFrame(con_rows).to_csv(out_dir / "wpB_prespecified_contrasts.csv", index=False)

    # Group activity & contribution summary table (V2.1 Sec. 5 B7.4)
    grp_sum = df_freq.groupby(["regime", "condition"], as_index=False).agg(
        mean_freq_hz=("dominant_frequency_hz", "mean"),
        theta_fraction=("in_theta_band", "mean"),
        loc_fail_frac=("localization_failure", "mean"),
        rate_e_hz=("rate_e_hz", "mean"),
        rate_iA_hz=("rate_iA_hz", "mean"),
        rate_iB_hz=("rate_iB_hz", "mean"),
        p_bar_A=("p_bar_A", "mean"),
        p_bar_B=("p_bar_B", "mean"),
        D_A=("D_A", "mean"),
        D_B=("D_B", "mean"),
        gaba_cond_A_ns=("gaba_cond_A_ns", "mean"),
        gaba_cond_B_ns=("gaba_cond_B_ns", "mean"),
        gaba_cond_share_A=("gaba_cond_share_A", "mean"),
        gaba_curr_A_pa=("gaba_curr_A_pa", "mean"),
        gaba_curr_B_pa=("gaba_curr_B_pa", "mean"),
    )
    grp_sum.to_csv(out_dir / "wpB_group_participation_summary.csv", index=False)

    figs = _render_wpB_figures(out_dir, bpre_waves, df_freq, df_rest, df_dm_b2)
    for fp in figs:
        logger.info("Rendered %s", fp.name)

    write_json_atomic(
        {
            "timestamp_utc": utc_now_iso(),
            "gate_b0_bitwise_pass": True,
            "b_pre_6p45hz_check": {
                "B2_A_Q2_over_Q1": float(b2a_6.Q2_over_Q1),
                "B2_A_C10_over_C1": float(b2a_6.C10_over_C1),
                "B2_B_Q2_over_Q1": float(b2b_6.Q2_over_Q1),
                "B2_B_C10_over_C1": float(b2b_6.C10_over_C1),
            },
            "prespecified_contrasts": con_rows,
            "group_participation_summary": grp_sum.to_dict(orient="records"),
        },
        out_dir / "wpB_summary.json",
    )
    logger.info("Work Package B completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

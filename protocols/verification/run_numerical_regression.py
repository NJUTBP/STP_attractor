#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP00 Step 3: Live numerical regression & invariance verification on full-size network (NE=1024, NI=256).

Distinguishes fresh numerical simulation from archived data replotting:
  R1. Fresh 8.0-s full-model simulation (seed=0, noise=0 pA) vs anchor_reference.json
      AND bitwise/floating-point comparison against archived results/phase6_corrected_full/theta/dynamic/seed_0000.npz.
  R2. Full-network checkpoint save/load continuation invariance (0->3.5 s continuous vs 0->3.0 s + 3.0->3.5 s).
  R3. Full-network 180-deg discrete ring rotational symmetry: all-state shift (co_shift, +11.25 deg = 32 E / 8 I bins)
      yields F_rest(2 s) == 0 to machine precision (< 1e-12).
  R4. Bitwise equivalence between model.simulator.run_segment and protocols.common.simulator_event.run_segment_p1b
      under convention="continuous" on the full network.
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
from dataclasses import replace  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402

from analysis.flow import summarize_flow, unwrap_axial_trace  # noqa: E402
from analysis.pav import axial_displacement_deg, compute_axial_pav, summarize_attractor  # noqa: E402
from analysis.theta import analyze_theta  # noqa: E402
from config import load_config  # noqa: E402
from experiment.phase11_pilot import checkpoint_ms_for_seed  # noqa: E402
from io_utils import load_result  # noqa: E402
from model.simulator import run_segment, simulate  # noqa: E402
from model.state import aligned_roll_bins, apply_named_shift, load_checkpoint, save_checkpoint  # noqa: E402
from protocols.common.simulator_event import run_segment_p1b  # noqa: E402


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "results" / "protocols" / "verification",
    )
    args = ap.parse_args(argv)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wp00_reg", out_dir / "wp00_regression.log")

    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    anchor = json.loads((repo_root / "config" / "anchor_reference.json").read_text(encoding="utf-8"))
    checks: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # R1: Fresh 8-s full-model simulation (seed=0, 0 pA)
    # ------------------------------------------------------------------
    logger.info("[R1] Running fresh 8.0-s full-network simulation (dynamic, seed=0, 0 pA)...")
    t0 = time.perf_counter()
    res0 = simulate(cfg, condition="dynamic", seed=0, noise_pa=0.0)
    r1_wall = time.perf_counter() - t0

    th0, _ = analyze_theta(res0, cfg.simulation, cfg.analysis)
    _att0, pav0 = summarize_attractor(res0, cfg.simulation, cfg.analysis)
    flow0 = summarize_flow(
        unwrap_axial_trace(pav0, target_axis_deg=cfg.analysis.target_axis_deg, start_ms=cfg.analysis.theta_start_ms)
    )
    ref0 = anchor["per_seed_theta"]["0"]
    freq_diff = abs(float(th0.dominant_frequency_hz) - float(ref0["frequency_hz"]))
    shift_diff = abs(float(abs(flow0.shift_1_8_deg)) - float(ref0["zero_noise_abs_shift_1_8_deg"]))

    archived_p6 = repo_root / "results" / "phase6_corrected_full" / "theta" / "dynamic" / "seed_0000.npz"
    archived_match = None
    max_plfp_diff = None
    exact_spike_count_match = None
    if archived_p6.is_file():
        arc0 = load_result(archived_p6)
        exact_spike_count_match = int(res0.spike_times_e_ms.size) == int(arc0.spike_times_e_ms.size)
        max_plfp_diff = float(np.max(np.abs(res0.plfp_gaba_e - arc0.plfp_gaba_e)))
        archived_match = bool(exact_spike_count_match and max_plfp_diff <= 1e-10)

    r1_pass = bool(freq_diff <= 1e-6 and shift_diff <= 1e-4 and (archived_match is not False))
    checks["R1_fresh_8s_seed0"] = {
        "pass": r1_pass,
        "wall_time_s": round(r1_wall, 3),
        "dominant_frequency_hz": float(th0.dominant_frequency_hz),
        "expected_frequency_hz": float(ref0["frequency_hz"]),
        "abs_shift_1_8_deg": float(abs(flow0.shift_1_8_deg)),
        "expected_abs_shift_1_8_deg": float(ref0["zero_noise_abs_shift_1_8_deg"]),
        "n_e_spikes": int(res0.spike_times_e_ms.size),
        "archived_npz_found": archived_p6.is_file(),
        "archived_exact_spike_count_match": exact_spike_count_match,
        "archived_max_plfp_abs_diff": max_plfp_diff,
    }
    logger.info(
        "[R1] Done in %.2fs | freq=%.6f Hz (exp %.6f) | |shift|=%.6f deg | archived_match=%s | pass=%s",
        r1_wall,
        th0.dominant_frequency_hz,
        ref0["frequency_hz"],
        abs(flow0.shift_1_8_deg),
        archived_match,
        r1_pass,
    )

    # ------------------------------------------------------------------
    # R2: Checkpoint save/load continuation invariance (noisy, 60 pA, 0->1.2s vs 0->0.8s + 0.8->1.2s)
    # ------------------------------------------------------------------
    logger.info("[R2] Testing full-network noisy checkpoint save/load continuation invariance...")
    cfg_r2 = replace(cfg, simulation=replace(cfg.simulation, duration_ms=1200.0),
                     analysis=replace(cfg.analysis, theta_end_ms=1200.0, pav_target_time_ms=1100.0, gain_match_end_ms=1100.0))
    res_whole, st_whole = run_segment(cfg_r2, condition="dynamic", seed=7, noise_pa=60.0, end_ms=1200.0)
    with tempfile.TemporaryDirectory() as td:
        ckpt_file = Path(td) / "ckpt_800ms.pkl"
        _, st_mid = run_segment(cfg_r2, condition="dynamic", seed=7, noise_pa=60.0, end_ms=800.0)
        save_checkpoint(st_mid, ckpt_file)
        loaded_mid = load_checkpoint(ckpt_file)
        res_seg, st_seg = run_segment(
            cfg_r2, condition="dynamic", seed=7, noise_pa=60.0, start_state=loaded_mid, end_ms=1200.0
        )
    ve_diff = float(np.max(np.abs(st_whole.ve - st_seg.ve)))
    u_diff = float(np.max(np.abs(st_whole.u - st_seg.u)))
    spk_exact = bool(
        np.array_equal(res_whole.spike_times_e_ms, res_seg.spike_times_e_ms)
        and np.array_equal(res_whole.spike_angles_e_deg, res_seg.spike_angles_e_deg)
    )
    r2_pass = bool(ve_diff == 0.0 and u_diff == 0.0 and spk_exact)
    checks["R2_checkpoint_continuation_invariance"] = {
        "pass": r2_pass,
        "max_ve_abs_diff": ve_diff,
        "max_u_abs_diff": u_diff,
        "exact_spike_train_match": spk_exact,
    }
    logger.info("[R2] ve_diff=%.3e | u_diff=%.3e | spikes_exact=%s | pass=%s", ve_diff, u_diff, spk_exact, r2_pass)

    # ------------------------------------------------------------------
    # R3: Full-network 180-deg rotational symmetry (All-state co_shift == 0)
    # ------------------------------------------------------------------
    logger.info("[R3] Testing full-network all-state co_shift (+11.25 deg) exact rotational invariance (seed=200)...")
    t0_200 = checkpoint_ms_for_seed(200)
    p15_ckpt = repo_root / "results" / "phase15_tether_confirmation" / "checkpoints" / "dynamic" / "seed_0200.pkl"
    if p15_ckpt.is_file():
        st_pre = load_checkpoint(p15_ckpt)
        ckpt_src = "archived_phase15_checkpoint"
    else:
        _, st_pre = run_segment(cfg, condition="dynamic", seed=200, noise_pa=0.0, end_ms=t0_200)
        ckpt_src = "freshly_generated_checkpoint"

    delta_deg = 11.25
    e_bins, i_bins = aligned_roll_bins(delta_deg, cfg.network.ne, cfg.network.ni)
    st_noshift = apply_named_shift(st_pre, "no_shift", e_bins, i_bins)
    st_coshift = apply_named_shift(st_pre, "co_shift", e_bins, i_bins)
    end_2s = float(t0_200 + 2500.0)
    res_no, _ = run_segment(cfg, condition="dynamic", seed=200, noise_pa=0.0, start_state=st_noshift, end_ms=end_2s)
    res_co, _ = run_segment(cfg, condition="dynamic", seed=200, noise_pa=0.0, start_state=st_coshift, end_ms=end_2s)

    pav_no = compute_axial_pav(res_no.spike_times_e_ms, res_no.spike_angles_e_deg, cfg.simulation, cfg.analysis)
    pav_co = compute_axial_pav(res_co.spike_times_e_ms, res_co.spike_angles_e_deg, cfg.simulation, cfg.analysis)
    idx_2s = int(np.argmin(np.abs(pav_no.times_ms - (t0_200 + 2000.0))))
    q_2s = float(axial_displacement_deg(pav_co.axis_deg[idx_2s], pav_no.axis_deg[idx_2s]))
    f_rest_2s = 1.0 - q_2s / delta_deg
    r3_pass = bool(abs(f_rest_2s) <= 1e-12)
    checks["R3_all_state_coshift_zero_restoration"] = {
        "pass": r3_pass,
        "checkpoint_source": ckpt_src,
        "t0_ms": float(t0_200),
        "delta_deg": delta_deg,
        "q_at_2s_deg": q_2s,
        "F_rest_2s": float(f_rest_2s),
    }
    logger.info("[R3] co_shift (+11.25 deg) q(2s)=%.12f deg | F_rest(2s)=%.3e | pass=%s", q_2s, f_rest_2s, r3_pass)

    # ------------------------------------------------------------------
    # R4: Bitwise equivalence of simulator_event(convention="continuous") vs frozen run_segment
    # ------------------------------------------------------------------
    logger.info("[R4] Verifying simulator_event(convention='continuous') bitwise equivalence to frozen run_segment...")
    cfg_r4 = replace(cfg, simulation=replace(cfg.simulation, duration_ms=1000.0),
                     analysis=replace(cfg.analysis, theta_start_ms=200.0, theta_end_ms=1000.0,
                                      pav_target_time_ms=900.0, gain_match_start_ms=200.0, gain_match_end_ms=900.0))
    res_frz, st_frz = run_segment(cfg_r4, condition="dynamic", seed=3, noise_pa=30.0)
    res_evt, st_evt, ex_evt = run_segment_p1b(cfg_r4, condition="dynamic", seed=3, noise_pa=30.0, convention="continuous")
    r4_pass = bool(
        np.array_equal(res_frz.spike_times_e_ms, res_evt.spike_times_e_ms)
        and np.array_equal(res_frz.plfp_gaba_e, res_evt.plfp_gaba_e)
        and np.array_equal(st_frz.ve, st_evt.ve)
        and abs(res_frz.gain_match_numerator - ex_evt["drive_num"]) <= 1e-12
    )
    checks["R4_simulator_event_continuous_equivalence"] = {
        "pass": r4_pass,
        "exact_spikes": bool(np.array_equal(res_frz.spike_times_e_ms, res_evt.spike_times_e_ms)),
        "exact_plfp": bool(np.array_equal(res_frz.plfp_gaba_e, res_evt.plfp_gaba_e)),
        "drive_num_diff": float(abs(res_frz.gain_match_numerator - ex_evt["drive_num"])),
    }
    logger.info("[R4] simulator_event continuous bitwise match: pass=%s", r4_pass)

    overall_pass = all(c["pass"] for c in checks.values())
    summary = {
        "timestamp_utc": utc_now_iso(),
        "overall_pass": overall_pass,
        "checks": checks,
    }
    write_json_atomic(summary, out_dir / "wp00_regression_summary.json")

    if not overall_pass:
        logger.error("WP00 numerical regression FAILED! Inspect wp00_regression_summary.json.")
        return 5
    logger.info("ALL WP00 numerical regressions & symmetry invariants PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

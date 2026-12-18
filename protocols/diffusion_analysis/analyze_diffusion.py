#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Work Package C (V2.1 Sec. 5.4): Complete finite-time bump diffusion & paired statistical analysis.

Reads existing raw local simulations WITHOUT launching new simulations:
  1. Primary dataset: results/phase16/module_C/branches/*.npz
     (16 independent trial seeds 200..215 x 2 paired OU noise draws x {30, 60} pA x {dynamic, static_gain}, 10.0 s)
  2. Cross-dataset bridge: results/phase13_attractor_confirmation/combos/tf_1000_tr_20/
     (16 independent trial seeds 100..115 x {0, 30, 60, 90} pA x {dynamic, static_gain}, 8.0 s, SI Fig. S9)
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
from collections import defaultdict  # noqa: E402
import json  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.p0_msd import relative_trace_on_grid  # noqa: E402
from analysis.pav import compute_axial_pav, summarize_attractor  # noqa: E402
from config import load_config  # noqa: E402
from io_utils import load_result  # noqa: E402
from phase16.reduced_model import drive_offset, efficacy  # noqa: E402
from protocols.diffusion_analysis.diffusion_math import (  # noqa: E402
    aggregate_hierarchical_curves,
    axial_center_and_resultant,
    axial_unwrap_deg,
    compute_time_lag_msd,
    dax_deg,
    fit_linear_diffusion,
    paired_cluster_bootstrap_diffusion,
    sliding_spike_pav_on_grid,
)

FIT_WINDOWS_MODC = [
    ("primary_2_8s", (2.0, 8.0)),
    ("sens_1_6s", (1.0, 6.0)),
    ("sens_3_8s", (3.0, 8.0)),
    ("legacy_4_8s", (4.0, 8.0)),
    ("full_2_10s", (2.0, 10.0)),
    ("early_0p1_0p5s", (0.1, 0.5)),
]


def _decode_meta(meta_arr) -> dict:
    if hasattr(meta_arr, "ndim") and meta_arr.ndim == 0:
        return json.loads(str(meta_arr.item()))
    return json.loads(str(meta_arr))


def analyze_module_c(
    phase16_root: Path,
    cfg,
    out_dir: Path,
    n_boot: int,
    logger,
) -> dict:
    branch_dir = phase16_root / "module_C" / "branches"
    npz_files = sorted(branch_dir.glob("*.npz")) if branch_dir.is_dir() else []
    if not npz_files:
        raise FileNotFoundError(f"No Module-C .npz files found in {branch_dir}")

    logger.info("Loading %d raw Module-C branch trajectories from %s...", len(npz_files), branch_dir)
    u_base = float(cfg.stf.u_baseline)

    branch_qc_rows: list[dict] = []
    # Nested containers: (condition, noise, readout) -> seed -> dict[draw -> 1D array]
    draws_map: dict[tuple[str, float, str], dict[int, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    lag_map: dict[tuple[str, float], dict[int, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    rel_eff_map: dict[float, dict[int, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    rel_u_map: dict[float, dict[int, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))

    common_t_s: np.ndarray | None = None
    common_pav_t_s: np.ndarray | None = None
    common_tau_s: np.ndarray | None = None

    for fp in npz_files:
        with np.load(fp, allow_pickle=False) as d:
            meta = _decode_meta(d["meta"])
            cond = str(meta["condition"])
            noise = float(meta["noise"])
            seed = int(meta["seed"])
            draw = int(meta["draw"])
            t0_ms = float(meta["t0_ms"])

            theta_e = d["theta_e"].astype(float)
            snap_t_ms = d["snap_t"].astype(float)
            t_s = snap_t_ms / 1000.0
            snap_s = d["snap_s"].astype(float)
            spike_t_ms = d["spike_t"].astype(float)
            spike_a_deg = d["spike_a"].astype(float)

            phi_s, res_s = axial_center_and_resultant(snap_s, theta_e)
            delta_phi_s = axial_unwrap_deg(phi_s, zero_origin=True)

            # Secondary readout: 400-ms sliding-window spike PAV evaluated from 0.40 s to 10.00 s every 20 ms
            pav_mask = snap_t_ms >= 400.0 - 1e-6
            pav_grid_ms = snap_t_ms[pav_mask]
            pav_axis, pav_len = sliding_spike_pav_on_grid(spike_t_ms, spike_a_deg, pav_grid_ms, window_ms=400.0)
            # Interpolate any isolated empty window if needed (should not happen in localized runs)
            if np.any(~np.isfinite(pav_axis)) and np.any(np.isfinite(pav_axis)):
                ok = np.isfinite(pav_axis)
                # unwrap known points first, then interpolate
                unw_ok = axial_unwrap_deg(pav_axis[ok], zero_origin=True)
                delta_phi_pav = np.interp(pav_grid_ms, pav_grid_ms[ok], unw_ok)
            else:
                delta_phi_pav = axial_unwrap_deg(pav_axis, zero_origin=True)

            # Localization health checks
            ref_s = float(np.nanmedian(res_s[(t_s >= 0.2) & (t_s <= 1.5)]))
            late_s = float(np.nanmedian(res_s[(t_s >= 7.5) & (t_s <= 10.0)]))
            ratio_s = late_s / ref_s if (np.isfinite(ref_s) and ref_s > 0) else float("nan")

            pav_t_s = pav_grid_ms / 1000.0
            ref_p = float(np.nanmedian(pav_len[(pav_t_s >= 0.5) & (pav_t_s <= 2.0)]))
            late_p = float(np.nanmedian(pav_len[(pav_t_s >= 7.5) & (pav_t_s <= 10.0)]))
            ratio_p = late_p / ref_p if (np.isfinite(ref_p) and ref_p > 0) else float("nan")
            loc_fail = bool((not np.isfinite(ratio_s)) or ratio_s < 0.5 or (not np.isfinite(ratio_p)) or ratio_p < 0.5)

            # Time-lag MSD on stationary post-transient portion t >= 1.0 s (dt = 0.02 s, lags up to 5.0 s)
            stat_mask = t_s >= 1.0 - 1e-9
            dt_s = float(np.median(np.diff(t_s)))
            tau_s, lag_msd = compute_time_lag_msd(delta_phi_s[stat_mask], dt_s, max_lag_s=5.0)

            if common_t_s is None:
                common_t_s = t_s
                common_pav_t_s = pav_t_s
                common_tau_s = tau_s
            else:
                if len(t_s) != len(common_t_s) or not np.allclose(t_s, common_t_s, atol=1e-6):
                    raise RuntimeError(f"Inconsistent snap_t grid in {fp.name}")

            draws_map[(cond, noise, "snap_s")][seed][draw] = delta_phi_s
            draws_map[(cond, noise, "spike_pav_400ms")][seed][draw] = delta_phi_pav
            lag_map[(cond, noise)][seed][draw] = lag_msd

            if "snap_u" in d.files and cond == "dynamic":
                snap_u = d["snap_u"].astype(float)
                snap_r = d["snap_R"].astype(float)
                k_scale = float(meta["scale_kwargs"]["temporal_gain_scale"])
                psi_u, _ = axial_center_and_resultant(np.maximum(snap_u - u_base, 0.0), theta_e)
                off_drive, _ = drive_offset(snap_s, efficacy(snap_u, snap_r, cond, u_base, k_scale), theta_e)
                delta_eff = -np.asarray(off_drive, dtype=float)
                delta_u = dax_deg(phi_s, psi_u)
                rel_eff_map[noise][seed][draw] = delta_eff
                rel_u_map[noise][seed][draw] = delta_u

            branch_qc_rows.append({
                "file": fp.name,
                "condition": cond,
                "noise_pa": noise,
                "seed": seed,
                "draw": draw,
                "t0_ms": t0_ms,
                "duration_s": float(t_s[-1]),
                "n_snapshots": int(t_s.size),
                "n_e_spikes": int(spike_t_ms.size),
                "snap_s_resultant_ref": ref_s,
                "snap_s_resultant_late": late_s,
                "snap_s_localization_ratio": ratio_s,
                "snap_s_resultant_p05": float(np.nanpercentile(res_s, 5.0)),
                "pav400_resultant_ref": ref_p,
                "pav400_resultant_late": late_p,
                "pav400_localization_ratio": ratio_p,
                "localization_failure": loc_fail,
                "endpoint_displacement_10s_deg": float(delta_phi_s[-1]),
                "max_abs_displacement_deg": float(np.max(np.abs(delta_phi_s))),
            })

    assert common_t_s is not None and common_pav_t_s is not None and common_tau_s is not None
    df_qc = pd.DataFrame(branch_qc_rows).sort_values(["condition", "noise_pa", "seed", "draw"])
    df_qc.to_csv(out_dir / "wpC_moduleC_branch_qc.csv", index=False)

    n_fail = int(df_qc["localization_failure"].sum())
    logger.info("Module-C QC complete: %d branches | localization failures = %d", len(df_qc), n_fail)

    # Convert seed->draw dicts to seed->2D arrays
    def _to_seed_arrays(d_seed_draw: dict[int, dict[int, np.ndarray]]) -> dict[int, np.ndarray]:
        out = {}
        for s in sorted(d_seed_draw):
            draws = [d_seed_draw[s][dr] for dr in sorted(d_seed_draw[s])]
            out[s] = np.stack(draws, axis=0)
        return out

    # 1. Time-resolved ensemble curves (uncentered MSD, mean drift, centered V(t), relative Var(delta_eff), Var(delta_u))
    curve_rows: list[dict] = []
    for cond in ("dynamic", "static_gain"):
        for noise in (30.0, 60.0):
            s_arr = _to_seed_arrays(draws_map[(cond, noise, "snap_s")])
            agg = aggregate_hierarchical_curves(s_arr)
            per_seed_msd = agg["per_seed_msd_deg2"]
            sem_msd = np.std(per_seed_msd, axis=0, ddof=1) / np.sqrt(per_seed_msd.shape[0])

            var_deff = np.full(common_t_s.shape, np.nan)
            var_du = np.full(common_t_s.shape, np.nan)
            if cond == "dynamic" and noise in rel_eff_map:
                deff_runs = np.concatenate(list(_to_seed_arrays(rel_eff_map[noise]).values()), axis=0)
                du_runs = np.concatenate(list(_to_seed_arrays(rel_u_map[noise]).values()), axis=0)
                var_deff = np.var(deff_runs, axis=0)
                var_du = np.var(du_runs, axis=0)

            for i, ts in enumerate(common_t_s):
                curve_rows.append({
                    "condition": cond,
                    "noise_pa": noise,
                    "t_s": float(ts),
                    "mean_drift_deg": float(agg["mean_drift_deg"][i]),
                    "msd_uncentered_deg2": float(agg["msd_uncentered_deg2"][i]),
                    "msd_uncentered_sem_deg2": float(sem_msd[i]),
                    "var_centered_deg2": float(agg["var_centered_deg2"][i]),
                    "var_sample_unbiased_deg2": float(agg["var_sample_unbiased_deg2"][i]),
                    "var_delta_eff_deg2": float(var_deff[i]),
                    "var_delta_u_deg2": float(var_du[i]),
                })
    pd.DataFrame(curve_rows).to_csv(out_dir / "wpC_moduleC_time_curves.csv", index=False)

    # 2. Time-lag MSD curves
    lag_rows: list[dict] = []
    lag_seed_arrays: dict[tuple[str, float], dict[int, np.ndarray]] = {}
    for cond in ("dynamic", "static_gain"):
        for noise in (30.0, 60.0):
            l_arr = _to_seed_arrays(lag_map[(cond, noise)])
            lag_seed_arrays[(cond, noise)] = l_arr
            seed_means = np.stack([np.mean(v, axis=0) for v in l_arr.values()], axis=0)
            mean_lag = np.mean(seed_means, axis=0)
            sem_lag = np.std(seed_means, axis=0, ddof=1) / np.sqrt(seed_means.shape[0])
            for i, tau in enumerate(common_tau_s):
                lag_rows.append({
                    "condition": cond,
                    "noise_pa": noise,
                    "tau_s": float(tau),
                    "lag_msd_mean_deg2": float(mean_lag[i]),
                    "lag_msd_sem_deg2": float(sem_lag[i]),
                })
    pd.DataFrame(lag_rows).to_csv(out_dir / "wpC_moduleC_lag_msd_curves.csv", index=False)

    # 3. Multi-window paired cluster bootstrap (uncentered MSD, centered V(t), and spike_pav_400ms readout)
    fit_summary_rows: list[dict] = []
    raw_boot_cache: dict[tuple[str, float, str], dict] = {}

    for noise in (30.0, 60.0):
        for w_label, w_bounds in FIT_WINDOWS_MODC:
            for curve_key in ("msd_uncentered_deg2", "var_centered_deg2"):
                res_b = paired_cluster_bootstrap_diffusion(
                    _to_seed_arrays(draws_map[("dynamic", noise, "snap_s")]),
                    _to_seed_arrays(draws_map[("static_gain", noise, "snap_s")]),
                    common_t_s,
                    w_bounds,
                    curve_key=curve_key,
                    n_boot=n_boot,
                    rng_seed=20261216,
                )
                raw_boot_cache[(w_label, noise, curve_key)] = res_b["_raw_boot"]
                for metric_name in ("D_full", "D_static", "Delta_D_static_minus_full", "Ratio_D_full_over_static"):
                    m = res_b[metric_name]
                    fit_summary_rows.append({
                        "readout": "snap_s_20ms",
                        "estimator": curve_key,
                        "window_label": w_label,
                        "window_start_s": w_bounds[0],
                        "window_end_s": w_bounds[1],
                        "noise_pa": noise,
                        "metric": metric_name,
                        "point_estimate": m["point_estimate"],
                        "ci_low": m["ci_low"],
                        "ci_high": m["ci_high"],
                        "boot_median": m["boot_median"],
                        "boot_se": m["boot_se"],
                        "prob_gt_zero": m["prob_gt_zero"],
                        "r2": m.get("r2", np.nan),
                        "intercept_deg2": m.get("intercept_deg2", np.nan),
                        "n_seed_clusters": m["n_seed_clusters"],
                    })

        # Secondary readout sensitivity check on primary 2-8 s window (400-ms spike PAV)
        res_pav = paired_cluster_bootstrap_diffusion(
            _to_seed_arrays(draws_map[("dynamic", noise, "spike_pav_400ms")]),
            _to_seed_arrays(draws_map[("static_gain", noise, "spike_pav_400ms")]),
            common_pav_t_s,
            (2.0, 8.0),
            curve_key="msd_uncentered_deg2",
            n_boot=n_boot,
            rng_seed=20261216,
        )
        for metric_name in ("D_full", "D_static", "Delta_D_static_minus_full", "Ratio_D_full_over_static"):
            m = res_pav[metric_name]
            fit_summary_rows.append({
                "readout": "spike_pav_400ms",
                "estimator": "msd_uncentered_deg2",
                "window_label": "primary_2_8s",
                "window_start_s": 2.0,
                "window_end_s": 8.0,
                "noise_pa": noise,
                "metric": metric_name,
                "point_estimate": m["point_estimate"],
                "ci_low": m["ci_low"],
                "ci_high": m["ci_high"],
                "boot_median": m["boot_median"],
                "boot_se": m["boot_se"],
                "prob_gt_zero": m["prob_gt_zero"],
                "r2": m.get("r2", np.nan),
                "intercept_deg2": m.get("intercept_deg2", np.nan),
                "n_seed_clusters": m["n_seed_clusters"],
            })

        # Time-lag MSD paired bootstrap (short lag 0.04-0.30 s vs long lag 1.50-4.00 s)
        f_lag_mat = np.stack([np.mean(v, axis=0) for v in lag_seed_arrays[("dynamic", noise)].values()], axis=0)
        s_lag_mat = np.stack([np.mean(v, axis=0) for v in lag_seed_arrays[("static_gain", noise)].values()], axis=0)
        rng = np.random.default_rng(20261217)
        n_s = f_lag_mat.shape[0]
        ix_mat = rng.integers(0, n_s, size=(n_boot, n_s))
        for lag_label, lag_win in [("lag_short_0p04_0p30s", (0.04, 0.30)), ("lag_long_1p5_4p0s", (1.50, 4.00))]:
            ff0 = fit_linear_diffusion(common_tau_s, np.mean(f_lag_mat, axis=0), lag_win)
            fs0 = fit_linear_diffusion(common_tau_s, np.mean(s_lag_mat, axis=0), lag_win)
            mask_tau = (common_tau_s >= lag_win[0] - 1e-9) & (common_tau_s <= lag_win[1] + 1e-9)
            tc = common_tau_s[mask_tau] - np.mean(common_tau_s[mask_tau])
            denom = float(np.dot(tc, tc))
            bf = np.array([0.5 * float(np.dot(np.mean(f_lag_mat[ix][:, mask_tau], axis=0), tc)) / denom for ix in ix_mat])
            bs = np.array([0.5 * float(np.dot(np.mean(s_lag_mat[ix][:, mask_tau], axis=0), tc)) / denom for ix in ix_mat])
            bd = bs - bf
            for mname, pt, arr, r2v in [
                ("D_full", ff0.d_eff_deg2_per_s, bf, ff0.r2),
                ("D_static", fs0.d_eff_deg2_per_s, bs, fs0.r2),
                ("Delta_D_static_minus_full", fs0.d_eff_deg2_per_s - ff0.d_eff_deg2_per_s, bd, np.nan),
            ]:
                fit_summary_rows.append({
                    "readout": "time_lag_msd_post1s",
                    "estimator": "lag_msd_deg2",
                    "window_label": lag_label,
                    "window_start_s": lag_win[0],
                    "window_end_s": lag_win[1],
                    "noise_pa": noise,
                    "metric": mname,
                    "point_estimate": float(pt),
                    "ci_low": float(np.percentile(arr, 2.5)),
                    "ci_high": float(np.percentile(arr, 97.5)),
                    "boot_median": float(np.median(arr)),
                    "boot_se": float(np.std(arr, ddof=1)),
                    "prob_gt_zero": float(np.mean(arr > 0.0)),
                    "r2": float(r2v) if np.isfinite(r2v) else np.nan,
                    "intercept_deg2": np.nan,
                    "n_seed_clusters": n_s,
                })

    # Noise interaction on primary_2_8s: (Delta_D_60 - Delta_D_30) and D_60 / D_30
    b30 = raw_boot_cache[("primary_2_8s", 30.0, "msd_uncentered_deg2")]
    b60 = raw_boot_cache[("primary_2_8s", 60.0, "msd_uncentered_deg2")]
    dd_diff_boot = b60["delta_d"] - b30["delta_d"]

    df_fits = pd.DataFrame(fit_summary_rows)
    df_fits.to_csv(out_dir / "wpC_moduleC_diffusion_fits_and_contrasts.csv", index=False)

    # Per-seed individual D_eff (2-8 s) table for paired inspection
    seed_rows: list[dict] = []
    f_seeds = _to_seed_arrays(draws_map[("dynamic", 30.0, "snap_s")])
    for noise in (30.0, 60.0):
        fa = _to_seed_arrays(draws_map[("dynamic", noise, "snap_s")])
        sa = _to_seed_arrays(draws_map[("static_gain", noise, "snap_s")])
        for s in sorted(fa):
            f_curve = np.mean(fa[s] ** 2, axis=0)
            s_curve = np.mean(sa[s] ** 2, axis=0)
            df_s = fit_linear_diffusion(common_t_s, f_curve, (2.0, 8.0)).d_eff_deg2_per_s
            ds_s = fit_linear_diffusion(common_t_s, s_curve, (2.0, 8.0)).d_eff_deg2_per_s
            fl_curve = np.mean(lag_seed_arrays[("dynamic", noise)][s], axis=0)
            sl_curve = np.mean(lag_seed_arrays[("static_gain", noise)][s], axis=0)
            dfl_s = fit_linear_diffusion(common_tau_s, fl_curve, (1.5, 4.0)).d_eff_deg2_per_s
            dsl_s = fit_linear_diffusion(common_tau_s, sl_curve, (1.5, 4.0)).d_eff_deg2_per_s
            seed_rows.append({
                "noise_pa": noise,
                "seed": s,
                "D_full_2_8s": df_s,
                "D_static_2_8s": ds_s,
                "Delta_D_2_8s": ds_s - df_s,
                "D_full_lag_1p5_4s": dfl_s,
                "D_static_lag_1p5_4s": dsl_s,
                "Delta_D_lag_1p5_4s": dsl_s - dfl_s,
            })
    pd.DataFrame(seed_rows).to_csv(out_dir / "wpC_moduleC_per_seed_diffusion.csv", index=False)

    p30_row = df_fits[(df_fits.readout == "snap_s_20ms") & (df_fits.estimator == "msd_uncentered_deg2")
                      & (df_fits.window_label == "primary_2_8s") & (df_fits.noise_pa == 30.0)].set_index("metric")
    p60_row = df_fits[(df_fits.readout == "snap_s_20ms") & (df_fits.estimator == "msd_uncentered_deg2")
                      & (df_fits.window_label == "primary_2_8s") & (df_fits.noise_pa == 60.0)].set_index("metric")
    dd_pt = float(p60_row.loc["Delta_D_static_minus_full", "point_estimate"] - p30_row.loc["Delta_D_static_minus_full", "point_estimate"])

    return {
        "n_branches": len(df_qc),
        "n_seeds": len(f_seeds),
        "localization_failures": n_fail,
        "primary_2_8s_30pA": p30_row[["point_estimate", "ci_low", "ci_high", "r2"]].to_dict(orient="index"),
        "primary_2_8s_60pA": p60_row[["point_estimate", "ci_low", "ci_high", "r2"]].to_dict(orient="index"),
        "interaction_DeltaD60_minus_DeltaD30": {
            "point_estimate": dd_pt,
            "ci_low": float(np.percentile(dd_diff_boot, 2.5)),
            "ci_high": float(np.percentile(dd_diff_boot, 97.5)),
        },
    }


def analyze_phase13_bridge(
    phase13_root: Path,
    cfg,
    out_dir: Path,
    n_boot: int,
    logger,
) -> dict:
    """Cross-check Phase-13 anchor confirmation set (seeds 100..115, noise 0/30/60/90 pA, 8.0 s, SI Fig. S9)."""
    anchor_dir = phase13_root / "combos" / "tf_1000_tr_20"
    if not anchor_dir.is_dir():
        logger.info("Phase-13 raw folder %s not present; skipping raw Phase-13 bridge.", anchor_dir)
        return {"available": False, "reason": f"missing {anchor_dir}"}

    # Discover condition folder names for Full and Static in Phase 13
    n0_dir = anchor_dir / "noise_000"
    if not n0_dir.is_dir():
        return {"available": False, "reason": f"missing {n0_dir}"}
    sub_conds = sorted([p.name for p in n0_dir.iterdir() if p.is_dir()])
    static_name = "dynamic_static" if "dynamic_static" in sub_conds else ("static_gain" if "static_gain" in sub_conds else None)
    if "dynamic" not in sub_conds or static_name is None:
        return {"available": False, "reason": f"expected dynamic + static folder in {sub_conds}"}

    logger.info("Cross-auditing Phase-13 noise-robustness set (%s vs %s across 0/30/60/90 pA)...", "dynamic", static_name)
    refs: dict[tuple[str, int], object] = {}
    for cname in ("dynamic", static_name):
        for fp in sorted((n0_dir / cname).glob("seed_*.npz")):
            r = load_result(fp)
            refs[(cname, int(r.seed))] = compute_axial_pav(r.spike_times_e_ms, r.spike_angles_e_deg, cfg.simulation, cfg.analysis)

    p13_fit_rows: list[dict] = []
    p13_curve_rows: list[dict] = []
    step_ms = float(cfg.analysis.pav_step_ms)

    for noise_tag, noise_pa in [("noise_030", 30.0), ("noise_060", 60.0), ("noise_090", 90.0)]:
        ndir = anchor_dir / noise_tag
        if not ndir.is_dir():
            continue
        cond_draws: dict[str, dict[int, np.ndarray]] = {"dynamic": {}, static_name: {}}
        loc_fail_counts = {"dynamic": 0, static_name: 0}
        elapsed_s_grid: np.ndarray | None = None

        for cname in ("dynamic", static_name):
            for fp in sorted((ndir / cname).glob("seed_*.npz")):
                r = load_result(fp)
                att, pav = summarize_attractor(r, cfg.simulation, cfg.analysis)
                if att.localization_failure:
                    loc_fail_counts[cname] += 1
                rt = relative_trace_on_grid(pav, refs[(cname, int(r.seed))], start_ms=1000.0, end_ms=7000.0, step_ms=step_ms)
                elapsed_s_grid = rt.elapsed_ms / 1000.0
                cond_draws[cname][int(r.seed)] = rt.relative_from_origin_deg[None, :]

        if elapsed_s_grid is None:
            continue

        for cname, label in [("dynamic", "full"), (static_name, "static")]:
            agg = aggregate_hierarchical_curves(cond_draws[cname])
            sem = np.std(agg["per_seed_msd_deg2"], axis=0, ddof=1) / np.sqrt(len(cond_draws[cname]))
            for i, ts in enumerate(elapsed_s_grid):
                p13_curve_rows.append({
                    "condition": label,
                    "noise_pa": noise_pa,
                    "elapsed_from_1s_s": float(ts),
                    "msd_uncentered_deg2": float(agg["msd_uncentered_deg2"][i]),
                    "msd_sem_deg2": float(sem[i]),
                    "var_centered_deg2": float(agg["var_centered_deg2"][i]),
                })

        for w_label, w_bounds in [("p13_2_6s_elapsed", (2.0, 6.0)), ("p13_3p5_6s_elapsed", (3.5, 6.0)), ("p13_0p5_2s_elapsed", (0.5, 2.0))]:
            res_b = paired_cluster_bootstrap_diffusion(
                cond_draws["dynamic"],
                cond_draws[static_name],
                elapsed_s_grid,
                w_bounds,
                curve_key="msd_uncentered_deg2",
                n_boot=n_boot,
                rng_seed=20261218,
            )
            for mname in ("D_full", "D_static", "Delta_D_static_minus_full", "Ratio_D_full_over_static"):
                m = res_b[mname]
                p13_fit_rows.append({
                    "window_label": w_label,
                    "window_start_s": w_bounds[0],
                    "window_end_s": w_bounds[1],
                    "noise_pa": noise_pa,
                    "metric": mname,
                    "point_estimate": m["point_estimate"],
                    "ci_low": m["ci_low"],
                    "ci_high": m["ci_high"],
                    "prob_gt_zero": m["prob_gt_zero"],
                    "r2": m.get("r2", np.nan),
                    "full_loc_failures": loc_fail_counts["dynamic"],
                    "static_loc_failures": loc_fail_counts[static_name],
                    "n_seed_clusters": m["n_seed_clusters"],
                })

    pd.DataFrame(p13_curve_rows).to_csv(out_dir / "wpC_phase13_bridge_curves.csv", index=False)
    pd.DataFrame(p13_fit_rows).to_csv(out_dir / "wpC_phase13_bridge_fits.csv", index=False)
    return {"available": True, "static_folder_used": static_name, "n_fit_rows": len(p13_fit_rows)}


def _write_diagnostic_markdown(out_dir: Path, modc_info: dict, p13_info: dict) -> None:
    df_fits = pd.read_csv(out_dir / "wpC_moduleC_diffusion_fits_and_contrasts.csv")
    lines = [
        "# 工作包 C（有限时间扩散分析与统计严谨性核验）本地实测诊断摘要",
        "",
        f"- **生成时间（UTC）**：`{utc_now_iso()}`",
        f"- **主数据集（`phase16/module_C`）分支数**：`{modc_info['n_branches']}`（独立 trial 种子数：`{modc_info['n_seeds']}`）",
        f"- **局域化失败分支数**：`{modc_info['localization_failures']}`",
        f"- **跨数据集桥接（`phase13` 0–90 pA，对应 Fig. S9）是否已联动分析**：`{p13_info.get('available', False)}`",
        "",
        "## 1. 主窗口（`2–8 s`，20-ms `snap_s` 读出）有效扩散系数 $D_{\\mathrm{eff}}$ 与 16-Trial 配对 Bootstrap 95% CI",
        "",
        "| 估计量 | 噪声 (pA) | 指标 | 点估计 | 95% CI 下界 | 95% CI 上界 | $P(>0)$ | 线性度 $R^2$ |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    sub = df_fits[(df_fits.readout == "snap_s_20ms") & (df_fits.window_label == "primary_2_8s")]
    for _, r in sub.iterrows():
        r2_str = f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "—"
        lines.append(
            f"| `{r['estimator']}` | {r['noise_pa']:.0f} | `{r['metric']}` | "
            f"{r['point_estimate']:.3f} | {r['ci_low']:.3f} | {r['ci_high']:.3f} | "
            f"{r['prob_gt_zero']:.3f} | {r2_str} |"
        )

    lines.extend([
        "",
        "## 2. 时间滞后均方位移 $\\overline{\\delta^2(\\tau)}$（稳态段 $t \\ge 1\\ \\mathrm{s}$）短滞后 vs 长滞后有效扩散系数",
        "",
        "| 滞后窗口 | 噪声 (pA) | 指标 | 点估计 | 95% CI 下界 | 95% CI 上界 | 线性度 $R^2$ |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ])
    sub_lag = df_fits[df_fits.readout == "time_lag_msd_post1s"]
    for _, r in sub_lag.iterrows():
        r2_str = f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "—"
        lines.append(
            f"| `{r['window_label']}` | {r['noise_pa']:.0f} | `{r['metric']}` | "
            f"{r['point_estimate']:.3f} | {r['ci_low']:.3f} | {r['ci_high']:.3f} | {r2_str} |"
        )

    if p13_info.get("available") and (out_dir / "wpC_phase13_bridge_fits.csv").is_file():
        df_p13 = pd.read_csv(out_dir / "wpC_phase13_bridge_fits.csv")
        lines.extend([
            "",
            "## 3. 跨数据集桥接（`phase13_attractor_confirmation`, `seeds 100..115`, `30/60/90 pA`，相对零噪声轨迹 `2–6 s` elapsed）",
            "",
            "| 窗口 | 噪声 (pA) | 指标 | 点估计 | 95% CI 下界 | 95% CI 上界 | Full/Static 失局域数 |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ])
        for _, r in df_p13[df_p13.window_label == "p13_2_6s_elapsed"].iterrows():
            lines.append(
                f"| `{r['window_label']}` | {r['noise_pa']:.0f} | `{r['metric']}` | "
                f"{r['point_estimate']:.3f} | {r['ci_low']:.3f} | {r['ci_high']:.3f} | "
                f"{int(r['full_loc_failures'])}/{int(r['static_loc_failures'])} |"
            )

    # Diagnostic summary is stored in wpC_summary.json


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=repo_root / "config" / "phase4_causal.toml")
    ap.add_argument("--phase16-root", type=Path, default=repo_root / "results" / "phase16")
    ap.add_argument("--phase13-root", type=Path, default=repo_root / "results" / "phase13_attractor_confirmation")
    ap.add_argument("--output-dir", type=Path, default=repo_root / "results" / "protocols" / "diffusion_analysis")
    ap.add_argument("--bootstrap-repeats", type=int, default=10_000)
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wpC_analyze", out_dir / "wpC_analysis.log")

    cfg = load_config(args.config)
    modc_info = analyze_module_c(args.phase16_root.resolve(), cfg, out_dir, int(args.bootstrap_repeats), logger)
    p13_info = analyze_phase13_bridge(args.phase13_root.resolve(), cfg, out_dir, int(args.bootstrap_repeats), logger)
    _write_diagnostic_markdown(out_dir, modc_info, p13_info)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "bootstrap_repeats": int(args.bootstrap_repeats),
        "module_C": modc_info,
        "phase13_bridge": p13_info,
    }
    write_json_atomic(summary, out_dir / "wpC_summary.json")
    logger.info("Work Package C statistical analysis completed cleanly. Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

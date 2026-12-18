# -*- coding: utf-8 -*-
"""Pure mathematical & statistical functions for axial ring diffusion (V2.1 Work Package C).

All angular quantities are in axial degrees on a 180-deg-periodic ring (two symmetric bumps 180 deg apart).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LinearDiffusionFit:
    window_start_s: float
    window_end_s: float
    slope_deg2_per_s: float
    d_eff_deg2_per_s: float
    intercept_deg2: float
    r2: float
    n_points: int


def dax_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Shortest signed axial difference a - b in [-90, 90) degrees."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 90.0) % 180.0 - 90.0


def axial_center_and_resultant(weights: np.ndarray, theta_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Doubled-angle axial centroid in [0, 180) deg and normalized resultant length in [0, 1]."""
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    theta = np.asarray(theta_deg, dtype=float)
    z = np.sum(w * np.exp(2j * np.deg2rad(theta)), axis=-1)
    mass = np.sum(w, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        center = (0.5 * np.rad2deg(np.angle(z))) % 180.0
        resultant = np.where(mass > 1e-15, np.abs(z) / mass, np.nan)
    return center, resultant


def axial_unwrap_deg(axis_deg: np.ndarray, *, zero_origin: bool = True) -> np.ndarray:
    """Unwrap an axial angle trajectory phi(t) in [0, 180) deg via Phi(t) = 0.5 * unwrap(2 * phi(t)).

    Supports 1D (n_time,) or 2D (..., n_time) arrays along the last axis.
    When ``zero_origin=True``, subtracts Phi(..., 0) so displacement starts at 0.
    """
    phi = np.asarray(axis_deg, dtype=float)
    if phi.shape[-1] == 0:
        return phi.copy()
    rad2 = np.deg2rad(2.0 * phi)
    unwrapped_deg = 0.5 * np.rad2deg(np.unwrap(rad2, axis=-1))
    if zero_origin:
        unwrapped_deg = unwrapped_deg - unwrapped_deg[..., :1]
    return unwrapped_deg


def sliding_spike_pav_on_grid(
    spike_t_ms: np.ndarray,
    spike_a_deg: np.ndarray,
    grid_ms: np.ndarray,
    window_ms: float = 400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(N_spikes + N_grid) doubled-angle sliding-window spike PAV on an arbitrary sorted time grid."""
    t = np.asarray(spike_t_ms, dtype=float)
    a = np.asarray(spike_a_deg, dtype=float)
    g = np.asarray(grid_ms, dtype=float)
    if t.size == 0 or g.size == 0:
        return np.full(g.shape, np.nan), np.zeros(g.shape, dtype=float)

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    a2 = np.deg2rad(2.0 * a[order])
    ccos = np.concatenate([[0.0], np.cumsum(np.cos(a2))])
    csin = np.concatenate([[0.0], np.cumsum(np.sin(a2))])

    hi = np.searchsorted(t, g, side="right")
    lo = np.searchsorted(t, g - float(window_ms), side="right")
    counts = hi - lo
    vx = ccos[hi] - ccos[lo]
    vy = csin[hi] - csin[lo]

    axis = np.where(counts > 0, (0.5 * np.rad2deg(np.arctan2(vy, vx))) % 180.0, np.nan)
    length = np.where(counts > 0, np.sqrt(vx * vx + vy * vy) / np.maximum(counts, 1), 0.0)
    return axis, length


def aggregate_hierarchical_curves(seed_to_draws: dict[int, np.ndarray], sampled_seeds: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Aggregate displacement trajectories Delta_Phi_{s, d}(t) treating seed as the independent statistical unit.

    Parameters
    ----------
    seed_to_draws : dict[int, np.ndarray]
        Maps seed -> array of shape (n_draws, n_time) containing unwrapped Delta_Phi(t) in degrees.
    sampled_seeds : optional 1D int array
        Seeds selected in a cluster bootstrap replicate (with replacement).

    Returns
    -------
    dict with keys:
        mean_drift_deg : <Delta_Phi(t)> averaged within seed first, then across seeds
        msd_uncentered_deg2 : <Delta_Phi(t)^2> averaged within seed first, then across seeds
        var_centered_deg2 : msd_uncentered_deg2 - mean_drift_deg^2
        var_sample_unbiased_deg2 : sample variance across all pooled runs (ddof=1)
        per_seed_msd_deg2 : shape (n_clusters, n_time)
        per_seed_drift_deg : shape (n_clusters, n_time)
    """
    if sampled_seeds is None:
        seeds = sorted(seed_to_draws.keys())
    else:
        seeds = [int(s) for s in sampled_seeds]

    per_seed_msd = []
    per_seed_drift = []
    pooled_runs = []
    for s in seeds:
        draws = np.asarray(seed_to_draws[s], dtype=float)  # (n_draws, n_time)
        if draws.ndim == 1:
            draws = draws[None, :]
        per_seed_drift.append(np.mean(draws, axis=0))
        per_seed_msd.append(np.mean(draws * draws, axis=0))
        pooled_runs.append(draws)

    mat_drift = np.stack(per_seed_drift, axis=0)
    mat_msd = np.stack(per_seed_msd, axis=0)
    all_runs = np.concatenate(pooled_runs, axis=0)

    mean_drift = np.mean(mat_drift, axis=0)
    msd_unc = np.mean(mat_msd, axis=0)
    var_cent = np.maximum(0.0, msd_unc - mean_drift * mean_drift)
    var_unbiased = np.var(all_runs, axis=0, ddof=1) if all_runs.shape[0] > 1 else var_cent.copy()

    return {
        "mean_drift_deg": mean_drift,
        "msd_uncentered_deg2": msd_unc,
        "var_centered_deg2": var_cent,
        "var_sample_unbiased_deg2": var_unbiased,
        "per_seed_msd_deg2": mat_msd,
        "per_seed_drift_deg": mat_drift,
    }


def compute_time_lag_msd(
    phi_unwrapped: np.ndarray,
    dt_s: float,
    *,
    max_lag_s: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-averaged lag MSD <[Phi(t + tau) - Phi(t)]^2>_t for 1D or 2D (..., n_time) trajectories."""
    x = np.asarray(phi_unwrapped, dtype=float)
    n_t = x.shape[-1]
    max_k = min(int(round(max_lag_s / dt_s)), n_t - 2)
    lags = np.arange(1, max_k + 1, dtype=int)
    tau_s = lags * float(dt_s)
    out = np.empty(x.shape[:-1] + (lags.size,), dtype=float)
    for idx, k in enumerate(lags):
        diff = x[..., k:] - x[..., :-k]
        out[..., idx] = np.mean(diff * diff, axis=-1)
    return tau_s, out


def fit_linear_diffusion(t_s: np.ndarray, y_deg2: np.ndarray, window_s: tuple[float, float]) -> LinearDiffusionFit:
    """Fit y(t) ~= intercept + 2 * D_eff * t on [window_start_s, window_end_s] without forcing zero intercept."""
    t = np.asarray(t_s, dtype=float)
    y = np.asarray(y_deg2, dtype=float)
    lo, hi = float(window_s[0]), float(window_s[1])
    mask = (t >= lo - 1e-9) & (t <= hi + 1e-9) & np.isfinite(t) & np.isfinite(y)
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 4:
        return LinearDiffusionFit(lo, hi, float("nan"), float("nan"), float("nan"), float("nan"), n_pts)
    tt = t[mask]
    yy = y[mask]
    slope, intercept = np.polyfit(tt, yy, 1)
    pred = slope * tt + intercept
    ss_res = float(np.sum((yy - pred) ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return LinearDiffusionFit(
        window_start_s=lo,
        window_end_s=hi,
        slope_deg2_per_s=float(slope),
        d_eff_deg2_per_s=float(0.5 * slope),
        intercept_deg2=float(intercept),
        r2=float(r2),
        n_points=n_pts,
    )


def paired_cluster_bootstrap_diffusion(
    full_seed_draws: dict[int, np.ndarray],
    static_seed_draws: dict[int, np.ndarray],
    t_s: np.ndarray,
    window_s: tuple[float, float],
    *,
    curve_key: str = "msd_uncentered_deg2",
    n_boot: int = 10_000,
    rng_seed: int = 20261216,
) -> dict[str, dict]:
    """16-trial nested-draw paired cluster bootstrap for D_full, D_static, Delta_D = D_static - D_full, and ratio."""
    shared_seeds = np.array(sorted(set(full_seed_draws).intersection(static_seed_draws)), dtype=int)
    if shared_seeds.size < 2:
        raise ValueError("Need at least 2 shared trial seeds for paired cluster bootstrap.")

    agg_f0 = aggregate_hierarchical_curves(full_seed_draws, shared_seeds)
    agg_s0 = aggregate_hierarchical_curves(static_seed_draws, shared_seeds)
    fit_f0 = fit_linear_diffusion(t_s, agg_f0[curve_key], window_s)
    fit_s0 = fit_linear_diffusion(t_s, agg_s0[curve_key], window_s)

    d_f0 = fit_f0.d_eff_deg2_per_s
    d_s0 = fit_s0.d_eff_deg2_per_s
    delta0 = d_s0 - d_f0
    ratio0 = d_f0 / d_s0 if (np.isfinite(d_s0) and abs(d_s0) > 1e-12) else float("nan")

    # Precompute per-seed mean squared & mean drift vectors so 10,000 bootstrap resamples run in < 0.2 s!
    # Note: for a resampled seed vector w_i (counts summing to N),
    # ensemble mean_drift = mean(mat_drift[idx], axis=0), ensemble msd_unc = mean(mat_msd[idx], axis=0),
    # and var_centered = msd_unc - mean_drift^2 — algebraically identical to calling aggregate_hierarchical_curves!
    f_msd_mat = agg_f0["per_seed_msd_deg2"]      # (N, T)
    f_drf_mat = agg_f0["per_seed_drift_deg"]     # (N, T)
    s_msd_mat = agg_s0["per_seed_msd_deg2"]      # (N, T)
    s_drf_mat = agg_s0["per_seed_drift_deg"]     # (N, T)

    t = np.asarray(t_s, dtype=float)
    mask = (t >= window_s[0] - 1e-9) & (t <= window_s[1] + 1e-9)
    tt = t[mask]
    tt_centered = tt - np.mean(tt)
    denom_t = float(np.dot(tt_centered, tt_centered))
    if denom_t <= 0:
        raise ValueError("Degenerate time window for linear regression.")

    f_msd_w = f_msd_mat[:, mask]
    f_drf_w = f_drf_mat[:, mask]
    s_msd_w = s_msd_mat[:, mask]
    s_drf_w = s_drf_mat[:, mask]

    rng = np.random.default_rng(rng_seed)
    n_s = shared_seeds.size
    idx_mat = rng.integers(0, n_s, size=(n_boot, n_s))

    d_f_boot = np.empty(n_boot, dtype=float)
    d_s_boot = np.empty(n_boot, dtype=float)

    use_centered = curve_key == "var_centered_deg2"
    if not use_centered and curve_key != "msd_uncentered_deg2":
        raise ValueError(f"Unsupported curve_key: {curve_key}")

    for b in range(n_boot):
        ix = idx_mat[b]
        yf = np.mean(f_msd_w[ix], axis=0)
        ys = np.mean(s_msd_w[ix], axis=0)
        if use_centered:
            mf = np.mean(f_drf_w[ix], axis=0)
            ms = np.mean(s_drf_w[ix], axis=0)
            yf = np.maximum(0.0, yf - mf * mf)
            ys = np.maximum(0.0, ys - ms * ms)
        d_f_boot[b] = 0.5 * float(np.dot(yf, tt_centered)) / denom_t
        d_s_boot[b] = 0.5 * float(np.dot(ys, tt_centered)) / denom_t

    delta_boot = d_s_boot - d_f_boot
    pos_mask = d_s_boot > 1e-6
    ratio_boot = np.where(pos_mask, d_f_boot / np.where(pos_mask, d_s_boot, np.nan), np.nan)
    ratio_valid = ratio_boot[np.isfinite(ratio_boot)]

    def _ci(pt: float, arr: np.ndarray, extra: dict | None = None) -> dict:
        fin = arr[np.isfinite(arr)]
        d = {
            "point_estimate": float(pt),
            "ci_low": float(np.percentile(fin, 2.5)) if fin.size else float("nan"),
            "ci_high": float(np.percentile(fin, 97.5)) if fin.size else float("nan"),
            "boot_median": float(np.median(fin)) if fin.size else float("nan"),
            "boot_se": float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan"),
            "prob_gt_zero": float(np.mean(fin > 0.0)) if fin.size else float("nan"),
            "n_valid_boot": int(fin.size),
            "n_seed_clusters": int(n_s),
        }
        if extra:
            d.update(extra)
        return d

    return {
        "D_full": _ci(d_f0, d_f_boot, {"r2": fit_f0.r2, "intercept_deg2": fit_f0.intercept_deg2}),
        "D_static": _ci(d_s0, d_s_boot, {"r2": fit_s0.r2, "intercept_deg2": fit_s0.intercept_deg2}),
        "Delta_D_static_minus_full": _ci(delta0, delta_boot),
        "Ratio_D_full_over_static": _ci(
            ratio0,
            ratio_valid,
            {"positive_static_denom_fraction": float(np.mean(pos_mask))},
        ),
        "_raw_boot": {
            "d_full": d_f_boot,
            "d_static": d_s_boot,
            "delta_d": delta_boot,
        },
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Work Package C: Render manuscript-style candidate Fig. S8 (extended) and 8-panel diagnostic sheet.

Matches the exact visual grammar of make_suppfigures/visual_grammar.py:
  - Open L-shaped spines (top & right off), Arial/Helvetica sans-serif
  - Full (#0072B2, solid, filled circle) vs Static (#7A7A7A, dotted, open circle)
  - 174 mm drawing width, parenthesized bold panel labels (a)-(f)
"""
from __future__ import annotations

import sys
from pathlib import Path

REV_ROOT = Path(__file__).resolve().parents[1]
if str(REV_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REV_ROOT.parent))

from protocols.common.env_guard import (  # noqa: E402
    get_protocols_root,
    get_repo_root,
    pin_single_thread_blas,
    setup_logger,
)

pin_single_thread_blas()

import argparse  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MM = 1.0 / 25.4
COLOR_FULL = "#0072B2"
COLOR_STATIC = "#7A7A7A"
COLOR_DIFF = "#D55E00"
COLOR_U = "#E69F00"
COLOR_MID = "#8C8C8C"


def _apply_manuscript_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _running_mean(y: np.ndarray, w: int = 25) -> np.ndarray:
    s = pd.Series(y)
    return s.rolling(w, center=True, min_periods=1).mean().to_numpy(float)


def render_candidate_figs8(data_dir: Path, fig_dir: Path) -> list[Path]:
    curves = pd.read_csv(data_dir / "wpC_moduleC_time_curves.csv")
    lag = pd.read_csv(data_dir / "wpC_moduleC_lag_msd_curves.csv")
    fits = pd.read_csv(data_dir / "wpC_moduleC_diffusion_fits_and_contrasts.csv")

    _apply_manuscript_rc()
    fig, axes = plt.subplots(3, 2, figsize=(174 * MM, 152 * MM))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.08, top=0.94, wspace=0.28, hspace=0.42)

    # Row 0: Var(delta_eff) at 30 pA and 60 pA (log scale, raw + 0.5-s running mean)
    all_v = curves[curves.condition == "dynamic"]["var_delta_eff_deg2"].to_numpy(float)
    all_v = all_v[np.isfinite(all_v) & (all_v > 0)]
    ylo, yhi = (all_v.min() / 1.5, all_v.max() * 1.5) if all_v.size else (1e-4, 2.0)

    for col, noise in enumerate((30.0, 60.0)):
        ax = axes[0, col]
        g = curves[(curves.condition == "dynamic") & np.isclose(curves.noise_pa, noise)].sort_values("t_s")
        ax.plot(g.t_s, g.var_delta_eff_deg2, color=COLOR_FULL, lw=0.5, alpha=0.28)
        ax.plot(g.t_s, _running_mean(g.var_delta_eff_deg2.to_numpy(float), 25), color=COLOR_FULL, lw=1.35)
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Elapsed time (s)")
        if col == 0:
            ax.set_ylabel(r"Var($\delta_{\mathrm{eff}}$) (deg$^2$)")
        ax.set_title(rf"$\sigma_\eta = {int(noise)}$ pA", loc="left", fontsize=8.4, pad=4)

    # Row 1: Ensemble MSD(t) (solid/dotted) + centered V(t) (thin dashed overlay) + 2-8 s shaded fit window
    for col, noise in enumerate((30.0, 60.0)):
        ax = axes[1, col]
        ax.axvspan(2.0, 8.0, color="#F2F4F7", zorder=0)
        top = 1.0
        for cond, color, ls, lbl in [
            ("dynamic", COLOR_FULL, "-", "Full"),
            ("static_gain", COLOR_STATIC, ":", "Static"),
        ]:
            g = curves[(curves.condition == cond) & np.isclose(curves.noise_pa, noise)].sort_values("t_s")
            t = g.t_s.to_numpy(float)
            msd = g.msd_uncentered_deg2.to_numpy(float)
            sem = g.msd_uncentered_sem_deg2.to_numpy(float)
            ax.fill_between(t, msd - sem, msd + sem, color=color, alpha=0.14, lw=0)
            ax.plot(t, msd, color=color, ls=ls, lw=1.3, label=lbl)
            top = max(top, float(np.nanmax(msd + sem)))
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_ylim(-0.03 * top, 1.08 * top)
        ax.set_xlabel("Elapsed time (s)")
        if col == 0:
            ax.set_ylabel(r"MSD of $\varphi_s$ (deg$^2$)")
            ax.legend(loc="upper left")

    # Row 2 Left (e): Time-lag MSD(tau) for 30 & 60 pA
    axe = axes[2, 0]
    for noise, alpha_band, lw in [(30.0, 0.12, 1.05), (60.0, 0.15, 1.35)]:
        for cond, color, ls in [("dynamic", COLOR_FULL, "-"), ("static_gain", COLOR_STATIC, ":")]:
            g = lag[(lag.condition == cond) & np.isclose(lag.noise_pa, noise)].sort_values("tau_s")
            lbl = f"{'Full' if cond == 'dynamic' else 'Static'} ({int(noise)} pA)"
            axe.plot(g.tau_s, g.lag_msd_mean_deg2, color=color, ls=ls, lw=lw,
                     alpha=0.65 if noise == 30.0 else 1.0, label=lbl)
    axe.axvspan(1.5, 4.0, color="#F2F4F7", zorder=0)
    axe.set_xlim(0, 5.0)
    axe.set_xlabel(r"Time lag $\tau$ (s)")
    axe.set_ylabel(r"Time-lag MSD $\overline{\delta^2(\tau)}$ (deg$^2$)")
    axe.legend(loc="upper left", fontsize=6.8, ncol=1)

    # Row 2 Right (f): Effective diffusion D_eff (2-8 s primary, 16-trial cluster bootstrap 95% CI)
    axf = axes[2, 1]
    sub = fits[(fits.readout == "snap_s_20ms") & (fits.estimator == "msd_uncentered_deg2") & (fits.window_label == "primary_2_8s")]
    x_pos = {30.0: 0.0, 60.0: 1.0}
    offsets = {"D_full": -0.11, "D_static": 0.11}
    for mname, color, mfc, lbl in [
        ("D_full", COLOR_FULL, COLOR_FULL, "Full (2–8 s)"),
        ("D_static", COLOR_STATIC, "white", "Static (2–8 s)"),
    ]:
        for noise in (30.0, 60.0):
            r = sub[(np.isclose(sub.noise_pa, noise)) & (sub.metric == mname)].iloc[0]
            x = x_pos[noise] + offsets[mname]
            pt, lo, hi = float(r.point_estimate), float(r.ci_low), float(r.ci_high)
            axf.errorbar(
                [x], [pt], yerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
                color=color, marker="o", mfc=mfc, mec=color, mew=0.85, ms=4.6,
                ls="none", capsize=2.4, elinewidth=0.95,
            )
    axf.axhline(0.0, color=COLOR_MID, ls=":", lw=0.6)
    axf.set_xticks([0.0, 1.0], ["30", "60"])
    axf.set_xlim(-0.45, 1.45)
    axf.set_xlabel(r"Noise amplitude $\sigma_\eta$ (pA)")
    axf.set_ylabel(r"$D_{\mathrm{eff}}$ (deg$^2$ s$^{-1}$)")
    axf.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=4.5, mfc=COLOR_FULL, mec=COLOR_FULL, color=COLOR_FULL, label="Full"),
            Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=COLOR_STATIC, color=COLOR_STATIC, label="Static"),
        ],
        loc="upper left",
    )

    letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    for idx, ax in enumerate(axes.flat):
        ax.text(-0.18, 1.06, letters[idx], transform=ax.transAxes, fontsize=9.6, fontweight="bold", va="bottom", ha="left")

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in (".pdf", ".png"):
        out = fig_dir / f"FigS8_candidate_extended{ext}"
        fig.savefig(out, dpi=300 if ext == ".png" else None)
        saved.append(out)
    plt.close(fig)
    return saved


def render_diagnostic_sheet(data_dir: Path, fig_dir: Path) -> list[Path]:
    curves = pd.read_csv(data_dir / "wpC_moduleC_time_curves.csv")
    fits = pd.read_csv(data_dir / "wpC_moduleC_diffusion_fits_and_contrasts.csv")
    per_seed = pd.read_csv(data_dir / "wpC_moduleC_per_seed_diffusion.csv")
    qc = pd.read_csv(data_dir / "wpC_moduleC_branch_qc.csv")

    _apply_manuscript_rc()
    fig, axes = plt.subplots(2, 3, figsize=(220 * MM, 130 * MM))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.11, top=0.91, wspace=0.30, hspace=0.38)

    # Panel 1: Mean drift <Delta Phi(t)> check
    ax = axes[0, 0]
    for noise, lw in [(30.0, 0.9), (60.0, 1.3)]:
        for cond, color, ls in [("dynamic", COLOR_FULL, "-"), ("static_gain", COLOR_STATIC, ":")]:
            g = curves[(curves.condition == cond) & np.isclose(curves.noise_pa, noise)].sort_values("t_s")
            ax.plot(g.t_s, g.mean_drift_deg, color=color, ls=ls, lw=lw, label=f"{cond[:4]} {int(noise)}pA")
    ax.axhline(0.0, color=COLOR_MID, ls=":", lw=0.6)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel(r"Mean drift $\langle\Delta\Phi(t)\rangle$ (deg)")
    ax.set_title("Ensemble drift check", fontsize=8.4)
    ax.legend(fontsize=6.6, ncol=2)

    # Panel 2: Uncentered MSD vs Centered V(t) at 60 pA
    ax = axes[0, 1]
    for cond, color in [("dynamic", COLOR_FULL), ("static_gain", COLOR_STATIC)]:
        g = curves[(curves.condition == cond) & np.isclose(curves.noise_pa, 60.0)].sort_values("t_s")
        ax.plot(g.t_s, g.msd_uncentered_deg2, color=color, ls="-", lw=1.2, label=f"{cond[:4]} MSD")
        ax.plot(g.t_s, g.var_centered_deg2, color=color, ls="--", lw=1.0, alpha=0.8, label=f"{cond[:4]} V(t)")
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Second moment / variance (deg$^2$)")
    ax.set_title("Uncentered MSD vs centered V(t) (60 pA)", fontsize=8.4)
    ax.legend(fontsize=6.8)

    # Panel 3: Window sensitivity of Delta_D = D_static - D_full
    ax = axes[0, 2]
    win_order = ["sens_1_6s", "primary_2_8s", "sens_3_8s", "legacy_4_8s", "full_2_10s"]
    win_labels = ["1–6s", "2–8s*", "3–8s", "4–8s", "2–10s"]
    x = np.arange(len(win_order), dtype=float)
    for noise, off, mfc in [(30.0, -0.12, "white"), (60.0, 0.12, COLOR_DIFF)]:
        pts, los, his = [], [], []
        for wl in win_order:
            r = fits[(fits.readout == "snap_s_20ms") & (fits.estimator == "msd_uncentered_deg2")
                     & (fits.window_label == wl) & np.isclose(fits.noise_pa, noise)
                     & (fits.metric == "Delta_D_static_minus_full")].iloc[0]
            pts.append(float(r.point_estimate))
            los.append(max(0.0, float(r.point_estimate - r.ci_low)))
            his.append(max(0.0, float(r.ci_high - r.point_estimate)))
        ax.errorbar(x + off, pts, yerr=[los, his], color=COLOR_DIFF, marker="o", mfc=mfc,
                    mec=COLOR_DIFF, ms=4.2, ls="none", capsize=2.0, label=f"{int(noise)} pA")
    ax.axhline(0.0, color=COLOR_MID, ls=":", lw=0.6)
    ax.set_xticks(x, win_labels)
    ax.set_xlabel("Fit window")
    ax.set_ylabel(r"$\Delta D = D_{\mathrm{static}} - D_{\mathrm{full}}$ (deg$^2$/s)")
    ax.set_title("Window sensitivity (95% CI)", fontsize=8.4)
    ax.legend(fontsize=7.0)

    # Panel 4: Paired per-seed D_eff (time-lag 1.5-4.0 s, 60 pA)
    ax = axes[1, 0]
    g60 = per_seed[np.isclose(per_seed.noise_pa, 60.0)].sort_values("seed")
    for _, r in g60.iterrows():
        ax.plot([0, 1], [r.D_full_lag_1p5_4s, r.D_static_lag_1p5_4s], color="#BDBDBD", lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(g60)), g60.D_full_lag_1p5_4s, color=COLOR_FULL, s=16, zorder=3, label="Full")
    ax.scatter(np.ones(len(g60)), g60.D_static_lag_1p5_4s, facecolors="white", edgecolors=COLOR_STATIC, s=18, zorder=3, label="Static")
    ax.set_xticks([0, 1], ["Full", "Static"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(r"Seed lag-$D_{\mathrm{eff}}$ (1.5–4 s) (deg$^2$/s)")
    ax.set_title("16 paired seeds (60 pA, time-lag)", fontsize=8.4)

    # Panel 5: Localization ratios across all 128 branches
    ax = axes[1, 1]
    for idx, (cond, noise, col_c) in enumerate([
        ("dynamic", 30.0, COLOR_FULL),
        ("static_gain", 30.0, COLOR_STATIC),
        ("dynamic", 60.0, COLOR_FULL),
        ("static_gain", 60.0, COLOR_STATIC),
    ]):
        sub_q = qc[(qc.condition == cond) & np.isclose(qc.noise_pa, noise)]
        jitter = np.linspace(-0.12, 0.12, len(sub_q))
        ax.scatter(np.full(len(sub_q), idx) + jitter, sub_q.snap_s_localization_ratio,
                   s=12, alpha=0.75, color=col_c)
    ax.axhline(0.5, color="#C0392B", ls="--", lw=0.8, label="Cutoff 0.5")
    ax.set_xticks([0, 1, 2, 3], ["Full\n30pA", "Stat\n30pA", "Full\n60pA", "Stat\n60pA"])
    ax.set_ylabel("Late / early resultant ratio")
    ax.set_title("Localization QC (128 branches)", fontsize=8.4)
    ax.legend(fontsize=6.8)

    # Panel 6: Phase-13 bridge (30, 60, 90 pA) if available, else Var(delta_u)
    ax = axes[1, 2]
    p13_file = data_dir / "wpC_phase13_bridge_fits.csv"
    if p13_file.is_file():
        p13 = pd.read_csv(p13_file)
        sub13 = p13[p13.window_label == "p13_2_6s_elapsed"]
        for mname, col_c, mfc, off, lbl in [
            ("D_full", COLOR_FULL, COLOR_FULL, -2.2, "Full (P13)"),
            ("D_static", COLOR_STATIC, "white", 2.2, "Static (P13)"),
        ]:
            g = sub13[sub13.metric == mname].sort_values("noise_pa")
            pts = g.point_estimate.to_numpy(float)
            los = np.maximum(0.0, pts - g.ci_low.to_numpy(float))
            his = np.maximum(0.0, g.ci_high.to_numpy(float) - pts)
            ax.errorbar(g.noise_pa.to_numpy(float) + off, pts, yerr=[los, his], color=col_c,
                        marker="o", mfc=mfc, mec=col_c, ms=4.2, ls="none", capsize=2.0, label=lbl)
        ax.set_xticks([30, 60, 90], ["30", "60", "90"])
        ax.set_xlabel(r"Noise amplitude $\sigma_\eta$ (pA)")
        ax.set_ylabel(r"$D_{\mathrm{eff}}$ (2–6 s elapsed) (deg$^2$/s)")
        ax.set_title("Fig. S9 dataset bridge (Phase 13)", fontsize=8.4)
        ax.legend(fontsize=7.0)
    else:
        for noise, ls in [(30.0, "--"), (60.0, "-")]:
            g = curves[(curves.condition == "dynamic") & np.isclose(curves.noise_pa, noise)].sort_values("t_s")
            ax.plot(g.t_s, g.var_delta_u_deg2, color=COLOR_U, ls=ls, lw=1.1, label=f"{int(noise)} pA")
        ax.set_xlabel("Elapsed time (s)")
        ax.set_ylabel(r"Var($\varphi_s - \psi_u$) (deg$^2$)")
        ax.set_title("Global facilitation-trace offset variance", fontsize=8.4)
        ax.legend(fontsize=7.0)

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in (".pdf", ".png"):
        out = fig_dir / f"wpC_diagnostic_overview{ext}"
        fig.savefig(out, dpi=300 if ext == ".png" else None)
        saved.append(out)
    plt.close(fig)
    return saved


def main(argv=None) -> int:
    repo_root = get_repo_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=repo_root / "model_sweep_tables" / "diffusion_analysis")
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    data_dir = args.data_dir.resolve()
    fig_dir = (args.output_dir or (data_dir / "figures")).resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("diffusion_plot", fig_dir / "diffusion_plot.log")

    s1 = render_candidate_figs8(data_dir, fig_dir)
    s2 = render_diagnostic_sheet(data_dir, fig_dir)
    for p in s1 + s2:
        logger.info("Rendered %s (%d bytes)", p.name, p.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

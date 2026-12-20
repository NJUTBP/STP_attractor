"""Figure 5: route-specific frequency control and transient bump correction
under graded route attenuation and target-subpopulation STP heterogeneity.

Zero duplicate schematics: every panel presents distinct quantitative simulation or mechanism data
using the frozen manuscript visual grammar (174-mm Layout -> 146.5-mm print width).

  (a) Dominant frequency across coupling strengths (lambda_o, lambda_r in [0, 1]) + D-matched controls;
  (b) Normalized within-cycle E->I synaptic drive waveforms G(phi)/<G>, showing why lambda_r governs frequency;
  (c) Positional restoration F_rest(2 s) across coupling strengths;
  (d) Single-synapse 10-pulse cycle-integrated NMDA contribution C_n/C_1 at 6.45 Hz across facilitating vs depressing targets;
  (e) Dominant frequency across target-dependent STP conditions (+ D_g-matched controls);
  (f) Positional restoration F_rest(2 s) across target-dependent STP conditions.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

import visual_grammar as vg

STEM = 'Fig5_Continuous_routes_and_target_heterogeneity'
CAPTION_KEY = 'Fig5'
SOURCE_FILES = [
    'Fig5AC_wpA_setting_summary.csv',
    'Fig5A_wpA_auxiliary_controls.csv',
    'Fig5B_wpA_cycle_drive_waveforms.csv',
    'Fig5D_wpB_pulse_train_6p45Hz.csv',
    'Fig5E_wpB_frequency_by_trial.csv',
    'Fig5E_wpB_Dg_matched_by_trial.csv',
    'Fig5F_wpB_restoration_by_trial.csv',
]


def load_source_data(source: Path, window=None):
    source = Path(source)
    return {
        'wpa': pd.read_csv(source / 'Fig5AC_wpA_setting_summary.csv'),
        'wpa_aux': pd.read_csv(source / 'Fig5A_wpA_auxiliary_controls.csv'),
        'wpa_wf': pd.read_csv(source / 'Fig5B_wpA_cycle_drive_waveforms.csv'),
        'wpb_train': pd.read_csv(source / 'Fig5D_wpB_pulse_train_6p45Hz.csv'),
        'wpb_freq': pd.read_csv(source / 'Fig5E_wpB_frequency_by_trial.csv'),
        'wpb_dg': pd.read_csv(source / 'Fig5E_wpB_Dg_matched_by_trial.csv'),
        'wpb_rest': pd.read_csv(source / 'Fig5F_wpB_restoration_by_trial.csv'),
    }


def _boot_ci(vals, rng, n_boot=4000):
    vals = np.asarray(vals, dtype=float)
    m = float(np.mean(vals))
    bs = np.mean(vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))], axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def draw_figure(d):
    L = vg.Layout(111.0)
    fig = L.fig

    # 2 rows x 3 columns on explicit millimetre grid (width = 174 mm)
    X = (15.5, 73.5, 131.5)
    W = 40.5
    H = 34.5
    YT, YB = 65.5, 15.0

    C_FULL = vg.MODELS['full']['color']
    C_OUT = vg.MODELS['output']['color']
    C_REL = vg.MODELS['release']['color']
    C_STAT = vg.MODELS['static']['color']
    C_DEP = vg.VARIABLES['drive']

    # Balanced dash patterns so legend handles show symmetric segments on both sides of the centered marker
    LS_DASH = (0, (3.2, 1.4))
    LS_DASHDOT = (0, (2.5, 1.0, 0.85, 1.0))

    df_a = d['wpa']
    df_aux = d['wpa_aux']
    sub_lo = df_a[np.isclose(df_a['lambda_r'], 1.0)].sort_values('lambda_o')
    sub_lr = df_a[np.isclose(df_a['lambda_o'], 1.0)].sort_values('lambda_r')
    c55 = df_a[np.isclose(df_a['lambda_o'], 0.5) & np.isclose(df_a['lambda_r'], 0.5)].iloc[0]

    # Clean Line2D legend handles (matching vg.model_handle, avoiding vertical errorbar-cap collisions)
    def _route_handles():
        h_lo = Line2D([0], [0], color=C_OUT, ls=LS_DASH, lw=1.15, marker='^', ms=3.8, mfc=C_OUT, mec=C_OUT)
        h_lr = Line2D([0], [0], color=C_REL, ls=LS_DASHDOT, lw=1.15, marker='s', ms=3.5, mfc=C_REL, mec=C_REL)
        h_55 = Line2D([0], [0], marker='D', ls='none', color=C_FULL, mfc='white', mew=0.95, ms=3.6)
        return (
            [h_lo, h_lr, h_55],
            [
                r'Output coupling ($\lambda_\mathrm{r}=1$)',
                r'Release coupling ($\lambda_\mathrm{o}=1$)',
                '$(0.5, 0.5)$',
            ],
        )

    # --- (a) Dominant frequency vs coupling strength ---
    axa = L.axes(X[0], YT, W, H)
    axa.errorbar(
        sub_lo['lambda_o'], sub_lo['mean_freq_hz'],
        yerr=[sub_lo['mean_freq_hz'] - sub_lo['freq_ci_low'], sub_lo['freq_ci_high'] - sub_lo['mean_freq_hz']],
        color=C_OUT, marker='^', ms=4.2, lw=1.2, ls=LS_DASH, capsize=1.8, zorder=3
    )
    axa.errorbar(
        sub_lr['lambda_r'], sub_lr['mean_freq_hz'],
        yerr=[sub_lr['mean_freq_hz'] - sub_lr['freq_ci_low'], sub_lr['freq_ci_high'] - sub_lr['mean_freq_hz']],
        color=C_REL, marker='s', ms=4.0, lw=1.2, ls=LS_DASHDOT, capsize=1.8, zorder=4
    )
    axa.plot(0.5, c55['mean_freq_hz'], marker='D', ls='none', ms=4.1, color=C_FULL, mfc='white', mew=0.95, zorder=5)
    d_lo = df_aux[(df_aux['regime'] == 'D_matched') & np.isclose(df_aux['lambda_o'], 0.5)].iloc[0]
    d_lr = df_aux[(df_aux['regime'] == 'D_matched') & np.isclose(df_aux['lambda_r'], 0.5)].iloc[0]
    axa.plot(0.5, d_lo['mean_freq_hz'], marker='^', ls='none', ms=4.6, color=C_OUT, mfc='white', mew=0.95, zorder=5)
    axa.plot(0.5, d_lr['mean_freq_hz'], marker='s', ls='none', ms=4.3, color=C_REL, mfc='white', mew=0.95, zorder=5)
    axa.set(xlim=(-0.06, 1.06), xticks=[0, 0.25, 0.5, 0.75, 1], ylim=(3.8, 13.6), yticks=[4, 6, 8, 10, 12],
            xlabel=r'Coupling strength ($\lambda_\mathrm{o}$ or $\lambda_\mathrm{r}$)',
            ylabel='Dominant frequency (Hz)')
    vg.g_ticks(axa, 'xy')
    ha, la = _route_handles()
    h_dm_o = Line2D([0], [0], marker='^', ls='none', color=C_OUT, mfc='white', mew=0.90, ms=3.7)
    h_dm_r = Line2D([0], [0], marker='s', ls='none', color=C_REL, mfc='white', mew=0.90, ms=3.5)
    ha.append((h_dm_o, h_dm_r))
    la.append(r'$\mathcal{D}$-matched ($\lambda_\mathrm{o}/\lambda_\mathrm{r}=0.5$)')
    axa.legend(ha, la, loc='upper right', bbox_to_anchor=(1.03, 1.04), borderaxespad=0.0,
               fontsize=6.0, handlelength=2.0, handletextpad=0.40,
               labelspacing=0.32, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.45)})

    # --- (b) Normalized within-cycle E->I drive waveform G(phi)/<G> ---
    axb = L.axes(X[1], YT, W, H)
    wf = d['wpa_wf']
    wf_specs = [
        ('lo1p00_lr1p00', 'Full $(1, 1)$', C_FULL, '-', 1.3),
        ('lo0p50_lr1p00', r'Half $\lambda_\mathrm{o}$ $(0.5, 1)$', C_OUT, LS_DASH, 1.15),
        ('lo0p00_lr1p00', 'Release-only $(0, 1)$', C_OUT, ':', 1.15),
        ('lo1p00_lr0p50', r'Half $\lambda_\mathrm{r}$ $(1, 0.5)$', C_REL, LS_DASHDOT, 1.2),
        ('lo1p00_lr0p00', 'Output-only $(1, 0)$', C_REL, ':', 1.25),
    ]
    for col_name, lbl, col, ls, lw in wf_specs:
        axb.plot(wf['phase'], wf[col_name], color=col, ls=ls, lw=lw, label=lbl)
    axb.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], ylim=(0.38, 1.92), yticks=[0.5, 1.0, 1.5],
            xlabel='Normalized cycle phase',
            ylabel=r'Cycle drive $G(\phi)/\langle G\rangle$')
    vg.g_ticks(axb, 'xy')
    axb.legend(loc='upper right', fontsize=6.1, handlelength=1.85, handletextpad=0.45, labelspacing=0.28)

    # --- (c) Positional restoration F_rest(2 s) vs coupling strength ---
    axc = L.axes(X[2], YT, W, H)
    vg.zero_line(axc)
    axc.errorbar(
        sub_lo['lambda_o'] - 0.012, sub_lo['mean_F_2s'],
        yerr=[sub_lo['mean_F_2s'] - sub_lo['F_ci_low'], sub_lo['F_ci_high'] - sub_lo['mean_F_2s']],
        color=C_OUT, marker='^', ms=4.2, lw=1.2, ls=LS_DASH, capsize=1.8, zorder=4
    )
    axc.errorbar(
        sub_lr['lambda_r'] + 0.012, sub_lr['mean_F_2s'],
        yerr=[sub_lr['mean_F_2s'] - sub_lr['F_ci_low'], sub_lr['F_ci_high'] - sub_lr['mean_F_2s']],
        color=C_REL, marker='s', ms=4.0, lw=1.2, ls=LS_DASHDOT, capsize=1.8, zorder=3
    )
    axc.plot(0.5, c55['mean_F_2s'], marker='D', ls='none', ms=4.1, color=C_FULL, mfc='white', mew=0.95, zorder=5)
    axc.set(xlim=(-0.06, 1.06), xticks=[0, 0.25, 0.5, 0.75, 1], ylim=(-0.185, 0.42), yticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4],
            xlabel=r'Coupling strength ($\lambda_\mathrm{o}$ or $\lambda_\mathrm{r}$)',
            ylabel=r'$F_\mathrm{rest}$(2 s)')
    vg.g_ticks(axc, 'xy')
    hc, lc = _route_handles()
    axc.legend(hc, lc, loc='lower right', bbox_to_anchor=(1.03, 0.0), borderaxespad=0.0,
               fontsize=6.0, handlelength=2.0, handletextpad=0.40, labelspacing=0.32)

    # --- (d) Single-synapse 6.45 Hz cycle-integrated NMDA contribution C_n / C_1 ---
    axd = L.axes(X[0], YB, W, H)
    vg.zero_line(axd, y=1.0)
    tr_df = d['wpb_train']
    # Slow fac. uses a solid line + odd-cycle square markers; Fast fac. uses a dashed line + even-cycle open diamonds
    # so neither curve occludes the other at overlapping points while both lines run across all 10 cycles.
    syn_specs = [
        ('B0_A', 'Ref. fac. $(0.4, 1, 20)$', C_FULL, '-', 'o', C_FULL, 3.2, 0.8, 4, None),
        ('B1_A', 'Fast fac. $(0.4, 0.5, 10)$', '#56B4E9', LS_DASH, 'D', 'white', 3.1, 0.95, 5, [1, 3, 5, 7, 9]),
        ('B1_B', 'Slow fac. $(0.4, 2, 40)$', C_REL, '-', 's', C_REL, 3.2, 0.8, 4, [0, 2, 4, 6, 8]),
        ('B2_A', 'Strong fac. $(0.2, 1.5, 20)$', C_OUT, '-', '^', C_OUT, 3.5, 0.8, 4, None),
        ('B2_B', 'Depressing $(0.6, 0.1, 160)$', C_DEP, '-', 'v', C_DEP, 3.5, 0.8, 4, None),
    ]
    for grp, lbl, col, ls, mk, mfc, ms, mew, zo, mevery in syn_specs:
        sub = tr_df[tr_df['group'] == grp].sort_values('pulse_index')
        axd.plot(sub['pulse_index'], sub['C_over_C1'], color=col, ls=ls, marker=mk,
                 markevery=mevery, mfc=mfc, mec=col, mew=mew, ms=ms, lw=1.1, label=lbl, zorder=zo)
    axd.set(xlim=(0.6, 10.4), xticks=[1, 4, 7, 10], ylim=(0.86, 2.86), yticks=[1.0, 1.5, 2.0, 2.5],
            xlabel='Cycle index at 6.45 Hz',
            ylabel=r'Cycle drive $C_n/C_1$')
    vg.g_ticks(axd, 'xy')
    axd.legend(loc='upper left', bbox_to_anchor=(0.02, 1.06), borderaxespad=0.0,
               fontsize=6.05, handlelength=2.0, handletextpad=0.45, labelspacing=0.26)

    # --- (e) Dominant frequency across target-dependent STP conditions ---
    axe = L.axes(X[1], YB, W, H)
    rng = np.random.default_rng(20261217)
    regimes = ['B0', 'B1', 'B2', 'B2_bal']
    reg_lbls = ['Homog.\nfac.', 'Heterog.\nfac.', 'Mixed\n(equal $g$)', 'Mixed\n(balanced)']
    # Unified model order across (e) and (f): Full, Output-only, Release-only, Static
    cond_specs = [
        ('dynamic', 'Full', C_FULL, 'o', True, -0.24),
        ('u_output_only', 'Output-only', C_OUT, '^', True, -0.08),
        ('u_release_only', 'Release-only', C_REL, 's', True, 0.08),
        ('static_gain', 'Static', C_STAT, 'o', False, 0.24),
    ]
    df_bf = d['wpb_freq']
    df_dg = d['wpb_dg']
    for ci_idx, (cond, lbl, col, mk, filled, dx) in enumerate(cond_specs):
        xs, ys, ylo, yhi = [], [], [], []
        for ri, reg in enumerate(regimes):
            vals = df_bf[(df_bf['regime'] == reg) & (df_bf['condition'] == cond)]['dominant_frequency_hz'].values
            m, lo, hi = _boot_ci(vals, rng)
            xs.append(ri + dx); ys.append(m); ylo.append(m - lo); yhi.append(hi - m)
        axe.errorbar(xs, ys, yerr=[ylo, yhi], ls='none', marker=mk, ms=4.0, color=col,
                     mfc=(col if filled else 'white'), mew=0.9, lw=0.95, capsize=1.5, zorder=3 + ci_idx)
    for ri, reg in [(2, 'B2'), (3, 'B2_bal')]:
        for cond, _, col, _, _, dx in cond_specs[1:]:
            sub_dg = df_dg[(df_dg['regime'] == reg) & (df_dg['condition'] == cond)]
            if len(sub_dg) > 0:
                axe.plot(ri + dx, sub_dg['dominant_frequency_hz'].mean(), marker='D', ls='none', ms=3.6,
                         color=col, mfc='white', mew=0.85, zorder=8)
    axe.set(xlim=(-0.5, 3.5), ylim=(3.4, 19.2), yticks=[4, 8, 12, 16],
            xlabel='STP condition', ylabel='Dominant frequency (Hz)')
    axe.set_xticks(range(4), reg_lbls)
    axe.tick_params(axis='x', labelsize=5.8)
    vg.categorical(axe)
    vg.g_ticks(axe, 'y')

    def _model_point_handles():
        hs, ls_ = [], []
        for _, lbl, col, mk, filled, _ in cond_specs:
            ms_ = 3.9 if mk == '^' else 3.6
            hs.append(Line2D([0], [0], marker=mk, ls='none', color=col,
                             mfc=(col if filled else 'white'), mec=col, mew=0.9, ms=ms_))
            ls_.append(lbl)
        return hs, ls_

    he, le = _model_point_handles()
    he.append(Line2D([0], [0], marker='D', ls='none', color='#555555', mfc='white', mew=0.85, ms=3.5))
    le.append(r'$\mathcal{D}_g$-matched')
    axe.legend(he, le, loc='upper left', ncol=2, fontsize=6.1, columnspacing=0.65,
               handlelength=1.1, handletextpad=0.35, labelspacing=0.38)

    # --- (f) Positional restoration F_rest(2 s) across target-dependent STP conditions ---
    axf = L.axes(X[2], YB, W, H)
    vg.zero_line(axf)
    df_br = d['wpb_rest']
    for ci_idx, (cond, lbl, col, mk, filled, dx) in enumerate(cond_specs):
        xs, ys, ylo, yhi = [], [], [], []
        for ri, reg in enumerate(regimes):
            vals = df_br[(df_br['regime'] == reg) & (df_br['condition'] == cond)
                         & (df_br['shift_kind'] == 'activity_shift')]['F_2s'].values
            m, lo, hi = _boot_ci(vals, rng)
            xs.append(ri + dx); ys.append(m); ylo.append(m - lo); yhi.append(hi - m)
        axf.errorbar(xs, ys, yerr=[ylo, yhi], ls='none', marker=mk, ms=4.0, color=col,
                     mfc=(col if filled else 'white'), mew=0.9, lw=0.95, capsize=1.5, zorder=3 + ci_idx)
    axf.set(xlim=(-0.5, 3.5), ylim=(-0.26, 0.74), yticks=[-0.2, 0, 0.2, 0.4, 0.6],
            xlabel='STP condition', ylabel=r'$F_\mathrm{rest}$(2 s)')
    axf.set_xticks(range(4), reg_lbls)
    axf.tick_params(axis='x', labelsize=5.8)
    vg.categorical(axf)
    vg.g_ticks(axf, 'y')
    hf, lf = _model_point_handles()
    axf.legend(hf, lf, loc='upper left', fontsize=6.2,
               handlelength=1.1, handletextpad=0.35, labelspacing=0.38)

    # Explicit millimetre letter grid
    LX = (1.5, 59.5, 117.5)
    LY = (106.0, 55.5)
    for ci, let in enumerate('abc'):
        L.letter(LX[ci], LY[0], let)
    for ci, let in enumerate('def'):
        L.letter(LX[ci], LY[1], let)

    return fig

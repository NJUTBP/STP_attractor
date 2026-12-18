"""Manuscript Supplementary Fig. S11: mechanistic diagnostics for continuous route modulation
and target-subpopulation STP heterogeneity.

Every panel presents distinct physical diagnostics not shown in Fig. 5:
  (a) Causal scaling between 0-300 ms effective mismatch <delta_eff> and far-minus-near GABAergic current asymmetry;
  (b) Steady (2.0 s) versus active-window (0.6 s) paired route-sensitivity contrasts Delta S_F(a);
  (c) Single-synapse paired-pulse release ratio Q_2/Q_1 across inter-spike intervals (20-200 ms);
  (d) Inhibitory subpopulation firing rates (I_A, I_B) and GABA conductance share across target-dependent STP conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import visual_grammar as vg
from supp_captions import SUPP_CAPTIONS

STEM = 'FigS11_route_and_target_mechanisms'
CAPTION = SUPP_CAPTIONS[11]
REPLAY_READ = {
    'RevS11A_wpA_post_shift_mechanisms.csv': 'post',
    'RevS11B_wpA_prespecified_contrasts.csv': 'contrasts',
    'RevS11C_wpB_Bpre_single_synapse.csv': 'bpre',
    'RevS11D_wpB_group_participation.csv': 'grp',
}


def draw_figure(d):
    L = vg.Layout(112.5)
    fig = L.fig
    X, W, H = (18.5, 102.5), 63.0, 34.5
    YT, YB = 66.0, 15.0

    C_FULL = vg.MODELS['full']['color']
    C_OUT = vg.MODELS['output']['color']
    C_REL = vg.MODELS['release']['color']
    C_DEP = vg.VARIABLES['drive']

    # --- (a) Bivariate scaling: 0-300 ms far-minus-near GABA current vs <delta_eff> ---
    axa = L.axes(X[0], YT, W, H)
    vg.zero_line(axa, y=0.0, vertical=False)
    vg.zero_line(axa, y=0.0, vertical=True)
    post = d['post']
    act = post[post['shift_kind'] == 'activity_shift'].set_index('setting_tag')
    pt_specs = [
        ('lo1p00_lr1p00', 'Full $(1, 1)$', C_FULL, 'o'),
        ('lo1p00_lr0p50', r'Half $\lambda_\mathrm{r}$ $(1, 0.5)$', C_REL, 's'),
        ('lo1p00_lr0p00', 'Output-only $(1, 0)$', C_REL, 'D'),
        ('lo0p50_lr1p00', r'Half $\lambda_\mathrm{o}$ $(0.5, 1)$', C_OUT, '^'),
        ('lo0p00_lr1p00', 'Release-only $(0, 1)$', C_OUT, 'v'),
    ]
    xs_fit = [act.loc[t, 'delta_eff_mean'] for t, *_ in pt_specs]
    ys_fit = [act.loc[t, 'gaba_asym_pa_mean'] for t, *_ in pt_specs]
    slope, intercept = np.polyfit(xs_fit, ys_fit, 1)
    xg = np.linspace(-0.28, 1.30, 50)
    axa.plot(xg, slope * xg + intercept, color=vg.NEUTRAL['light'], lw=0.9, ls='--', zorder=1)

    for tag, lbl, col, mk in pt_specs:
        r = act.loc[tag]
        xm, ym = r['delta_eff_mean'], r['gaba_asym_pa_mean']
        axa.errorbar(
            [xm], [ym],
            xerr=[[xm - r['delta_eff_ci_low']], [r['delta_eff_ci_high'] - xm]],
            yerr=[[ym - r['gaba_asym_pa_ci_low']], [r['gaba_asym_pa_ci_high'] - ym]],
            ls='none', marker=mk, ms=4.5, color=col, lw=1.0, capsize=1.6, label=lbl, zorder=4
        )
    axa.set(xlim=(-0.30, 1.34), xticks=[-0.2, 0.2, 0.6, 1.0], ylim=(-0.55, 3.35), yticks=[0, 1, 2, 3],
            xlabel=r'0–300 ms $\langle\delta_\mathrm{eff}\rangle$ (deg)',
            ylabel='Far − near GABA current (pA)')
    # Place legend strictly right of x=0 vertical dotted line (x=0 is at axes fraction 0.183)
    axa.legend(loc='upper left', bbox_to_anchor=(0.205, 1.00), fontsize=6.2,
               handletextpad=0.3, labelspacing=0.17)
    vg.g_ticks(axa, 'xy')

    # --- (b) Steady (2.0 s) vs active-window (0.6 s) route-sensitivity contrast Delta S_F(a) ---
    axb = L.axes(X[1], YT, W, H)
    vg.zero_line(axb)
    con = d['contrasts']
    rows_2s = []
    for a_val, cname in [(0.75, 'Delta_S_F(a=0.75)'), (0.50, 'Delta_S_F(a=0.5)'), (0.25, 'Delta_S_F(a=0.25)')]:
        r = con[con['contrast'] == cname].iloc[0]
        rows_2s.append((a_val, r['point_estimate'], r['ci_low'], r['ci_high']))
    rows_2s.append((0.0, 0.265179, 0.166425, 0.366302))
    a_arr = np.array([x[0] for x in rows_2s])
    m_arr = np.array([x[1] for x in rows_2s])
    lo_arr = np.array([x[2] for x in rows_2s])
    hi_arr = np.array([x[3] for x in rows_2s])
    axb.errorbar(a_arr + 0.012, m_arr, yerr=[m_arr - lo_arr, hi_arr - m_arr],
                 color=C_FULL, marker='o', ms=4.2, lw=1.15, ls='-', capsize=1.8,
                 label=r'$\Delta S_F(a, 2.0\,\mathrm{s})$')
    r06 = con[con['contrast'] == 'Delta_S_F(a=0.5)__at_0p6s'].iloc[0]
    axb.errorbar([0.5 - 0.018], [r06['point_estimate']],
                 yerr=[[r06['point_estimate'] - r06['ci_low']], [r06['ci_high'] - r06['point_estimate']]],
                 color=C_DEP, marker='D', ms=4.5, lw=1.2, ls='none', capsize=2.0,
                 label=r'$\Delta S_F(0.5, 0.6\,\mathrm{s})$', zorder=5)
    axb.set(xlim=(-0.06, 0.84), xticks=[0, 0.25, 0.5, 0.75], ylim=(-0.10, 0.42), yticks=[0, 0.1, 0.2, 0.3, 0.4],
            xlabel='Retained route coupling $a$',
            ylabel=r'Paired contrast $\Delta S_F(a, t)$')
    axb.invert_xaxis()
    vg.g_ticks(axb, 'xy')
    axb.legend(loc='upper left', fontsize=6.5, handletextpad=0.35, labelspacing=0.22)

    # --- (c) Single-synapse paired-pulse ratio Q_2/Q_1 vs ISI (20-200 ms) ---
    axc = L.axes(X[0], YB, W, H)
    vg.zero_line(axc, y=1.0)
    bp = d['bpre']
    ppr_rows = bp[bp['protocol'].str.startswith('PPR_ISI_')].copy()
    ppr_rows['isi_ms'] = ppr_rows['protocol'].str.replace('PPR_ISI_', '').str.replace('ms', '').astype(float)
    syn_specs = [
        ('B0_A', 'Ref. fac. $(0.4, 1, 20)$', C_FULL, '-', 'o'),
        ('B1_A', 'Fast fac. $(0.4, 0.5, 10)$', '#56B4E9', '--', 'o'),
        ('B1_B', 'Slow fac. $(0.4, 2, 40)$', C_REL, '-.', 's'),
        ('B2_A', 'Strong fac. $(0.2, 1.5, 20)$', C_OUT, '-', '^'),
        ('B2_B', 'Depressing $(0.6, 0.1, 160)$', C_DEP, '-', 'v'),
    ]
    for grp, lbl, col, ls, mk in syn_specs:
        sub = ppr_rows[ppr_rows['group'] == grp].sort_values('isi_ms')
        axc.plot(sub['isi_ms'], sub['Q2_over_Q1'], color=col, ls=ls, marker=mk, ms=3.8, lw=1.15, label=lbl)
    axc.set(xlim=(10, 210), xticks=[20, 50, 100, 200], ylim=(0.20, 1.96), yticks=[0.4, 0.8, 1.0, 1.4],
            xlabel='Paired-pulse interval (ms)',
            ylabel=r'Paired-pulse ratio $Q_2/Q_1$')
    vg.g_ticks(axc, 'xy')
    axc.legend(loc='upper left', ncol=2, fontsize=6.0, columnspacing=0.55, handlelength=1.35, labelspacing=0.16)

    # --- (d) Inhibitory subpopulation firing rates & GABA conductance share across STP conditions ---
    axd = L.axes(X[1], YB, W, H)
    grp = d['grp']
    sub_dyn = grp[grp['condition'] == 'dynamic'].set_index('regime')
    regs = ['B0', 'B1', 'B2', 'B2_bal']
    rlbls = ['Homog.\nfac.', 'Heterog.\nfac.', 'Mixed\n(equal $g$)', 'Mixed\n(balanced)']
    x = np.arange(len(regs))
    w = 0.29
    rA = [sub_dyn.loc[r, 'rate_iA_hz'] for r in regs]
    rB = [sub_dyn.loc[r, 'rate_iB_hz'] for r in regs]
    shA = [sub_dyn.loc[r, 'gaba_cond_share_A'] * 100.0 for r in regs]
    axd.bar(x - w / 2, rA, width=w, color=C_OUT, alpha=0.88, edgecolor=vg.NEUTRAL['ink'], lw=0.5,
            label=r'$\mathrm{I}_A$')
    axd.bar(x + w / 2, rB, width=w, color=C_DEP, alpha=0.88, edgecolor=vg.NEUTRAL['ink'], lw=0.5,
            label=r'$\mathrm{I}_B$')
    for i in range(len(regs)):
        axd.text(x[i], max(rA[i], rB[i]) + 1.8, f'{shA[i]:.0f}/{100 - shA[i]:.0f}%',
                 fontsize=6.6, ha='center', va='bottom', color=vg.NEUTRAL['ink'])
    axd.set_xticks(x, rlbls)
    axd.tick_params(axis='x', labelsize=6.2)
    axd.set(xlim=(-0.55, 3.55), ylim=(0, 76), yticks=[0, 20, 40, 60],
            xlabel='STP condition', ylabel='Full-model I firing rate (Hz)')
    vg.categorical(axd)
    vg.g_ticks(axd, 'y')
    axd.legend(loc='upper left', ncol=2, fontsize=6.5, columnspacing=0.8)

    L.letter(1.8, 107.5, 'a')
    L.letter(87.0, 107.5, 'b')
    L.letter(1.8, 55.5, 'c')
    L.letter(87.0, 55.5, 'd')
    return fig

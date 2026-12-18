"""Manuscript Supplementary Fig. S12: velocity-driven bump motion, trailing synaptic-reference lag,
moving perturbation recovery, and target-tracking trade-off under signed I->E kernel shifts.

  (a) Steady bump phase velocity across signed I->E kernel shifts delta in [-8, +8] deg (velocity calibration);
  (b) Trailing effective-reference lag <phi_s - psi_eff> across signed kernel shifts delta in [-4, +4] deg ;
  (c) Moving restoration fraction F_rest^mov(t) for t >= 0.4 s (free of pre-shift spikes in the 400-ms trailing window)
      after +-11.25 deg activity-only shifts during delta = +-1 deg motion ;
  (d) Post-perturbation 0.4-2.0 s RMSE (150-ms centered readout) relative to the common uncalibrated static-model reference trajectory versus each model's own steady-velocity trajectory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import visual_grammar as vg
from supp_captions import SUPP_CAPTIONS

STEM = 'FigS12_velocity_driven_navigation'
CAPTION = SUPP_CAPTIONS[12]
REPLAY_READ = {
    'RevS12A_wpD_D0_prescan.csv': 'd0',
    'RevS12B_wpD_D1_by_trial.csv': 'd1',
    'RevS12C_wpD_D2_time_courses.csv': 'd2',
    'RevS12D_wpD_D3_common_target_by_trial.csv': 'd3_common',
    'RevS12D_wpD_D3_own_gain_contrasts.csv': 'd3_own',
}


def _boot_ci(vals, rng, n_boot=4000):
    vals = np.asarray(vals, dtype=float)
    m = float(np.mean(vals))
    bs = np.mean(vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))], axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def draw_figure(d):
    L = vg.Layout(110.0)
    fig = L.fig
    X, W, H = (18.5, 102.5), 63.0, 34.5
    YT, YB = 63.5, 12.5

    cond_specs = [
        ('dynamic', vg.MODELS['full']),
        ('u_output_only', vg.MODELS['output']),
        ('u_release_only', vg.MODELS['release']),
        ('static_gain', vg.MODELS['static']),
    ]

    # --- (a) Bidirectional bump velocity across signed kernel shift delta ---
    axa = L.axes(X[0], YT, W, H)
    vg.zero_line(axa, y=0.0, vertical=False)
    vg.zero_line(axa, y=0.0, vertical=True)
    d0 = d['d0']
    for cond, enc in cond_specs:
        sub = d0[d0['condition'] == cond].sort_values('delta_shift_deg')
        axa.plot(sub['delta_shift_deg'], sub['mean_v'], color=enc['color'], ls=enc['ls'],
                 marker=enc['marker'], ms=3.8, mfc=vg.marker_face(enc), mec=enc['color'], mew=0.8,
                 lw=1.15, label=enc['label'])
    axa.set(xlim=(-8.6, 8.6), xticks=[-8, -4, 0, 4, 8], ylim=(-72, 72), yticks=[-60, -30, 0, 30, 60],
            xlabel=r'Signed kernel shift $\delta$ (deg)',
            ylabel=r'Bump velocity (deg s$^{-1}$)')
    vg.g_ticks(axa, 'xy')
    axa.legend(loc='upper left', fontsize=6.6, handlelength=1.7, labelspacing=0.18)

    # --- (b) Trailing reference lag <phi_s - psi_eff> across moving drives delta in [-4, +4] ---
    axb = L.axes(X[1], YT, W, H)
    vg.zero_line(axb, y=0.0, vertical=False)
    vg.zero_line(axb, y=0.0, vertical=True)
    d1 = d['d1']
    deltas = [-4.0, -1.0, 0.0, 1.0, 4.0]
    rng = np.random.default_rng(20261217)
    for cond, enc in cond_specs:
        sub_c = d1[d1['condition'] == cond]
        ms_l, lo_l, hi_l = [], [], []
        for dl in deltas:
            vals = sub_c[np.isclose(sub_c['delta_shift_deg'], dl)]['mean_phi_minus_psi_eff_deg'].values
            m, lo, hi = _boot_ci(vals, rng)
            ms_l.append(m); lo_l.append(m - lo); hi_l.append(hi - m)
        axb.errorbar(deltas, ms_l, yerr=[lo_l, hi_l], color=enc['color'], ls=enc['ls'],
                     marker=enc['marker'], ms=3.9, mfc=vg.marker_face(enc), mec=enc['color'], mew=0.8,
                     lw=1.15, capsize=1.6)
    axb.set(xlim=(-4.5, 4.5), xticks=[-4, -1, 0, 1, 4], ylim=(-0.78, 0.78), yticks=[-0.6, -0.3, 0, 0.3, 0.6],
            xlabel=r'Signed kernel shift $\delta$ (deg)',
            ylabel=r'Mean lag $\varphi_s - $' + vg.psi('eff') + ' (deg)')
    vg.g_ticks(axb, 'xy')

    # --- (c) Moving restoration time course F_rest^mov(t) at |delta| = 1 deg (t >= 0.4 s, pure post-shift window) ---
    axc = L.axes(X[0], YB, W, H)
    vg.zero_line(axc)
    d2 = d['d2']
    d2_act = d2[(d2['shift_kind'] == 'activity_shift') & (d2['dt_s'] >= 0.40 - 1e-9)]
    for cond, enc in cond_specs:
        sub = d2_act[d2_act['condition'] == cond].sort_values('dt_s')
        if len(sub) == 0:
            continue
        axc.fill_between(sub['dt_s'], sub['ci_low'], sub['ci_high'], color=enc['color'], alpha=0.14, lw=0)
        axc.plot(sub['dt_s'], sub['mean_F_mov'], color=enc['color'], ls=enc['ls'], lw=1.2, label=enc['label'])
    axc.set(xlim=(0.40, 2.50), xticks=[0.4, 1.0, 1.5, 2.0, 2.5], ylim=(-0.08, 0.44), yticks=[0, 0.1, 0.2, 0.3, 0.4],
            xlabel='Time after moving shift (s)',
            ylabel=r'$F_\mathrm{rest}^\mathrm{mov}(t)$')
    vg.g_ticks(axc, 'xy')
    axc.legend(loc='upper left', ncol=2, fontsize=6.4, columnspacing=0.8, handlelength=1.6, labelspacing=0.18)

    # --- (d) Direct trade-off comparison: Common uncalibrated target RMSE vs Own-gain target RMSE ---
    axd = L.axes(X[1], YB, W, H)
    axd.axhline(11.25, color=vg.NEUTRAL['mid'], ls=':', lw=vg.LW['ref'], zorder=0)
    d3c = d['d3_common']
    d3c_150 = d3c[d3c['readout'].str.contains('150ms')]
    d3o = d['d3_own'].set_index('contrast')
    own_keys = {
        'dynamic': 'Full_own_gain_RMSE_deg',
        'u_output_only': 'Output_own_gain_RMSE_deg',
        'u_release_only': 'Release_own_gain_RMSE_deg',
        'static_gain': 'Static_own_gain_RMSE_deg',
    }
    for idx_c, (cond, enc) in enumerate(cond_specs):
        # Common uncalibrated target RMSE (filled markers, left offset)
        vals_c = d3c_150[d3c_150['condition'] == cond].groupby('seed')['rmse_target_0p4_2s_raw_deg'].mean().values
        mc, loc_, hic = _boot_ci(vals_c, rng)
        axd.errorbar([idx_c - 0.14], [mc], yerr=[[mc - loc_], [hic - mc]],
                     ls='none', marker='o', ms=4.4, color=enc['color'], mfc=enc['color'],
                     mec=enc['color'], mew=0.85, lw=1.1, capsize=1.8, zorder=4)
        # Own-gain-calibrated target RMSE (open diamonds, right offset)
        ro = d3o.loc[own_keys[cond]]
        mo, loo, hio = ro['mean'], ro['ci_low'], ro['ci_high']
        axd.errorbar([idx_c + 0.14], [mo], yerr=[[mo - loo], [hio - mo]],
                     ls='none', marker='D', ms=4.2, color=enc['color'], mfc='white',
                     mec=enc['color'], mew=0.95, lw=1.1, capsize=1.8, zorder=5)

    axd.set_xticks(range(4), ['Full', 'Output-\nonly', 'Release-\nonly', 'Static'])
    axd.set(xlim=(-0.5, 3.5), ylim=(6.8, 25.0), yticks=[8, 12, 16, 20, 24],
            ylabel='Tracking RMSE (deg)')
    vg.categorical(axd)
    vg.g_ticks(axd, 'y')
    hd = [
        Line2D([0], [0], ls='none', marker='o', ms=4.3, color='#444444', mfc='#444444', label='Static-model reference'),
        Line2D([0], [0], ls='none', marker='D', ms=4.1, color='#444444', mfc='white', mew=0.95, label='Own-velocity reference'),
    ]
    axd.legend(handles=hd, loc='upper right', fontsize=6.4, handletextpad=0.35, labelspacing=0.20)

    L.letter(1.8, 105.0, 'a')
    L.letter(87.0, 105.0, 'b')
    L.letter(1.8, 53.0, 'c')
    L.letter(87.0, 53.0, 'd')
    return fig

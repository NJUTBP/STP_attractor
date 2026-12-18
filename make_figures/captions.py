# -*- coding: utf-8 -*-
"""Main-figure legends for the manuscript (Figs. 1-5)."""

CAPTIONS = {
    'Fig1': (
        'Fig. 1. Persistent activity and theta-band oscillations in the full model at the reference '
        'point and σ_η = 90 pA. (a) Network schematic. (b) Spatiotemporal firing pattern '
        'of E neurons (left; black bar indicates cue presentation) and mean firing rate of each E '
        'neuron over 1–8 s (right). Gray bar, the interval expanded in (c), (e), and (f). (c) '
        'Spatiotemporal firing patterns of E (top) and I (bottom) neurons. (d) Power spectral density '
        'for I_inh recorded over 1–8 s, with the primary peak at f_0 = 5.08 Hz and harmonics at 2f_0 '
        'and 3f_0; bar, 4–12 Hz. (e, f) Heat maps showing the temporal evolution of each E neuron’s '
        'facilitation (e) and depletion (f) variables reconstructed from the recorded spike trains. '
        'The color scales start at U and 0, respectively; a square-root color scale is used for D_i.'
    ),
    'Fig2': (
        'Fig. 2. Oscillation frequencies in route-isolated models and their dependence on the release '
        'fraction. (a) Schematic of the output and release routes through which the facilitation '
        'variable affects E→I transmission. (b) Mean-subtracted inhibitory currents from example '
        'trials (common scale bar, 0.5 nA). (c) Dominant frequencies of the output-only and '
        'release-only models versus the full-model frequency across 42 (τ_f, τ_r) settings '
        '(means over four trials). Dotted line, identity line; black circles, reference point. (d) '
        'STP-modulated NMDA-mediated contribution, c(t) = u^+ s^NMDA(t)[1 − ρ exp(−t/τ_r)], for a '
        'single E neuron firing at the reference frequency, normalized to its peak value without '
        'depletion. Results are shown for ρ = U (= 0.4) and ρ = ū_rel (= 0.89). (e) F(ρ, τ_r, p̄) as '
        'a function of ρ for τ_r = 5, 20, and 80 ms (each point is averaged over four trials). The '
        'upward-pointing triangle and large circle indicate the output-only and full models, '
        'respectively, at the reference point. (f) Self-consistent frequencies predicted by '
        'f = F[u^+(f), τ_r, p̄] versus the corresponding full-model frequencies for the (τ_f, τ_r) '
        'sweep (filled markers; symbols as in e) and the U sweep (open squares). Dotted line, '
        'identity line.'
    ),
    'Fig3': (
        'Fig. 3. Positional correction after activity-only and selective STP-state shifts in the full '
        'model. (a–c) Example trial [black circles in (d)] following shifts of neuronal activity '
        'alone (a), activity and {u_i} (b), or activity and {R_i} (c). Top: Angular intervals '
        'corresponding to values above half the maximum for each 180°-folded and averaged profile: '
        's_i^NMDA (blue), u_i − U (orange), and D_i (green), measured 10 ms after the shift. '
        'Bottom: Angular displacements of φ_s and ψ_u relative to the corresponding unshifted '
        'trajectories, sampled every 10 ms. (d) F_rest(2 s) across the 16 trials. Points represent '
        'individual trials, and bars indicate means. Lines connect the paired activity-only and '
        'activity + {u_i} measurements for each trial.'
    ),
    'Fig4': (
        'Fig. 4. Route dependence of positional correction and dynamics of the effective synaptic '
        'reference following 11.25° activity-only shifts. (a) F_rest(2 s) across the 16 trials '
        '(same symbol conventions as in Fig. 3(d)). Lines connect the output-only and release-only '
        'values from each trial. (b) Time courses of F_rest(t) with the {u_i} profile free (open '
        'markers) or clamped at its pre-shift values (filled markers), calculated from spike counts '
        'in a trailing 150-ms window (T_w = 150 ms). Shading, 95% CIs for the clamped conditions '
        '(16 trials; 15 for the release-only clamp contrast). (c) Angular displacements of φ_s, '
        'ψ_eff, ψ_u, and ψ_D relative to the corresponding unshifted trajectories in the full model '
        '(means across 16 trials, plotted at 20-ms intervals). The lower panel shows δ_eff (shading '
        'in both panels, pointwise 95% CIs for φ_s, ψ_eff, and δ_eff).'
    ),
    'Fig5': (
        'Fig. 5. Oscillation frequency and positional correction under graded route attenuation '
        'and target-dependent STP at E→I synapses (16 paired trials per setting). '
        '(a) Dominant oscillation frequency across single-axis sweeps of λ_o (at λ_r = 1) and '
        'λ_r (at λ_o = 1) at matched mean efficacy. Open diamond, (0.5, 0.5); open triangle and '
        'square at 0.5, contribution-matched controls for (0.5, 1) and (1, 0.5). '
        '(b) Normalized cycle-averaged E→I synaptic contribution waveforms G(φ)/⟨G⟩ over 1–7 s. '
        '(c) Restoration fraction F_rest(2 s) after 11.25° activity-only shifts across graded route '
        'attenuation. (d) Single-synapse normalized cycle-integrated NMDA contribution C_n/C_1 '
        'across 10-pulse trains at 6.45 Hz for the tested (U, τ_f in s, τ_r in ms) parameter triples. '
        '(e) Dominant oscillation frequencies of the full, output-only, release-only, and static '
        'models across target-dependent STP conditions (homogeneous facilitation, heterogeneous '
        'facilitation, mixed facilitation and depression with equal baseline conductances, and '
        'conductance-balanced mixed STP); open diamonds, subpopulation contribution-matched controls. '
        '(f) Restoration fraction F_rest(2 s) after 11.25° activity-only shifts '
        'across the same four STP conditions. Error bars in (a), (c), (e), and (f), 95% bootstrap CIs.'
    ),
}

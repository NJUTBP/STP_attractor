# STP_attractor

Code and bundled source data accompanying:

> **Dual Routes of Synaptic Facilitation Regulate Theta Oscillations and Transient Bump Correction**  
> Boyuan Li, Ruizhi Xiao, Jian Zhang, Wei Wang*, and Feng Liu*

Implements a spiking excitatory–inhibitory (E–I) continuous-attractor ring network with Tsodyks–Markram short-term synaptic plasticity (STP) at E→I synapses, separating postsynaptic efficacy scaling (**output route**) from spike-driven resource depletion (**release route**). Reproduces **Figures 1–5** and **Supplementary Figures S1–S12** directly from bundled source tables or full network simulations.

## 1. Setup

Requires Python 3.10+ (tested on 3.11):

```bash
python -m pip install -r requirements.txt
```

## 2. Reproduce All Figures

Generate all main-text (`Figure1_final`–`Figure5_final`) and supplementary (`FigS1_final`–`FigS12_final`) figures (vector PDF and 600-dpi PNG) from bundled source tables without re-running simulations:

```bash
python make_figures/render_all_figures.py --output outputs/figures
```

*(Convenience wrappers `./run_all_figures.sh` and `RUN_ALL_FIGURES.bat` are also provided.)*

To redraw specific figures only:

```bash
python make_figures/tools/replay_figures.py --figures 3 4 5 --output outputs/replay_main
python make_suppfigures/tools/replay_supplementary_figures.py --figures 7 8 11 12 --output outputs/replay_supp
```

## 3. Tests & Simulations

Verify installation with the test suite and a quick single-trial smoke run:

```bash
python -m pytest
python scripts/run_single.py --config config/smoke.toml --condition dynamic --seed 0 --output results/smoke_run.npz
```

<details>
<summary><strong>Extended simulation protocols (click to expand)</strong></summary>

All scripts support `--help` and resumable trial-level checkpointing:

```bash
# Graded route attenuation (Sec. 3.5, S12; Fig. 5a–c, S11a–b, Table S4)
python protocols/graded_routes/run_graded_routes.py --workers 16

# Target-dependent STP across two I subpopulations (Sec. 3.5, S13; Fig. 5d–f, S11c–d, Table S5)
python protocols/target_dependent_stp/run_target_dependent_stp.py --workers 16

# Driven bump motion under signed I→E kernel shifts (Sec. 3.6, S14; Fig. S12, Table S6)
python protocols/driven_motion/run_driven_motion.py --workers 16

# Finite-time apparent diffusivity & time-lag MSD diagnostics (Sec. 3.4, S7; Fig. S8)
python protocols/diffusion_analysis/plot_diffusion_diagnostics.py --output-dir outputs/diffusion_diagnostics

# Baseline utilization U sweep, contribution-matched controls, and fixed-release networks (Sec. 3.2, S9–S11)
python protocols/utilization_sweep/run_u_sweep.py --plan
python protocols/contribution_matched/run_contribution_matched.py --help
python protocols/release_fraction/run_release_fraction.py --plan
```

</details>

## 4. Repository Structure

| Directory | Contents |
| :--- | :--- |
| `model/`, `config/` | Spiking LIF E–I ring network, Tsodyks–Markram STP, state-shift operators, and TOML parameter configs |
| `experiment/`, `scripts/` | Core route-isolation, frozen-profile, parameter-sweep, and displacement protocols |
| `phase16/` | Facilitation-profile clamping, effective synaptic reference ($\psi_{\mathrm{eff}}$), and reduced 2D dynamics (Sec. 3.4) |
| `protocols/` | Extended circuit analyses and control suites (graded routes, target-dependent STP, driven motion, diffusion, $U$ sweeps, controls) |
| `analysis/`, `plot/`, `io_utils/`, `utils/` | Spectral/theta PSD, population-vector readout, paired bootstrap statistics, and I/O helpers |
| `make_figures/`, `make_suppfigures/` | Plotting scripts, vector schematics, and bundled source tables for Figs. 1–5 and S1–S12 |
| `model_sweep_tables/`, `outputs/figures/` | Pre-computed summary tables (CSV/JSON) and pre-rendered publication figures |
| `tests/` | Unit, protocol-invariant, and figure-panel test suites (`pytest`) |

## License

MIT License. See [LICENSE](LICENSE) for details.

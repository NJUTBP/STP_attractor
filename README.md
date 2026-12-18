# STP_attractor

Simulation, analysis, and figure-reproduction code accompanying the manuscript:

> **Dual Routes of Synaptic Facilitation Regulate Theta Oscillations and Transient Bump Correction**
> Boyuan Li, Ruizhi Xiao, Jian Zhang, Wei Wang*, and Feng Liu*

This repository implements a spiking excitatory–inhibitory (E–I) continuous-attractor ring network with Tsodyks–Markram short-term synaptic plasticity (STP) at E→I synapses, separating the postsynaptic efficacy scaling (**output route**) and spike-driven resource depletion (**release route**) of synaptic facilitation. It includes all network simulation protocols, mathematical and numerical invariant tests, and bundled source tables required to reproduce main-text **Figures 1–5** and **Supplementary Figures S1–S12** in one command.

## 1. Environment Setup

Python 3.10+ (tested with Python 3.11) is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
```

## 2. One-Click Figure Reproduction

To regenerate all **5 main-text figures** (`Figure1_final`–`Figure5_final`) and **12 supplementary figures** (`FigS1_final`–`FigS12_final`) as vector PDFs and 600-dpi PNGs from the bundled source tables without launching multi-hour network simulations:

```bash
# Linux / macOS
./run_all_figures.sh

# Windows
RUN_ALL_FIGURES.bat

# Or directly via Python (custom output directory optional)
python make_figures/render_all_figures.py --output outputs/figures
```

To redraw individual main-text or supplementary figures selectively:

```bash
python make_figures/tools/replay_figures.py --figures 3 4 5 --output outputs/replay_main
python make_suppfigures/tools/replay_supplementary_figures.py --figures 7 8 11 12 --output outputs/replay_supp
```

## 3. Running Simulations and Unit Tests

Run the full unit, protocol-invariant, and figure-panel test suite:

```bash
python run_all_tests.py
# or simply:
python -m pytest
```

Run a quick single-trial smoke simulation to verify the installation:

```bash
python scripts/run_single.py --config config/smoke.toml --condition dynamic --seed 0 --output results/smoke_run.npz
```

Run extended simulation protocols (each script supports `--help` and resumable trial-level checkpointing):

```bash
# Graded route attenuation (Sec. 3.5, Sec. S12, Fig. 5a-c, Fig. S11a-b, Table S4)
python protocols/graded_routes/run_graded_routes.py --workers 16

# Target-dependent STP across two inhibitory subpopulations (Sec. 3.5, Sec. S13, Fig. 5d-f, Fig. S11c-d, Table S5)
python protocols/target_dependent_stp/run_target_dependent_stp.py --workers 16

# Driven bump motion under signed I->E kernel shifts (Sec. 3.6, Sec. S14, Fig. S12, Table S6)
python protocols/driven_motion/run_driven_motion.py --workers 16

# Finite-time apparent diffusivity and stationary time-lag MSD diagnostics (Sec. 3.4, Sec. S7, Fig. S8)
python protocols/diffusion_analysis/plot_diffusion_diagnostics.py --output-dir outputs/diffusion_diagnostics

# Baseline utilization U sweep, contribution-matched controls, and fixed-release networks (Secs. 3.2, S9-S11)
python protocols/utilization_sweep/run_u_sweep.py --plan
python protocols/contribution_matched/run_contribution_matched.py --help
python protocols/release_fraction/run_release_fraction.py --plan
```

## 4. Repository Structure

| Directory | Description |
| :--- | :--- |
| `model/` | Spiking LIF E–I ring network, periodic Gaussian connectivity, Tsodyks–Markram STP dynamics, and state-shift operators |
| `config/` | TOML parameter configurations (`phase4_causal.toml` reference point, parameter-grid configs, `smoke.toml`) and typed schema |
| `experiment/`, `scripts/` | Route-isolation, frozen-profile, parameter-sweep, and selective state-displacement simulation protocols |
| `phase16/` | Facilitation-profile clamping, effective synaptic reference ($\psi_{\mathrm{eff}}$) kinematics, and two-variable reduced dynamics (Sec. 3.4) |
| `protocols/` | Extended circuit and control protocols: `graded_routes/`, `target_dependent_stp/`, `driven_motion/`, `diffusion_analysis/`, `contribution_matched/`, `utilization_sweep/`, `efficacy_stats/`, `release_fraction/`, `release_reduction/`, `noisy_rhythm/`, and `verification/` |
| `analysis/`, `plot/`, `io_utils/`, `utils/` | Spectral/PSD theta analysis, axial population-vector readout, paired bootstrap statistics, and file I/O helpers |
| `make_figures/` | Publication figure scripts for **Figures 1–5**, vector circuit schematics (`assets/`), and figure source tables (`source_data/`) |
| `make_suppfigures/` | Publication figure scripts for **Supplementary Figures S1–S12** and bundled source tables (`source_data/`, `bundled_data/`) |
| `model_sweep_tables/` | Pre-computed parameter-sweep and extended-protocol summary tables (CSV/JSON) |
| `outputs/figures/` | Pre-rendered PDF and PNG files for Figures 1–5 and Supplementary Figures S1–S12 |
| `tests/` | Core network, connectivity, STP route, clamping, and statistical unit tests (executed together with `protocols/` and `make_figures/tests/` via `pytest`) |

Repository URL: https://github.com/NJUTBP/STP_attractor

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

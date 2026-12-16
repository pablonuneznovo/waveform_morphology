# Reproducing the paper figures

This folder contains the simulation code, connectome matrix, schematics, and empirical analysis scripts for Figures 1-7 and Supplementary Figures S1-S13 of the paper.

## Contents

- `figure_1.py` - Figure 1: single-node waveform morphology, two-node spectral and directed connectivity, local-versus-bivariate irreversibility, and the two-dimensional identifiability map.
- `figure_2.py` - Figure 2: global irreversibility across network reciprocity, synaptic asymmetry, and network size.
- `figure_3.py` - Figure 3: phase-dependent perturbation responses and interaction shifts.
- `figure_4.py` - Figure 4: global and anterior inhibitory kinetic slowing on the empirical 90-region AAL connectome.
- `supplementary_figure_1.py` - Supplementary Figure S1: band-averaged imaginary coherency across supercritical operating points.
- `supplementary_figure_2.py` - Supplementary Figure S2: heterogeneous local synaptic kinetics under symmetric structural coupling.
- `supplementary_figure_3.py` - Supplementary Figure S3: estimated gPDC across autoregressive model orders ($p = 2\text{--}150$).
- `supplementary_figure_4.py` - Supplementary Figure S4: equivalence between linearised and direct sigmoidal inter-node coupling.
- `supplementary_figure_5.py` - Supplementary Figure S5: fast, intermediate, and slow synaptic kinetics in coupled perturbations.
- `supplementary_figure_10.py` - Supplementary Figure S10: sensitivity of bivariate time-irreversibility to the lag.
- `lib/` - shared model integrators, spectral estimators, connectome helpers, and heterogeneous-kinetics routines.
- `data/SC_AAL90.mat` and `data/AAL_labels.mat` - empirical 90-region AAL structural connectivity matrix (Tzourio-Mazoyer et al., 2002, and Deco et al., 2017) and region labels used in Figure 4.
- `abstracts/Figure 1.png` through `abstracts/Figure 4.png` - schematic panels used in Figures 1-3.
- `requirements.txt` - Python dependencies.
- `empirical/` - human sEEG and macaque ECoG analysis code for Figures 5-7 and Supplementary Figures S6-S9 and S11-S13.

All modelling figure scripts (`figure_1.py` through `figure_4.py`, `supplementary_figure_1.py` through `supplementary_figure_5.py`, and `supplementary_figure_10.py`) run standalone from this folder without participant recordings.

## Python setup and execution

Python 3.11 was used to run the scripts. From this folder:

```bash
python -m pip install -r requirements.txt
python figure_1.py
python figure_2.py
python figure_3.py
python figure_4.py
python supplementary_figure_1.py
python supplementary_figure_2.py
python supplementary_figure_3.py
python supplementary_figure_4.py
python supplementary_figure_5.py
python supplementary_figure_10.py
```

The scripts write 600 dpi PNG and SVG files to `figures/`, named `fig1` through `fig4`, `figS1` through `figS5`, and `figS10`, and cache intermediate simulation arrays in `cache/`. Figures 1-4 and the supplementary analyses reproduce the simulations from scratch on first run and may take several minutes depending on CPU core count.

The empirical analyses have separate data requirements and setup instructions in [`empirical/README.md`](empirical/README.md).

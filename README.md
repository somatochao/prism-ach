# Cortical acetylcholine imaging across layers analysis

This repository contains the preprocessing, quantitative analysis, and figure
rendering code used for the accompanying laminar ACh imaging study.

## Repository structure

```text
00_two_photon_preprocessing/  MATLAB and Python two-photon preprocessing
01_analyses/                  Main analyses
02_figure1/                   Figure 1 and Supplementary Figures 1–3
03_figure2/                   Figure 2 and Supplementary Figure 4
04_figure3/                   Figure 3 and Supplementary Figures 5–7
05_figure4/                   Figure 4 and Supplementary Figures 8–10
```

The figure folders contain rendering scripts only. Analytical workflows
are centralized in `01_analyses` so that analysis and presentation remain
separate.


## Data

The scripts currently expect the released data, including:

- row-resolved dF/F time series and session metadata;
- processed FaceMap facial-motion and pupil traces;
- standardized 100-row depth profiles and session/animal indices;
- compact plot-ready NPZ and CSV files used by the figure renderers.

The large two-dimensional prism movies are not included because of their size.
They are available from the authors on reasonable request.

## Software requirements

The code was organized and tested with Python 3.11. The principal Python
dependencies are:

```text
numpy
scipy
scikit-learn
matplotlib
```

The preprocessing workflow additionally requires MATLAB, Scanbox utilities, and access to the original SBX recordings when starting from raw imaging data.

## Preprocessing

`00_two_photon_preprocessing` contains the MATLAB tools used to define prism masks and cortical orientation axes and the Python workflow used to align, resample, baseline-correct, and export row-resolved dF/F data.

The main analyses do not require the large intermediate 2-D movies; they use the available row-resolved data.

## Main analyses

Run analysis scripts from `01_analyses`. Important entry points are:

- `run_clustering.py` — PCA, signed-split NMF, and full-dimensional K-means
  sweeps for K=2–10, including temporal-shuffle controls;
- `boundary_detection.py` — animal-bootstrap laminar boundary detection;
- `transition_enrichment.py` — transition enrichment, count balancing,
  centroid distance, travel distance, and transition-associated dF/F change;
- `run_diffusion.py` — anisotropic PC-space diffusion null and overlap,
  transition-probability, and enrichment-distance quantification;
- `transition_fluorescence.py` — global and layer-resolved transition
  fluorescence changes and reliability-ceiling analysis;
- `ROC.py` and `modulation_index.py` — motif-related behavioral analyses;
- `behavior_encoding.py` — depth- and layer-resolved raised-cosine ridge
  models for GRAB-ACh and mutant animals;
- `motif_reconstruction.py` — behavioral-kernel motif reconstruction and
  motif-label permutation control;
- `interlaminar_prediction.py` — bidirectional interlaminar prediction and
  low-pass cutoff analysis.

Please cite the associated publication when using this code or its derived
data.

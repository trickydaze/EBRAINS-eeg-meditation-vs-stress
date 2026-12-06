# preprocessing_check — independent check of the ds003969 preprocessing

Author: Simone (branch `simone/preprocessing-check`). Status: 6 Dec 2026, 3 subjects.

This folder re-implements, as a parametrised script, the preprocessing in
`Pre-processing/sub-001_preprocessing.ipynb` (Nauman, commit `716befc`). It then varies one choice at a time
to see how much the planned biomarkers depend on it. It does **not** replace the original notebook: the
`nauman` pipeline is meant to reproduce it.

## What is here

| File | Purpose |
|---|---|
| `config.yaml` | All parameters (copied from the notebook), subjects, pipelines/variants, biomarker definitions |
| `pipeline.py` | Preprocessing: `nauman` (exact reproduction) and `mastoid` pipelines, plus the derived `ocular_only` and `csd` variants |
| `compare_nauman.py` | Compares the reproduction with the QC tables and ICA committed in `Pre-processing/results/sub-001` |
| `check_aux_channels.py` | Where were EXG1–EXG8 placed? Peripheral physiology (ECG on EXG7, GSR, respiration) per run |
| `biomarkers.py` | Epochs per condition, PSD per condition, FMθ / posterior α / (high) β, sensitivity to the variant |
| `ebrains_interop.py` | Feasibility test of Neo → Elephant, FRITES `conn_spec` and FRITES `WfMi` on the cleaned epochs (separate environment: `requirements-analysis.txt`) |
| `results/` | Small TSV/JSON/MD outputs (versioned) |
| `figures/` | PNG figures (versioned) |

Cleaned data (`*_epo.fif`, ICA) are written to `<bids_root>/derivatives/preproc_check/` and are **not** committed.

## Pipelines and variants

| Name | What changes compared with `nauman` | Why |
|---|---|---|
| `nauman` | nothing: same steps, order, parameters and MNE version (1.6.1) | reproduction |
| `mastoid` | linked-mastoid reference (mean of EXG5, EXG6) instead of common average, applied before ICA | the reference changes the topography and amplitude of broad rhythms such as posterior alpha; EXG5/EXG6 are the mastoids (see `results/aux/`) |
| `ocular_only` | same ICA, but only ocular components removed (muscle ICs kept) | measures how much the permissive muscle-IC removal affects (high) beta |
| `csd` | `nauman` epochs transformed to current source density (surface Laplacian, MNE defaults) | reference-free estimate; reduces volume conduction for local rhythms such as frontal-midline theta |

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.11
export DS003969_ROOT=/path/to/ds003969        # or edit bids_root in config.yaml
python pipeline.py                            # ~1.5 min per subject and pipeline on a laptop
python compare_nauman.py                      # needs sub-001
python check_aux_channels.py
python biomarkers.py
```

Data: OpenNeuro ds003969 v1.0.0 (CC0, https://doi.org/10.18112/openneuro.ds003969.v1.0.0), about 600 MB per
subject. Single files can be downloaded from `https://s3.amazonaws.com/openneuro.org/ds003969/<path>`
(v1.0.0 is the only snapshot) or with `openneuro-py download --dataset ds003969 --include sub-001`.

## Notes on tools

- **Neo** (EBRAINS) was evaluated for I/O: version 0.14.6 has no reader for BioSemi BDF (only `EDFIO` for
  `.edf`, `BrainVisionIO`, `NWBIO`), so the data are read with MNE. Converting cleaned epochs to
  `neo.AnalogSignal` is possible later, for Elephant.
- **Elephant 1.2.1 requires numpy ≥ 2** and cannot share an environment with MNE 1.6.1. Elephant 1.1.1 can.
  For the analysis phase a separate, recent environment (MNE ≥ 1.13, numpy 2) is the simpler option.
- **FRITES 0.4.6** installs alongside MNE 1.6.1 (checked with a dry run).
- MNE's `ICA.apply(exclude=...)` takes the **union** with `ica.exclude` (MNE 1.6.1); `pipeline.py` sets
  `ica.exclude` explicitly for that reason.

## Limitations

Three subjects only (sub-001, sub-002, sub-033). All condition comparisons are descriptive. Epochs are not
independent, so no p-values are reported. See `notes/02_preprocessing_check.md` in the project folder for the
full discussion.

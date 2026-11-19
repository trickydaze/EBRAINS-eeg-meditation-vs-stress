# Pre-processing — ds003969 (v1.0.0)

EEG preprocessing pipeline (MNE-Python) preparing OpenNeuro [ds003969](https://openneuro.org/datasets/ds003969/versions/1.0.0) for the meditation vs. thinking/"stress" comparison. Currently run on **sub-001**.

## Contents
| Path | What it is |
|---|---|
| sub-001_preprocessing.ipynb | Full pipeline, documented, executed with outputs |
| results/sub-001/sub-001_desc-preproc_report.html | QC report (open in a browser) |
| results/sub-001/figures/ | Channel QC, PSD before/after ICA, PSD by state, alpha topographies, epoch retention, ICA components |
| results/sub-001/*_qc_runs.tsv | Per-run QC: annotated time, muscle %, epochs kept/rejected, alpha peak, line-noise residual |
| results/sub-001/*_channelqc.tsv | Bad-channel metrics per channel |
| results/sub-001/*_ica_components.tsv, *_ica_ica.fif | ICA scores/labels and the fitted ICA |
| results/sub-001/*_summary.json | All parameters and key outcomes |

Preprocessed data (.fif, ~450 MB per subject) and raw BDF files are **not** committed (GitHub 100 MB limit); regenerate them with the notebook.

## Dataset notes
- BioSemi ActiveTwo, 64 EEG ch (biosemi64), 1024 Hz, CMS/DRL reference, 50 Hz mains, eyes closed.
- 4 blocks of ~10 min per participant: med1breath (breath-counting meditation), med2 (tradition-specific meditation), think1/think2 (instructed active thinking).
- There is **no explicit stress induction**: the thinking blocks are used as the contrast to meditation. GSR/respiration/plethysmograph channels in the raw files can test for an arousal difference.
- Trigger codes (60/64/124/254) are sparse and inconsistent; each run is treated as one continuous condition block.

## Pipeline
1. Load BDF; bipolar HEOG from EXG1-EXG2; biosemi64 montage; drop unused aux channels.
2. Annotate 5 s run edges and +/-2 s around triggers.
3. Resample to 512 Hz; notch 50/100/150/200 Hz; annotate muscle bursts (110-140 Hz envelope z-score > 5).
4. Band-pass 0.5-100 Hz (zero-phase FIR); resample to 256 Hz.
5. Bad channels pooled over the 4 runs (robust z of variance, HF noise, median neighbour correlation); spherical-spline interpolation; average reference.
6. Extended-Infomax ICA (30 comps) on a 1 Hz high-passed copy of all runs; remove ocular (HEOG / Fp + low-frequency check) and muscle (MNE find_bads_muscle) components.
7. 2-s fixed-length epochs per condition; reject annotated segments and epochs above one adaptive peak-to-peak threshold shared by all conditions.
8. QC tables, figures and HTML report.

## sub-001 outcome
- Bad channel: Fp1 (interpolated).
- ICA: 7 of 30 components removed (2 ocular, 5 muscle).
- Peak-to-peak threshold: 113.6 uV.
- Clean 2-s epochs: **560 meditation** (breath 281, tradition 279), **543 thinking** (think1 272, think2 271); 89-93 % retained per run.
- Alpha peak 8.5-9.25 Hz posterior, as expected for eyes closed.

## Caveats for analysis
- Block order for sub-001: med1breath, med2, think1, think2 (both meditation blocks first), so state is confounded with time-on-task; use block_order / onset_s metadata as covariates.
- Muscle-burst time is higher during thinking (2.2-3.0 %) than meditation (0.05-1.6 %); check gamma effects against a muscle control.
- Use epochs.equalize_event_counts before classification or trial-wise statistics.

## Reproduce
Requires Python 3.8+, mne >= 1.6, numpy, scipy, pandas, matplotlib.
1. Download ds003969 (at least README, participants.tsv and sub-XXX/) from OpenNeuro.
2. Set the environment variable DS003969_ROOT to that folder (or edit BIDS_ROOT in the first code cell) and SUB to the subject number.
3. Run the notebook (~13 min per subject, ~1 GB RAM). Outputs go to DS003969_ROOT/derivatives/preproc/sub-XXX/eeg/.

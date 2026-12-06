# Reproduction check: sub-001, `nauman` pipeline vs committed outputs (716befc)

## Summary

| item | Nauman (Windows, MNE 1.6.1) | this run (macOS, MNE 1.6.1) |
|---|---|---|
| bad_channels | `['Fp1']` | `['Fp1']` |
| ica_excluded | `[5, 8, 11, 15, 16, 18, 26]` | `[5, 8, 11, 15, 16, 17, 26]` |
| ica_labels | `{'5': ['eog(HEOG)'], '8': ['eog(Fp)'], '11': ['muscle'], '15': ['muscle'], '16': ['muscle'], '18': ['muscle'], '26': ['muscle']}` | `{'5': ['eog(HEOG)'], '8': ['eog(Fp)'], '11': ['muscle'], '15': ['muscle'], '16': ['muscle'], '17': ['muscle'], '26': ['muscle']}` |
| ptp_threshold_uV | `113.6` | `113.3` |
| epochs_per_condition | `{'breath': 281, 'think1': 272, 'think2': 271, 'tradition': 279}` | `{'breath': 281, 'think1': 272, 'think2': 271, 'tradition': 279}` |
| epochs_per_state | `{'meditation': 560, 'thinking': 543}` | `{'meditation': 560, 'thinking': 543}` |
| n_epochs_total | `1103` | `1103` |

Parameters identical to the notebook: **True**

## Per-run QC (Nauman / this run)

| task | muscle_s | epochs_after_annot | epochs_ptp_rejected | epochs_final | alpha_peak_hz | line50_pre_db |
|---|---|---|---|---|---|---|
| med1breath | 9.7 / 9.7 | 282 / 282 | 1 / 1 | 281 / 281 | 8.75 / 8.75 | -18.98 / -18.98 |
| med2 | 0.3 / 0.3 | 289 / 289 | 10 / 10 | 279 / 279 | 8.5 / 8.5 | -19.64 / -19.64 |
| think1 | 13.6 / 13.6 | 277 / 277 | 5 / 5 | 272 / 272 | 9.25 / 9.25 | -10.31 / -10.31 |
| think2 | 17.9 / 17.9 | 280 / 280 | 9 / 9 | 271 / 271 | 8.75 / 8.75 | -5.597 / -5.597 |

## Channel metrics (64 channels)

| metric | max abs difference | correlation |
|---|---|---|
| sd_uV | 0 | 1.00000 |
| hf_ratio | 0 | 1.00000 |
| nbr_corr | 0 | 1.00000 |
| z_logsd | 0 | 1.00000 |
| z_hf | 0 | 1.00000 |
| z_corr | 0 | 1.00000 |

## ICA solution

Components matched one-to-one by |correlation| of scalp maps (Hungarian algorithm). Median |r| = 1.000; 30/30 above 0.95; min = 0.999.

Excluded by Nauman: [5, 8, 11, 15, 16, 18, 26]; matched to my components [5, 8, 11, 15, 16, 17, 26] (|r| [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]); excluded by me: [5, 8, 11, 15, 16, 17, 26].


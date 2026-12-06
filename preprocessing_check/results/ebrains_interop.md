# EBRAINS tools on our cleaned epochs (feasibility)

mne 1.13.2, neo 0.14.6, numpy 2.4.6

## 1. Neo → Elephant welch_psd vs MNE (sub-001, 1103 epochs, 64 channels)

- Conversion of every 2-s epoch to `neo.AnalogSignal` (µV, 256 Hz) + `elephant.spectral.welch_psd`: 4.3 s.
- Correlation of log-PSD, Elephant vs MNE, 1–45 Hz, all channels: r = 0.999993.
- Ratio Elephant/MNE: median 1.0000, range 0.9708–1.0587.
- So Elephant reproduces the MNE spectra on our data once the epochs are converted; it adds no new information for band power, but it works and it is the EBRAINS-native route.

## 2. FRITES `conn_spec`: frontal-midline ↔ parietal-midline coherence (CSD epochs)

| subject | band | coherence meditation | coherence thinking | difference |
|---|---|---|---|---|
| sub-001 | θ 4–8 | 0.433 | 0.423 | +0.010 |
| sub-001 | α 8–13 | 0.488 | 0.515 | -0.027 |
| sub-002 | θ 4–8 | 0.405 | 0.410 | -0.005 |
| sub-002 | α 8–13 | 0.547 | 0.495 | +0.051 |
| sub-033 | θ 4–8 | 0.405 | 0.387 | +0.018 |
| sub-033 | α 8–13 | 0.579 | 0.612 | -0.033 |

## 3. FRITES `WfMi`: mutual information between alpha power (8–13 Hz, log) and condition

Fixed effect over 3 subjects, epochs as trials, 200 permutations, max-statistic correction; 3.0 s.

- Channels with highest MI: O2 (MI 0.057, p 0.005), PO7 (MI 0.050, p 0.005), PO8 (MI 0.048, p 0.005), O1 (MI 0.044, p 0.005), FC4 (MI 0.037, p 0.005).
- Channels with corrected p < 0.05: 64/64.
- With fixed-effect inference over 3 subjects whose differences go in opposite directions, MI only says that alpha power differs between conditions *within* subjects; it says nothing about the population. The point here is that the workflow runs on our data; the real analysis needs `inference='rfx'` over many subjects.


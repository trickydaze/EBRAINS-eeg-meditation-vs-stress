"""Compare the `nauman` reproduction with the outputs committed in Pre-processing/results/sub-001 (commit 716befc).

Only QC tables, the summary and the ICA solution are in the repo (the cleaned .fif files are not), so the
comparison is on those. Writes results/compare_nauman_sub-001.md and a figure.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from pipeline import HERE, load_config  # noqa: E402

mne.set_log_level("ERROR")
THEIRS = HERE.parent / "Pre-processing" / "results" / "sub-001"


def main():
    cfg = load_config()
    mine_res = cfg["results_root"] / "nauman"
    lines = ["# Reproduction check: sub-001, `nauman` pipeline vs committed outputs (716befc)", ""]

    s_t = json.loads((THEIRS / "sub-001_desc-preproc_summary.json").read_text())
    s_m = json.loads((mine_res / "sub-001_desc-preproc_summary.json").read_text())
    lines += ["## Summary", "", "| item | Nauman (Windows, MNE %s) | this run (macOS, MNE %s) |" % (s_t["mne_version"], s_m["mne_version"]), "|---|---|---|"]
    for k in ["bad_channels", "ica_excluded", "ica_labels", "ptp_threshold_uV", "epochs_per_condition", "epochs_per_state", "n_epochs_total"]:
        lines.append(f"| {k} | `{s_t[k]}` | `{s_m[k]}` |")
    params_equal = s_t["params"] == {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in cfg["params"].items()}
    lines += ["", f"Parameters identical to the notebook: **{params_equal}**", ""]

    q_t = pd.read_csv(THEIRS / "sub-001_desc-qc_runs.tsv", sep="\t").set_index("task")
    q_m = pd.read_csv(mine_res / "sub-001_desc-qc_runs.tsv", sep="\t").set_index("task")
    cols = ["muscle_s", "epochs_after_annot", "epochs_ptp_rejected", "epochs_final", "alpha_peak_hz", "line50_pre_db"]
    lines += ["## Per-run QC (Nauman / this run)", "", "| task | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t in q_t.index:
        lines.append(f"| {t} | " + " | ".join(f"{q_t.loc[t, c]:.4g} / {q_m.loc[t, c]:.4g}" for c in cols) + " |")

    c_t = pd.read_csv(THEIRS / "sub-001_desc-channelqc.tsv", sep="\t").set_index("ch")
    c_m = pd.read_csv(mine_res / "sub-001_desc-channelqc.tsv", sep="\t").set_index("ch")
    lines += ["", "## Channel metrics (64 channels)", "", "| metric | max abs difference | correlation |", "|---|---|---|"]
    for c in ["sd_uV", "hf_ratio", "nbr_corr", "z_logsd", "z_hf", "z_corr"]:
        d = (c_t[c] - c_m.loc[c_t.index, c]).abs().max()
        r = np.corrcoef(c_t[c], c_m.loc[c_t.index, c])[0, 1]
        lines.append(f"| {c} | {d:.4g} | {r:.5f} |")

    # ICA: match components by absolute correlation of their scalp maps (mixing matrix columns)
    ica_t = mne.preprocessing.read_ica(THEIRS / "sub-001_desc-ica_ica.fif")
    ica_m = mne.preprocessing.read_ica(cfg["deriv_root"] / "nauman" / "sub-001" / "eeg" / "sub-001_desc-ica_ica.fif")
    A_t, A_m = ica_t.get_components(), ica_m.get_components()  # (n_channels, n_components)
    C = np.abs(np.corrcoef(A_t.T, A_m.T)[:30, 30:])
    row, col = linear_sum_assignment(-C)
    match = pd.DataFrame(dict(nauman_ic=row, mine_ic=col, abs_r=C[row, col].round(3)))
    match["nauman_excluded"] = match.nauman_ic.isin(ica_t.exclude)
    match["mine_excluded"] = match.mine_ic.isin(ica_m.exclude)
    match.to_csv(cfg["results_root"] / "compare_nauman_sub-001_ica_match.tsv", sep="\t", index=False)
    lines += ["", "## ICA solution", "",
              f"Components matched one-to-one by |correlation| of scalp maps (Hungarian algorithm). "
              f"Median |r| = {np.median(match.abs_r):.3f}; {int((match.abs_r > 0.95).sum())}/30 above 0.95; "
              f"min = {match.abs_r.min():.3f}.", "",
              f"Excluded by Nauman: {sorted(ica_t.exclude)}; matched to my components "
              f"{[int(match.set_index('nauman_ic').loc[i, 'mine_ic']) for i in sorted(ica_t.exclude)]} "
              f"(|r| {[float(match.set_index('nauman_ic').loc[i, 'abs_r']) for i in sorted(ica_t.exclude)]}); "
              f"excluded by me: {sorted(ica_m.exclude)}.", ""]
    (cfg["results_root"] / "compare_nauman_sub-001.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(range(30), match.sort_values("nauman_ic").abs_r, color=["tab:red" if e else "tab:gray" for e in match.sort_values("nauman_ic").nauman_excluded])
    ax.set(xlabel="Nauman IC", ylabel="|r| with matched IC", ylim=(0, 1.02), title="sub-001: ICA maps, Nauman vs reproduction (red = excluded)")
    fig.tight_layout()
    (cfg["fig_root"] / "compare").mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg["fig_root"] / "compare" / "sub-001_ica_match.png", dpi=110)


if __name__ == "__main__":
    main()

"""Epochs per condition, PSD per condition and biomarker sensitivity to preprocessing choices.

For each variant (nauman, mastoid, ocular_only, csd) and subject:
- epochs kept per condition;
- Welch PSD of each 2-s epoch (1-45 Hz, 0.5 Hz resolution);
- band power for the biomarkers in config.yaml, absolute (dB) and relative (band / 1-45 Hz total);
- meditation - thinking difference, per subject, and per run (block order) to show order effects.

Descriptive only: 3 subjects, epochs are not independent, no inferential statistics.
Outputs: results/biomarkers_*.tsv, figures/biomarkers/*.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import load_config  # noqa: E402

mne.set_log_level("ERROR")
VARIANTS = ["nauman", "mastoid", "ocular_only", "csd"]
COLORS = {"nauman": "tab:blue", "mastoid": "tab:green", "ocular_only": "tab:red", "csd": "tab:purple"}


def epoch_psd(cfg, ep):
    p = cfg["psd"]
    kind = "csd" if "csd" in ep.get_channel_types() else "eeg"  # CSD-transformed channels have type "csd"
    sp = ep.compute_psd(method="welch", fmin=p["fmin"], fmax=p["fmax"], n_fft=p["n_fft"], n_per_seg=p["n_fft"], picks=kind)
    return sp.get_data(), sp.freqs, list(sp.ch_names)  # (n_epochs, n_ch, n_freqs)


def band_table(cfg, ep, psd, freqs, chs):
    tot = psd[:, :, (freqs >= cfg["psd"]["fmin"]) & (freqs <= cfg["psd"]["fmax"])].sum(-1)
    md = ep.metadata.reset_index(drop=True)
    out = md[["subject", "task", "state", "condition", "block_order"]].copy()
    for name, b in cfg["biomarkers"].items():
        lo, hi = b["band"]
        idx = slice(None) if b["channels"] == "all" else [chs.index(c) for c in b["channels"]]
        fm = (freqs >= lo) & (freqs < hi)
        bp = psd[:, idx, :][:, :, fm].mean(-1)  # mean PSD in band, per channel
        rel = psd[:, idx, :][:, :, fm].sum(-1) / tot[:, idx]
        out[f"{name}_db"] = 10 * np.log10(bp.mean(1))
        out[f"{name}_rel"] = rel.mean(1)
    return out


def main():
    cfg = load_config()
    fig_dir = cfg["fig_root"] / "biomarkers"
    fig_dir.mkdir(parents=True, exist_ok=True)
    subjects = [f"sub-{s}" for s in cfg["subjects"]]
    names = list(cfg["biomarkers"])
    rows, counts, psd_store = [], [], {}
    for v in VARIANTS:
        for sub in subjects:
            f = cfg["deriv_root"] / v / sub / "eeg" / f"{sub}_task-all_desc-clean_epo.fif"
            if not f.exists():
                print("missing", f)
                continue
            ep = mne.read_epochs(f, preload=True)
            psd, freqs, chs = epoch_psd(cfg, ep)
            t = band_table(cfg, ep, psd, freqs, chs)
            t.insert(0, "variant", v)
            rows.append(t)
            for cond, n in ep.metadata.groupby(["state", "condition"]).size().items():
                counts.append(dict(variant=v, subject=sub, state=cond[0], condition=cond[1], epochs=int(n)))
            info = ep.copy().pick(chs).info
            psd_store[(v, sub)] = (psd, freqs, ep.metadata.state.values, chs, info)
            print(v, sub, len(ep))
    T = pd.concat(rows, ignore_index=True)
    res = cfg["results_root"]
    pd.DataFrame(counts).to_csv(res / "biomarkers_epochs_per_condition.tsv", sep="\t", index=False)

    # per subject x variant: meditation - thinking
    cols = [f"{n}_{k}" for n in names for k in ("db", "rel")]
    by_state = T.groupby(["variant", "subject", "state"])[cols].mean()
    diff = (by_state.xs("meditation", level="state") - by_state.xs("thinking", level="state"))
    sd = T.groupby(["variant", "subject"])[cols].std()
    d_eff = diff / sd  # standardized by the pooled epoch SD (descriptive)
    diff.round(4).to_csv(res / "biomarkers_med_minus_think.tsv", sep="\t")
    d_eff.round(3).to_csv(res / "biomarkers_med_minus_think_d.tsv", sep="\t")
    T.groupby(["variant", "subject", "task", "state", "block_order"])[cols].mean().round(4).to_csv(res / "biomarkers_per_run.tsv", sep="\t")
    by_state.round(4).to_csv(res / "biomarkers_by_state.tsv", sep="\t")
    print(diff.round(3))

    # Figure 1: PSD per condition, nauman variant, three ROIs
    rois = {"FMθ ROI (Fz, AFz, Cz)": cfg["biomarkers"]["fm_theta"]["channels"],
            "posterior (O1 O2 Oz POz PO3 PO4 Pz)": cfg["biomarkers"]["alpha_po"]["channels"], "all channels": "all"}
    fig, axes = plt.subplots(len(subjects), 3, figsize=(13, 3.2 * len(subjects)), sharex=True)
    for i, sub in enumerate(subjects):
        psd, freqs, state, chs, _ = psd_store[("nauman", sub)]
        for j, (lab, ch) in enumerate(rois.items()):
            ax = axes[i, j]
            idx = slice(None) if ch == "all" else [chs.index(c) for c in ch]
            for st, col in [("meditation", "tab:blue"), ("thinking", "tab:orange")]:
                m = 10 * np.log10(psd[state == st][:, idx].mean(1) * 1e12)
                mu, se = m.mean(0), m.std(0) / np.sqrt(len(m))
                ax.plot(freqs, mu, color=col, label=st)
                ax.fill_between(freqs, mu - 2 * se, mu + 2 * se, color=col, alpha=0.2)
            for lo, hi in [(4, 8), (8, 13), (20, 30)]:
                ax.axvspan(lo, hi, color="k", alpha=0.05)
            ax.set_title(f"{sub} — {lab}", fontsize=9)
            if j == 0:
                ax.set_ylabel("dB (µV²/Hz)")
            if i == len(subjects) - 1:
                ax.set_xlabel("Hz")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("PSD per condition, `nauman` pipeline (mean ± 2 SE over 2-s epochs; shaded: θ, α, high β)")
    fig.tight_layout()
    fig.savefig(fig_dir / "psd_by_condition_nauman.png", dpi=100)
    plt.close(fig)

    # Figure 2: sensitivity of med - think differences to the variant
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 6.5))
    for r_, kind in enumerate(["db", "rel"]):
        for j, n in enumerate(names):
            ax = axes[r_, j]
            for k, v in enumerate(VARIANTS):
                vals = [diff.loc[(v, s), f"{n}_{kind}"] if (v, s) in diff.index else np.nan for s in subjects]
                ax.plot(np.arange(len(subjects)) + (k - 1.5) * 0.15, vals, "o", color=COLORS[v], label=v)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(subjects)))
            ax.set_xticklabels(subjects, fontsize=8)
            ax.set_title(f"{n} ({'dB' if kind == 'db' else 'relative power'})", fontsize=9)
    axes[0, 0].set_ylabel("meditation − thinking (dB)")
    axes[1, 0].set_ylabel("meditation − thinking (rel.)")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Biomarker differences by preprocessing variant (CSD: dB not comparable in absolute terms, relative power is)")
    fig.tight_layout()
    fig.savefig(fig_dir / "biomarker_sensitivity.png", dpi=100)
    plt.close(fig)

    # Figure 3: topographies of med - think (dB) per band, nauman and mastoid, mean over subjects
    bands = {"θ 4–8": (4, 8), "α 8–13": (8, 13), "high β 20–30": (20, 30)}
    vs = ["nauman", "mastoid", "csd"]
    fig, axes = plt.subplots(len(vs), len(bands), figsize=(3.3 * len(bands), 3 * len(vs)))
    for i, v in enumerate(vs):
        for j, (lab, (lo, hi)) in enumerate(bands.items()):
            maps, info = [], None
            for sub in subjects:
                if (v, sub) not in psd_store:
                    continue
                psd, freqs, state, chs, info = psd_store[(v, sub)]
                fm = (freqs >= lo) & (freqs < hi)
                bp = 10 * np.log10(psd[:, :, fm].mean(-1))
                maps.append(bp[state == "meditation"].mean(0) - bp[state == "thinking"].mean(0))
            m = np.mean(maps, 0)
            lim = np.abs(m).max()
            im, _ = mne.viz.plot_topomap(m, info, axes=axes[i, j], show=False, cmap="RdBu_r", vlim=(-lim, lim))
            axes[i, j].set_title(f"{v}: {lab} Hz", fontsize=9)
            plt.colorbar(im, ax=axes[i, j], shrink=0.7, label="dB")
    fig.suptitle(f"Meditation − thinking, mean of {len(subjects)} subjects (red = more power in meditation)")
    fig.tight_layout()
    fig.savefig(fig_dir / "topo_med_minus_think.png", dpi=100)
    plt.close(fig)

    # Figure 4: epochs kept
    C = pd.DataFrame(counts)
    piv = C.pivot_table(index=["subject", "state"], columns="variant", values="epochs", aggfunc="sum")[VARIANTS[:3]]
    piv.plot.bar(figsize=(8, 3.5), color=[COLORS[v] for v in piv.columns])
    plt.ylabel("2-s epochs kept")
    plt.title("Epochs kept per state and variant (csd = same epochs as nauman)")
    plt.tight_layout()
    plt.savefig(fig_dir / "epochs_kept.png", dpi=100)


if __name__ == "__main__":
    main()

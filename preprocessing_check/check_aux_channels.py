"""Checks on the non-scalp channels of ds003969 (inferred points in notes/01).

1. Where were EXG1-EXG8 placed? The dataset does not document it (channels.tsv: MISC, header: "Active Electrode").
   Test: after common-average referencing of the 64 scalp channels + EXG, which scalp channels does each EXG
   correlate with (1-30 Hz)? HEOG electrodes at the outer canthi should correlate with F7/F8/FT7/FT8 with
   opposite sign, mastoids with TP7/TP8/P9/P10.
2. Physiological arousal: skin conductance (GSR, nS), respiration rate (belt), heart rate (IR finger
   plethysmograph), skin temperature, per run -> meditation vs thinking.

Outputs: results/aux/*.tsv and figures/aux/*.png
"""
from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.signal as ss  # noqa: E402

from pipeline import load_config  # noqa: E402

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")
SF = 128.0  # analysis rate for these checks
EXG = [f"EXG{i}" for i in range(1, 9)]


def load(cfg, sub, task):
    raw = mne.io.read_raw_bdf(cfg["bids_root"] / f"sub-{sub}" / "eeg" / f"sub-{sub}_task-{task}_eeg.bdf", preload=True)
    raw.drop_channels(["Status"])
    t0 = raw.info["meas_date"]
    raw.resample(SF)
    return raw, t0


def exg_placement(raw):
    scalp = raw.ch_names[:64]
    x = raw.get_data(picks=scalp + EXG)
    x = x - x[:64].mean(0)  # common average of the scalp channels
    x = mne.filter.filter_data(x, SF, 1.0, 30.0)
    x = x[:, int(10 * SF):-int(10 * SF)]  # skip edges
    c = np.corrcoef(x)
    rows = []
    for i, e in enumerate(EXG):
        r = c[64 + i, :64]
        order = np.argsort(-np.abs(r))[:4]
        rows.append(dict(exg=e, sd_uV=round(float(x[64 + i].std() * 1e6), 1),
                         top_scalp=", ".join(f"{scalp[j]} ({r[j]:+.2f})" for j in order)))
    # bipolar tests
    def bip(a, b):
        return x[raw.ch_names.index(a) if a in scalp else 64 + EXG.index(a)] - x[raw.ch_names.index(b) if b in scalp else 64 + EXG.index(b)]
    heog = bip("EXG1", "EXG2")
    tests = {f"corr(EXG1-EXG2, {a}-{b})": float(np.corrcoef(heog, bip(a, b))[0, 1]) for a, b in [("F7", "F8"), ("FT7", "FT8"), ("AF7", "AF8"), ("T7", "T8")]}
    veog = bip("EXG3", "EXG4")
    tests.update({f"corr(EXG3-EXG4, {a})": float(np.corrcoef(veog, x[raw.ch_names.index(a)])[0, 1]) for a in ["Fp1", "Fp2", "Fpz"]})
    return pd.DataFrame(rows), tests


PHYSIO = ["GSR1", "GSR2", "Resp", "Plet", "Temp", "Erg1", "Erg2"]


def cardiac(raw):
    """Heart rate from EXG7, which carries an ECG (QRS complexes verified visually on sub-001 and sub-033)."""
    r = raw.copy().pick(["EXG7"]).set_channel_types({"EXG7": "ecg"})
    ev, _, hr_mne = mne.preprocessing.find_ecg_events(r, ch_name="EXG7", l_freq=5, h_freq=35, qrs_threshold="auto")
    ibi = np.diff(ev[:, 0]) / r.info["sfreq"]
    ibi = ibi[(ibi > 0.4) & (ibi < 1.6)]
    d = np.diff(ibi)
    d = d[np.abs(d) < 0.3]  # drop successive differences caused by missed/extra beats
    hr = float(60 / np.median(ibi))
    ratio = len(ev) / (r.times[-1] * hr / 60)  # detected / expected beats; >1.1 = extra detections (e.g. T waves)
    ok = 0.9 <= ratio <= 1.1
    return {"ecg_hr_bpm": hr, "ecg_rmssd_ms": float(1000 * np.sqrt(np.mean(d ** 2))) if ok else np.nan,
            "ecg_beats_detected": int(len(ev)), "ecg_detect_ratio": round(float(ratio), 2)}


def physio(raw):
    out = cardiac(raw)
    if not set(PHYSIO) <= set(raw.ch_names):  # some recordings (e.g. sub-033) have EEG + EXG only
        return out
    # skin conductance: low-pass 1 Hz, mean level and drift (nS); first/last 10 s skipped
    for g in ["GSR1", "GSR2"]:
        v = raw.get_data(picks=g)[0]  # header unit nS; MNE 1.6.1 does not rescale non-uV BDF channels (cal = 1)
        v = mne.filter.filter_data(v[None], SF, None, 1.0)[0][int(10 * SF):-int(10 * SF)]
        t = np.arange(len(v)) / SF / 60
        out[f"{g}_mean_nS"] = float(np.mean(v))
        out[f"{g}_slope_nS_per_min"] = float(np.polyfit(t, v, 1)[0])
        if g == "GSR1":
            ds = v[:: int(SF / 4)]  # 4 Hz
            onsets, _ = ss.find_peaks(-ds, distance=4)   # local minima
            peaks, _ = ss.find_peaks(ds, distance=4)
            n_scr = 0
            for pk in peaks:  # amplitude from the preceding minimum within 1-5 s
                prev = onsets[(onsets < pk) & (onsets >= pk - 20)]
                if len(prev) and pk - prev[-1] >= 4 and ds[pk] - ds[prev[-1]] > 50:
                    n_scr += 1
            out["GSR1_scr_per_min"] = n_scr / (len(v) / SF / 60)
    # respiration: dominant frequency 0.1-0.7 Hz, 60-s Welch
    r = raw.get_data(picks="Resp")[0]
    r = mne.filter.filter_data(r[None], SF, 0.05, 1.0)[0]
    f, p = ss.welch(r, fs=SF, nperseg=int(60 * SF))
    b = (f >= 0.1) & (f <= 0.7)
    out["resp_rate_bpm"] = float(60 * f[b][np.argmax(p[b])])
    out["resp_power_ratio"] = float(p[b].max() / p[b].mean())  # >~3 means a clear respiratory peak
    # NB: the plethysmograph (Plet) was checked visually on sub-001/002: flat white noise up to ~6 Hz with
    # lines at exactly 1, 2, 3 Hz and no cardiac peak -> sensor not connected, heart rate NOT computed.
    out["plet_sd_uV"] = float(raw.get_data(picks="Plet")[0].std() * 1e6)
    tmp = raw.get_data(picks="Temp")[0]  # header unit Celsius, not rescaled
    out["temp_C"] = float(np.median(tmp))
    for c in ["Erg1", "Erg2"]:
        out[f"{c}_sd"] = float(raw.get_data(picks=c)[0].std() * 1e6)
    return out


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=cfg["subjects"])
    a = ap.parse_args()
    res = cfg["results_root"] / "aux"
    fig_dir = cfg["fig_root"] / "aux"
    res.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    exg_rows, test_rows, phys_rows = [], [], []
    for sub in a.subjects:
        for task, (state, cond) in cfg["runs"].items():
            raw, t0 = load(cfg, sub, task)
            df, tests = exg_placement(raw)
            df.insert(0, "task", task)
            df.insert(0, "subject", f"sub-{sub}")
            exg_rows.append(df)
            test_rows.append(dict(subject=f"sub-{sub}", task=task, **{k: round(v, 2) for k, v in tests.items()}))
            phys_rows.append(dict(subject=f"sub-{sub}", task=task, state=state, start=t0, **physio(raw)))
            print(f"sub-{sub} {task} done")
    exg = pd.concat(exg_rows, ignore_index=True)
    tests = pd.DataFrame(test_rows)
    phys = pd.DataFrame(phys_rows)
    phys["block_order"] = phys.groupby("subject")["start"].rank().astype(int)
    exg.to_csv(res / "exg_placement.tsv", sep="\t", index=False)
    tests.to_csv(res / "exg_bipolar_tests.tsv", sep="\t", index=False)
    phys.drop(columns="start").round(3).to_csv(res / "physio_per_run.tsv", sep="\t", index=False)

    # summary: meditation minus thinking, per subject
    num = [c for c in phys.columns if c not in ("subject", "task", "state", "start", "block_order")]
    summ = phys.groupby(["subject", "state"])[num].mean().round(3)
    summ.to_csv(res / "physio_by_state.tsv", sep="\t")
    print(summ.T)

    keys = [("ecg_hr_bpm", "Heart rate (bpm, ECG on EXG7)"), ("ecg_rmssd_ms", "HRV RMSSD (ms)"),
            ("GSR1_mean_nS", "Skin conductance level GSR1 (nS)"), ("GSR1_scr_per_min", "Phasic SCRs per min (>50 nS)"),
            ("resp_rate_bpm", "Respiration (breaths/min, low confidence)")]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.4))
    for ax, (k, lab) in zip(axes, keys):
        for sub, d in phys.sort_values("block_order").groupby("subject"):
            d = d.dropna(subset=[k])
            if d.empty:
                continue
            ax.plot(d.block_order, d[k], "-", color="0.7", lw=1)
            for _, r in d.iterrows():
                ax.plot(r.block_order, r[k], "o", color="tab:blue" if r.state == "meditation" else "tab:orange")
            ax.annotate(sub, (d.block_order.iloc[-1], d[k].iloc[-1]), fontsize=7, xytext=(3, 0), textcoords="offset points")
        ax.set(title=lab, xlabel="block order", xticks=[1, 2, 3, 4])
    axes[0].plot([], [], "o", color="tab:blue", label="meditation")
    axes[0].plot([], [], "o", color="tab:orange", label="thinking")
    axes[0].legend(fontsize=8)
    fig.suptitle("Peripheral physiology per run (descriptive, n = %d)" % phys.subject.nunique())
    fig.tight_layout()
    fig.savefig(fig_dir / "physio_by_block.png", dpi=110)


if __name__ == "__main__":
    main()

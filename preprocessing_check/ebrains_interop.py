"""Feasibility check: do the EBRAINS analysis tools run on our cleaned epochs?

Run in a SEPARATE environment (numpy >= 2; Elephant 1.2.1 does not install next to MNE 1.6.1):
    mne==1.13.2 frites==0.4.6 neo==0.14.6 elephant==1.2.1

1. MNE epochs -> neo.AnalogSignal -> elephant.spectral.welch_psd, compared with the MNE PSD.
2. FRITES conn_spec: theta/alpha coherence between a frontal-midline (Fz, AFz) and a parietal-midline (Pz, POz)
   sensor group, meditation vs thinking (CSD epochs, to limit volume conduction). Sensor-level proxy only:
   it is NOT mPFC-PCC connectivity, which needs source reconstruction.
3. FRITES WfMi: mutual information between posterior alpha power and condition, fixed effect over 3 subjects.

Descriptive feasibility test (3 subjects). Outputs: results/ebrains_interop.md
"""
from __future__ import annotations

import time

import mne
import numpy as np
import quantities as pq
from pathlib import Path

import neo
from elephant.spectral import welch_psd
from frites.conn import conn_spec
from frites.dataset import DatasetEphy
from frites.workflow import WfMi

import yaml

HERE = Path(__file__).resolve().parent
mne.set_log_level("ERROR")
cfg = yaml.safe_load((HERE / "config.yaml").read_text())
ROOT = (HERE / cfg["bids_root"]).resolve() / cfg["derivatives_subdir"]
SUBS = [f"sub-{s}" for s in cfg["subjects"]]
out = ["# EBRAINS tools on our cleaned epochs (feasibility)", "",
       f"mne {mne.__version__}, neo {neo.__version__}, numpy {np.__version__}", ""]


def epochs(variant, sub):
    return mne.read_epochs(ROOT / variant / sub / "eeg" / f"{sub}_task-all_desc-clean_epo.fif", preload=True)


# 1. Neo + Elephant vs MNE ---------------------------------------------------------------------------
ep = epochs("nauman", "sub-001").pick("eeg")
X = ep.get_data()  # (n_epochs, n_ch, n_times), volts
sf = ep.info["sfreq"]
t0 = time.time()
blk = neo.Block(name="sub-001 nauman")
seg = neo.Segment(name="all epochs")
blk.segments.append(seg)
psd_el = []
for i in range(len(X)):
    sig = neo.AnalogSignal(X[i].T * 1e6, units="uV", sampling_rate=sf * pq.Hz,
                           array_annotations={"channel_names": np.array(ep.ch_names)})
    if i < 3:
        seg.analogsignals.append(sig)
    f_el, p = welch_psd(sig, len_segment=X.shape[-1], overlap=0.0, window="hann", detrend="constant")
    psd_el.append(np.asarray(p))  # (n_ch, n_freqs) in uV^2/Hz
psd_el = np.mean(psd_el, 0)
f_el = np.asarray(f_el)
sp = ep.compute_psd(method="welch", n_fft=X.shape[-1], n_per_seg=X.shape[-1], fmin=0, fmax=sf / 2)
psd_mne = sp.get_data().mean(0) * 1e12
fm = (f_el >= 1) & (f_el <= 45)
r = np.corrcoef(np.log(psd_el[:, fm]).ravel(), np.log(psd_mne[:, fm]).ravel())[0, 1]
ratio = psd_el[:, fm] / psd_mne[:, fm]
out += ["## 1. Neo → Elephant welch_psd vs MNE (sub-001, 1103 epochs, 64 channels)", "",
        f"- Conversion of every 2-s epoch to `neo.AnalogSignal` (µV, 256 Hz) + `elephant.spectral.welch_psd`: {time.time() - t0:.1f} s.",
        f"- Correlation of log-PSD, Elephant vs MNE, 1–45 Hz, all channels: r = {r:.6f}.",
        f"- Ratio Elephant/MNE: median {np.median(ratio):.4f}, range {ratio.min():.4f}–{ratio.max():.4f}.",
        "- So Elephant reproduces the MNE spectra on our data once the epochs are converted; it adds no new information "
        "for band power, but it works and it is the EBRAINS-native route.", ""]

# 2. FRITES spectral connectivity (sensor proxy) ----------------------------------------------------
out += ["## 2. FRITES `conn_spec`: frontal-midline ↔ parietal-midline coherence (CSD epochs)", "",
        "| subject | band | coherence meditation | coherence thinking | difference |", "|---|---|---|---|---|"]
foi = np.array([[4.0, 8.0], [8.0, 13.0]])
freqs = np.arange(4.0, 13.5, 0.5)
for sub in SUBS:
    e = epochs("csd", sub)
    data = e.get_data(picks=["Fz", "AFz", "Pz", "POz"])
    data = np.stack([data[:, :2].mean(1), data[:, 2:].mean(1)], 1)  # 2 'ROIs'
    state = e.metadata.state.values
    res = {}
    for st in ["meditation", "thinking"]:
        c = conn_spec(data[state == st], freqs=freqs, roi=["frontal_mid", "parietal_mid"], times=e.times, sfreq=e.info["sfreq"],
                      foi=foi, metric="coh", sm_times=0.5, sm_freqs=1, mode="morlet", n_cycles=freqs / 2, n_jobs=1, verbose=False)
        res[st] = c.mean(("trials", "times")).values.squeeze()  # (n_foi,)
    for k, band in enumerate(["θ 4–8", "α 8–13"]):
        out.append(f"| {sub} | {band} | {res['meditation'][k]:.3f} | {res['thinking'][k]:.3f} | {res['meditation'][k] - res['thinking'][k]:+.3f} |")

# 3. FRITES WfMi: information between alpha power and condition --------------------------------------
xs, ys = [], []
for sub in SUBS:
    e = epochs("nauman", sub).pick("eeg")
    p = e.compute_psd(method="welch", fmin=8, fmax=13, n_fft=512, n_per_seg=512).get_data().mean(-1)  # (n_ep, n_ch)
    xs.append(np.log10(p)[..., None])  # (n_ep, n_ch, 1 'time')
    ys.append((e.metadata.state.values == "meditation").astype(int))
    roi = e.ch_names
ds = DatasetEphy(xs, y=ys, roi=[roi] * len(SUBS), times=np.array([0.0]), verbose=False)
wf = WfMi(mi_type="cd", inference="ffx", verbose=False)
t0 = time.time()
mi, pv = wf.fit(ds, mcp="maxstat", n_perm=200, random_state=0, n_jobs=1)
mi_v, pv_v = mi.values.squeeze(), pv.values.squeeze()
top = np.argsort(-mi_v)[:5]
out += ["", "## 3. FRITES `WfMi`: mutual information between alpha power (8–13 Hz, log) and condition", "",
        f"Fixed effect over {len(SUBS)} subjects, epochs as trials, 200 permutations, max-statistic correction; {time.time() - t0:.1f} s.", "",
        f"- Channels with highest MI: {', '.join(f'{roi[i]} (MI {mi_v[i]:.3f}, p {pv_v[i]:.3f})' for i in top)}.",
        f"- Channels with corrected p < 0.05: {int((pv_v < 0.05).sum())}/64.",
        "- With fixed-effect inference over 3 subjects whose differences go in opposite directions, MI only says that "
        "alpha power differs between conditions *within* subjects; it says nothing about the population. The point here is that "
        "the workflow runs on our data; the real analysis needs `inference='rfx'` over many subjects.", ""]

(HERE / "results" / "ebrains_interop.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

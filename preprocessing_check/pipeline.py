"""Independent, parametrised re-implementation of the ds003969 preprocessing in
Pre-processing/sub-001_preprocessing.ipynb (Nauman, commit 716befc), plus variants.

The `nauman` pipeline follows the notebook step by step (same functions, same order, same parameters,
read from config.yaml). The other pipelines/variants change one choice at a time, see config.yaml.

Usage (from the project venv):
    python pipeline.py                 # all subjects and pipelines in config.yaml
    python pipeline.py --subjects 001 --pipelines nauman
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.signal  # noqa: E402
import yaml  # noqa: E402
from mne_bids import BIDSPath  # noqa: E402

HERE = Path(__file__).resolve().parent
mne.set_log_level("WARNING")
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------- config
def load_config(path: Path = HERE / "config.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    root = Path(os.environ.get("DS003969_ROOT", cfg["bids_root"])).expanduser()
    cfg["bids_root"] = root if root.is_absolute() else (HERE / root).resolve()
    cfg["deriv_root"] = cfg["bids_root"] / cfg["derivatives_subdir"]
    cfg["results_root"] = HERE / "results"
    cfg["fig_root"] = HERE / "figures"
    return cfg


def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med)) + 1e-12
    return (x - med) / mad


# --------------------------------------------------------------------------- helpers (verbatim logic of the notebook)
def annotate_muscle(raw, threshold, band, min_length_good=0.2):
    """Notebook re-implementation of mne.preprocessing.annotate_muscle_zscore for EEG (cell 5)."""
    sf = raw.info["sfreq"]
    r = raw.copy().pick("eeg").filter(*band)
    r.apply_hilbert(envelope=True)
    x = r.get_data(reject_by_annotation="NaN")
    del r
    nanm = np.isnan(x[0])
    x = (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True)
    s = np.nansum(x, 0) / np.sqrt(x.shape[0])
    del x
    s[nanm] = 0.0
    s = mne.filter.filter_data(s, sf, None, 4.0)
    art = (s > threshold) & ~nanm
    d = np.diff(np.r_[0, art.astype(int), 0])
    on, off = np.where(d == 1)[0], np.where(d == -1)[0]
    keep_on, keep_off = [], []
    for a, b in zip(on, off):
        if keep_off and (a - keep_off[-1]) < min_length_good * sf:
            keep_off[-1] = b
        else:
            keep_on.append(a)
            keep_off.append(b)
    on, off = np.array(keep_on, int), np.array(keep_off, int)
    return mne.Annotations(on / sf, (off - on) / sf, ["BAD_muscle"] * len(on), orig_time=raw.annotations.orig_time), s


def channel_metrics(raw):
    """Per-channel metrics on clean (non-annotated) data, median-referenced (cell 5)."""
    eeg = raw.copy().pick("eeg")
    lo = eeg.copy().filter(1.0, 40.0).get_data(reject_by_annotation="omit")
    hi = eeg.copy().filter(55.0, 95.0).get_data(reject_by_annotation="omit")
    lo = lo - np.median(lo, 0)
    hi = hi - np.median(hi, 0)
    sd = lo.std(1)
    hf = hi.std(1) / (sd + 1e-15)
    adj, _ = mne.channels.find_ch_adjacency(eeg.info, "eeg")
    adj = adj.toarray().astype(bool)
    np.fill_diagonal(adj, False)
    win = int(2 * raw.info["sfreq"])
    nw = lo.shape[1] // win
    nc = np.zeros((nw, lo.shape[0]))
    for w in range(nw):
        c = np.nan_to_num(np.corrcoef(lo[:, w * win:(w + 1) * win]))
        nc[w] = [np.median(c[i, adj[i]]) for i in range(len(c))]
    return pd.DataFrame(dict(ch=eeg.ch_names, sd_uV=sd * 1e6, hf_ratio=hf, nbr_corr=np.median(nc, 0)))


# --------------------------------------------------------------------------- stages
class Subject:
    def __init__(self, cfg: dict, sub: str, pipeline: str):
        self.cfg, self.sub, self.pipeline = cfg, sub, pipeline
        self.P = cfg["params"]
        self.reference = cfg["pipelines"][pipeline]["reference"]
        self.eeg_dir = cfg["bids_root"] / f"sub-{sub}" / "eeg"
        self.out = cfg["deriv_root"] / pipeline / f"sub-{sub}" / "eeg"
        self.res = cfg["results_root"] / pipeline
        self.fig = cfg["fig_root"] / pipeline
        for d in (self.out, self.res, self.fig):
            d.mkdir(parents=True, exist_ok=True)
        self.montage = mne.channels.make_standard_montage(cfg["montage"])
        self.mastoids = cfg["mastoid_channels"] if self.reference == "mastoids" else []
        self.drop = [c for c in cfg["drop_channels"] if c not in self.mastoids]
        self.filt_picks = ["eeg", "eog"] + (["misc"] if self.mastoids else [])

    def bdf(self, task):
        # Paths are built with MNE-BIDS. The BDF is then read with mne.io.read_raw_bdf exactly as in the notebook
        # (mne_bids.read_raw_bids would re-type channels from channels.tsv and change the reproduction).
        p = BIDSPath(subject=self.sub, task=task, datatype="eeg", suffix="eeg", extension=".bdf",
                     root=self.cfg["bids_root"]).fpath
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    # cell 3
    def run_table(self):
        rows = []
        for task, (state, cond) in self.cfg["runs"].items():
            rw = mne.io.read_raw_bdf(self.bdf(task), preload=False)
            ev = mne.find_events(rw, stim_channel="Status", shortest_event=1, mask=0xFF, mask_type="and")
            rows.append(dict(task=task, state=state, condition=cond, start=rw.info["meas_date"],
                             duration_s=round(rw.n_times / rw.info["sfreq"], 1), sfreq=rw.info["sfreq"],
                             n_channels=len(rw.ch_names),
                             triggers=[(round(s / rw.info["sfreq"], 1), int(c)) for s, _, c in ev]))
        df = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
        df["block_order"] = np.arange(1, len(df) + 1)
        self.runs_df = df
        return df

    # cell 5
    def stage1(self, task):
        P = self.P
        raw = mne.io.read_raw_bdf(self.bdf(task), preload=False, exclude=self.drop)
        sf0 = raw.info["sfreq"]
        ev = mne.find_events(raw, stim_channel="Status", shortest_event=1, mask=0xFF, mask_type="and")
        raw.load_data()
        raw.drop_channels(["Status"])
        h1, h2 = self.cfg["heog_pair"]
        raw = mne.set_bipolar_reference(raw, h1, h2, ch_name="HEOG", drop_refs=True, copy=False)
        raw.set_channel_types({"HEOG": "eog", **{m: "misc" for m in self.mastoids}})
        raw.set_montage(self.montage, on_missing="ignore" if self.mastoids else "raise")
        dur = raw.times[-1]
        on, du, de = [0.0, dur - P["edge_s"]], [P["edge_s"]] * 2, ["BAD_edge"] * 2
        for s, _, c in ev:
            on.append(max(0.0, s / sf0 - P["marker_pad_s"]))
            du.append(2 * P["marker_pad_s"])
            de.append(f"BAD_marker_{c}")
        raw.set_annotations(mne.Annotations(on, du, de))
        raw.resample(P["sfreq_mid"])
        raw.notch_filter(P["notch"], picks=self.filt_picks)
        mus, _ = annotate_muscle(raw, threshold=P["muscle_z"], band=tuple(P["muscle_band"]), min_length_good=0.2)
        raw.set_annotations(raw.annotations + mus)
        raw.filter(P["l_freq"], P["h_freq"], picks=self.filt_picks, fir_design="firwin", phase="zero")
        raw.resample(P["sfreq"])
        a = raw.annotations
        qc = dict(task=task, duration_s=round(dur, 1), n_triggers=len(ev),
                  edge_marker_s=round(float(sum(d for d, s in zip(a.duration, a.description) if not s.startswith("BAD_muscle"))), 1),
                  muscle_s=round(float(sum(d for d, s in zip(a.duration, a.description) if s.startswith("BAD_muscle"))), 1))
        qc["muscle_pct"] = round(100 * qc["muscle_s"] / dur, 2)
        m = channel_metrics(raw)
        m["task"] = task
        return raw, m, qc

    # cell 7
    def bad_channels(self, M):
        P = self.P
        M = M.copy()
        M["z_logsd"] = M.groupby("task")["sd_uV"].transform(lambda s: robust_z(np.log(s)))
        M["z_hf"] = M.groupby("task")["hf_ratio"].transform(lambda s: robust_z(np.log(s)))
        M["z_corr"] = M.groupby("task")["nbr_corr"].transform(robust_z)
        agg = M.groupby("ch", sort=False)[["sd_uV", "hf_ratio", "nbr_corr", "z_logsd", "z_hf", "z_corr"]].median()
        agg["min_sd_uV"] = M.groupby("ch", sort=False)["sd_uV"].min()
        z = P["badch_z"]
        crit = pd.DataFrame({"high_var": agg.z_logsd > z, "low_var": agg.z_logsd < -z, "hf_noise": agg.z_hf > z,
                             "low_corr": (agg.z_corr < -z) | (agg.nbr_corr < P["badch_min_corr"]),
                             "flat": agg.min_sd_uV < P["flat_uV"]})
        agg["bad"] = crit.any(axis=1)
        agg["reasons"] = crit.apply(lambda r: ",".join(r.index[r]), axis=1)
        agg["severity"] = agg[["z_logsd", "z_hf"]].abs().max(axis=1).combine(-agg.z_corr, max)
        bads = agg[agg.bad].sort_values("severity", ascending=False)
        max_bad = int(P["max_bad_frac"] * 64)
        if len(bads) > max_bad:
            print(f"  WARNING: {len(bads)} channels flagged; keeping the {max_bad} most severe.")
            bads = bads.iloc[:max_bad]
        self.agg = agg
        return list(bads.index)

    def rereference(self, raw):
        if self.reference == "average":
            raw.set_eeg_reference("average", projection=False)
        elif self.reference == "mastoids":
            ref = raw.get_data(picks=self.mastoids).mean(0)
            raw.apply_function(lambda x: x - ref, picks="eeg", channel_wise=False)
            raw.drop_channels(self.mastoids)
        else:
            raise ValueError(self.reference)
        return raw

    # cell 7 (second half): interpolation + reference -> stage 2
    def stage2(self, raw, bads):
        raw.info["bads"] = list(bads)
        if bads:
            raw.interpolate_bads(reset_bads=True, mode="accurate")
        return self.rereference(raw)

    # cell 9
    def fit_ica(self, stage2):
        P = self.P
        chunks, info_ica = [], None
        for task in self.runs_df.task:
            r = stage2[task].copy()
            r.filter(P["ica_l_freq"], None, picks=["eeg", "eog"])
            a = r.annotations
            keep = np.array([not d.startswith("BAD_muscle") for d in a.description], bool)
            r.set_annotations(mne.Annotations(a.onset[keep], a.duration[keep], a.description[keep], orig_time=a.orig_time))
            ep = mne.make_fixed_length_epochs(r, duration=2.0, reject_by_annotation=True, preload=True)[::2]
            chunks.append(ep.get_data().astype(np.float32))
            info_ica = ep.info
            del r, ep
            gc.collect()
        X = np.concatenate(chunks).astype(np.float64)
        del chunks
        eeg_idx = mne.pick_types(info_ica, eeg=True)
        ok = np.ptp(X[:, eeg_idx], axis=-1).max(-1) < P["ica_train_ptp_uV"] * 1e-6
        ep_ica = mne.EpochsArray(X[ok], info_ica)
        del X
        ica = mne.preprocessing.ICA(n_components=P["ica_n"], method=P["ica_method"], fit_params=dict(extended=True),
                                    max_iter="auto", random_state=P["ica_seed"])
        ica.fit(ep_ica, picks="eeg")

        src = ica.get_sources(ep_ica).get_data()
        f, pxx = scipy.signal.welch(src, fs=P["sfreq"], nperseg=int(2 * P["sfreq"]), axis=-1)
        pxx = pxx.mean(0)
        del src
        lf_ratio = pxx[:, (f >= 1) & (f < 4)].mean(1) / pxx[:, (f >= 8) & (f < 13)].mean(1)
        heog_idx, heog_sc = ica.find_bads_eog(ep_ica, ch_name="HEOG", threshold=P["eog_z"])
        fp_idx, fp_sc = ica.find_bads_eog(ep_ica, ch_name=["Fp1", "Fp2"], threshold=P["eog_z"])
        fp_idx = [i for i in fp_idx if lf_ratio[i] > P["eog_lf_ratio"]]
        mus_idx, mus_sc = ica.find_bads_muscle(ep_ica, threshold=P["muscle_ica_thr"])
        labels = {}
        for i in heog_idx:
            labels.setdefault(int(i), []).append("eog(HEOG)")
        for i in fp_idx:
            labels.setdefault(int(i), []).append("eog(Fp)")
        for i in mus_idx:
            labels.setdefault(int(i), []).append("muscle")
        excl = sorted(labels, key=lambda i: -max(abs(np.asarray(heog_sc)[i]), mus_sc[i]))[:P["ica_max_exclude"]]
        ica.exclude = sorted(excl)
        tab = pd.DataFrame({"comp": range(ica.n_components_), "HEOG_r": np.round(heog_sc, 2),
                            "Fp1_r": np.round(fp_sc[0], 2), "Fp2_r": np.round(fp_sc[1], 2),
                            "muscle_score": np.round(mus_sc, 2), "lf_alpha_ratio": np.round(lf_ratio, 2),
                            "excluded": [i in ica.exclude for i in range(ica.n_components_)],
                            "label": [",".join(labels.get(i, [])) for i in range(ica.n_components_)]})
        tab["var_explained_pct"] = [round(100 * float(ica.get_explained_variance_ratio(ep_ica, components=[i], ch_type="eeg")["eeg"]), 2)
                                    for i in range(ica.n_components_)]
        self.ica_train_info = dict(n_epochs=len(ep_ica), dropped=int((~ok).sum()), n_iter=int(ica.n_iter_))
        return ica, labels, tab

    # cell 11 (+ adaptive rejection)
    def make_epochs(self, stage2, ica, exclude, run_qc):
        P = self.P
        ep_runs, psd_post = {}, {}
        run_qc = {k: dict(v) for k, v in run_qc.items()}
        # NB: ICA.apply(exclude=...) takes the UNION with ica.exclude (MNE 1.6.1, ICA._check_exclude),
        # so the set of removed components is controlled by temporarily replacing ica.exclude.
        saved_exclude, ica.exclude = list(ica.exclude), sorted(int(i) for i in exclude)
        for _, row in self.runs_df.iterrows():
            task = row.task
            state, cond = self.cfg["runs"][task]
            key = f"{state}/{cond}"
            r = stage2[task].copy()
            ica.apply(r)
            sp = r.compute_psd(method="welch", fmin=1.0, fmax=100.0, n_fft=int(4 * P["sfreq"]), picks="eeg", reject_by_annotation=True)
            psd_post[task] = sp.get_data()
            self.freqs = sp.freqs
            n_possible = int(round(r.times[-1] + 1 / P["sfreq"])) // int(P["epoch_len"])
            ep = mne.make_fixed_length_epochs(r, duration=P["epoch_len"], reject_by_annotation=True, preload=True,
                                              id=self.cfg["event_id"][key])
            ep.event_id = {key: self.cfg["event_id"][key]}
            ep.metadata = pd.DataFrame(dict(subject=f"sub-{self.sub}", task=task, state=state, condition=cond,
                                            block_order=int(row.block_order),
                                            onset_s=(ep.events[:, 0] - r.first_samp) / P["sfreq"]))
            run_qc[task].update(epochs_possible=n_possible, epochs_after_annot=len(ep))
            ep_runs[task] = ep
            del r
            gc.collect()
        ica.exclude = saved_exclude
        ptp = {t: np.ptp(e.get_data(picks="eeg"), axis=-1) for t, e in ep_runs.items()}
        allmax = np.concatenate([p.max(1) for p in ptp.values()])
        thr = float(np.clip(np.median(allmax) + P["ptp_mad_k"] * 1.4826 * np.median(np.abs(allmax - np.median(allmax))),
                            P["ptp_min_uV"] * 1e-6, P["ptp_max_uV"] * 1e-6))
        for t, e in ep_runs.items():
            bad_amp = ptp[t].max(1) > thr
            bad_flat = ptp[t].min(1) < P["flat_epoch_uV"] * 1e-6
            e.drop(np.where(bad_amp | bad_flat)[0], reason="PTP/flat")
            run_qc[t].update(epochs_ptp_rejected=int((bad_amp | bad_flat).sum()), epochs_final=len(e),
                             pct_kept=round(100 * len(e) / run_qc[t]["epochs_possible"], 1))
        epochs = mne.concatenate_epochs([ep_runs[t] for t in self.runs_df.task], add_offset=True)
        return epochs, run_qc, psd_post, thr

    # cell 13 (QC table)
    def qc_table(self, run_qc, psd_pre, psd_post, ch_names):
        qc = pd.DataFrame(run_qc.values()).merge(self.runs_df[["task", "state", "condition", "block_order"]], on="task")
        post_ch = ["O1", "O2", "Oz", "POz", "PO3", "PO4", "Pz"]
        pidx = [ch_names.index(c) for c in post_ch]
        F = self.freqs
        band = (F >= 7) & (F <= 14)
        qc["alpha_peak_hz"] = [float(F[band][np.argmax(psd_post[t][pidx][:, band].mean(0))]) for t in qc.task]
        qc["line50_pre_db"] = [float(10 * np.log10(psd_pre[t][np.argmin(abs(F - 50))] /
                                                   psd_pre[t][(abs(F - 50) > 2) & (abs(F - 50) < 5)].mean())) for t in qc.task]
        cols = ["block_order", "task", "state", "condition", "duration_s", "n_triggers", "edge_marker_s", "muscle_s", "muscle_pct",
                "epochs_possible", "epochs_after_annot", "epochs_ptp_rejected", "epochs_final", "pct_kept", "alpha_peak_hz", "line50_pre_db"]
        return qc[cols].sort_values("block_order")


# --------------------------------------------------------------------------- driver
def save_variant(cfg, variant, sub, epochs, qc, extra):
    out = cfg["deriv_root"] / variant / f"sub-{sub}" / "eeg"
    res = cfg["results_root"] / variant
    out.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    epochs.save(out / f"sub-{sub}_task-all_desc-clean_epo.fif", overwrite=True)
    if qc is not None:
        qc.to_csv(res / f"sub-{sub}_desc-qc_runs.tsv", sep="\t", index=False)
    summary = dict(subject=f"sub-{sub}", variant=variant, mne_version=mne.__version__, **extra,
                   epochs_per_condition=epochs.metadata.groupby("condition").size().to_dict(),
                   epochs_per_state=epochs.metadata.groupby("state").size().to_dict(), n_epochs_total=len(epochs))
    (res / f"sub-{sub}_desc-preproc_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"  [{variant}] sub-{sub}: {summary['epochs_per_state']}  ({extra.get('ptp_threshold_uV', '-')} uV)")


def plot_channel_qc(S: Subject, bads):
    agg = S.agg
    info64 = mne.create_info(list(agg.index), S.P["sfreq"], "eeg")
    info64.set_montage(S.montage)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, lab in zip(axes, ["z_logsd", "z_hf", "nbr_corr"], ["z log-SD (1-40 Hz)", "z HF-noise ratio", "neighbour corr"]):
        im, _ = mne.viz.plot_topomap(agg[col].values, info64, axes=ax, show=False,
                                     cmap="RdBu_r" if col != "nbr_corr" else "viridis",
                                     mask=agg.index.isin(bads), mask_params=dict(markersize=8, markerfacecolor="r"))
        ax.set_title(lab)
        plt.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(f"sub-{S.sub} [{S.pipeline}] channel QC (red = bad: {', '.join(bads) or 'none'})")
    fig.tight_layout()
    fig.savefig(S.fig / f"sub-{S.sub}_channel_qc.png", dpi=100)
    plt.close(fig)


def run(cfg, sub, pipeline):
    print(f"== sub-{sub} | pipeline {pipeline}")
    S = Subject(cfg, sub, pipeline)
    S.run_table()
    raws, metrics, run_qc = {}, [], {}
    for task in S.runs_df.task:
        raw, m, q = S.stage1(task)
        raws[task] = raw
        metrics.append(m)
        run_qc[task] = q
    M = pd.concat(metrics, ignore_index=True)
    bads = S.bad_channels(M)
    S.agg.round(3).to_csv(S.res / f"sub-{sub}_desc-channelqc.tsv", sep="\t")
    plot_channel_qc(S, bads)
    mastoid_qc = {}
    if S.mastoids:
        for task, r in raws.items():
            rr = r.copy().filter(1.0, 40.0, picks=["eeg", "misc"])
            ref = np.median(rr.get_data(picks="eeg", reject_by_annotation="omit"), 0)
            d = rr.get_data(picks=S.mastoids, reject_by_annotation="omit") - ref
            mastoid_qc[task] = {m: round(float(np.std(d[i]) * 1e6), 2) for i, m in enumerate(S.mastoids)}
            mastoid_qc[task]["corr_EXG5_EXG6"] = round(float(np.corrcoef(d)[0, 1]), 3)
    psd_pre = {}
    for task in S.runs_df.task:
        raws[task] = S.stage2(raws[task], bads)
        sp = raws[task].compute_psd(method="welch", fmin=1.0, fmax=100.0, n_fft=int(4 * S.P["sfreq"]), picks="eeg",
                                    reject_by_annotation=True)
        psd_pre[task] = sp.get_data().mean(0)
    ica, labels, tab = S.fit_ica(raws)
    tab.to_csv(S.res / f"sub-{sub}_desc-ica_components.tsv", sep="\t", index=False)
    ica.save(S.out / f"sub-{sub}_desc-ica_ica.fif", overwrite=True)

    epochs, qc_runs, psd_post, thr = S.make_epochs(raws, ica, ica.exclude, run_qc)
    qc = S.qc_table(qc_runs, psd_pre, psd_post, epochs.ch_names)
    base_extra = dict(reference=S.reference, bad_channels=bads, ica_train=S.ica_train_info,
                      ica_excluded=[int(i) for i in ica.exclude], ica_labels={int(k): v for k, v in labels.items()},
                      ptp_threshold_uV=round(thr * 1e6, 1), mastoid_sd_uV=mastoid_qc,
                      block_order=list(S.runs_df.task))
    save_variant(cfg, pipeline, sub, epochs, qc, base_extra)

    for vname, v in cfg.get("derived", {}).items():
        if v["base"] != pipeline:
            continue
        if v.get("csd"):
            ep_csd = mne.preprocessing.compute_current_source_density(epochs.copy())
            save_variant(cfg, vname, sub, ep_csd, None, dict(base_extra, derived_from=pipeline, transform="CSD (spherical spline, MNE defaults)"))
        if "exclude_labels" in v:
            # all components labelled e.g. "eog(...)", even those the original max-12 cap left out of ica.exclude
            keep = sorted(i for i, labs in labels.items() if any(lab.startswith(tuple(v["exclude_labels"])) for lab in labs))
            ep_v, qc_v, psd_v, thr_v = S.make_epochs(raws, ica, keep, run_qc)
            qc_v = S.qc_table(qc_v, psd_pre, psd_v, ep_v.ch_names)
            save_variant(cfg, vname, sub, ep_v, qc_v, dict(base_extra, derived_from=pipeline, ica_excluded=keep,
                                                            ptp_threshold_uV=round(thr_v * 1e6, 1)))
    del raws, epochs
    gc.collect()


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="*", default=cfg["subjects"])
    ap.add_argument("--pipelines", nargs="*", default=list(cfg["pipelines"]))
    a = ap.parse_args()
    print("MNE", mne.__version__, "| BIDS root:", cfg["bids_root"])
    for sub in a.subjects:
        for p in a.pipelines:
            run(cfg, sub, p)


if __name__ == "__main__":
    main()

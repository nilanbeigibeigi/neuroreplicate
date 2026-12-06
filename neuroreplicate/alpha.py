"""Experiment 1: the Berger effect.

Closing the eyes increases alpha (8-13 Hz) power over the back of the head (Berger, 1929). We test it
on every subject, estimate each person's individual alpha peak frequency (IAF), map the effect across
the scalp, and train a cross-subject classifier that has to work on people it never saw.
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_raw, interpolate_bad_channels, reject_epochs
from .stats import paired_test, bootstrap_ci

V2_TO_UV2 = 1e12


def subject_epochs(subject: int, cond: str, cfg: dict) -> mne.Epochs:
    a = cfg["alpha"]
    raw = load_raw(subject, a["runs"][cond], cfg)
    bads = interpolate_bad_channels(raw, cfg)
    raw.filter(a["l_freq"], a["h_freq"], verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    ep = mne.make_fixed_length_epochs(raw, duration=a["epoch_seconds"], preload=True, verbose="ERROR")
    ep = reject_epochs(ep, cfg)
    ep.info["description"] = ",".join(bads)          # remember which channels were repaired
    return ep


def psd(epochs: mne.Epochs, cfg: dict):
    """Welch PSD per epoch: returns (epochs, channels, freqs) in µV²/Hz and the frequency axis."""
    sf = epochs.info["sfreq"]
    sp = epochs.compute_psd(method="welch", fmin=1, fmax=40, n_fft=int(sf * 2), n_overlap=int(sf), verbose="ERROR")
    return sp.get_data() * V2_TO_UV2, sp.freqs


def band_power(p: np.ndarray, freqs: np.ndarray, band) -> np.ndarray:
    m = (freqs >= band[0]) & (freqs < band[1])
    return p[..., m].mean(axis=-1)


def individual_alpha_peak(spec: np.ndarray, freqs: np.ndarray, rng_hz) -> float:
    """Frequency of the largest spectral peak inside the alpha search range (1/f trend removed)."""
    m = (freqs >= rng_hz[0]) & (freqs <= rng_hz[1])
    f, s = freqs[m], np.log10(spec[m])
    trend = np.polyval(np.polyfit(f, s, 1), f)        # remove the 1/f slope inside the window
    return float(f[np.argmax(s - trend)])


def run(subjects: list[int], cfg: dict, out: Path) -> dict:
    a = cfg["alpha"]
    out.mkdir(parents=True, exist_ok=True)
    bands = a["bands"]
    rows, X, y, groups = [], [], [], []
    topo_eo, topo_ec, spectra = [], [], {"eyes_open": [], "eyes_closed": []}
    ch_names = info = freqs = None

    for s in subjects:
        try:
            ep = {c: subject_epochs(s, c, cfg) for c in ("eyes_open", "eyes_closed")}
        except Exception as e:                      # keep going; log the failure
            print(f"  subject {s}: skipped ({e})")
            continue
        if min(len(ep["eyes_open"]), len(ep["eyes_closed"])) < 5:
            print(f"  subject {s}: skipped (too few clean epochs)")
            continue
        res = {"subject": s}
        for c, e in ep.items():
            p, freqs = psd(e, cfg)
            ch_names, info = e.ch_names, e.info
            roi = [ch_names.index(r) for r in a["roi"]]
            mean_spec = p.mean(axis=0)                          # (channels, freqs)
            spectra[c].append(mean_spec[roi].mean(axis=0))
            alpha_ch = band_power(mean_spec, freqs, bands["alpha"])
            (topo_ec if c == "eyes_closed" else topo_eo).append(alpha_ch)
            res[f"alpha_roi_{c}"] = float(alpha_ch[roi].mean())
            res[f"n_epochs_{c}"] = len(e)
            res[f"interpolated_{c}"] = e.info["description"] or ""
            # features for the classifier: log band power, every channel
            feats = np.concatenate([np.log10(band_power(p, freqs, b)) for b in bands.values()], axis=1)
            X.append(feats); y += [int(c == "eyes_closed")] * len(feats); groups += [s] * len(feats)
        res["alpha_ratio_ec_eo"] = res["alpha_roi_eyes_closed"] / res["alpha_roi_eyes_open"]
        res["iaf_hz"] = individual_alpha_peak(spectra["eyes_closed"][-1], freqs, a["iaf_range"])
        rows.append(res)
        print(f"  subject {s:3d}: alpha EC/EO = {res['alpha_ratio_ec_eo']:.2f}, IAF = {res['iaf_hz']:.1f} Hz")

    df = pd.DataFrame(rows)
    df.to_csv(out / "alpha_per_subject.csv", index=False)

    # ---- group statistics on log alpha power (log makes power roughly normal) ----
    ec, eo = np.log10(df.alpha_roi_eyes_closed), np.log10(df.alpha_roi_eyes_open)
    stats_ = paired_test(ec.values, eo.values)
    ratio_ci = bootstrap_ci(df.alpha_ratio_ec_eo.values, seed=cfg["seed"])

    # ---- cross-subject classifier: train on some people, test on new people ----
    X, y, groups = np.vstack(X), np.array(y), np.array(groups)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    yhat, yprob = np.zeros_like(y), np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=a["cv_folds"]).split(X, y, groups):
        clf.fit(X[tr], y[tr]); yhat[te] = clf.predict(X[te]); yprob[te] = clf.predict_proba(X[te])[:, 1]
    per_subj = pd.Series(yhat == y).groupby(groups).mean()

    summary = {
        "n_subjects": int(len(df)),
        "n_epochs": int(len(y)),
        "alpha_ratio_median": float(df.alpha_ratio_ec_eo.median()),
        "alpha_ratio_mean": float(df.alpha_ratio_ec_eo.mean()),
        "alpha_ratio_ci95": ratio_ci,
        "pct_subjects_alpha_increase": stats_["pct_a_gt_b"],
        "paired_test_log_alpha": stats_,
        "iaf_mean_hz": float(df.iaf_hz.mean()), "iaf_sd_hz": float(df.iaf_hz.std()),
        "classifier": {
            "model": "Logistic regression on log band power (64 ch x 4 bands), subject-wise 10-fold CV",
            "accuracy": float(accuracy_score(y, yhat)),
            "f1": float(f1_score(y, yhat)),
            "roc_auc": float(roc_auc_score(y, yprob)),
            "per_subject_accuracy_mean": float(per_subj.mean()),
            "per_subject_accuracy_median": float(per_subj.median()),
        },
    }
    with open(out / "alpha_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---- figures ----
    from .figures import alpha_figures
    alpha_figures(df, np.array(topo_eo), np.array(topo_ec), spectra, freqs, info, per_subj, summary, cfg, out)
    return summary

"""Experiment 2: left- vs right-hand motor imagery (the basis of brain-computer interfaces).

Imagining a hand movement weakens the mu rhythm (8-13 Hz) over the OPPOSITE side of the motor cortex:
event-related desynchronization, ERD (Pfurtscheller & Lopes da Silva, 1999). We (1) measure that ERD
at C3/C4 across all subjects, and (2) decode left vs right imagery per subject with CSP + LDA,
the standard BCI baseline, testing every subject against a proper finite-sample chance level.
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import Pipeline

from .data import load_raw, interpolate_bad_channels
from .stats import binomial_chance_level, one_sample_vs, bootstrap_ci

EVENTS = {"T1": 0, "T2": 1}          # T1 = left fist, T2 = right fist (in imagery runs)


def subject_data(subject: int, cfg: dict):
    m = cfg["motor_imagery"]
    raw = load_raw(subject, m["runs"], cfg)
    interpolate_bad_channels(raw, cfg)
    raw.set_eeg_reference("average", verbose="ERROR")
    events, ev_id = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR")
    picks = mne.pick_types(raw.info, eeg=True)

    # decoding data: mu+beta band, 0.5-2.5 s after the cue
    r_dec = raw.copy().filter(m["l_freq"], m["h_freq"], verbose="ERROR")
    ep = mne.Epochs(r_dec, events, ev_id, m["tmin"], m["tmax"], picks=picks, baseline=None, preload=True, verbose="ERROR")
    X, y = ep.get_data(copy=False), (ep.events[:, 2] == 2).astype(int)

    # ERD data (Pfurtscheller & Lopes da Silva, 1999), computed the classic way:
    #  1. small Laplacian at C3/C4 (channel minus its 4 neighbours) to isolate local motor-cortex activity
    #  2. band-pass 8-13 Hz, epoch with padding, remove the evoked response so only INDUCED power remains
    #  3. Hilbert power per trial, average over trials, then % change from the pre-cue baseline
    e = m["erd"]
    lap = {"C3": ["FC3", "C1", "C5", "CP3"], "C4": ["FC4", "C2", "C6", "CP4"]}
    src = raw.get_data()
    idx = {n: i for i, n in enumerate(raw.ch_names)}
    lap_data = np.stack([src[idx[c]] - src[[idx[n] for n in lap[c]]].mean(0) for c in e["channels"]])
    r_lap = mne.io.RawArray(lap_data, mne.create_info(e["channels"], raw.info["sfreq"], "eeg"), verbose="ERROR")
    r_lap.set_meas_date(raw.info["meas_date"])               # keep annotation timing identical to the source
    r_lap.set_annotations(raw.annotations)
    r_lap.filter(*e["band"], verbose="ERROR")
    pad = 1.0
    ep_erd = mne.Epochs(r_lap, events, ev_id, e["tmin"] - pad, e["tmax"] + pad, baseline=None, preload=True, verbose="ERROR")
    d = ep_erd.get_data(copy=False)
    lab = (ep_erd.events[:, 2] == 2).astype(int)
    t = ep_erd.times
    keep = (t >= e["tmin"]) & (t <= e["tmax"])
    erd_by = {}
    for name, k in (("left", 0), ("right", 1)):
        x = d[lab == k]
        x = x - x.mean(axis=0, keepdims=True)                    # remove evoked (phase-locked) response
        pw = (np.abs(hilbert(x, axis=-1)) ** 2).mean(axis=0)[:, keep]   # trial-averaged induced power
        tt = t[keep]
        base = pw[:, (tt >= e["baseline"][0]) & (tt < e["baseline"][1])].mean(axis=1, keepdims=True)
        erd_by[name] = (pw - base) / base * 100
    t = t[keep]
    return X, y, ep.info, erd_by, t


def run(subjects: list[int], cfg: dict, out: Path) -> dict:
    m = cfg["motor_imagery"]
    out.mkdir(parents=True, exist_ok=True)
    rows, erds, patterns, info, times = [], [], {}, None, None
    for s in subjects:
        try:
            X, y, info_s, erd_by, times = subject_data(s, cfg)
        except Exception as e:
            print(f"  subject {s}: skipped ({e})")
            continue
        info = info_s
        pipe = Pipeline([("csp", CSP(n_components=m["csp_components"], reg="ledoit_wolf", log=True)),
                         ("lda", LinearDiscriminantAnalysis())])
        cv = StratifiedKFold(n_splits=m["cv_folds"], shuffle=True, random_state=cfg["seed"])
        if m["permutations"]:            # optional: exact per-subject null distribution (slow: 100x the fits)
            acc, perm, p = permutation_test_score(pipe, X, y, cv=cv, n_permutations=m["permutations"],
                                                  random_state=cfg["seed"], n_jobs=-1)
        else:                            # default: the binomial chance level below is the significance test
            acc, p = cross_val_score(pipe, X, y, cv=cv, n_jobs=-1).mean(), float("nan")
        chance = binomial_chance_level(len(y))
        rows.append({"subject": s, "n_trials": int(len(y)), "accuracy": float(acc),
                     "p_perm": float(p), "chance_level_p05": chance, "above_chance": bool(acc > chance)})
        erds.append(np.stack([erd_by["left"], erd_by["right"]]))                       # (2 cond, 2 ch, times)
        print(f"  subject {s:3d}: acc = {acc:.2f} (chance threshold {chance:.2f})")

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No subject could be processed; see the 'skipped' messages above.")
    df.to_csv(out / "mi_per_subject.csv", index=False)

    # CSP patterns from the best subject, to show WHERE on the scalp the decoder looks
    best = int(df.sort_values("accuracy").iloc[-1].subject)
    Xb, yb, info_b, _, _ = subject_data(best, cfg)
    csp = CSP(n_components=m["csp_components"], reg="ledoit_wolf", log=True).fit(Xb, yb)
    patterns = {"subject": best, "patterns": csp.patterns_[:4], "info": info_b}

    erds = np.array(erds)
    grand = np.median(erds, axis=0)        # (cond[left,right], ch[C3,C4], times); median = robust to outliers
    tw = (times >= 0.5) & (times <= 2.5)
    # lateralisation: for right-hand imagery, ERD should be stronger (more negative) at C3 than C4, and vice versa
    lat_right = erds[:, 1, 0, :][:, tw].mean(1) - erds[:, 1, 1, :][:, tw].mean(1)   # C3 - C4, right hand
    lat_left = erds[:, 0, 0, :][:, tw].mean(1) - erds[:, 0, 1, :][:, tw].mean(1)    # C3 - C4, left hand
    lat_index = lat_right - lat_left        # negative = textbook contralateral pattern
    df["lateralization_index"] = lat_index
    df.to_csv(out / "mi_per_subject.csv", index=False)

    summary = {
        "n_subjects": int(len(df)),
        "trials_per_subject_median": float(df.n_trials.median()),
        "decoder": "CSP (6 components, Ledoit-Wolf) + LDA, 5-fold stratified CV within each subject",
        "accuracy_mean": float(df.accuracy.mean()),
        "accuracy_median": float(df.accuracy.median()),
        "accuracy_ci95": bootstrap_ci(df.accuracy.values, seed=cfg["seed"]),
        "accuracy_vs_50": one_sample_vs(df.accuracy.values, 0.5),
        "pct_above_binomial_chance": float(df.above_chance.mean() * 100),
        "pct_perm_p_lt_05": None if df.p_perm.isna().all() else float((df.p_perm < 0.05).mean() * 100),
        "erd_mu_window_0.5_2.5s": {
            "C3_right_hand": float(grand[1, 0, tw].mean()), "C4_right_hand": float(grand[1, 1, tw].mean()),
            "C3_left_hand": float(grand[0, 0, tw].mean()), "C4_left_hand": float(grand[0, 1, tw].mean()),
        },
        # per-person % values have heavy tails, so the median + Wilcoxon test is the primary (robust) statistic
        "lateralization_index": one_sample_vs(lat_index, 0.0),
        "pct_subjects_contralateral": float((lat_index < 0).mean() * 100),
        "best_subject": best,
    }
    with open(out / "mi_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    from .figures import mi_figures
    mi_figures(df, grand, times, patterns, summary, cfg, out)
    return summary

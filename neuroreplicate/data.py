"""Downloading and loading PhysioNet EEGMMIDB recordings with MNE-Python."""
from __future__ import annotations

import os
from pathlib import Path

import mne
import numpy as np
import yaml
from mne.datasets import eegbci

ROOT = Path(__file__).resolve().parents[1]
# 10-05 electrode positions (renamed from "standard_1005" in recent MNE versions)
MONTAGE = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"


def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_subjects(spec: str | int | list, exclude: list[int] | None = None) -> list[int]:
    """'1-5,8' -> [1, 2, 3, 4, 5, 8], minus excluded subjects."""
    if isinstance(spec, int):
        out = [spec]
    elif isinstance(spec, list):
        out = [int(s) for s in spec]
    else:
        out = []
        for part in str(spec).split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
    ex = set(exclude or [])
    return sorted(s for s in set(out) if s not in ex)


def data_path(cfg: dict) -> Path:
    p = ROOT / cfg["dataset"]["data_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def download(subjects: list[int], runs: list[int], cfg: dict) -> None:
    for s in subjects:
        eegbci.load_data(s, runs, path=str(data_path(cfg)), update_path=False, verbose="ERROR")


def load_raw(subject: int, runs: list[int] | int, cfg: dict) -> mne.io.BaseRaw:
    """Load and concatenate runs for one subject, with standard 10-05 channel names and positions."""
    runs = [runs] if isinstance(runs, int) else list(runs)
    files = eegbci.load_data(subject, runs, path=str(data_path(cfg)), update_path=False, verbose="ERROR")
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="ERROR") for f in files]
    raw = mne.concatenate_raws(raws, verbose="ERROR") if len(raws) > 1 else raws[0]
    eegbci.standardize(raw)
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose="ERROR")
    return raw


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-12
    return (x - med) / mad


def interpolate_bad_channels(raw: mne.io.BaseRaw, cfg: dict) -> list[str]:
    """Find broken channels and repair them by spherical-spline interpolation from their neighbours.

    A channel is "bad" when its variance is far above that of its 6 nearest neighbours, or when it is flat.
    Comparing with neighbours (not with the whole head) matters: real brain activity such as eyes-closed
    alpha is spatially smooth, so it raises a whole region together and is NOT mistaken for a bad channel.
    Returns the names that were repaired.
    """
    picks = mne.pick_types(raw.info, eeg=True)
    names = [raw.ch_names[i] for i in picks]
    data = raw.copy().filter(1, 40, verbose="ERROR").get_data(picks=picks)
    lv = np.log10(data.var(axis=1) + 1e-30)
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in picks])
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    nb = np.argsort(dist, axis=1)[:, 1:7]
    excess = lv - np.median(lv[nb], axis=1)                    # log-variance above the neighbourhood
    z = _robust_z(excess)
    flat = data.std(axis=1) < 0.5e-6
    # bad = statistical outlier AND at least 10x the neighbours' variance (a real broken contact), or flat;
    # never repair more than 10% of channels (worst first), so a noisy recording can't be "cleaned" into fiction
    cand = [i for i in range(len(names))
            if (z[i] > cfg["cleaning"]["bad_channel_z"] and excess[i] > np.log10(cfg["cleaning"]["min_variance_ratio"])) or flat[i]]
    cand = sorted(cand, key=lambda i: -excess[i])[: max(1, len(names) // 10)]
    bads = [names[i] for i in cand]
    if bads:
        raw.info["bads"] = bads
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    return bads


def reject_epochs(epochs: mne.Epochs, cfg: dict) -> mne.Epochs:
    """Drop epochs whose largest peak-to-peak amplitude is an outlier within this recording."""
    d = epochs.get_data(copy=False)
    worst = (d.max(-1) - d.min(-1)).max(1) * 1e6
    keep = (_robust_z(worst) <= cfg["cleaning"]["epoch_z"]) & (worst <= cfg["cleaning"]["max_uv"])
    return epochs[np.where(keep)[0]]

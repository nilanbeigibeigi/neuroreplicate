"""Tests run on synthetic signals, so they need no download (pytest -q)."""
import numpy as np
import mne
import pytest

from neuroreplicate import stats, alpha
from neuroreplicate.data import parse_subjects, load_config, MONTAGE

CH = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
      "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4",
      "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "FT7", "FT8", "T7", "T8", "T9", "T10",
      "TP7", "TP8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4",
      "PO8", "O1", "Oz", "O2", "Iz"]


def fake_raw(eyes_closed: bool, seconds=60, sf=160.0, seed=0):
    rng = np.random.default_rng(seed + eyes_closed)
    t = np.arange(int(seconds * sf)) / sf
    data = rng.normal(0, 5e-6, (len(CH), len(t)))
    raw = mne.io.RawArray(data, mne.create_info(CH, sf, "eeg"), verbose="ERROR")
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose="ERROR")
    # alpha generator behind Oz: amplitude falls off smoothly with distance, like real volume conduction
    pos = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    w = np.exp(-np.linalg.norm(pos - pos[CH.index("Oz")], axis=1) / 0.05)
    amp = 20e-6 if eyes_closed else 4e-6
    raw._data += np.outer(w, amp * np.sin(2 * np.pi * 10 * t))
    return raw


def test_parse_subjects():
    assert parse_subjects("1-5,8", exclude=[3]) == [1, 2, 4, 5, 8]
    assert parse_subjects("1-109", exclude=[88, 92, 100, 104])[-1] == 109
    assert len(parse_subjects("1-109", exclude=[88, 92, 100, 104])) == 105


def test_chance_level_above_half_for_small_n():
    assert stats.binomial_chance_level(40) > 0.6
    assert abs(stats.binomial_chance_level(100000) - 0.5) < 0.01


def test_paired_effect_size_sign():
    a, b = np.arange(10) + 1.0, np.arange(10) + np.linspace(0, .5, 10)
    r = stats.paired_test(a, b)
    assert r["cohens_dz"] > 0 and r["pct_a_gt_b"] == 100


def test_alpha_pipeline_detects_berger_effect(monkeypatch, tmp_path):
    cfg = load_config()
    cfg["alpha"]["cv_folds"] = 3
    monkeypatch.setattr(alpha, "load_raw", lambda s, run, cfg: fake_raw(run == 2, seed=s))
    summary = alpha.run([1, 2, 3, 4, 5, 6], cfg, tmp_path)
    assert summary["pct_subjects_alpha_increase"] == 100
    assert summary["alpha_ratio_median"] > 5
    assert abs(summary["iaf_mean_hz"] - 10) <= 0.5
    assert summary["classifier"]["accuracy"] > 0.9
    assert (tmp_path / "alpha_topomap.png").exists()


def test_iaf_finds_peak():
    f = np.arange(1, 41, 0.5)
    spec = 1 / f + 2 * np.exp(-0.5 * ((f - 9.5) / 0.7) ** 2)
    assert alpha.individual_alpha_peak(spec, f, [7, 14]) == pytest.approx(9.5, abs=0.5)


def fake_mi_raw(seed=0, n_trials=30, sf=160.0):
    """Cue every 4 s; imagined hand suppresses 10 Hz mu over the opposite motor cortex."""
    rng = np.random.default_rng(seed)
    seconds = n_trials * 4 + 4
    t = np.arange(int(seconds * sf)) / sf
    data = rng.normal(0, 3e-6, (len(CH), len(t)))
    labels = rng.integers(0, 2, n_trials)
    mu_c3 = np.full(len(t), 10e-6); mu_c4 = np.full(len(t), 10e-6)
    for k, lab in enumerate(labels):
        on = (t >= 2 + 4 * k) & (t < 2 + 4 * k + 3)
        (mu_c3 if lab == 1 else mu_c4)[on] = 2e-6          # right hand -> C3 drops; left -> C4 drops
    raw = mne.io.RawArray(data, mne.create_info(CH, sf, "eeg"), verbose="ERROR")
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose="ERROR")
    pos = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    for ch, amp in (("C3", mu_c3), ("C4", mu_c4)):      # one mu generator under each hand area
        w = np.exp(-np.linalg.norm(pos - pos[CH.index(ch)], axis=1) / 0.025)
        f = 10 + rng.uniform(0.1, 0.4)                     # not an exact multiple of the 4 s trial rate, so
        raw._data += np.outer(w, amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)))   # not phase-locked to the cue
    raw.set_meas_date(1262304000)                          # real EDF files carry a recording date
    raw.set_annotations(mne.Annotations([2 + 4 * k for k in range(n_trials)], [4.1] * n_trials,
                                        ["T2" if l else "T1" for l in labels]))
    return raw


def test_motor_imagery_pipeline(monkeypatch, tmp_path):
    from neuroreplicate import motor_imagery
    cfg = load_config()
    cfg["motor_imagery"]["permutations"] = 5
    monkeypatch.setattr(motor_imagery, "load_raw", lambda s, runs, cfg: fake_mi_raw(seed=s))
    summary = motor_imagery.run([1, 2, 3, 4], cfg, tmp_path)
    assert summary["accuracy_mean"] > 0.8
    erd = summary["erd_mu_window_0.5_2.5s"]
    assert erd["C3_right_hand"] < erd["C4_right_hand"]       # contralateral desynchronization
    assert summary["lateralization_index"]["mean"] < 0
    assert (tmp_path / "mi_erd.png").exists()


def test_bad_channel_found_but_alpha_kept():
    from neuroreplicate.data import interpolate_bad_channels
    raw = fake_raw(eyes_closed=True, seed=3)
    d = raw.get_data(); d[CH.index("CP6")] *= 25          # one broken electrode
    raw._data = d
    bads = interpolate_bad_channels(raw, load_config())
    assert bads == ["CP6"]                                 # strong occipital alpha is NOT flagged

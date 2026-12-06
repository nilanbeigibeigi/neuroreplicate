"""Publication-style figures for both experiments."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

INK, MUTED = "#1d2321", "#66706c"
EO, EC = "#b5814a", "#1f5c57"
LEFT, RIGHT = "#4a7fb5", "#c0504d"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "savefig.dpi": 150})


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def alpha_figures(df, topo_eo, topo_ec, spectra, freqs, info, per_subj, summary, cfg, out):
    # 1. grand-average occipital spectrum
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for c, col, lab in (("eyes_open", EO, "Eyes open"), ("eyes_closed", EC, "Eyes closed")):
        s = np.log10(np.array(spectra[c]))
        mu, se = s.mean(0), s.std(0) / np.sqrt(len(s))
        ax.plot(freqs, mu, color=col, lw=2, label=lab)
        ax.fill_between(freqs, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=.2, lw=0)
    ax.axvspan(*cfg["alpha"]["bands"]["alpha"], color="#000", alpha=.05)
    ax.set(xlabel="Frequency (Hz)", ylabel="log10 power (µV²/Hz)", xlim=(1, 40),
           title=f"Occipital spectrum (O1/Oz/O2), n = {summary['n_subjects']} people, 95% CI")
    ax.legend(frameon=False)
    _save(fig, out, "alpha_spectrum")

    # 2. per-subject paired change
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    eo, ec = np.log10(df.alpha_roi_eyes_open), np.log10(df.alpha_roi_eyes_closed)
    for a, b in zip(eo, ec):
        ax.plot([0, 1], [a, b], color=EC if b > a else "#c0504d", alpha=.35, lw=1)
    ax.scatter(np.zeros(len(eo)), eo, color=EO, s=12, zorder=3)
    ax.scatter(np.ones(len(ec)), ec, color=EC, s=12, zorder=3)
    ax.set_xticks([0, 1], ["Eyes open", "Eyes closed"]); ax.set_xlim(-.3, 1.3)
    p = summary["paired_test_log_alpha"]
    ax.set(ylabel="log10 occipital alpha power (µV²/Hz)",
           title=f"Alpha rises in {p['pct_a_gt_b']:.0f}% of people\n(Wilcoxon p = {p['p_wilcoxon']:.1e}, dz = {p['cohens_dz']:.2f})")
    _save(fig, out, "alpha_paired")

    # 3. scalp map of the effect
    ratio = np.log10(topo_ec.mean(0) / topo_eo.mean(0))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im, _ = mne.viz.plot_topomap(ratio, info, axes=ax, show=False, cmap="Greens", contours=4)
    fig.colorbar(im, ax=ax, shrink=.75, label="log10 alpha ratio (closed / open)")
    ax.set_title("Where alpha increases on the scalp")
    _save(fig, out, "alpha_topomap")

    # 4. individual alpha peak frequency
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(df.iaf_hz, bins=np.arange(7, 14.5, .5), color=EC, edgecolor="white")
    ax.set(xlabel="Individual alpha peak frequency (Hz)", ylabel="People",
           title=f"Everyone's alpha is different: {summary['iaf_mean_hz']:.1f} ± {summary['iaf_sd_hz']:.1f} Hz")
    _save(fig, out, "alpha_iaf")

    # 5. classifier accuracy per unseen person
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(per_subj.values * 100, bins=np.arange(0, 105, 5), color=EC, edgecolor="white")
    ax.axvline(50, color=MUTED, ls="--", lw=1)
    c = summary["classifier"]
    ax.set(xlabel="Accuracy on a person never seen in training (%)", ylabel="People",
           title=f"Cross-subject decoding: {c['accuracy']*100:.1f}% (AUC {c['roc_auc']:.2f})")
    _save(fig, out, "alpha_classifier")


def mi_figures(df, grand, times, patterns, summary, cfg, out):
    # 1. per-subject accuracy vs chance
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    d = df.sort_values("accuracy").reset_index(drop=True)
    cols = [RIGHT if a else "#c9cecb" for a in d.above_chance]
    ax.bar(range(len(d)), d.accuracy * 100, color=cols, width=.85)
    ax.plot(range(len(d)), d.chance_level_p05 * 100, color=INK, lw=1, ls="--", label="chance threshold (p < .05)")
    ax.axhline(50, color=MUTED, lw=.8)
    ax.set(xticks=[], xlabel="Subjects (sorted)", ylabel="Accuracy (%)", ylim=(0, 100),
           title=f"Left vs right hand imagery, per person: mean {summary['accuracy_mean']*100:.1f}%, "
                 f"{summary['pct_above_binomial_chance']:.0f}% of people above chance")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out, "mi_accuracy")

    # 2. ERD time courses at C3 / C4
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for k, (ax, ch) in enumerate(zip(axes, cfg["motor_imagery"]["erd"]["channels"])):
        ax.plot(times, grand[0, k], color=LEFT, lw=2, label="imagine LEFT hand")
        ax.plot(times, grand[1, k], color=RIGHT, lw=2, label="imagine RIGHT hand")
        ax.axhline(0, color=MUTED, lw=.8); ax.axvline(0, color=MUTED, lw=.8, ls=":")
        ax.axvspan(.5, 2.5, color="#000", alpha=.04)
        side = "left" if ch == "C3" else "right"
        ax.set(title=f"{ch} ({side} motor cortex)", xlabel="Time from cue (s)")
    axes[0].set_ylabel("Mu power change vs baseline (%)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle(f"Mu-rhythm ERD (Laplacian, induced power), median of {summary['n_subjects']} people", x=.01, ha="left", fontsize=11)
    _save(fig, out, "mi_erd")

    # 3. CSP spatial patterns
    pats, info = patterns["patterns"], patterns["info"]
    fig, axes = plt.subplots(1, len(pats), figsize=(2.3 * len(pats), 2.6))
    for i, ax in enumerate(axes):
        mne.viz.plot_topomap(pats[i], info, axes=ax, show=False, cmap="RdBu_r", contours=0)
        ax.set_title(f"CSP {i+1}", fontsize=9)
    fig.suptitle(f"What the decoder looks at (subject {patterns['subject']})", x=.01, ha="left", fontsize=11)
    _save(fig, out, "mi_csp_patterns")

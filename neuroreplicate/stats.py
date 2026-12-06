"""Small, tested statistics helpers used across experiments."""
from __future__ import annotations

import numpy as np
from scipy import stats


def binomial_chance_level(n_trials: int, n_classes: int = 2, alpha: float = 0.05) -> float:
    """Accuracy needed to beat chance at significance `alpha` for a finite number of trials.

    Combrisson & Jerbi (2015), J Neurosci Methods 250:126-136. With few trials, 50% is NOT the right
    threshold for a 2-class problem: random guessing often scores higher by luck.
    """
    return float(stats.binom.ppf(1 - alpha, n_trials, 1.0 / n_classes) / n_trials)


def cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size for paired samples: mean difference / SD of differences."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean() / d.std(ddof=1))


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired t-test + Wilcoxon signed-rank (non-parametric check) + effect size."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_rel(a, b)
    w = stats.wilcoxon(a, b)
    return {
        "n": int(len(a)),
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "t": float(t.statistic), "p_t": float(t.pvalue),
        "wilcoxon_W": float(w.statistic), "p_wilcoxon": float(w.pvalue),
        "cohens_dz": cohens_dz(a, b),
        "pct_a_gt_b": float((a > b).mean() * 100),
    }


def one_sample_vs(x: np.ndarray, value: float) -> dict:
    x = np.asarray(x, float)
    t = stats.ttest_1samp(x, value)
    w = stats.wilcoxon(x - value)
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "sd": float(x.std(ddof=1)),
            "t": float(t.statistic), "p_t": float(t.pvalue), "p_wilcoxon": float(w.pvalue)}


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, ci: float = 95, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)

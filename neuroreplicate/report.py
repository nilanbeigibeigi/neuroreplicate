"""Turns the JSON summaries into a readable REPORT.md and a summary.json for the results website."""
import json
import platform
import shutil
from datetime import date
from pathlib import Path

import mne
import sklearn

from .data import ROOT


def _p(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def write_report(out: Path, cfg: dict):
    a = json.load(open(out / "alpha_summary.json"))
    m = json.load(open(out / "mi_summary.json"))
    pa, cl = a["paired_test_log_alpha"], a["classifier"]
    lat = m["lateralization_index"]
    erd = m["erd_mu_window_0.5_2.5s"]
    lines = [
        "# NeuroReplicate: results report",
        "",
        f"Generated {date.today().isoformat()} · MNE {mne.__version__} · scikit-learn {sklearn.__version__} · Python {platform.python_version()}",
        f"Data: {cfg['dataset']['name']} (Schalk et al., 2004; Goldberger et al., 2000). Excluded subjects: {cfg['dataset']['exclude']}.",
        "",
        "## Experiment 1: alpha rhythm, eyes open vs eyes closed (Berger effect)",
        "",
        f"- **{a['n_subjects']} people**, {a['n_epochs']} clean 2-second epochs.",
        f"- Occipital alpha power (O1/Oz/O2) was higher with eyes closed in **{pa['pct_a_gt_b']:.0f}%** of people.",
        f"- Median increase: **×{a['alpha_ratio_median']:.2f}**. Mean ×{a['alpha_ratio_mean']:.2f}, 95% bootstrap CI [{a['alpha_ratio_ci95'][0]:.2f}, {a['alpha_ratio_ci95'][1]:.2f}].",
        f"- Paired test on log power: t({pa['n']-1}) = {pa['t']:.2f}, p = {_p(pa['p_t'])}; Wilcoxon p = {_p(pa['p_wilcoxon'])}; Cohen's dz = {pa['cohens_dz']:.2f}.",
        f"- Individual alpha peak frequency: **{a['iaf_mean_hz']:.1f} ± {a['iaf_sd_hz']:.1f} Hz**.",
        f"- Cross-subject classifier (tested only on unseen people): accuracy **{cl['accuracy']*100:.1f}%**, F1 {cl['f1']:.2f}, ROC AUC {cl['roc_auc']:.2f}. Median per-person accuracy {cl['per_subject_accuracy_median']*100:.0f}%.",
        "",
        "![](alpha_spectrum.png) ![](alpha_paired.png)",
        "![](alpha_topomap.png) ![](alpha_iaf.png) ![](alpha_classifier.png)",
        "",
        "## Experiment 2: left vs right hand motor imagery (BCI)",
        "",
        f"- **{m['n_subjects']} people**, median {m['trials_per_subject_median']:.0f} imagery trials each.",
        f"- Decoder: {m['decoder']}.",
        f"- Mean accuracy **{m['accuracy_mean']*100:.1f}%** (median {m['accuracy_median']*100:.1f}%, 95% CI [{m['accuracy_ci95'][0]*100:.1f}, {m['accuracy_ci95'][1]*100:.1f}]). Against 50%: t = {m['accuracy_vs_50']['t']:.2f}, p = {_p(m['accuracy_vs_50']['p_t'])}.",
        f"- **{m['pct_above_binomial_chance']:.0f}%** of people beat the finite-sample chance threshold (binomial, p < .05; Combrisson & Jerbi, 2015)."
        + (f" {m['pct_perm_p_lt_05']:.0f}% have permutation p < .05." if m.get('pct_perm_p_lt_05') is not None else ""),
        f"- Mu ERD 0.5–2.5 s (small Laplacian, induced power, median across people): right-hand imagery C3 {erd['C3_right_hand']:.1f}% vs C4 {erd['C4_right_hand']:.1f}%; left-hand imagery C3 {erd['C3_left_hand']:.1f}% vs C4 {erd['C4_left_hand']:.1f}%.",
        f"- Lateralization index (negative = contralateral ERD, as textbooks predict): median {lat['median']:.1f} points, Wilcoxon p = {_p(lat['p_wilcoxon'])}; {m['pct_subjects_contralateral']:.0f}% of people show the contralateral pattern. (Mean {lat['mean']:.1f}, t-test p = {_p(lat['p_t'])}: per-person % values have heavy tails, so the robust test is primary.)",
        "",
        "![](mi_accuracy.png)",
        "![](mi_erd.png)",
        "![](mi_csp_patterns.png)",
        "",
        "## Notes",
        "",
        "- All cross-validation keeps preprocessing that learns from data (scaling, CSP) inside each training fold, so there is no information leakage.",
        "- The CSP patterns figure shows the best-scoring subject. It is chosen after the fact, for illustration only.",
        "- The motor-imagery accuracies on this dataset are known to be modest (few trials per person, 3 runs). Treat them as a baseline, not a state-of-the-art claim.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    docs = ROOT / "docs"
    (docs / "figures").mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        shutil.copy(f, docs / "figures" / f.name)
    json.dump({"generated": date.today().isoformat(), "alpha": a, "motor_imagery": m,
               "versions": {"mne": mne.__version__, "sklearn": sklearn.__version__}},
              open(docs / "summary.json", "w"), indent=2)
    print(f"Report written to {out / 'REPORT.md'}")

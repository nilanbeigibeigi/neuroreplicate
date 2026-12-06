# NeuroReplicate: results report

Generated 2026-12-06 · MNE 1.13.2 · scikit-learn 1.9.1 · Python 3.13.9
Data: PhysioNet EEG Motor Movement/Imagery (EEGMMIDB) v1.0.0 (Schalk et al., 2004; Goldberger et al., 2000). Excluded subjects: [88, 92, 100, 104].

## Experiment 1: alpha rhythm, eyes open vs eyes closed (Berger effect)

- **104 people**, 5739 clean 2-second epochs.
- Occipital alpha power (O1/Oz/O2) was higher with eyes closed in **97%** of people.
- Median increase: **×5.57**. Mean ×9.86, 95% bootstrap CI [7.98, 11.92].
- Paired test on log power: t(103) = 18.09, p = 9.4e-34; Wilcoxon p = 1.1e-18; Cohen's dz = 1.77.
- Individual alpha peak frequency: **10.2 ± 0.9 Hz**.
- Cross-subject classifier (tested only on unseen people): accuracy **78.8%**, F1 0.80, ROC AUC 0.87. Median per-person accuracy 83%.

![](alpha_spectrum.png) ![](alpha_paired.png)
![](alpha_topomap.png) ![](alpha_iaf.png) ![](alpha_classifier.png)

## Experiment 2: left vs right hand motor imagery (BCI)

- **105 people**, median 45 imagery trials each.
- Decoder: CSP (6 components, Ledoit-Wolf) + LDA, 5-fold stratified CV within each subject.
- Mean accuracy **59.4%** (median 57.8%, 95% CI [56.6, 62.1]). Against 50%: t = 6.60, p = 1.7e-09.
- **33%** of people beat the finite-sample chance threshold (binomial, p < .05; Combrisson & Jerbi, 2015).
- Mu ERD 0.5–2.5 s (small Laplacian, induced power, median across people): right-hand imagery C3 -23.3% vs C4 -14.9%; left-hand imagery C3 -17.5% vs C4 -21.5%.
- Lateralization index (negative = contralateral ERD, as textbooks predict): median -10.3 points, Wilcoxon p = 0.002; 64% of people show the contralateral pattern. (Mean -5.3, t-test p = 0.679: per-person % values have heavy tails, so the robust test is primary.)

![](mi_accuracy.png)
![](mi_erd.png)
![](mi_csp_patterns.png)

## Notes

- All cross-validation keeps preprocessing that learns from data (scaling, CSP) inside each training fold, so there is no information leakage.
- The CSP patterns figure shows the best-scoring subject. It is chosen after the fact, for illustration only.
- The motor-imagery accuracies on this dataset are known to be modest (few trials per person, 3 runs). Treat them as a baseline, not a state-of-the-art claim.
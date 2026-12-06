# NeuroReplicate

**Reproducible EEG + machine-learning analyses on real human brain data.**

NeuroReplicate re-tests two classic neuroscience findings on **105 people** from the public [PhysioNet EEG Motor Movement/Imagery dataset](https://doi.org/10.13026/C28G6P) (64-channel EEG, BCI2000). One command runs everything, from the raw EDF files to statistics, figures and a written report.

**[▶ Results website](https://nilanbeigibeigi.github.io/neuroreplicate/)** · **[Full report with all statistics](results/REPORT.md)** · built by [Nilan Beigi](https://nilanbeigibeigi.github.io/Nilan-Portfolio/)

| Finding | Question | Result on real data |
|---|---|---|
| **Berger effect** (1929) | Does alpha (8–13 Hz) grow over the visual cortex when the eyes close? | Yes in **97% of 104 people**. Median **×5.6** increase, paired t(103) = 18.1, p ≈ 1e-33, Cohen's dz = 1.77. Individual alpha peak **10.2 ± 0.9 Hz**. |
| ↳ ML | Can a model detect eyes closed in a person it has **never seen**? | **78.8%** accuracy, ROC AUC **0.87** (subject-wise 10-fold CV) |
| **Motor-imagery ERD** (Pfurtscheller, 1999) | Does imagining a hand movement suppress the mu rhythm over the opposite motor cortex? | Mu power drops **15–23%** after the cue, more on the opposite side. Right hand: C3 −23% vs C4 −15%; left hand: C4 −21% vs C3 −17%. **64%** of people show the contralateral pattern (median index −10.3, Wilcoxon p = 0.002). The mean-based t-test is not significant (p = 0.68) because a few people have extreme values. |
| ↳ BCI decoding | Can CSP + LDA tell left- from right-hand imagery for each person? | Mean **59.4%** (95% CI 56.6–62.1%) with ~45 trials per person. **33%** of people are clearly above the finite-sample chance level. |

![Alpha spectrum](docs/figures/alpha_spectrum.png)
![ERD](docs/figures/mi_erd.png)

## Why this is research-grade, not a demo

- **Real data, proper citations.** The pipeline downloads the original EDF files from PhysioNet. Nothing is simulated.
- **No data leakage.** Scaling and CSP are fit inside each training fold. The alpha classifier is tested only on people it never saw.
- **Honest significance.** With ~45 trials, 50% is the wrong chance level. Each person is tested against a binomial threshold (Combrisson & Jerbi, 2015), and an optional permutation test is available. Group effects report effect sizes, bootstrap CIs and non-parametric tests.
- **Careful cleaning:**
  - Broken electrodes are found by comparing each channel with its 6 nearest neighbours, then repaired by spherical-spline interpolation.
  - Noisy epochs are rejected *within each recording*. A fixed µV cutoff would throw away eyes-closed data just because strong alpha makes it larger, which biases the very effect being measured.
- **Textbook ERD method.** Small Laplacian at C3/C4, evoked response removed (induced power only), trial-averaged power, % change vs. the pre-cue baseline, median across people.
- **Tested.** Unit tests (`pytest`) run the full pipelines on synthetic EEG with known ground truth. They check, for example, that a broken channel is repaired while real occipital alpha is not mistaken for noise.
- **Configurable.** Every analysis choice (bands, windows, thresholds, subjects, CV folds) lives in [`config.yaml`](config.yaml).

## Run it

```bash
git clone https://github.com/nilanbeigibeigi/neuroreplicate && cd neuroreplicate
python -m venv .venv && .venv/Scripts/activate      # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q                                           # 7 tests, synthetic data, ~20 s
python -m neuroreplicate all                        # downloads ~1 GB, runs both experiments, writes the report
python -m neuroreplicate all --subjects 1-10        # quick run on 10 people
```

Outputs go to `results/`: per-subject CSVs, JSON summaries, figures and `REPORT.md`. The website in `docs/` reads `docs/summary.json`.

## Use it for your own question

- **Change parameters:** edit `config.yaml` (for example, test the theta band or a different time window).
- **Add an experiment:** copy `neuroreplicate/alpha.py`. The loader (`data.load_raw`), the cleaning (`interpolate_bad_channels`, `reject_epochs`) and the statistics (`stats.py`) are reusable building blocks.
- **Other runs in the dataset:** 14 runs per person, including real movement, imagined movement, and both fists vs. both feet. Point the config at different run numbers.

## Project structure

```
neuroreplicate/
  data.py            download, load, channel cleaning, epoch rejection
  alpha.py           experiment 1: Berger effect + cross-subject classifier + IAF
  motor_imagery.py   experiment 2: ERD/ERS + per-subject CSP/LDA decoding
  stats.py           paired tests, effect sizes, bootstrap CI, binomial chance level
  figures.py         publication-style figures
  report.py          REPORT.md + docs/summary.json
tests/               pytest suite on synthetic EEG
config.yaml          every analysis choice
results/             outputs (CSV, JSON, PNG, REPORT.md)
docs/                results website (GitHub Pages)
```

## Limitations

- Motor-imagery accuracies are modest because this dataset has only ~45 imagery trials per person and no calibration session. This is a well-known property of EEGMMIDB. Treat 59% as a transparent baseline, not a state-of-the-art claim.
- The CSP pattern figure uses the best-scoring person, chosen after the fact, for illustration only.
- Subjects 88, 92, 100 (recorded at 128 Hz) and 104 are excluded, as is standard for this dataset.

## Data and citations

Please cite the dataset and PhysioNet if you use this work (see [`CITATION.cff`](CITATION.cff)):

- Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (v1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
- Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Trans. Biomed. Eng.* 51(6), 1034–1043.
- Goldberger, A.L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215–e220.

Methods: Gramfort et al. (2013) *MNE-Python*; Pfurtscheller & Lopes da Silva (1999) *Clin. Neurophysiol.* (ERD/ERS); Combrisson & Jerbi (2015) *J. Neurosci. Methods* (chance levels).

Raw EEG files are **not** redistributed in this repository. They are downloaded from PhysioNet under its terms. Code: MIT License.

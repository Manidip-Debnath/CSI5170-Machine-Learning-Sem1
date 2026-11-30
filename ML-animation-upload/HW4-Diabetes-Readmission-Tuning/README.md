<p align="center"><img src="assets/banner_animated.gif" alt="An Oakland University Project — Predicting 30-Day Hospital Readmission: Model Selection and Hyperparameter Tuning" width="100%"></p>

# Predicting 30-Day Hospital Readmission — Model Selection & Hyperparameter Tuning

<p align="center"><img src="assets/animation.gif" alt="Cross-validation PR-AUC moving from default to tuned settings" width="85%"></p>

**An Oakland University course project** · CSI 5170/4170 Machine Learning · Fall 2026 · Homework 4
Author: **Manidip Debnath** (Oakland University)

> **Disclaimer.** This is a student coursework repository. It is **not** an official Oakland University publication or product, and the OU name and logos are used only to identify the course. The models are for education and research, **not for clinical use**.

---

> **Which version was graded?** The Homework 4 submission is in [`submission/`](submission/), unchanged. Everything else here is a later extension with a wider search, and its results differ: it selects XGBoost (test PR-AUC 0.231), while the submission selected HistGradientBoosting (0.228).

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | The files in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: a wider search, nested cross-validation, paper, slides, tests and documentation |

## The question

> When the signal is weak and the classes are imbalanced, **does hyperparameter tuning really help — and for whom?**

I answer it on the public *Diabetes 130-US Hospitals (1999–2008)* data (UCI #296, 101,766 encounters) with a protocol designed not to flatter the result: patient-grouped splits, leak-free pipelines, thresholds chosen on validation data, a test set scored **once** within this extension (the submission had already scored the same test set), patient-cluster bootstrap intervals and a nested cross-validation check.

## Headline results (one run, seed 42)

| | |
|---|---|
| Usable encounters / positive rate | 99,340 / 11.4 % (split 59,605 · 19,868 · 19,867) |
| Models compared | 8 (LR, DT, RF, ExtraTrees, HistGB, XGBoost, LightGBM, MLP) + soft-vote ensemble |
| Selected model (one-standard-error rule) | **XGBoost** |
| Test PR-AUC (base rate 0.114) | **0.231** (95 % patient-cluster CI 0.214 – 0.253) |
| Tuning gain, chosen model, test | **+0.026** PR-AUC (paired CI +0.018 … +0.036) |
| Tuning gain, nested CV (3 outer folds) | **+0.027**, positive in 3 / 3 folds |
| Best *untuned* model on test | HistGradientBoosting, 0.226 — within 0.005 of the best tuned model |
| Resampling (SMOTE / under-sampling) | no gain over class weights + a tuned threshold |

**Take-away.** Tuning rescues high-variance learners (decision tree +0.078, MLP +0.051, extra trees +0.041, XGBoost +0.030 validation PR-AUC) but barely moves LightGBM / HistGradientBoosting; the tuned models end up bunched within ≈ 0.01 PR-AUC. Full numbers: [`docs/RESULTS.md`](docs/RESULTS.md). Weak spots (modest absolute performance, a near-tie between XGBoost and LightGBM, one range-edge optimum) are stated plainly in the notebook §14–15 and in [`docs/SCOPE.md`](docs/SCOPE.md).

## Pipeline

<p align="center"><img src="assets/animated/pipeline.gif" alt="Pipeline diagram" width="100%"></p>

Source: [`docs/diagrams/pipeline.dot`](docs/diagrams/pipeline.dot) (Graphviz) · vector copy: [`assets/pipeline.svg`](assets/pipeline.svg).

## What is in the repository

| Deliverable | File |
|---|---|
| **Notebook** (clean source) | [`notebooks/HW4_Manidip_Debnath_source.ipynb`](notebooks/HW4_Manidip_Debnath_source.ipynb) |
| **Executed notebook** with every output | [`notebooks/HW4_Manidip_Debnath_executed.ipynb`](notebooks/HW4_Manidip_Debnath_executed.ipynb) · [HTML copy](notebooks/HW4_Manidip_Debnath_executed.html) |
| **Outputs** — CSV tables, 23 figures, EDA dashboard | [`outputs/`](outputs/) |
| **Report** — IEEE-format paper (extension) | [PDF](paper/HW4_readmission_paper.pdf) · [LaTeX source](paper/) |
| **Slides** — PowerPoint deck (15 slides) + PDF copy | [`slides/`](slides/) |
| **Code** — notebook as one script, builders, tests | [`src/`](src/) · [`scripts/`](scripts/) · [`tests/`](tests/) |
| **Docs** — map, scope, methodology, results, reproduction, brainstorm | [`docs/`](docs/) |

New here? Start with [`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md) (where everything is) and [`docs/SCOPE.md`](docs/SCOPE.md) (what is — and is not — claimed). The reasoning behind the repository layout is in [`docs/BRAINSTORM.md`](docs/BRAINSTORM.md).

## Rubric map (Homework 4)

| Rubric part | Points | Where |
|---|---|---|
| Data — selection, postmortem, cleaning, split, pipeline, imbalance, visualisation | 15 | Notebook §1–8, figures 01–10 |
| Models & tuning — 8 models, defaults, grid / random search, resampling | 35 | §9–11b, figures 11–15 |
| Metrics & charts — validation and test evaluation, curves, intervals | 20 | §12–13, figures 16–21 |
| Analysis — tuning effect, accuracy vs cost, limitations | 20 | §14–15 (and the paper) |
| Report PDF | 10 | [`paper/`](paper/) |

## Read this first: honest caveats

- **Modest absolute performance.** Test PR-AUC is 0.231 against a base rate of 0.114 (ROC-AUC 0.67). That is typical for administrative readmission data, but it is not a strong predictor and must not be used clinically.
- **Tuning helps unevenly.** It lifted seven of eight models on validation, mostly the weaker defaults. For logistic regression, HistGradientBoosting and LightGBM the change is under 0.002.
- **Near-tie in the final pick.** XGBoost, LightGBM and Extra Trees are statistically indistinguishable; the tie-break is run time and can flip between runs. See [`docs/MODEL_CHOICE.md`](docs/MODEL_CHOICE.md).
- **Resampling did not help.** SMOTE and under-sampling lowered PR-AUC in 6 of 6 cases on the tuned top 3.
- **Single seed, assumed costs.** Intervals show test-set noise, not split-to-split variance. The 5:1 cost ratio is an assumption.
- **Coursework.** Not an official Oakland University publication.

## Quick start

```bash
git clone https://github.com/Manidip-Debnath/CSI5170-Machine-Learning-Sem1.git && cd CSI5170-Machine-Learning-Sem1/HW4-Diabetes-Readmission-Tuning
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# the dataset is already in ./data (see data/README.md)
jupyter lab notebooks/HW4_Manidip_Debnath_source.ipynb   # or open it in VS Code → Run All
```

Run time ≈ 90 minutes on two CPU cores (≈ 35 min on a recent laptop); a smoke test with `HW4_FAST=1` takes ≈ 6 minutes. Details: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Tests

```bash
pytest tests -q --ignore=tests/test_fuzz_100k.py     # 85 unit / white-box / black-box tests, ≈ 10 s
```
They `exec` the notebook's own library cells, so they test the code that produced the results.

## Data and licence

Data: Strack et al. (2014), UCI Machine Learning Repository #296, **CC BY 4.0** — not redistributed here, see [`data/README.md`](data/README.md). Code and documents: MIT ([`LICENSE`](LICENSE)). Logos: property of Oakland University, used as supplied ([`assets/README.md`](assets/README.md)).

## Citation

See [`CITATION.cff`](CITATION.cff).

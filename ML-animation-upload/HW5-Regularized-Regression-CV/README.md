<p align="center"><img src="assets/banner_animated.gif" alt="Oakland University course project banner" width="100%"></p>

<p align="center"><img src="assets/animation.gif" alt="Training and validation error as lambda grows" width="85%"></p>

<h1 align="center">Regularized Linear & Logistic Regression with Cross-Validation</h1>
<p align="center"><b>Library vs from-scratch implementations on Medical Insurance Costs</b><br>
An <b>Oakland University</b> course project - CSI 5170/4170 Machine Learning (Fall 2026, Homework 5)<br>
Author: <b>Manidip Debnath</b></p>

<p align="center">
<img alt="python" src="https://img.shields.io/badge/python-3.11%2B-blue">
<img alt="numpy-only" src="https://img.shields.io/badge/from--scratch-NumPy%20only-b59a5a">
<img alt="tests" src="https://img.shields.io/badge/randomized%20checks-310%2C406%20passed-brightgreen">
<img alt="mutants" src="https://img.shields.io/badge/mutants%20killed-23%2F23-brightgreen">
<img alt="coverage" src="https://img.shields.io/badge/coverage-98%25-brightgreen">
<img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

> *Unofficial student coursework. The Oakland University name and Grizzly logo are trademarks of Oakland University, shown only to identify the course; they are not covered by the MIT licence and imply no endorsement.*

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | From the HW5 zip: `HW5.ipynb`, `HW5.html`, the main code and test scripts, `data/`, figures 01 to 16, `results/`, the IEEE report and the extended notes (figure links later repaired) |
| **Added later** | Banner, pipeline diagram, slides, brainstorm, scope, project map, CI, and the v2 work: `advanced.py`, `test_advanced.py`, figures 17 to 20 |

## What this project does
It predicts **medical insurance charges** two ways and studies how the regularization strength **λ** changes the models:

| Task | Target | Model | Selected by |
|---|---|---|---|
| Regression | `log(charges)` | Ridge | repeated 5-fold CV **MSE** |
| Classification | top-quartile cost (≥ $16,658, ~25% positive) | L2 logistic regression | repeated 5-fold CV **log-loss** |

Each model is implemented **twice**: with scikit-learn (`GridSearchCV`) and **from scratch in NumPy** (ridge closed form/SVD, logistic gradient descent and Newton-IRLS, lasso coordinate descent). The scratch code may use scikit-learn **only** to generate cross-validation folds, as the assignment requires.

## Pipeline
<p align="center"><img src="assets/animated/pipeline.gif" alt="Pipeline diagram" width="100%"></p>

<details><summary>Same pipeline as a Mermaid diagram (renders on GitHub)</summary>

```mermaid
flowchart LR
  A[insurance.csv<br/>1,338 rows] --> B[Clean<br/>1 duplicate removed]
  B --> C[Stratified 80/20 split<br/>1,069 / 268]
  C --> D[Features<br/>base 8 / poly2 44]
  D --> E[Standardize<br/>inside each CV fold]
  E --> F[Library path<br/>GridSearchCV]
  E --> G[Scratch path<br/>NumPy only]
  F --> H[Select λ<br/>min CV and 1-SE]
  G --> H
  H --> I[Test metrics<br/>+ bootstrap CIs]
  I --> J[Analysis of λ<br/>paths, learning curve,<br/>nested CV, 200 splits]
  J --> K[Verification<br/>310k checks, 23 mutants]
  K --> L[Report, notebook, slides]
```
</details>

## Key results (test set, 268 rows)
| | Features | λ* (lib = scratch) | MAE ($) / MSE (log) / R² | Acc / F1 / AUC |
|---|---|---|---|---|
| Ridge | base (8) | 3.55 | 3,809 / 0.174 / 0.771 | - |
| Ridge | **poly2 (44)** | 1.26 | **2,638 / 0.130 / 0.829** | - |
| Logistic | base (8) | 3.55 | - | 0.918 / 0.810 / 0.879 |
| Logistic | poly2 (44) | 0.631 | - | 0.922 / 0.817 / 0.866 |

* The library and from-scratch versions pick **the same λ in all four settings** and agree on coefficients to < 1e-5.
* **Feature engineering beat regularization at n = 1,069**: degree-2 terms lift ridge R² from 0.771 to 0.829.
* Tuned λ gives a **small but significant** gain in logistic log-loss (+0.014) and AUC (+0.003) over 200 random splits; for ridge MSE it is negligible. With **n = 30** it is large: ridge test MSE **18.4 → 0.30**.
* Too large a λ underfits; F1 at the 0.5 threshold falls to **0** even while AUC stays high (probabilities shrink toward the base rate).
* Newton-IRLS needs **6** iterations where gradient descent needs **~130** (base features; ~16,000 on collinear poly2).

<p align="center"><img src="figures/animated/02_cv_curves.gif" width="49%"> <img src="figures/animated/07_learning_curve.gif" width="49%"></p>

## Advanced extensions (v2)
Run `python advanced.py` (about 5 s). Idea scoring is in [`docs/BRAINSTORM_V2.md`](docs/BRAINSTORM_V2.md).

| Extension | Result |
|---|---|
| **Elastic net from scratch** (coordinate descent) | Matches `sklearn.ElasticNet` to **9e-12**. CV picks alpha 0.0041, l1_ratio 0.7; test MSE 0.175 vs ridge 0.174 with 8 of 8 features kept |
| **Conformal prediction intervals** | Overall coverage is valid (80.1 / 90.1 / 95.2% for 80 / 90 / 95% targets), **but smokers get only 62% at the 80% target** |
| **Mondrian (per-group) conformal** | Repairs it: smokers 81.1%, non-smokers 80.3% at the 80% target |
| **Selection stability** (200 bootstraps) | Age, BMI, children, smoker: always selected. `region_northwest` only 11% (lasso); elastic net is steadier on correlated dummies |
| **Subgroup audit** | Smokers: MAE about **$11,400** vs $2,100 for non-smokers; model over-predicts smokers and under-predicts non-smokers |

<p align="center"><img src="figures/animated/18_conformal.gif" width="49%"> <img src="figures/animated/20_subgroup_audit.gif" width="49%"></p>

## Quick start
```bash
git clone <this-repo-url> && cd <repo>
pip install -r requirements.txt
python hw5.py                    # ~10 min on 2 cores: regenerates figures/ and results/
python run_tests.py              # randomized test suite (default 300k checks; use --target 20000 for a quick run)
python mutation_test.py          # injects 23 bugs - the suite must catch every one
python make_ieee.py              # rebuilds docs/IEEE report (needs pdflatex)
jupyter nbconvert --to notebook --execute HW5.ipynb   # or open HW5.ipynb and Run All
```
The executed output is already included - open **`HW5.html`** to read the notebook with all plots, no setup needed.

## Repository contents
| Path | What |
|---|---|
| [`docs/IEEE_Report.pdf`](docs/IEEE_Report.pdf) | Main report, IEEE two-column format (8 pages) |
| [`docs/HW5_Slides.pptx`](docs/HW5_Slides.pptx) | Presentation deck |
| [`HW5.ipynb`](HW5.ipynb) / [`HW5.html`](HW5.html) | Executed master notebook and its rendered output |
| [`scratch.py`](scratch.py) | From-scratch NumPy implementations |
| [`hw5.py`](hw5.py) | Complete pipeline script |
| [`run_tests.py`](run_tests.py), [`mutation_test.py`](mutation_test.py) | Verification suite |
| [`advanced.py`](advanced.py), [`test_advanced.py`](test_advanced.py) | v2: elastic net, conformal intervals, stability, subgroup audit |
| [`docs/BRAINSTORM_V2.md`](docs/BRAINSTORM_V2.md) | Second brainstorm: reviewer questions, scored ideas, findings |
| [`docs/BRAINSTORM.md`](docs/BRAINSTORM.md) | Design thinking, decisions, red flags found and fixed |
| [`docs/SCOPE.md`](docs/SCOPE.md) | In/out of scope, acceptance criteria |
| [`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md) | Annotated file tree and data flow |
| [`docs/Extended_Technical_Notes.pdf`](docs/Extended_Technical_Notes.pdf) | Auto-generated extended notes |
| `figures/`, `results/`, `data/`, `assets/` | Plots, numeric results, dataset, banner/diagram |

## Verification
* **310,406 randomized checks, 0 failures** - unit, white-box, black-box and integration blocks; numerical warnings count as failures ([report](docs/TEST_REPORT.md)).
* **Mutation testing:** 23 plausible bugs (penalized intercept, unsafe step size, flipped AUC, ...) injected one at a time; the suite caught **23/23** ([report](docs/MUTATION_REPORT.md)).
* **98%** line + branch coverage of `scratch.py`.
* The audit found and fixed real defects (omitted `smoker` predictor, duplicate row, charges-derived feature, GD overflow, Newton convergence) - see [BRAINSTORM](docs/BRAINSTORM.md).

## Limitations
One 268-row test split cannot resolve differences below ~0.01 AUC (hence the 200-split study); the 1-SE rule treats 50 repeated-CV scores as independent; errors are in log units. The models are for teaching only - sex and region are protected/proxy attributes and must not be used to price real insurance.

## Data & references
Medical Insurance Costs from B. Lantz, *Machine Learning with R* (Packt, 2013) - <https://github.com/stedy/Machine-Learning-with-R-datasets>. Hoerl & Kennard (1970) ridge regression; Tibshirani (1996) lasso; Pedregosa et al. (2011) scikit-learn; Efron (1979) bootstrap. Full list in the report.

## Author
**Manidip Debnath** - Oakland University, CSI 5170/4170 Machine Learning.

# Project scope

*Author: Manidip Debnath - CSI 5170/4170, Oakland University*

## In scope
| # | Item | Where |
|---|---|---|
| 1 | Public dataset, missing-value/duplicate handling, standardization, EDA plots | notebook sec. 1; `figures/01_eda.png` |
| 2 | Library ridge + L2 logistic with grid search and cross-validation (`GridSearchCV`, repeated 5-fold) | notebook sec. 2 |
| 3 | The same models **from scratch in NumPy** (ridge closed form/SVD, logistic GD + Newton/IRLS, lasso CD); sklearn used only to generate CV folds | `scratch.py`, notebook sec. 2 (scratch path) and the `%%writefile` cell |
| 4 | MAE, MSE (+R2); accuracy, F1 (+AUC, log-loss) computed by hand and cross-checked; **bar charts** with bootstrap CIs | notebook sec. 3-4; `figures/04_*`, `05_*` |
| 5 | Analysis of the impact of lambda: CV curves, coefficient paths, learning curve, nested CV, Monte-Carlo study, bias-variance, lasso, calibration, scaling | notebook sec. 5-9 (incl. 8b, 8c); `figures/` |
| 6 | Brief report | `docs/IEEE_Report.pdf` (IEEE two-column, 8 pages) |
| 7 | Verification of the from-scratch code | `run_tests.py`, `mutation_test.py`, `docs/TEST_REPORT.md`, `docs/MUTATION_REPORT.md` |
| 8 | Presentation | `docs/HW5_Slides.pptx` |

## Out of scope
- Non-linear models, elastic net, GLMs, deep learning.
- Causal claims about insurance pricing; fairness / regulatory analysis.
- Hyper-parameter search other than lambda (and alpha for lasso).
- Deployment, APIs, or a web UI.
- Real-world use: sex and region are protected / proxy attributes; the models are for teaching.

## Assumptions
- `data/insurance.csv` (Lantz, *Machine Learning with R*) is the dataset; one duplicate row is removed (1,337 rows used).
- Cost threshold = 75th percentile of the whole dataset (a fixed business definition).
- Random seed 42; stratified 80/20 split (1,069 train / 268 test); the test set is used once after lambda is chosen.

## Acceptance criteria (all met)
- [x] Library and scratch choose the **same lambda** in every setting and agree on coefficients (< 1e-5).
- [x] No error outputs in the executed notebook; all figures regenerate from `hw5.py`.
- [x] 0 failures in 310,406 randomized checks; 23/23 injected bugs detected; 98% coverage of `scratch.py`.
- [x] Every number in the report is generated from `results/results.json`.

## Known limitations
One 268-row test set cannot resolve differences below ~0.01 AUC (the 200-split study compensates); the 1-SE rule treats 50 repeated-CV scores as independent (understates the SE); regression errors are in log units.

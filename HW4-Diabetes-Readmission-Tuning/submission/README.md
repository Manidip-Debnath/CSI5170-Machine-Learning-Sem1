# Homework 4 as submitted

These are the files from the submission zip, unchanged (CSI 5170/4170, Fall 2026, Manidip Debnath).

The rest of this repository is a **later extension** with a wider hyperparameter search and a nested cross-validation section. Its results and conclusions differ:

| | Submitted (this folder) | Later extension |
|---|---|---|
| Selected model | HistGradientBoosting | XGBoost |
| Test PR-AUC (95% CI) | 0.228 (0.209 to 0.250) | 0.231 (0.214 to 0.253) |
| Gain from tuning the selected model | +0.002 (CI -0.003 to +0.007) | +0.026 (CI +0.018 to +0.036) |

The selected model differs between the two, so the two tuning gains are not a like-for-like comparison.

Both use the same split and seed, so the extension's test results are a second look at a test set the submission had already scored.

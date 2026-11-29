# Homework 5 - Regularized Linear and Logistic Regression with Cross-Validation
Author: **Manidip Debnath**  
CSI 5170/4170 Machine Learning, Fall 2026 - Oakland University

> Regenerated automatically by `hw5.py` -> `make_report.py` on every run (autosave); all numbers come from `results/`.

## Summary

- **Task.** Medical Insurance Costs (1337 rows after removing 1 duplicate). Ridge regression predicts `log(charges)`;
  logistic regression predicts whether a customer is in the **top cost quartile** (charges >= $16,658, 25% positive).
  Both are implemented **with scikit-learn and from scratch** (NumPy), tuned by a grid search over 41 values of the regularization coefficient λ with **repeated 5x10-fold CV**.
- **Library and scratch agree.** Same λ chosen in every setting, identical test metrics (to 4 decimals), coefficients within 7e-06 of scikit-learn.
- **Feature engineering mattered more than regularization.** Adding degree-2 terms (44 features) raised ridge R² from 0.77 to 0.83
  (test MAE $3,809 -> $2,638); the best new term is the known bmi x smoker interaction.
- **At n = 1069 the benefit of λ is small.** On the single test set the paired-bootstrap CIs include 0; over 200 random splits it is a small but significant gain in logistic log-loss / AUC, and negligible for ridge MSE (§4.2b). It becomes large when data is scarce:
  at n = 30 ridge test MSE falls from 18.45 to 0.30 and logistic log-loss from 2.27 to 0.43.
- **Verification.** 310,406 randomized unit / white-box / black-box / integration checks, 0 failures;
  mutation testing killed 23/23 injected bugs; 98% line+branch coverage of the scratch code.

## 1. Dataset and preprocessing (Part 1)

- **Data:** Medical Insurance Costs (`insurance.csv`; Lantz, *Machine Learning with R*; also on Kaggle as "Medical Cost Personal Datasets"). Downloaded from <https://github.com/stedy/Machine-Learning-with-R-datasets> (`insurance.csv`). Columns: `age, sex, bmi, children, smoker, region, charges`.
- **Cleaning:** no missing values; **1 exact duplicate row removed** (it could fall in both train and test).
  `charges` is right-skewed, so the regression target is `log(charges)` (MAE/MSE are in log units; a dollar MAE is also given).
- **Features:** one-hot encoding (`sex`, `region`, first level dropped) plus a smoker flag = 8 features (**base**). **poly2** = all monomials of degree <= 2 = 44 features
  (includes duplicated dummy columns, so the design matrix is collinear - exactly where ridge should help).
- **Standardization** (zero mean, unit variance) is fitted **on the training fold only** in every CV fold, so there is no leakage.
- **Split:** stratified 80/20 (1069 train / 268 test). The test set is used once, after λ is chosen by CV.
- **Why this classification target?** An earlier draft predicted `smoker` using `log(charges)` as a feature - but charges are a *consequence* of smoking. The top-quartile
  task uses only legitimate inputs, and an automated test now forbids any charges-derived predictor.

![Figure 1 - Data exploration: skewed charges, smoker effect, correlations, class balance, bmi x smoker interaction](../figures/01_eda.png){width=78%}

*Figure 1 - Data exploration: skewed charges, smoker effect, correlations, class balance, bmi x smoker interaction*

## 2. Methods (Parts 2 and 3)

| | Library (scikit-learn) | From scratch (NumPy only) |
|---|---|---|
| Ridge | `Ridge(alpha=λ)` | closed form `w = (XᵀX + λI')⁻¹Xᵀy`, bias unpenalized, `lstsq` fallback when singular |
| Logistic (L2) | `LogisticRegression(C=1/λ)` | **Newton / IRLS** with Armijo backtracking (used for CV); **gradient descent** with safe step `1/L` (cross-check) |
| L1 (extra) | `Lasso(alpha)` | cyclic coordinate descent with soft-thresholding |
| Grid search + CV | `GridSearchCV` | own CV loop over the same folds (scikit-learn supplies fold indices only, as allowed) |

Common protocol: λ in `logspace(-2, 4)` (41 values); `RepeatedKFold` / `RepeatedStratifiedKFold` with 5 folds x 10 repeats = 50 validation scores per λ;
ridge is selected by CV MSE and logistic regression by CV log-loss (smoother than F1). Two choices are reported: **λ\*** (lowest CV error) and the **1-SE rule**
(largest λ within one standard error of the best - the simpler model).

**Chosen λ** (identical for library and scratch): ridge base 3.55 / poly2 1.26;
logistic base 3.55 / poly2 0.631; 1-SE: ridge 56.2 / 14.1,
logistic 14.1 / 28.2.

![Figure 2 - Repeated-CV error vs λ. Library (blue) and scratch (orange) curves coincide; dotted = training error.](../figures/02_cv_curves.png){width=68%}

*Figure 2 - Repeated-CV error vs λ. Library (blue) and scratch (orange) curves coincide; dotted = training error.*

## 3. Evaluation and comparison (Part 4)

Metrics (computed by hand and cross-checked with scikit-learn to 1e-9): MAE, MSE, R² for regression; accuracy, F1, ROC-AUC, log-loss for classification
(`F1 = 2PR/(P+R)`). All values are on the **held-out test set**; brackets are 95% bootstrap CIs (10,000 resamples).

**Ridge regression on log(charges)**

| Features | Model | MAE | MSE [95% CI] | R² | MAE in $ |
|---|---|---|---|---|---|
| base | Unregularized | 0.258 | 0.174 [0.125, 0.230] | 0.771 | $3,825 |
| base | Library (λ*) | 0.258 | 0.174 [0.125, 0.230] | 0.771 | $3,809 |
| base | Scratch (λ*) | 0.258 | 0.174 [0.125, 0.230] | 0.771 | $3,809 |
| base | Scratch (1-SE λ) | 0.263 | 0.175 [0.128, 0.229] | 0.770 | $3,616 |
| poly2 | Unregularized | 0.207 | 0.130 [0.082, 0.187] | 0.829 | $2,666 |
| poly2 | Library (λ*) | 0.207 | 0.130 [0.083, 0.187] | 0.829 | $2,638 |
| poly2 | Scratch (λ*) | 0.207 | 0.130 [0.083, 0.187] | 0.829 | $2,638 |
| poly2 | Scratch (1-SE λ) | 0.207 | 0.133 [0.086, 0.189] | 0.825 | $2,569 |
| - | Predict-the-mean baseline | 0.703 | 0.762 | 0.000 | - |

![Figure 3 - Ridge test errors (bars) with 95% bootstrap CIs](../figures/04_bars_linear.png){width=58%}

*Figure 3 - Ridge test errors (bars) with 95% bootstrap CIs*

**Logistic regression - top-quartile cost**

| Features | Model | Accuracy | F1 [95% CI] | AUC | Log-loss |
|---|---|---|---|---|---|
| base | Unregularized | 0.918 | 0.810 [0.727, 0.882] | 0.878 | 0.276 |
| base | Library (λ*) | 0.918 | 0.810 [0.727, 0.882] | 0.879 | 0.276 |
| base | Scratch (λ*) | 0.918 | 0.810 [0.727, 0.882] | 0.879 | 0.276 |
| base | Scratch (1-SE λ) | 0.918 | 0.810 [0.727, 0.882] | 0.880 | 0.279 |
| poly2 | Unregularized | 0.925 | 0.825 [0.742, 0.894] | 0.858 | 0.279 |
| poly2 | Library (λ*) | 0.922 | 0.817 [0.734, 0.889] | 0.866 | 0.274 |
| poly2 | Scratch (λ*) | 0.922 | 0.817 [0.734, 0.889] | 0.866 | 0.274 |
| poly2 | Scratch (1-SE λ) | 0.918 | 0.810 [0.727, 0.882] | 0.882 | 0.273 |
| - | Majority-class baseline | 0.750 | 0.000 | 0.500 | - |

![Figure 4 - Logistic test metrics (bars) with 95% bootstrap CIs](../figures/05_bars_logistic.png){width=72%}

*Figure 4 - Logistic test metrics (bars) with 95% bootstrap CIs*

## 4. Analysis and reflection (Part 5)

**4.1 Effect of λ.** Both CV curves (Fig. 2) have the same three regimes. For small λ the penalty is negligible and the curve is flat. For large λ all weights are strongly shrunk toward 0 and
the model underfits: ridge CV MSE rises to 0.559 at λ = 10⁴ (the predict-the-mean baseline is 0.762).
Logistic regression is more fragile at the top of the grid: its F1 is flat (~0.84) and then falls to **0 from λ = 630.957**, because the shrunken probabilities never cross 0.5
and the model predicts "not high cost" for everyone. Log-loss, being smooth, degrades gracefully, which is why it is the selection criterion. With poly2 features the training
error (dotted) is clearly below the CV error for small λ and the gap closes as λ grows - the signature of overfitting being controlled.

**4.2 Did regularization help at n = 1069? On one test set, not detectably.** A paired bootstrap on the test set (same resamples for both models) gives:

| Features | Quantity | Mean gain | 95% CI | Significant? |
|---|---|---|---|---|
| base | ridge: test MSE reduction | +0.0000 | [-0.0003, +0.0003] | no |
| base | logistic: test log-loss reduction | -0.0002 | [-0.0029, +0.0029] | no |
| base | logistic: test AUC gain | +0.0015 | [-0.0001, +0.0034] | no |
| poly2 | ridge: test MSE reduction | -0.0002 | [-0.0010, +0.0006] | no |
| poly2 | logistic: test log-loss reduction | +0.0044 | [-0.0097, +0.0176] | no |
| poly2 | logistic: test AUC gain | +0.0082 | [-0.0064, +0.0236] | no |

Every interval includes 0: with 1069 samples and at most 44 features, variance is already low. CV does prefer a modest λ for poly2 (log-loss 0.252 at λ = 0.01
vs 0.241 at λ* = 0.631), but the effect is smaller than the noise of a 268-row test set. What *did* help is feature engineering
(R² 0.77 -> 0.83, MSE +0.044). The 1-SE models are simpler and, in most comparisons, statistically indistinguishable from the unregularized model; the exceptions (paired 95% CI excludes 0) are base linear MAE (gain -0.0055, CI [-0.0100, -0.0009] - the 1-SE model is *worse*).

**4.2b Removing the single-test-set limitation: 200 random 80/20 splits.** The 268-row test set is itself one random draw, so the study was repeated on 200 fresh stratified splits
(poly2 features; λ re-tuned by inner 5-fold CV on a 11-point sub-grid each time; median chosen λ = 0.63 for ridge and 0.63 for logistic). Positive values mean tuned regularization beats the unregularized fit:

| Quantity | Mean gain | 95% CI | Better in | Sign-test p |
|---|---|---|---|---|
| Ridge MSE reduction | +0.00008 | [-0.00000, +0.00016] | 67% of splits | 1.7e-06 |
| Ridge MAE reduction | +0.00009 | [-0.00003, +0.00020] | 66% of splits | 1.4e-05 |
| Logistic log-loss reduction | +0.01361 | [+0.00866, +0.01856] | 64% of splits | 0.00016 |
| Logistic AUC gain | +0.00267 | [+0.00119, +0.00415] | 62% of splits | 0.0011 |
| Logistic F1 gain (threshold 0.5) | -0.00273 | [-0.00419, -0.00127] | 29% of splits | 0.016 |

With 200 splits the picture is clearer than with one test set. Tuned regularization gives a **small but real improvement in the probabilistic / ranking quality** of the classifier (significant for: Logistic log-loss reduction, Logistic AUC gain), while the effect on ridge accuracy is tiny (+0.00008 MSE; CI includes 0). F1 at the fixed 0.5 threshold is slightly *worse* (-0.0027, CI [-0.0042, -0.0013]): shrinking probabilities toward the base rate moves some of them across the 0.5 cut-off, so a calibrated threshold (see the notebook's threshold study) matters more than λ for F1. A note on the ridge rows: the sign test (direction only) is significant while the CI of the mean (magnitude) includes 0 - the gain is consistently positive but numerically negligible (about 1e-4 in MSE, against a total MSE of about 0.14). These effects are small in absolute terms because n/p is large (about 24 rows per feature).

![Figure 5b - Distribution of the gain from tuned λ over 200 random splits](../figures/11_holdout_study.png){width=95%}

*Figure 5b - Distribution of the gain from tuned λ over 200 random splits*

**4.3 When regularization matters: the learning curve.** Re-fitting on subsamples (30 random draws each) with 44 features:

![Figure 5 - Test error vs training-set size, unregularized vs CV-tuned λ (mean ± sd over 30 subsamples)](../figures/07_learning_curve.png){width=75%}

*Figure 5 - Test error vs training-set size, unregularized vs CV-tuned λ (mean ± sd over 30 subsamples)*

At n = 30 (p > n) the unregularized fit is useless (MSE 18.45) while the CV-tuned ridge reaches 0.30; the logistic log-loss improves from 2.27 to 0.43.
The advantage disappears as n grows (at n = 1069: 0.130 vs 0.130). So the regularization coefficient is a *variance* control whose value scales with p/n.

**4.4 L2 vs L1.** The scratch lasso (coordinate descent) matches scikit-learn (max coefficient difference 3e-07, identical sparsity path). At its CV-optimal α = 0.001 it keeps
33 of 44 features with test MSE 0.1314 versus 0.1300 for ridge - similar accuracy, but sparse models become possible
(only 2 terms survive at the largest α). Dominant terms: `bmi x smoker_yes`, `age`, `age x smoker_yes`, `smoker_yes`.

![Figure 6 - Lasso: CV error vs α, number of non-zero coefficients, and coefficient paths](../figures/09_lasso.png){width=82%}

*Figure 6 - Lasso: CV error vs α, number of non-zero coefficients, and coefficient paths*

**4.5 Solvers.** For the same objective, Newton/IRLS needs 6 iterations and gradient descent 132 (at λ = 3.54813); both reach the same coefficients
(difference 4e-06). Newton is therefore used inside CV (2050 fits per grid). On the 44 collinear poly2 features at λ = 0.630957, gradient descent needs 16,390 iterations (converged: True) versus 8 for Newton (coefficient difference 3e-04); see Appendix, Fig. A4 for the base-feature comparison.

**4.6 Is the tuning procedure itself over-optimistic?** Nested CV (outer 5 x inner 5, scratch, poly2) gives MSE 0.1435 ± 0.034 against the plain CV minimum 0.1437
(negligible optimism for ridge) and log-loss 0.2474 ± 0.048 against 0.2413 (about 0.006 optimism for logistic).

**4.7 Limitations.** The headline metrics use one train/test split (§4.2b repeats the comparison on 200 splits); 41-point λ grid (7 per decade); only L2 (not L1) for logistic regression; the log-target errors are not in dollars;
the high-cost threshold uses the whole-data 75th percentile (a fixed business definition); the test set has only 268 rows, so differences below ~0.01 AUC cannot be resolved; the 1-SE rule treats the 50 repeated-CV scores as independent, which understates the standard error (0.0036 here versus 0.0113 if only the 5 folds counted), so the 1-SE model is less regularized than a conservative choice would be.

<div style="page-break-before:always"></div>

## Appendix A - Testing, red flags and fixes

**Strategy.** `run_tests.py` runs **310,406 randomized checks** (one check = one random scenario x one property): *unit* (sigmoid, metrics, standardizer, soft-threshold, AUC, polynomial features, 1-SE rule, bootstrap),
*white-box* (finite-difference gradient check, KKT/normal-equation optimality, monotone loss, bias unpenalized, line-search path), *black-box* (scratch vs scikit-learn on random problems, including
collinear and separable data), and *integration* (fold partitioning, no scaler leakage, `cv_evaluate` vs scikit-learn pipelines, end-to-end sanity of the real results, figures present).
Numerical RuntimeWarnings are treated as failures. To avoid overstating depth: 205,406 of the checks come from blocks other than the simple sigmoid and metric-formula ones. The Markdown report `TEST_REPORT.md` is autosaved every 5,000 checks.

| Block | Type | Checks | Failures | Pass rate |
|---|---|---:|---:|---:|
| U1 sigmoid | unit / white-box | 60,000 | 0 | 100.00% |
| U2 metrics vs sklearn | unit / black-box | 45,000 | 0 | 100.00% |
| U3 standardizer | unit / white-box | 24,000 | 0 | 100.00% |
| R1 ridge vs sklearn | black-box | 18,000 | 0 | 100.00% |
| R2 ridge properties | white-box | 16,800 | 0 | 100.00% |
| L1 logistic gradient check | white-box | 6,000 | 0 | 100.00% |
| L2 logistic fit: finite / monotone / vs sklearn | black-box + white-box | 7,500 | 0 | 100.00% |
| L3 logistic shrinkage over lambda grid | white-box | 3,600 | 0 | 100.00% |
| I1 CV splits & no-leakage | integration | 12,000 | 0 | 100.00% |
| I2 cv_evaluate vs sklearn pipelines | integration | 6,000 | 0 | 100.00% |
| N1 Newton logistic vs sklearn / KKT | black-box + white-box | 6,000 | 0 | 100.00% |
| N2 Newton vs gradient descent agree | black-box | 900 | 0 | 100.00% |
| K1 lasso (coordinate descent) vs sklearn / KKT | black-box + white-box | 10,500 | 0 | 100.00% |
| K2 soft-threshold operator | unit / white-box | 9,000 | 0 | 100.00% |
| A1 ROC-AUC vs sklearn (with ties) | unit / black-box | 24,000 | 0 | 100.00% |
| P1 polynomial features vs sklearn | unit / black-box | 9,000 | 0 | 100.00% |
| B1 bootstrap CI properties | unit / white-box | 3,601 | 0 | 100.00% |
| O1 one-standard-error rule | unit / white-box | 18,000 | 0 | 100.00% |
| X1 API contracts & edge cases | unit / white-box | 7,000 | 0 | 100.00% |
| V1 ridge SVD path / df / LOOCV / GCV | white-box + black-box | 23,324 | 0 | 100.00% |
| I3 real-data pipeline sanity | integration / black-box | 181 | 0 | 100.00% |

**Mutation testing** (`mutation_test.py`): 23 deliberate bugs are injected one at a time; the suite must fail on each. Result: **23/23 killed**.
Line+branch coverage of `scratch.py` under the suite: **98%**.

| # | Injected bug | Result | Caught by | Time |
|---:|---|---|---|---:|
| 1 | ridge penalizes the bias term | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |
| 2 | ridge: lambda divided by n | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |
| 3 | logistic GD: bias gets penalized | KILLED | L1 logistic gradient check, L2 logistic fit: finite / monotone / vs sklearn, N2 Newton vs gradient descent agree | 4s |
| 4 | logistic GD: fixed step size 0.5 (the original divergence bug) | KILLED | L2 logistic fit: finite / monotone / vs sklearn, L3 logistic shrinkage over lambda grid, N2 Newton vs gradient descent agree | 9s |
| 5 | sigmoid without overflow protection | KILLED | U1 sigmoid | 5s |
| 6 | standardizer uses ddof=1 | KILLED | U3 standardizer, I2 cv_evaluate vs sklearn pipelines | 6s |
| 7 | F1 formula missing factor 2 | KILLED | U2 metrics vs sklearn | 7s |
| 8 | MSE computed as MAE | KILLED | U2 metrics vs sklearn, I2 cv_evaluate vs sklearn pipelines | 6s |
| 9 | accuracy off by one sample | KILLED | U2 metrics vs sklearn | 7s |
| 10 | lasso threshold doubled | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT | 6s |
| 11 | soft-threshold without dead zone | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT, K2 soft-threshold operator | 10s |
| 12 | AUC ignores ties (max rank) | KILLED | A1 ROC-AUC vs sklearn (with ties) | 7s |
| 13 | AUC reversed | KILLED | A1 ROC-AUC vs sklearn (with ties) | 6s |
| 14 | CV leakage: scaler fitted on ALL rows | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |
| 15 | Newton gradient missing 1/n on penalty | KILLED | I2 cv_evaluate vs sklearn pipelines, N1 Newton logistic vs sklearn / KKT, N2 Newton vs gradient descent agree | 22s |
| 16 | one-SE rule picks smallest instead of largest lambda | KILLED | O1 one-standard-error rule | 6s |
| 17 | polynomial features drop the top degree | KILLED | P1 polynomial features vs sklearn | 6s |
| 18 | bootstrap not reproducible (breaks pairing) | KILLED | B1 bootstrap CI properties | 6s |
| 19 | ridge: lambda=0 fallback removed | KILLED | R1 ridge vs sklearn | 6s |
| 20 | effective df uses s instead of s^2 | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 21 | LOOCV without leverage correction | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 22 | SVD path loses intercept recentering | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 23 | log-loss sign error | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |

**Red flags found and resolved**

| # | Red flag | Cause | Fix |
|---|---|---|---|
| 1 | NaN / overflow in scratch logistic GD at large λ | fixed step 0.5 is unstable once `lr·λ/n > 2`; diverged fits silently entered the CV table | step `1/L` from the gradient's Lipschitz constant; convergence flag; warnings are errors |
| 2 | `LinAlgError` / wrong ridge fits at λ = 0 with collinear columns | `solve` on a singular XᵀX | minimum-norm `lstsq` fallback, verified against an exact full-rank oracle |
| 3 | Regression barely beat predict-the-mean | `smoker`, the dominant predictor, was missing | added; on the first-round split test MSE fell 0.559 -> 0.136 (predict-the-mean: 0.843) |
| 4 | Duplicate row in the data | train/test leakage risk | removed before splitting; row accounting asserted |
| 5 | Classifier used `log(charges)` to predict `smoker` | target-adjacent feature (leakage-like) | new task (top-quartile cost) with legitimate features; test forbids charges-derived predictors |
| 6 | Newton solver never reported convergence on some problems | Armijo test compares objective values below floating-point resolution | rounding slack + Newton-decrement stopping rule; KKT gradient < 1e-8 verified |
| 7 | Bar charts used a truncated y-axis | differences in the 4th decimal looked large | zero-based axes with bootstrap CI whiskers |
| 8 | 4 failures were bugs in the *tests* | exact float equality; too-tight stratification threshold; unreliable scikit-learn SVD solver as an oracle on rank-deficient data; wrong GD-vs-Newton assumption at huge λ | tests corrected; baseline report kept in `TEST_REPORT_baseline_before_fixes.md` |

## Appendix B - Cross-validation tables (mean over 50 validation folds; every 4th grid point shown)

**linear / poly2 features**

| λ | mse (lib) | mse (scratch) | train mse (lib) |
|---|---|---|---|
| 0.01 | 0.1439 | 0.1439 | 0.1332 |
| 0.0398107 | 0.1439 | 0.1439 | 0.1332 |
| 0.158489 | 0.1439 | 0.1439 | 0.1332 |
| 0.630957 | 0.1438 | 0.1438 | 0.1332 |
| 2.51189 | 0.1438 | 0.1438 | 0.1337 |
| 10 | 0.1461 | 0.1461 | 0.1370 |
| 39.8107 | 0.1582 | 0.1582 | 0.1499 |
| 158.489 | 0.1877 | 0.1877 | 0.1800 |
| 630.957 | 0.2292 | 0.2292 | 0.2232 |
| 2511.89 | 0.3328 | 0.3328 | 0.3283 |
| 10000 | 0.5593 | 0.5593 | 0.5554 |
**logistic / poly2 features**

| λ | logloss (lib) | logloss (scratch) | f1 (lib) | f1 (scratch) | train logloss (lib) |
|---|---|---|---|---|---|
| 0.01 | 0.2521 | 0.2521 | 0.8518 | 0.8518 | 0.1933 |
| 0.0398107 | 0.2468 | 0.2468 | 0.8524 | 0.8524 | 0.1948 |
| 0.158489 | 0.2429 | 0.2429 | 0.8526 | 0.8526 | 0.1987 |
| 0.630957 | 0.2413 | 0.2413 | 0.8522 | 0.8522 | 0.2060 |
| 2.51189 | 0.2431 | 0.2431 | 0.8477 | 0.8477 | 0.2164 |
| 10 | 0.2455 | 0.2455 | 0.8446 | 0.8446 | 0.2271 |
| 39.8107 | 0.2477 | 0.2477 | 0.8438 | 0.8438 | 0.2368 |
| 158.489 | 0.2615 | 0.2615 | 0.8455 | 0.8455 | 0.2561 |
| 630.957 | 0.3143 | 0.3143 | 0.8417 | 0.8417 | 0.3118 |
| 2511.89 | 0.4198 | 0.4198 | 0.2222 | 0.2222 | 0.4185 |
| 10000 | 0.5115 | 0.5115 | 0.0000 | 0.0000 | 0.5110 |
**linear / base features**

| λ | mse (lib) | mse (scratch) | train mse (lib) |
|---|---|---|---|
| 0.01 | 0.2060 | 0.2060 | 0.2014 |
| 0.0398107 | 0.2060 | 0.2060 | 0.2014 |
| 0.158489 | 0.2060 | 0.2060 | 0.2014 |
| 0.630957 | 0.2060 | 0.2060 | 0.2014 |
| 2.51189 | 0.2060 | 0.2060 | 0.2014 |
| 10 | 0.2060 | 0.2060 | 0.2015 |
| 39.8107 | 0.2071 | 0.2071 | 0.2028 |
| 158.489 | 0.2220 | 0.2220 | 0.2182 |
| 630.957 | 0.3263 | 0.3263 | 0.3226 |
| 2511.89 | 0.5749 | 0.5749 | 0.5712 |
| 10000 | 0.7667 | 0.7667 | 0.7637 |
**logistic / base features**

| λ | logloss (lib) | logloss (scratch) | f1 (lib) | f1 (scratch) | train logloss (lib) |
|---|---|---|---|---|---|
| 0.01 | 0.2558 | 0.2558 | 0.8431 | 0.8431 | 0.2469 |
| 0.0398107 | 0.2557 | 0.2557 | 0.8431 | 0.8431 | 0.2469 |
| 0.158489 | 0.2557 | 0.2557 | 0.8431 | 0.8431 | 0.2469 |
| 0.630957 | 0.2555 | 0.2555 | 0.8431 | 0.8431 | 0.2469 |
| 2.51189 | 0.2551 | 0.2551 | 0.8431 | 0.8431 | 0.2473 |
| 10 | 0.2568 | 0.2568 | 0.8431 | 0.8431 | 0.2507 |
| 39.8107 | 0.2738 | 0.2738 | 0.8431 | 0.8431 | 0.2700 |
| 158.489 | 0.3369 | 0.3369 | 0.8431 | 0.8431 | 0.3347 |
| 630.957 | 0.4473 | 0.4473 | 0.0000 | 0.0000 | 0.4461 |
| 2511.89 | 0.5250 | 0.5250 | 0.0000 | 0.0000 | 0.5246 |
| 10000 | 0.5528 | 0.5528 | 0.0000 | 0.0000 | 0.5527 |

## Appendix C - Additional figures

![Figure A1 - Logistic F1 and accuracy vs λ](../figures/03_f1_vs_lambda.png){width=85%}

*Figure A1 - Logistic F1 and accuracy vs λ*

![Figure A2 - Coefficient paths (scratch): all weights shrink toward 0 as λ grows](../figures/06_coef_paths.png){width=85%}

*Figure A2 - Coefficient paths (scratch): all weights shrink toward 0 as λ grows*

![Figure A3 - ROC curves and confusion matrix (poly2)](../figures/08_roc_confusion.png){width=80%}

*Figure A3 - ROC curves and confusion matrix (poly2)*

![Figure A4 - Scratch logistic solvers: Newton vs gradient descent](../figures/10_solvers.png){width=80%}

*Figure A4 - Scratch logistic solvers: Newton vs gradient descent*

## Appendix C2 - Computational scaling (training time in seconds, 44 features)

| n | scratch ridge (closed form) | sklearn Ridge | scratch logistic Newton | sklearn LogisticRegression (lbfgs) | scratch logistic GD (200 it.) |
|---|---|---|---|---|---|
| 1000 | 0.000 | 0.001 | 0.003 | 0.003 | 0.019 |
| 3000 | 0.001 | 0.002 | 0.008 | 0.004 | 0.040 |
| 10000 | 0.002 | 0.003 | 0.024 | 0.007 | 0.161 |
| 30000 | 0.005 | 0.008 | 0.060 | 0.014 | 0.485 |
| 100000 | 0.022 | 0.030 | 0.255 | 0.036 | 1.691 |

![Figure A5 - Training time vs number of rows (log-log)](../figures/12_scaling.png){width=70%}

*Figure A5 - Training time vs number of rows (log-log)*

The scratch closed-form ridge is as fast as scikit-learn (one Gram matrix and a 44x44 solve, O(np²)). Newton needs only 7 iterations even at n = 100,000, each O(np²); gradient descent is the slowest because of its much larger iteration count.

## Appendix D - Files and how to run

| File | Purpose |
|---|---|
| `hw5.py` | Full pipeline (Parts 1-5 plus extras); regenerates `figures/`, `results/`, `REPORT.md`, `REPORT.pdf` |
| `scratch.py` | From-scratch standardizer, ridge, logistic (GD and Newton), lasso, polynomial features, AUC, bootstrap, 1-SE rule, CV loop |
| `run_tests.py` | 300,000+ randomized check suite -> `TEST_REPORT.md` |
| `mutation_test.py` | mutation test (injected bugs) -> `MUTATION_REPORT.md` |
| `make_report.py` | Builds this report |

Run: `python hw5.py` (about 10 minutes on 2 cores), `python run_tests.py` (about 6 minutes), `python mutation_test.py` (about 2 minutes).

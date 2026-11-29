# Brainstorm - how the project was designed

*Author: Manidip Debnath - CSI 5170/4170, Oakland University.* This is the thinking that came **before** the code: how the assignment was read, which choices were open, what was decided and why, and what went wrong on the way.

## 1. Reading the assignment
Homework 5 asks for ridge (linear) and L2 logistic regression, with the regularization strength chosen by **grid search + cross-validation**, done **twice** (with libraries, then from scratch - libraries allowed only for CV), evaluated with MAE/MSE and accuracy/F1, shown as **bar charts**, and finished with an **analysis of the effect of lambda**.

| Part | Weight | Hidden difficulty worth planning for |
|---|---|---|
| 1 Dataset, EDA, preprocessing | 10 | choosing a dataset that supports *both* a regression and a classification target; leakage in scaling |
| 2 Library implementation | 20 | matching the *same* objective in both libraries (`C = 1/lambda`, un-penalized intercept) |
| 3 From scratch | 30 | numerics: step size, singular designs, convergence, overflow |
| 4 Metrics + bar charts | 20 | computing every metric by hand *and* cross-checking |
| 5 Analysis of lambda | 10 | going beyond "plot error vs lambda" |
| Report | 10 | brief, but backed by evidence |

## 2. Dataset brainstorm
Criteria: public and downloadable, small enough to run hundreds of CV fits, mixed numeric/categorical features, a natural continuous target *and* a defensible binary target, no missing-value drudgery, and something not already used in earlier coursework.

**Decision: Medical Insurance Costs** (1,338 customers: age, sex, BMI, children, smoker, region, charges).
- Charges are right-skewed -> regression target `log(charges)` (this makes squared error meaningful).
- Smoking x BMI / age interactions make **degree-2 features** a natural, genuinely collinear design where ridge should matter.
- Binary target = "top-quartile cost" (charges >= the 75th percentile, ~25% positive): balanced enough for F1 to be informative.

## 3. Design decisions (and the alternatives rejected)
| Question | Chosen | Rejected / why |
|---|---|---|
| Classification target | top-quartile charges | `log_charges` as a feature (leaks the target); a median split (too easy/balanced) |
| Regression features | all 6 raw variables incl. `smoker` | dropping `smoker` (first draft - removed the most important predictor) |
| Duplicates | drop the 1 duplicate row | keep (could land in both train and test) |
| Scaling | fit scaler **inside each CV fold** | scale once up-front (validation leakage) |
| lambda grid | 41 log-spaced values, 1e-2...1e4 | a 5-point grid (too coarse to see the optimum) |
| CV | repeated 5-fold x 10 (50 scores per lambda) | single 5-fold (noisy lambda* choice) |
| Selection metric | MSE (ridge), **log-loss** (logistic) | F1 (collapses to 0 when probabilities are shrunk below 0.5) |
| Logistic solver | gradient descent with step 1/L **and** Newton/IRLS | fixed learning rate (overflowed at large lambda) |
| Intercept | never penalized | penalizing it (mutation test catches this) |

## 4. "Advanced" ideas that were added on top of the requirement
1. **1-SE rule** next to the minimum-CV lambda.
2. **Paired bootstrap** (10,000 resamples) for model comparisons, with CIs on every bar.
3. **Nested CV** - is the tuning procedure itself optimistic?
4. **Learning curves** - regularization matters when n/p is small (n=30: ridge test MSE 18.4 -> 0.30).
5. **Bias-variance decomposition** over 500 training sets per size.
6. **200-split Monte-Carlo study** - removes dependence on a single 268-row test set.
7. **SVD ridge path, effective degrees of freedom, closed-form LOOCV/GCV.**
8. **Lasso** (coordinate descent) vs ridge; sparsity path.
9. **Calibration / threshold study** - why F1 collapses at large lambda.
10. **Scaling benchmark** to 100,000 rows; GD vs Newton iteration counts.
11. **Verification**: 310,406 randomized checks (unit / white-box / black-box / integration), **mutation testing** (23 injected bugs, all caught), 98% line+branch coverage.

## 5. Risk register - red flags found and fixed
| Red flag | Fix |
|---|---|
| Regression omitted `smoker` | all raw predictors used; test forbids charges-derived columns |
| Classifier used a charges-derived feature | redefined as top-quartile task |
| Duplicate row | removed, reported |
| GD overflow / NaN at large lambda | step size 1/L; mutation test confirms |
| Ridge crash at lambda=0 (collinear poly2) | `lstsq` fallback |
| Newton never reported convergence | Armijo slack + Newton-decrement stop |
| Truncated bar-chart axes exaggerate gaps | zero-based axes + CI whiskers |
| 1-SE standard error understated (50 correlated folds) | disclosed in the report |
| "Best lambda" in analysis picked on the test set | labelled descriptive-only |
| Report text out of date after scaling runs | all report numbers generated from `results.json` |

## 6. Ideas deliberately *not* done (future work)
Elastic net; a Gamma/Tweedie GLM for raw charges; fairness analysis of sex/region effects; Bayesian (Gaussian-prior) view of ridge; nonlinear models (trees/boosting) as a reference.

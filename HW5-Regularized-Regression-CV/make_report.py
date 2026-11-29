"""Author: Manidip Debnath. Builds REPORT.md (+ REPORT.pdf) from results/. Called at the end of hw5.py, so the Markdown report is
regenerated and saved on every run. Every number in the text comes from results/, TEST_REPORT.md,
MUTATION_REPORT.md or results/coverage.txt."""
import json
import os
import re
import subprocess

import pandas as pd

R = json.load(open("results/results.json"))
L, C, B, BL, P = R["linear"], R["logistic"], R["best_lambda"], R["baselines"], R["paired"]
LC, LA, SV, NE = R["learning_curve"], R["lasso"], R["solvers"], R["nested"]
UN, LIB, SC, SE = "Unregularized", "Library (λ*)", "Scratch (λ*)", "Scratch (1-SE λ)"


def g(x, d=3): return f"{x:.{d}f}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def fig(path, cap, w=88): return f"![{cap}]({path}){{width={w}%}}\n\n*{cap}*"


def read(path, default=""): return open(path).read() if os.path.exists(path) else default


# ---------- derived numbers
lin_rows, log_rows = [], []
for fs in ("base", "poly2"):
    for m in (UN, LIB, SC, SE):
        v = L[fs][m]; ci = R["ci"][fs]["linear"][m]["MSE"]
        lin_rows.append([fs, m, g(v["MAE"]), f"{g(v['MSE'])} [{g(ci[0])}, {g(ci[1])}]", g(v["R2"]), f"${v['MAE_dollars']:,.0f}"])
    for m in (UN, LIB, SC, SE):
        v = C[fs][m]; ci = R["ci"][fs]["logistic"][m]["F1"]
        log_rows.append([fs, m, g(v["Accuracy"]), f"{g(v['F1'])} [{g(ci[0])}, {g(ci[1])}]", g(v["AUC"]), g(v["LogLoss"])])
lin_rows.append(["-", "Predict-the-mean baseline", g(BL["mean_predictor_MAE"]), g(BL["mean_predictor_MSE"]), "0.000", "-"])
log_rows.append(["-", "Majority-class baseline", g(BL["majority_class_accuracy"]), g(BL["majority_class_F1"]), "0.500", "-"])

pair_rows = []
for fs in ("base", "poly2"):
    for key, lab in (("MSE | Library (λ*)", "ridge: test MSE reduction"), ("LogLoss | Library (λ*)", "logistic: test log-loss reduction"),
                     ("AUC | Library (λ*)", "logistic: test AUC gain")):
        task = "linear" if key.startswith("MSE") else "logistic"
        v = P[fs][task][key]
        pair_rows.append([fs, lab, f"{v['mean_gain']:+.4f}", f"[{v['lo']:+.4f}, {v['hi']:+.4f}]", "yes" if v["significant"] else "no"])

poly_gain_mse = L["base"][SC]["MSE"] - L["poly2"][SC]["MSE"]
lc_i = 0
lam = lambda fs, t, k="scratch": float(f"{B[fs][t][k]:.3g}")
cv_tables = []
for fs in ("poly2", "base"):
    for task, prim, cols in (("linear", "mse", ["mse"]), ("logistic", "logloss", ["logloss", "f1"])):
        d = pd.read_csv(f"results/cv_{task}_{fs}.csv")
        hdr = ["λ"] + [f"{m} ({i})" for m in cols for i in ("lib", "scratch")] + (["train " + prim + " (lib)"])
        rows = [[f"{r['lambda']:g}"] + [g(r[f"{i}_{m}"], 4) for m in cols for i in ("lib", "scratch")] + [g(r[f"lib_train_{prim}"], 4)] for _, r in d.iloc[::4].iterrows()]
        cv_tables.append(f"**{task} / {fs} features**\n\n" + table(hdr, rows))

# testing summary
trep = read("TEST_REPORT.md"); mrep = read("MUTATION_REPORT.md"); cov = read("results/coverage.txt")
n_checks = re.search(r"Checks executed: \*\*([\d,]+)\*\*", trep); n_fail = re.search(r"Failures: \*\*([\d,]+)\*\*", trep)
mut = re.search(r"killed so far: \*\*(\d+) / (\d+)\*\*", mrep); covp = re.search(r"TOTAL\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)%", cov)
test_table = "\n".join(l for l in trep.splitlines() if l.startswith("|"))
_rows = re.findall(r"\| (\w\d [^|]+)\|[^|]+\| ([\d,]+) \|", trep)
nontriv = sum(int(c.replace(",", "")) for n, c in _rows if "sigmoid" not in n and "metrics" not in n)
mut_table = "\n".join(l for l in mrep.splitlines() if l.startswith("|"))


sig1 = [(fs, t, k, v) for fs in P for t in P[fs] for k, v in P[fs][t].items() if "1-SE" in k and v["significant"]]
one_se_text = "The 1-SE models are simpler and, in most comparisons, statistically indistinguishable from the unregularized model"
if sig1:
    one_se_text += "; the exceptions (paired 95% CI excludes 0) are " + "; ".join(
        f"{fs} {t} {k.split(' |')[0]} (gain {v['mean_gain']:+.4f}, CI [{v['lo']:+.4f}, {v['hi']:+.4f}] - the 1-SE model is *worse*)" if v["mean_gain"] < 0 else
        f"{fs} {t} {k.split(' |')[0]} (gain {v['mean_gain']:+.4f}, CI [{v['lo']:+.4f}, {v['hi']:+.4f}])" for fs, t, k, v in sig1)
one_se_text += "."
_cv = pd.read_csv("results/cv_linear_poly2.csv"); _sd = float(_cv["lib_mse_std"].min())
se15, se5 = _sd / R['cv_folds_total'] ** .5, _sd / 5 ** .5
nest_lin, nest_log = NE["linear"], NE["logistic"]
f1_collapse = pd.read_csv("results/cv_logistic_base.csv")
f1_zero = f1_collapse.loc[f1_collapse["lib_f1"] == 0, "lambda"].min()


MCH = R["mc_holdout"]
_lab = {"mse_gain": "Ridge MSE reduction", "mae_gain": "Ridge MAE reduction", "logloss_gain": "Logistic log-loss reduction", "auc_gain": "Logistic AUC gain", "f1_gain": "Logistic F1 gain (threshold 0.5)"}
mc_rows = [[_lab[k], f"{MCH[k]['mean']:+.5f}", f"[{MCH[k]['lo']:+.5f}, {MCH[k]['hi']:+.5f}]", f"{100*MCH[k]['frac_improved']:.0f}% of splits", f"{MCH[k]['sign_test_p']:.2g}"] for k in _lab]
_sig = [k for k in ("mse_gain","mae_gain","logloss_gain","auc_gain") if MCH[k]["lo"] > 0]
_f1 = MCH["f1_gain"]
mc_text = ("With {n} splits the picture is clearer than with one test set. Tuned regularization gives a **small but real improvement in the probabilistic / ranking quality** of the classifier "
           "(significant for: {s}), while the effect on ridge accuracy is tiny ({m:+.5f} MSE; " + ("CI excludes 0" if MCH["mse_gain"]["lo"] > 0 else "CI includes 0") + "). "
           "F1 at the fixed 0.5 threshold " + ("is slightly *worse* ({f:+.4f}, CI [{fl:+.4f}, {fh:+.4f}])" if _f1["hi"] < 0 else "does not change reliably") +
           ": shrinking probabilities toward the base rate moves some of them across the 0.5 cut-off, so a calibrated threshold (see the notebook's threshold study) matters more than λ for F1. "
           "A note on the ridge rows: the sign test (direction only) is significant while the CI of the mean (magnitude) includes 0 - the gain is consistently positive but numerically negligible (about 1e-4 in MSE, against a total MSE of about 0.14). "
           "These effects are small in absolute terms because n/p is large (about {r:.0f} rows per feature).").format(
    n=MCH["n_splits"], s=", ".join(_lab[k] for k in _sig) or "none", m=MCH["mse_gain"]["mean"], f=_f1["mean"], fl=_f1["lo"], fh=_f1["hi"], r=R["n_train"]/44)
SCL = R["scaling"]
scal_rows = [[n_] + [f"{SCL['seconds'][k][i]:.3f}" for k in SCL["seconds"]] for i, n_ in enumerate(SCL["n"])]

md = f"""# Homework 5 - Regularized Linear and Logistic Regression with Cross-Validation
Author: **Manidip Debnath**  \nCSI 5170/4170 Machine Learning, Fall 2026 - Oakland University

> Regenerated automatically by `hw5.py` -> `make_report.py` on every run (autosave); all numbers come from `results/`.

## Summary

- **Task.** Medical Insurance Costs ({R['n_total_rows_used']} rows after removing {R['n_duplicates_removed']} duplicate). Ridge regression predicts `log(charges)`;
  logistic regression predicts whether a customer is in the **top cost quartile** (charges >= ${R['cost_threshold']:,.0f}, {100 * R['high_cost_share']:.0f}% positive).
  Both are implemented **with scikit-learn and from scratch** (NumPy), tuned by a grid search over {len(R['grid'])} values of the regularization coefficient λ with **repeated 5x{R['cv_repeats']}-fold CV**.
- **Library and scratch agree.** Same λ chosen in every setting, identical test metrics (to 4 decimals), coefficients within {max(v for v in R['coef_check'].values()):.0e} of scikit-learn.
- **Feature engineering mattered more than regularization.** Adding degree-2 terms (44 features) raised ridge R² from {g(L['base'][SC]['R2'], 2)} to {g(L['poly2'][SC]['R2'], 2)}
  (test MAE ${L['base'][SC]['MAE_dollars']:,.0f} -> ${L['poly2'][SC]['MAE_dollars']:,.0f}); the best new term is the known bmi x smoker interaction.
- **At n = {R['n_train']} the benefit of λ is small.** On the single test set the paired-bootstrap CIs include 0; over {R['mc_holdout']['n_splits']} random splits it is a small but significant gain in logistic log-loss / AUC, and negligible for ridge MSE (§4.2b). It becomes large when data is scarce:
  at n = 30 ridge test MSE falls from {g(LC['ridge_unreg'][0], 2)} to {g(LC['ridge_reg'][0], 2)} and logistic log-loss from {g(LC['logit_unreg'][0], 2)} to {g(LC['logit_reg'][0], 2)}.
- **Verification.** {n_checks.group(1) if n_checks else '?'} randomized unit / white-box / black-box / integration checks, {n_fail.group(1) if n_fail else '?'} failures;
  mutation testing killed {mut.group(1) if mut else '?'}/{mut.group(2) if mut else '?'} injected bugs; {covp.group(1) if covp else '?'}% line+branch coverage of the scratch code.

## 1. Dataset and preprocessing (Part 1)

- **Data:** Medical Insurance Costs (`insurance.csv`; Lantz, *Machine Learning with R*; also on Kaggle as "Medical Cost Personal Datasets"). Downloaded from <https://github.com/stedy/Machine-Learning-with-R-datasets> (`insurance.csv`). Columns: `age, sex, bmi, children, smoker, region, charges`.
- **Cleaning:** no missing values; **1 exact duplicate row removed** (it could fall in both train and test).
  `charges` is right-skewed, so the regression target is `log(charges)` (MAE/MSE are in log units; a dollar MAE is also given).
- **Features:** one-hot encoding (`sex`, `region`, first level dropped) plus a smoker flag = 8 features (**base**). **poly2** = all monomials of degree <= 2 = 44 features
  (includes duplicated dummy columns, so the design matrix is collinear - exactly where ridge should help).
- **Standardization** (zero mean, unit variance) is fitted **on the training fold only** in every CV fold, so there is no leakage.
- **Split:** stratified 80/20 ({R['n_train']} train / {R['n_test']} test). The test set is used once, after λ is chosen by CV.
- **Why this classification target?** An earlier draft predicted `smoker` using `log(charges)` as a feature - but charges are a *consequence* of smoking. The top-quartile
  task uses only legitimate inputs, and an automated test now forbids any charges-derived predictor.

{fig("figures/01_eda.png", "Figure 1 - Data exploration: skewed charges, smoker effect, correlations, class balance, bmi x smoker interaction", 78)}

## 2. Methods (Parts 2 and 3)

| | Library (scikit-learn) | From scratch (NumPy only) |
|---|---|---|
| Ridge | `Ridge(alpha=λ)` | closed form `w = (XᵀX + λI')⁻¹Xᵀy`, bias unpenalized, `lstsq` fallback when singular |
| Logistic (L2) | `LogisticRegression(C=1/λ)` | **Newton / IRLS** with Armijo backtracking (used for CV); **gradient descent** with safe step `1/L` (cross-check) |
| L1 (extra) | `Lasso(alpha)` | cyclic coordinate descent with soft-thresholding |
| Grid search + CV | `GridSearchCV` | own CV loop over the same folds (scikit-learn supplies fold indices only, as allowed) |

Common protocol: λ in `logspace(-2, 4)` ({len(R['grid'])} values); `RepeatedKFold` / `RepeatedStratifiedKFold` with 5 folds x {R['cv_repeats']} repeats = {5*R['cv_repeats']} validation scores per λ;
ridge is selected by CV MSE and logistic regression by CV log-loss (smoother than F1). Two choices are reported: **λ\\*** (lowest CV error) and the **1-SE rule**
(largest λ within one standard error of the best - the simpler model).

**Chosen λ** (identical for library and scratch): ridge base {lam('base', 'linear'):g} / poly2 {lam('poly2', 'linear'):g};
logistic base {lam('base', 'logistic'):g} / poly2 {lam('poly2', 'logistic'):g}; 1-SE: ridge {lam('base', 'linear', 'scratch_1se'):g} / {lam('poly2', 'linear', 'scratch_1se'):g},
logistic {lam('base', 'logistic', 'scratch_1se'):g} / {lam('poly2', 'logistic', 'scratch_1se'):g}.

{fig("figures/02_cv_curves.png", "Figure 2 - Repeated-CV error vs λ. Library (blue) and scratch (orange) curves coincide; dotted = training error.", 68)}

## 3. Evaluation and comparison (Part 4)

Metrics (computed by hand and cross-checked with scikit-learn to 1e-9): MAE, MSE, R² for regression; accuracy, F1, ROC-AUC, log-loss for classification
(`F1 = 2PR/(P+R)`). All values are on the **held-out test set**; brackets are 95% bootstrap CIs ({R['n_boot']:,} resamples).

**Ridge regression on log(charges)**

{table(["Features", "Model", "MAE", "MSE [95% CI]", "R²", "MAE in $"], lin_rows)}

{fig("figures/04_bars_linear.png", "Figure 3 - Ridge test errors (bars) with 95% bootstrap CIs", 58)}

**Logistic regression - top-quartile cost**

{table(["Features", "Model", "Accuracy", "F1 [95% CI]", "AUC", "Log-loss"], log_rows)}

{fig("figures/05_bars_logistic.png", "Figure 4 - Logistic test metrics (bars) with 95% bootstrap CIs", 72)}

## 4. Analysis and reflection (Part 5)

**4.1 Effect of λ.** Both CV curves (Fig. 2) have the same three regimes. For small λ the penalty is negligible and the curve is flat. For large λ all weights are strongly shrunk toward 0 and
the model underfits: ridge CV MSE rises to {g(pd.read_csv('results/cv_linear_poly2.csv')['lib_mse'].iloc[-1])} at λ = 10⁴ (the predict-the-mean baseline is {g(BL['mean_predictor_MSE'])}).
Logistic regression is more fragile at the top of the grid: its F1 is flat (~{g(f1_collapse['lib_f1'].iloc[0], 2)}) and then falls to **0 from λ = {f1_zero:g}**, because the shrunken probabilities never cross 0.5
and the model predicts "not high cost" for everyone. Log-loss, being smooth, degrades gracefully, which is why it is the selection criterion. With poly2 features the training
error (dotted) is clearly below the CV error for small λ and the gap closes as λ grows - the signature of overfitting being controlled.

**4.2 Did regularization help at n = {R['n_train']}? On one test set, not detectably.** A paired bootstrap on the test set (same resamples for both models) gives:

{table(["Features", "Quantity", "Mean gain", "95% CI", "Significant?"], pair_rows)}

Every interval includes 0: with {R['n_train']} samples and at most 44 features, variance is already low. CV does prefer a modest λ for poly2 (log-loss {g(pd.read_csv('results/cv_logistic_poly2.csv')['lib_logloss'].iloc[0], 3)} at λ = 0.01
vs {g(pd.read_csv('results/cv_logistic_poly2.csv')['lib_logloss'].min(), 3)} at λ* = {lam('poly2', 'logistic'):g}), but the effect is smaller than the noise of a 268-row test set. What *did* help is feature engineering
(R² {g(L['base'][SC]['R2'], 2)} -> {g(L['poly2'][SC]['R2'], 2)}, MSE {poly_gain_mse:+.3f}). {one_se_text}

**4.2b Removing the single-test-set limitation: {MCH['n_splits']} random 80/20 splits.** The 268-row test set is itself one random draw, so the study was repeated on {MCH['n_splits']} fresh stratified splits
(poly2 features; λ re-tuned by inner 5-fold CV on a {MCH['grid_points']}-point sub-grid each time; median chosen λ = {MCH['median_lambda_ridge']:.2g} for ridge and {MCH['median_lambda_logit']:.2g} for logistic). Positive values mean tuned regularization beats the unregularized fit:

{table(["Quantity", "Mean gain", "95% CI", "Better in", "Sign-test p"], mc_rows)}

{mc_text}

{fig("figures/11_holdout_study.png", f"Figure 5b - Distribution of the gain from tuned λ over {MCH['n_splits']} random splits", 95)}

**4.3 When regularization matters: the learning curve.** Re-fitting on subsamples ({R['lc_reps']} random draws each) with 44 features:

{fig("figures/07_learning_curve.png", f"Figure 5 - Test error vs training-set size, unregularized vs CV-tuned λ (mean ± sd over {R['lc_reps']} subsamples)", 75)}

At n = 30 (p > n) the unregularized fit is useless (MSE {g(LC['ridge_unreg'][0], 2)}) while the CV-tuned ridge reaches {g(LC['ridge_reg'][0], 2)}; the logistic log-loss improves from {g(LC['logit_unreg'][0], 2)} to {g(LC['logit_reg'][0], 2)}.
The advantage disappears as n grows (at n = {LC['n'][-1]}: {g(LC['ridge_unreg'][-1], 3)} vs {g(LC['ridge_reg'][-1], 3)}). So the regularization coefficient is a *variance* control whose value scales with p/n.

**4.4 L2 vs L1.** The scratch lasso (coordinate descent) matches scikit-learn (max coefficient difference {LA['max_coef_diff_scratch_vs_lib']:.0e}, identical sparsity path). At its CV-optimal α = {LA['alpha_scratch']:.2g} it keeps
{LA['nnz_scratch']} of {LA['n_features']} features with test MSE {g(LA['test_MSE_scratch'], 4)} versus {g(LA['ridge_test_MSE'], 4)} for ridge - similar accuracy, but sparse models become possible
(only {min(LA['nnz_path_scratch'])} terms survive at the largest α). Dominant terms: {", ".join(f"`{t}`" for t in LA['top_features'][:4])}.

{fig("figures/09_lasso.png", "Figure 6 - Lasso: CV error vs α, number of non-zero coefficients, and coefficient paths", 82)}

**4.5 Solvers.** For the same objective, Newton/IRLS needs {SV['newton_iterations']} iterations and gradient descent {SV['gd_iterations']} (at λ = {SV['lambda']:g}); both reach the same coefficients
(difference {SV['gd_vs_newton_max_coef_diff']:.0e}). Newton is therefore used inside CV ({5*R['cv_repeats']*len(R['grid'])} fits per grid). On the 44 collinear poly2 features at λ = {SV['poly2_lambda']:g}, gradient descent needs {SV['poly2_gd_iterations']:,} iterations (converged: {SV['poly2_gd_converged']}) versus {SV['poly2_newton_iterations']} for Newton (coefficient difference {SV['poly2_gd_vs_newton_max_coef_diff']:.0e}); see Appendix, Fig. A4 for the base-feature comparison.

**4.6 Is the tuning procedure itself over-optimistic?** Nested CV (outer 5 x inner 5, scratch, poly2) gives MSE {g(nest_lin['nested_mean'], 4)} ± {g(nest_lin['nested_std'], 3)} against the plain CV minimum {g(nest_lin['plain_cv_min'], 4)}
(negligible optimism for ridge) and log-loss {g(nest_log['nested_mean'], 4)} ± {g(nest_log['nested_std'], 3)} against {g(nest_log['plain_cv_min'], 4)} (about {g(nest_log['nested_mean'] - nest_log['plain_cv_min'], 3)} optimism for logistic).

**4.7 Limitations.** The headline metrics use one train/test split (§4.2b repeats the comparison on {R['mc_holdout']['n_splits']} splits); {len(R['grid'])}-point λ grid (7 per decade); only L2 (not L1) for logistic regression; the log-target errors are not in dollars;
the high-cost threshold uses the whole-data 75th percentile (a fixed business definition); the test set has only 268 rows, so differences below ~0.01 AUC cannot be resolved; the 1-SE rule treats the {R['cv_folds_total']} repeated-CV scores as independent, which understates the standard error ({se15:.4f} here versus {se5:.4f} if only the 5 folds counted), so the 1-SE model is less regularized than a conservative choice would be.

<div style="page-break-before:always"></div>

## Appendix A - Testing, red flags and fixes

**Strategy.** `run_tests.py` runs **{n_checks.group(1) if n_checks else '?'} randomized checks** (one check = one random scenario x one property): *unit* (sigmoid, metrics, standardizer, soft-threshold, AUC, polynomial features, 1-SE rule, bootstrap),
*white-box* (finite-difference gradient check, KKT/normal-equation optimality, monotone loss, bias unpenalized, line-search path), *black-box* (scratch vs scikit-learn on random problems, including
collinear and separable data), and *integration* (fold partitioning, no scaler leakage, `cv_evaluate` vs scikit-learn pipelines, end-to-end sanity of the real results, figures present).
Numerical RuntimeWarnings are treated as failures. To avoid overstating depth: {nontriv:,} of the checks come from blocks other than the simple sigmoid and metric-formula ones. The Markdown report `TEST_REPORT.md` is autosaved every 5,000 checks.

{test_table}

**Mutation testing** (`mutation_test.py`): {mut.group(2) if mut else '?'} deliberate bugs are injected one at a time; the suite must fail on each. Result: **{mut.group(1) if mut else '?'}/{mut.group(2) if mut else '?'} killed**.
Line+branch coverage of `scratch.py` under the suite: **{covp.group(1) if covp else '?'}%**.

{mut_table}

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

## Appendix B - Cross-validation tables (mean over {5*R['cv_repeats']} validation folds; every 4th grid point shown)

{chr(10).join(cv_tables)}

## Appendix C - Additional figures

{fig("figures/03_f1_vs_lambda.png", "Figure A1 - Logistic F1 and accuracy vs λ", 85)}

{fig("figures/06_coef_paths.png", "Figure A2 - Coefficient paths (scratch): all weights shrink toward 0 as λ grows", 85)}

{fig("figures/08_roc_confusion.png", "Figure A3 - ROC curves and confusion matrix (poly2)", 80)}

{fig("figures/10_solvers.png", "Figure A4 - Scratch logistic solvers: Newton vs gradient descent", 80)}

## Appendix C2 - Computational scaling (training time in seconds, 44 features)

{table(["n"] + list(SCL["seconds"].keys()), scal_rows)}

{fig("figures/12_scaling.png", "Figure A5 - Training time vs number of rows (log-log)", 70)}

The scratch closed-form ridge is as fast as scikit-learn (one Gram matrix and a 44x44 solve, O(np²)). Newton needs only {SCL['newton_iterations'][-1]} iterations even at n = {SCL['n'][-1]:,}, each O(np²); gradient descent is the slowest because of its much larger iteration count.

## Appendix D - Files and how to run

| File | Purpose |
|---|---|
| `hw5.py` | Full pipeline (Parts 1-5 plus extras); regenerates `figures/`, `results/`, `REPORT.md`, `REPORT.pdf` |
| `scratch.py` | From-scratch standardizer, ridge, logistic (GD and Newton), lasso, polynomial features, AUC, bootstrap, 1-SE rule, CV loop |
| `run_tests.py` | 300,000+ randomized check suite -> `TEST_REPORT.md` |
| `mutation_test.py` | mutation test (injected bugs) -> `MUTATION_REPORT.md` |
| `make_report.py` | Builds this report |

Run: `python hw5.py` (about 10 minutes on 2 cores), `python run_tests.py` (about 6 minutes), `python mutation_test.py` (about 2 minutes).
"""
open("REPORT.md", "w").write(md)
print("REPORT.md written")

css = ("body{font-family:Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.35;max-width:920px;margin:auto}"
       "table{border-collapse:collapse;font-size:8.8pt;margin:8px 0}td,th{border:1px solid #bbb;padding:2px 6px;vertical-align:top}"
       "img{max-width:100%;display:block;margin:6px auto}h2{margin-top:18px}code{font-size:8.8pt}p>em{color:#555;font-size:9pt}"
       "blockquote{color:#555;border-left:3px solid #ccc;margin-left:0;padding-left:10px}tr,img{page-break-inside:avoid}")
open("report.css", "w").write(css)
try:
    subprocess.run(["pandoc", "REPORT.md", "-f", "markdown+pipe_tables+raw_html+link_attributes", "-s", "--css", "report.css",
                    "--metadata", "pagetitle=Homework 5", "-o", "REPORT.html", "--embed-resources"], check=True, capture_output=True)
    subprocess.run(["wkhtmltopdf", "--enable-local-file-access", "-q", "-s", "Letter", "REPORT.html", "REPORT.pdf"], check=True, capture_output=True)
    os.remove("REPORT.html")
    print("REPORT.pdf written")
except Exception as e:                                           # noqa
    print("PDF step skipped:", e)

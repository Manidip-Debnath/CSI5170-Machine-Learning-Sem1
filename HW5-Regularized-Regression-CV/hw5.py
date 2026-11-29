"""
Author: Manidip Debnath
CSI 5170/4170 - Homework 5 (advanced version)
Regularized linear (ridge) and logistic regression with grid search + cross-validation,
implemented with libraries AND from scratch.  Dataset: Medical Insurance Costs.

  Regression task    : predict log(charges)
  Classification task: predict "high cost" (charges in the top quartile)
  Feature sets       : base (8 features) and poly2 (all degree<=2 terms, 44 features: collinear -> regularization matters)

Extras: repeated 5x3 CV, 1-SE rule, nested CV, Newton vs gradient descent, scratch lasso (L1), learning curves,
bootstrap CIs and paired tests, ROC/AUC.

Run:  python hw5.py   -> figures/, results/, REPORT.md, REPORT.pdf
"""
import json
import os
import subprocess
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, log_loss as sk_log_loss, mean_absolute_error,
                             mean_squared_error, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import scratch as S

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Unknown solver options")      # harmless scipy/sklearn version mismatch message (OptimizeWarning)
SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
LAMBDAS = np.logspace(-2, 4, 41)                 # shared grid for ridge / logistic (41 values, 7 per decade)
LAM_SUB, LAM_COARSE = LAMBDAS[::2], LAMBDAS[::4]  # sub-grids for the many inner-CV loops (learning curve, nested CV, hold-out study)
ALPHAS = np.logspace(-4, -0.5, 25)               # lasso grid
N_SPLITS, N_REPEATS = 5, 10
N_BOOT, LC_REPS = 10000, 30
N_FOLDS = N_SPLITS * N_REPEATS
R = {}


def save_partial(tag):
    json.dump(R, open("results/results_partial.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else list(o))
    print(f"[autosave] {tag}", flush=True)


# =====================================================================
# PART 1 - Data, preprocessing, exploration
# =====================================================================
df = pd.read_csv("data/insurance.csv")
N_RAW, N_DUP = len(df), int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)          # a duplicate could land in train AND test (leakage)
df.to_csv("data/insurance_clean.csv", index=False)
print(f"Raw rows {N_RAW}, duplicates removed {N_DUP}, kept {len(df)}; missing values: {int(df.isna().sum().sum())}")

df["log_charges"] = np.log(df["charges"])
df["smoker_bin"] = (df["smoker"] == "yes").astype(int)
THRESH = float(df["charges"].quantile(0.75))
df["high_cost"] = (df["charges"] >= THRESH).astype(int)

feat = pd.get_dummies(df[["age", "sex", "bmi", "children", "region"]], drop_first=True).astype(float)
feat["smoker_yes"] = df["smoker_bin"].astype(float)
NAMES = list(feat.columns)
X_all = feat.values
y_reg, y_clf = df["log_charges"].values, df["high_cost"].values
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y_clf)
Xtr_b, Xte_b = X_all[tr], X_all[te]
yr_tr, yr_te, yc_tr, yc_te = y_reg[tr], y_reg[te], y_clf[tr], y_clf[te]
FS = {"base": {"poly": False, "Xtr": Xtr_b, "Xte": Xte_b},
      "poly2": {"poly": True, "Xtr": S.poly_features(Xtr_b), "Xte": S.poly_features(Xte_b)}}
POLY_NAMES = [" x ".join(NAMES[j] for j in c) for deg in (1, 2)
              for c in __import__("itertools").combinations_with_replacement(range(len(NAMES)), deg)]
FS["base"]["names"], FS["poly2"]["names"] = NAMES, POLY_NAMES
R.update(n_raw_rows=N_RAW, n_duplicates_removed=N_DUP, n_total_rows_used=len(df), n_train=len(tr), n_test=len(te),
         cost_threshold=THRESH, high_cost_share=float(y_clf.mean()), features=NAMES,
         n_features={k: v["Xtr"].shape[1] for k, v in FS.items()}, grid=list(LAMBDAS), cv_repeats=N_REPEATS, n_boot=N_BOOT, lc_reps=LC_REPS)

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
ax[0, 0].hist(df["charges"], bins=40, color="#4C72B0"); ax[0, 0].axvline(THRESH, color="r", ls="--", label="top-quartile cut")
ax[0, 0].set_title("Charges (right-skewed)"); ax[0, 0].legend()
ax[0, 1].hist(df["log_charges"], bins=40, color="#55A868"); ax[0, 1].set_title("log(charges) = regression target")
df.boxplot(column="charges", by="smoker", ax=ax[0, 2]); ax[0, 2].set_title("Charges by smoker"); plt.suptitle("")
corr = df[["age", "bmi", "children", "smoker_bin", "charges", "high_cost"]].corr()
ax[1, 0].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax[1, 0].set_xticks(range(len(corr))); ax[1, 0].set_xticklabels(corr.columns, rotation=45)
ax[1, 0].set_yticks(range(len(corr))); ax[1, 0].set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax[1, 0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax[1, 0].set_title("Correlation matrix")
vc = df["high_cost"].value_counts().sort_index()
ax[1, 1].bar(["not high", "high cost"], vc.values, color=["#4C72B0", "#C44E52"]); ax[1, 1].set_title("Class balance (classification target)")
for k, v in enumerate(vc.values): ax[1, 1].text(k, v + 10, str(v), ha="center")
ax[1, 2].scatter(df["bmi"], df["charges"], c=df["smoker"].map({"yes": "#C44E52", "no": "#4C72B0"}), s=8, alpha=.6)
ax[1, 2].set_xlabel("bmi"); ax[1, 2].set_ylabel("charges"); ax[1, 2].set_title("BMI vs charges (red = smoker): interaction")
plt.tight_layout(); plt.savefig("figures/01_eda.png", dpi=130); plt.close()

cv_r = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
cv_c = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
save_partial("part1")

# =====================================================================
# PART 2 (library) and PART 3 (scratch): grid search with repeated 5-fold CV
# =====================================================================
yhard = lambda p: (p >= 0.5).astype(int)
MET_LIN = {"mse": S.mse, "mae": S.mae}
MET_CLF = {"logloss": S.log_loss, "f1": lambda y, p: S.f1(y, yhard(p)), "acc": lambda y, p: S.acc(y, yhard(p))}


def lib_pipe(poly, model):
    steps = [("poly", PolynomialFeatures(2, include_bias=False))] if poly else []
    return Pipeline(steps + [("sc", StandardScaler()), ("m", model)])


def lib_grid(task, poly, X, y):
    if task == "linear":
        gs = GridSearchCV(lib_pipe(poly, Ridge()), {"m__alpha": list(LAMBDAS)}, cv=cv_r, refit=False, return_train_score=True,
                          scoring={"mse": "neg_mean_squared_error", "mae": "neg_mean_absolute_error"})
        sign = {"mse": -1, "mae": -1}
    else:
        gs = GridSearchCV(lib_pipe(poly, LogisticRegression(max_iter=20000, tol=1e-10)), {"m__C": list(1.0 / LAMBDAS)},
                          cv=cv_c, refit=False, return_train_score=True,
                          scoring={"logloss": "neg_log_loss", "f1": "f1", "acc": "accuracy"})
        sign = {"logloss": -1, "f1": 1, "acc": 1}
    cr = gs.fit(X, y).cv_results_
    return {m: {"mean": sg * cr[f"mean_test_{m}"], "std": cr[f"std_test_{m}"], "train": sg * cr[f"mean_train_{m}"]}
            for m, sg in sign.items()}


def scratch_grid(task, Xp, y):
    if task == "linear":
        mets, splitter, mk, proba = MET_LIN, cv_r, (lambda lam: S.ScratchRidge(lam)), False
    else:
        mets, splitter, mk, proba = MET_CLF, cv_c, (lambda lam: S.ScratchLogRegNewton(lam)), True
    out = {m: {"mean": [], "std": [], "train": []} for m in mets}
    for lam in LAMBDAS:
        res = S.cv_evaluate(lambda lam=lam: mk(lam), Xp, y, splitter, mets, proba=proba)
        for m, (v, t) in res.items():
            out[m]["mean"].append(v.mean()); out[m]["std"].append(v.std()); out[m]["train"].append(t.mean())
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


CV, BEST = {}, {}
t0 = time.time()
for fs, cfg in FS.items():
    CV[fs], BEST[fs] = {}, {}
    for task, y in (("linear", yr_tr), ("logistic", yc_tr)):
        lib = lib_grid(task, cfg["poly"], cfg["Xtr"] if not cfg["poly"] else Xtr_b, y)
        sc = scratch_grid(task, cfg["Xtr"], y)
        CV[fs][task] = {"lib": lib, "scratch": sc}
        prim = "mse" if task == "linear" else "logloss"
        b = {}
        for impl, d in (("lib", lib), ("scratch", sc)):
            i, j = S.one_se_rule(d[prim]["mean"], d[prim]["std"], N_FOLDS, minimize=True)
            b[impl], b[impl + "_1se"] = float(LAMBDAS[i]), float(LAMBDAS[j])
        BEST[fs][task] = b
        rows = {"lambda": LAMBDAS}
        for impl, d in (("lib", lib), ("scratch", sc)):
            for m, v in d.items():
                rows[f"{impl}_{m}"], rows[f"{impl}_{m}_std"] = v["mean"], v["std"]
                if impl == "lib": rows[f"lib_train_{m}"] = v["train"]
        pd.DataFrame(rows).to_csv(f"results/cv_{task}_{fs}.csv", index=False)
        print(f"[{fs:5s}/{task:8s}] best lambda lib={b['lib']:.3g} scratch={b['scratch']:.3g} | 1-SE lib={b['lib_1se']:.3g} "
              f"scratch={b['scratch_1se']:.3g}   ({time.time() - t0:.0f}s)", flush=True)
R["best_lambda"] = BEST
R["cv_folds_total"] = N_FOLDS
save_partial("part2-3 CV grids")

# =====================================================================
# Final fits on the training split, evaluation on the held-out test split
# =====================================================================


def fit_lib(task, poly, lam):
    m = Ridge(alpha=lam) if task == "linear" else LogisticRegression(C=1.0 / lam, max_iter=50000, tol=1e-12)
    return lib_pipe(poly, m).fit(Xtr_b, yr_tr if task == "linear" else yc_tr)


def lib_out(task, pipe, X):
    return pipe.predict(X) if task == "linear" else pipe.predict_proba(X)[:, 1]


def fit_scratch(task, Xp, y, lam):
    sc = S.Standardizer().fit(Xp)
    m = (S.ScratchRidge(lam) if task == "linear" else S.ScratchLogRegNewton(lam)).fit(sc.transform(Xp), y)
    return sc, m


def scratch_out(task, sc, m, Xp):
    Z = sc.transform(Xp)
    return m.predict(Z) if task == "linear" else m.predict_proba(Z)


def eval_reg(p):
    return dict(MAE=mean_absolute_error(yr_te, p), MSE=mean_squared_error(yr_te, p),
                MAE_manual=S.mae(yr_te, p), MSE_manual=S.mse(yr_te, p),
                MAE_dollars=float(np.mean(np.abs(np.exp(yr_te) - np.exp(p)))),
                R2=float(1 - np.sum((yr_te - p) ** 2) / np.sum((yr_te - yr_te.mean()) ** 2)))


def eval_clf(pr):
    h = yhard(pr)
    return dict(Accuracy=accuracy_score(yc_te, h), F1=f1_score(yc_te, h, zero_division=0), AUC=roc_auc_score(yc_te, pr),
                LogLoss=sk_log_loss(yc_te, pr),
                Accuracy_manual=S.acc(yc_te, h), F1_manual=S.f1(yc_te, h), AUC_manual=S.roc_auc(yc_te, pr),
                LogLoss_manual=S.log_loss(yc_te, pr))


MODELS = ["Unregularized", "Library (λ*)", "Scratch (λ*)", "Scratch (1-SE λ)"]
OUT = {}                                          # test-set outputs per fs / task / model
R["linear"], R["logistic"], R["coef_check"] = {}, {}, {}
for fs, cfg in FS.items():
    poly = cfg["poly"]
    for task, y in (("linear", yr_tr), ("logistic", yc_tr)):
        b = BEST[fs][task]
        unreg = (LinearRegression() if task == "linear" else LogisticRegression(C=1e8, max_iter=50000, tol=1e-10))
        unreg = lib_pipe(poly, unreg).fit(Xtr_b, y)
        outs = {"Unregularized": lib_out(task, unreg, Xte_b)}
        pl = fit_lib(task, poly, b["lib"]); outs["Library (λ*)"] = lib_out(task, pl, Xte_b)
        sc, m = fit_scratch(task, cfg["Xtr"], y, b["scratch"]); outs["Scratch (λ*)"] = scratch_out(task, sc, m, cfg["Xte"])
        sc1, m1 = fit_scratch(task, cfg["Xtr"], y, b["scratch_1se"]); outs["Scratch (1-SE λ)"] = scratch_out(task, sc1, m1, cfg["Xte"])
        OUT.setdefault(fs, {})[task] = outs
        R[task][fs] = {k: (eval_reg(v) if task == "linear" else eval_clf(v)) for k, v in outs.items()}
        lib_coef = pl["m"].coef_.ravel()
        R["coef_check"][f"{fs}_{task}"] = float(np.max(np.abs(lib_coef - m.w[1:] if task == "logistic" else lib_coef - m.w[1:]))) \
            if b["lib"] == b["scratch"] else None
        if b["lib"] != b["scratch"]:                         # compare at the same lambda if the grids picked different ones
            pl2 = fit_lib(task, poly, b["scratch"])
            R["coef_check"][f"{fs}_{task}"] = float(np.max(np.abs(pl2["m"].coef_.ravel() - m.w[1:])))
R["baselines"] = {"mean_predictor_MSE": S.mse(yr_te, np.full(len(yr_te), yr_tr.mean())),
                  "mean_predictor_MAE": S.mae(yr_te, np.full(len(yr_te), yr_tr.mean())),
                  "majority_class_accuracy": S.acc(yc_te, np.zeros(len(yc_te), dtype=int)),
                  "majority_class_F1": S.f1(yc_te, np.zeros(len(yc_te), dtype=int)),
                  "prevalence_test": float(yc_te.mean())}
save_partial("test evaluation")

# ---- bootstrap CIs and paired comparisons (same resamples for every model -> paired)
MF = {"linear": {"MSE": S.mse, "MAE": S.mae},
      "logistic": {"Accuracy": lambda y, p: S.acc(y, yhard(p)), "F1": lambda y, p: S.f1(y, yhard(p)),
                   "AUC": S.roc_auc, "LogLoss": S.log_loss}}
R["ci"], R["paired"] = {}, {}
for fs in FS:
    R["ci"][fs], R["paired"][fs] = {}, {}
    for task, yt in (("linear", yr_te), ("logistic", yc_te)):
        smp = {m: {k: S.bootstrap(fn, [yt, OUT[fs][task][m]], N_BOOT, seed=7) for k, fn in MF[task].items()} for m in MODELS}
        R["ci"][fs][task] = {m: {k: list(S.ci(v)) for k, v in d.items()} for m, d in smp.items()}
        # sign convention: positive difference = regularized model better than unregularized
        better_low = {"MSE", "MAE", "LogLoss"}
        pr = {}
        for k in MF[task]:
            for m2 in ("Library (λ*)", "Scratch (λ*)", "Scratch (1-SE λ)"):
                diff = (smp["Unregularized"][k] - smp[m2][k]) if k in better_low else (smp[m2][k] - smp["Unregularized"][k])
                lo, hi = S.ci(diff)
                pr[f"{k} | {m2}"] = {"mean_gain": float(np.mean(diff)), "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)}
        R["paired"][fs][task] = pr
save_partial("bootstrap")

# ---- solver comparison on base features: gradient descent vs Newton (same objective)
sc_b = S.Standardizer().fit(FS["base"]["Xtr"]); Zb = sc_b.transform(FS["base"]["Xtr"])
lam_b = BEST["base"]["logistic"]["scratch"]
t0 = time.perf_counter(); gd = S.ScratchLogReg(lam_b).fit(Zb, yc_tr); t_gd = time.perf_counter() - t0
t0 = time.perf_counter(); nt = S.ScratchLogRegNewton(lam_b).fit(Zb, yc_tr); t_nt = time.perf_counter() - t0
ref_b = LogisticRegression(C=1 / lam_b, tol=1e-12, max_iter=50000).fit(Zb, yc_tr)
R["solvers"] = {"lambda": lam_b, "gd_iterations": len(gd.history), "newton_iterations": len(nt.history) - 1,
                "gd_seconds": t_gd, "newton_seconds": t_nt, "gd_converged": bool(gd.converged),
                "gd_vs_newton_max_coef_diff": float(np.max(np.abs(gd.w - nt.w))),
                "newton_vs_sklearn_max_coef_diff": float(np.max(np.abs(nt.w[1:] - ref_b.coef_.ravel()))),
                "gd_vs_sklearn_max_coef_diff": float(np.max(np.abs(gd.w[1:] - ref_b.coef_.ravel())))}
# GD vs Newton at poly2 scale (44 collinear features): why Newton is used inside CV
Zp = S.Standardizer().fit(FS["poly2"]["Xtr"]); Zp_ = Zp.transform(FS["poly2"]["Xtr"]); lam_p = BEST["poly2"]["logistic"]["scratch"]
gdp = S.ScratchLogReg(lam_p).fit(Zp_, yc_tr); ntp = S.ScratchLogRegNewton(lam_p).fit(Zp_, yc_tr)
R["solvers"].update(poly2_lambda=lam_p, poly2_gd_iterations=len(gdp.history), poly2_gd_converged=bool(gdp.converged),
                    poly2_newton_iterations=len(ntp.history) - 1, poly2_gd_vs_newton_max_coef_diff=float(np.max(np.abs(gdp.w - ntp.w))))
fstar = min(min(gd.history), min(nt.history))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].plot(np.maximum(np.array(gd.history) - fstar, 1e-17), label=f"Gradient descent ({len(gd.history)} it.)")
ax[0].plot(np.maximum(np.array(nt.history) - fstar, 1e-17), "o-", label=f"Newton / IRLS ({len(nt.history) - 1} it.)")
ax[0].set_yscale("log"); ax[0].set_xscale("symlog"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("objective - optimum")
ax[0].set_title(f"Convergence of the two scratch logistic solvers (λ={lam_b:g})"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].bar(["GD", "Newton"], [t_gd, t_nt], color=["#DD8452", "#4C72B0"]); ax[1].set_ylabel("seconds"); ax[1].set_title("Wall-clock time")
plt.tight_layout(); plt.savefig("figures/10_solvers.png", dpi=130); plt.close()

# =====================================================================
# Figures: CV curves, F1 vs lambda, bars, ROC
# =====================================================================
C_UN, C_LIB, C_SC, C_1SE = "#8C8C8C", "#4C72B0", "#DD8452", "#55A868"
COL = dict(zip(MODELS, [C_UN, C_LIB, C_SC, C_1SE]))


def cv_panel(a, fs, task, prim, ylabel):
    d = CV[fs][task]; bst = BEST[fs][task]
    a.errorbar(LAMBDAS, d["lib"][prim]["mean"], yerr=d["lib"][prim]["std"], marker="o", color=C_LIB, capsize=3, label="Library CV")
    a.errorbar(LAMBDAS, d["scratch"][prim]["mean"], yerr=d["scratch"][prim]["std"], marker="s", ls="--", color=C_SC, capsize=3, label="Scratch CV")
    a.plot(LAMBDAS, d["lib"][prim]["train"], ":", color="k", label="train (library)")
    a.axvline(bst["scratch"], color=C_SC, alpha=.5); a.axvline(bst["scratch_1se"], color=C_1SE, alpha=.7, ls="--")
    a.text(bst["scratch"], a.get_ylim()[1], " λ*", va="top", color=C_SC); a.text(bst["scratch_1se"], a.get_ylim()[1], " 1-SE", va="top", color=C_1SE)
    a.set_xscale("log"); a.set_xlabel("λ (log)"); a.set_ylabel(ylabel); a.set_title(f"{task} / {fs} features"); a.grid(alpha=.3); a.legend(fontsize=8)


fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for j, fs in enumerate(FS):
    cv_panel(ax[0, j], fs, "linear", "mse", "repeated 5x3 CV MSE (log-charges)")
    cv_panel(ax[1, j], fs, "logistic", "logloss", "repeated 5x3 CV log-loss")
ax[0, 0].set_yscale("log"); ax[0, 1].set_yscale("log")
plt.tight_layout(); plt.savefig("figures/02_cv_curves.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, fs in zip(ax, FS):
    d = CV[fs]["logistic"]
    a.errorbar(LAMBDAS, d["lib"]["f1"]["mean"], yerr=d["lib"]["f1"]["std"], marker="o", color=C_LIB, capsize=3, label="Library F1")
    a.errorbar(LAMBDAS, d["scratch"]["f1"]["mean"], yerr=d["scratch"]["f1"]["std"], marker="s", ls="--", color=C_SC, capsize=3, label="Scratch F1")
    a.plot(LAMBDAS, d["lib"]["acc"]["mean"], "^-", color="gray", label="Library accuracy")
    a.set_xscale("log"); a.set_xlabel("λ (log)"); a.set_title(f"Logistic: F1 and accuracy vs λ ({fs})"); a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.savefig("figures/03_f1_vs_lambda.png", dpi=130); plt.close()


def bars(task, metrics, fname, title):
    fig, ax = plt.subplots(2, len(metrics), figsize=(4.6 * len(metrics), 7.4))
    for i, fs in enumerate(FS):
        for j, mname in enumerate(metrics):
            a = ax[i, j]; vals, lo, hi = [], [], []
            for m in MODELS:
                v = R[task][fs][m][mname + "_manual"] if mname + "_manual" in R[task][fs][m] else R[task][fs][m][mname]
                c = R["ci"][fs][task][m].get(mname, [v, v])
                vals.append(v); lo.append(max(v - c[0], 0)); hi.append(max(c[1] - v, 0))
            a.bar(range(4), vals, yerr=[lo, hi], capsize=4, color=[COL[m] for m in MODELS])
            a.set_xticks(range(4)); a.set_xticklabels(["Unreg.", "Lib λ*", "Scratch λ*", "Scratch 1-SE"], rotation=20, fontsize=8)
            a.set_title(f"{mname} ({fs})"); a.set_ylim(0, max(np.array(vals) + np.array(hi)) * 1.18)
            for k, v in enumerate(vals): a.text(k, v + hi[k], f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.suptitle(title + "  (bars = test value, whiskers = 95% bootstrap CI)"); plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()


bars("linear", ["MAE", "MSE"], "figures/04_bars_linear.png", "Ridge regression on log(charges), held-out test set")
bars("logistic", ["Accuracy", "F1", "AUC"], "figures/05_bars_logistic.png", "Logistic regression (high-cost), held-out test set")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for m in ("Unregularized", "Library (λ*)", "Scratch (λ*)"):
    fpr, tpr = S.roc_curve(yc_te, OUT["poly2"]["logistic"][m])
    ax[0].plot(fpr, tpr, color=COL[m], label=f"{m}  AUC={R['logistic']['poly2'][m]['AUC_manual']:.3f}", lw=2 if "Scratch" in m else 1.3)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
ax[0].set_title("ROC curves (poly2 features)"); ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)
cm = S.confusion(yc_te, yhard(OUT["poly2"]["logistic"]["Scratch (λ*)"]))
ax[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, color="k")
ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1]); ax[1].set_xticklabels(["pred not high", "pred high"]); ax[1].set_yticklabels(["actual not high", "actual high"])
ax[1].set_title("Confusion matrix (scratch λ*, poly2)")
plt.tight_layout(); plt.savefig("figures/08_roc_confusion.png", dpi=130); plt.close()
R["confusion_scratch_poly2"] = cm.tolist()
save_partial("figures 1")

# =====================================================================
# Coefficient paths (scratch models)
# =====================================================================
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
for r_i, (task, y) in enumerate((("linear", yr_tr), ("logistic", yc_tr))):
    for c_i, fs in enumerate(FS):
        Xp = FS[fs]["Xtr"]; Z = S.Standardizer().fit(Xp).transform(Xp)
        W = np.array([(S.ScratchRidge(l) if task == "linear" else S.ScratchLogRegNewton(l)).fit(Z, y).w[1:] for l in LAMBDAS])
        a = ax[r_i, c_i]
        top = set(np.argsort(-np.abs(W[0]))[:8]) if fs == "poly2" else set(range(W.shape[1]))
        for k in range(W.shape[1]):
            a.plot(LAMBDAS, W[:, k], lw=1.6 if k in top else .6, color=None if k in top else "lightgray",
                   label=FS[fs]["names"][k] if k in top else None)
        a.set_xscale("log"); a.axhline(0, color="k", lw=.6); a.set_xlabel("λ (log)"); a.set_ylabel("weight (standardised)")
        a.set_title(f"{task} coefficients vs λ ({fs}" + (", top-8 labelled)" if fs == "poly2" else ")")); a.legend(fontsize=6, ncol=2); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/06_coef_paths.png", dpi=130); plt.close()

# =====================================================================
# Lasso (L1) from scratch vs library, poly2 features
# =====================================================================
Xp2, Xp2te = FS["poly2"]["Xtr"], FS["poly2"]["Xte"]
las_cv = {"scratch": [], "scratch_std": [], "lib": [], "lib_std": []}
for al in ALPHAS:
    res = S.cv_evaluate(lambda al=al: S.ScratchLasso(al), Xp2, yr_tr, cv_r, {"mse": S.mse})["mse"][0]
    las_cv["scratch"].append(res.mean()); las_cv["scratch_std"].append(res.std())
gsl = GridSearchCV(lib_pipe(True, Lasso(tol=1e-8, max_iter=200000)), {"m__alpha": list(ALPHAS)}, cv=cv_r,
                   scoring="neg_mean_squared_error", refit=False).fit(Xtr_b, yr_tr)
las_cv["lib"], las_cv["lib_std"] = list(-gsl.cv_results_["mean_test_score"]), list(gsl.cv_results_["std_test_score"])
a_s = float(ALPHAS[int(np.argmin(las_cv["scratch"]))]); a_l = float(ALPHAS[int(np.argmin(las_cv["lib"]))])
scl = S.Standardizer().fit(Xp2); lasso_s = S.ScratchLasso(a_s).fit(scl.transform(Xp2), yr_tr)
lasso_l = lib_pipe(True, Lasso(alpha=a_l, tol=1e-8, max_iter=200000)).fit(Xtr_b, yr_tr)
p_ls, p_ll = lasso_s.predict(scl.transform(Xp2te)), lasso_l.predict(Xte_b)
nnz_path_s = [int(np.sum(np.abs(S.ScratchLasso(al).fit(scl.transform(Xp2), yr_tr).coef_) > 1e-10)) for al in ALPHAS]
nnz_path_l = [int(np.sum(np.abs(lib_pipe(True, Lasso(alpha=al, tol=1e-8, max_iter=200000)).fit(Xtr_b, yr_tr)["m"].coef_) > 1e-10)) for al in ALPHAS]
rid = R["linear"]["poly2"]["Scratch (λ*)"]
R["lasso"] = {"alpha_scratch": a_s, "alpha_lib": a_l, "nnz_scratch": int(np.sum(np.abs(lasso_s.coef_) > 1e-10)),
              "nnz_lib": int(np.sum(np.abs(lasso_l["m"].coef_) > 1e-10)), "n_features": Xp2.shape[1],
              "test_MSE_scratch": S.mse(yr_te, p_ls), "test_MSE_lib": mean_squared_error(yr_te, p_ls * 0 + p_ll),
              "test_MAE_scratch": S.mae(yr_te, p_ls), "ridge_test_MSE": rid["MSE_manual"],
              "max_coef_diff_scratch_vs_lib": float(np.max(np.abs(lasso_s.coef_ - lasso_l["m"].coef_))),
              "cv_mse_scratch": las_cv["scratch"], "cv_mse_lib": las_cv["lib"], "alphas": list(ALPHAS),
              "nnz_path_scratch": nnz_path_s, "nnz_path_lib": nnz_path_l,
              "top_features": [POLY_NAMES[k] for k in np.argsort(-np.abs(lasso_s.coef_))[:6]]}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].errorbar(ALPHAS, las_cv["lib"], yerr=las_cv["lib_std"], marker="o", color=C_LIB, capsize=3, label="Library CV")
ax[0].errorbar(ALPHAS, las_cv["scratch"], yerr=las_cv["scratch_std"], marker="s", ls="--", color=C_SC, capsize=3, label="Scratch CV")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("α (log)"); ax[0].set_ylabel("CV MSE"); ax[0].set_title("Lasso: CV error vs α"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ALPHAS, nnz_path_l, "o-", color=C_LIB, label="Library"); ax[1].plot(ALPHAS, nnz_path_s, "s--", color=C_SC, label="Scratch")
ax[1].set_xscale("log"); ax[1].set_xlabel("α (log)"); ax[1].set_ylabel(f"non-zero coefficients (of {Xp2.shape[1]})"); ax[1].set_title("Sparsity from L1"); ax[1].legend(); ax[1].grid(alpha=.3)
Wl = np.array([S.ScratchLasso(al).fit(scl.transform(Xp2), yr_tr).coef_ for al in ALPHAS])
for k in range(Wl.shape[1]): ax[2].plot(ALPHAS, Wl[:, k], lw=.9)
ax[2].set_xscale("log"); ax[2].set_xlabel("α (log)"); ax[2].set_title("Lasso coefficient paths (scratch)"); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/09_lasso.png", dpi=130); plt.close()
save_partial("lasso")

# =====================================================================
# Learning curve: how much does regularization help as the training set grows?
# =====================================================================


def choose_lambda(Xraw, y, task, splitter, grid=None):
    grid = LAMBDAS if grid is None else grid
    prim, mk, proba = ({"mse": S.mse}, lambda lam: S.ScratchRidge(lam), False) if task == "linear" else \
                      ({"logloss": S.log_loss}, lambda lam: S.ScratchLogRegNewton(lam), True)
    key = next(iter(prim))
    scores = [S.cv_evaluate(lambda lam=lam: mk(lam), Xraw, y, splitter, prim, proba=proba)[key][0].mean() for lam in grid]
    return float(grid[int(np.argmin(scores))])


sizes = [30, 45, 60, 90, 120, 180, 240, 360, 480, 720, len(tr)]
LC = {"n": sizes, "ridge_unreg": [], "ridge_reg": [], "ridge_unreg_sd": [], "ridge_reg_sd": [],
      "logit_unreg": [], "logit_reg": [], "logit_unreg_sd": [], "logit_reg_sd": [], "f1_unreg": [], "f1_reg": [], "lam_ridge": []}
for n in sizes:
    acc_ = {k: [] for k in ("ru", "rr", "lu", "lr", "fu", "fr", "lam")}
    for rep in range(1 if n == len(tr) else LC_REPS):
        ii = np.arange(len(tr)) if n == len(tr) else train_test_split(np.arange(len(tr)), train_size=n, stratify=yc_tr, random_state=SEED + rep)[0]
        Xs, ys_r, ys_c = Xp2[ii], yr_tr[ii], yc_tr[ii]
        scn = S.Standardizer().fit(Xs); Z, Zt = scn.transform(Xs), scn.transform(Xp2te)
        acc_["ru"].append(S.mse(yr_te, S.ScratchRidge(0.0).fit(Z, ys_r).predict(Zt)))
        lam_r = choose_lambda(Xs, ys_r, "linear", KFold(5, shuffle=True, random_state=SEED), grid=LAM_SUB)
        acc_["lam"].append(lam_r); acc_["rr"].append(S.mse(yr_te, S.ScratchRidge(lam_r).fit(Z, ys_r).predict(Zt)))
        pu = S.ScratchLogRegNewton(1e-4).fit(Z, ys_c).predict_proba(Zt)
        lam_c = choose_lambda(Xs, ys_c, "logistic", StratifiedKFold(5, shuffle=True, random_state=SEED), grid=LAM_SUB)
        pr_ = S.ScratchLogRegNewton(lam_c).fit(Z, ys_c).predict_proba(Zt)
        acc_["lu"].append(S.log_loss(yc_te, pu)); acc_["lr"].append(S.log_loss(yc_te, pr_))
        acc_["fu"].append(S.f1(yc_te, yhard(pu))); acc_["fr"].append(S.f1(yc_te, yhard(pr_)))
    for k, a_, b_ in (("ridge_unreg", "ru", "ridge_unreg_sd"), ("ridge_reg", "rr", "ridge_reg_sd"),
                      ("logit_unreg", "lu", "logit_unreg_sd"), ("logit_reg", "lr", "logit_reg_sd")):
        LC[k].append(float(np.mean(acc_[a_]))); LC[b_].append(float(np.std(acc_[a_])))
    LC["f1_unreg"].append(float(np.mean(acc_["fu"]))); LC["f1_reg"].append(float(np.mean(acc_["fr"]))); LC["lam_ridge"].append(float(np.median(acc_["lam"])))
    print(f"[learning curve] n={n:4d} ridge MSE unreg={LC['ridge_unreg'][-1]:.3f} reg={LC['ridge_reg'][-1]:.3f} | "
          f"logloss unreg={LC['logit_unreg'][-1]:.3f} reg={LC['logit_reg'][-1]:.3f}", flush=True)
R["learning_curve"] = LC
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for a, (k, lab, ylab) in zip(ax, (("ridge", "Ridge regression", "test MSE (log-charges)"), ("logit", "Logistic regression", "test log-loss"))):
    a.errorbar(sizes, LC[k + "_unreg"], yerr=LC[k + "_unreg_sd"], marker="o", color=C_UN, capsize=3, label="unregularized (λ≈0)")
    a.errorbar(sizes, LC[k + "_reg"], yerr=LC[k + "_reg_sd"], marker="s", color=C_SC, capsize=3, label="CV-tuned λ (scratch)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("training set size n"); a.set_ylabel(ylab); a.set_title(f"{lab}: benefit of regularization vs n (poly2, 44 features)")
    a.legend(); a.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig("figures/07_learning_curve.png", dpi=130); plt.close()
save_partial("learning curve")

# =====================================================================
# Nested CV: unbiased estimate of the whole "tune lambda then evaluate" procedure (scratch, poly2)
# =====================================================================
R["nested"] = {}
for task, y, outer in (("linear", yr_tr, RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED + 1)),
                       ("logistic", yc_tr, RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED + 1))):
    scores, lams = [], []
    for a, b in outer.split(Xp2, y):
        inner = KFold(5, shuffle=True, random_state=SEED) if task == "linear" else StratifiedKFold(5, shuffle=True, random_state=SEED)
        lam = choose_lambda(Xp2[a], y[a], task, inner, grid=LAM_SUB); lams.append(lam)
        sc_, m_ = fit_scratch(task, Xp2[a], y[a], lam)
        o = scratch_out(task, sc_, m_, Xp2[b])
        scores.append(S.mse(y[b], o) if task == "linear" else S.log_loss(y[b], o))
    plain = CV["poly2"][task]["scratch"]["mse" if task == "linear" else "logloss"]["mean"].min()
    R["nested"][task] = {"metric": "MSE" if task == "linear" else "LogLoss", "nested_mean": float(np.mean(scores)),
                         "nested_std": float(np.std(scores)), "plain_cv_min": float(plain), "chosen_lambdas": lams}
save_partial("nested cv")


# =====================================================================
# Monte-Carlo hold-out study: 200 random 80/20 splits (removes the dependence on one 268-row test set)
# =====================================================================
import math
N_MC = 200
Xpoly_all = S.poly_features(X_all)
mc = {k: [] for k in ("mse_gain", "mae_gain", "logloss_gain", "auc_gain", "f1_gain", "lam_ridge", "lam_logit")}
t0 = time.time()
for rep in range(N_MC):
    a, b = train_test_split(idx, test_size=0.2, random_state=1000 + rep, stratify=y_clf)
    sc_ = S.Standardizer().fit(Xpoly_all[a]); Za, Zb = sc_.transform(Xpoly_all[a]), sc_.transform(Xpoly_all[b])
    lam_r = choose_lambda(Xpoly_all[a], y_reg[a], "linear", KFold(5, shuffle=True, random_state=rep), grid=LAM_COARSE)
    p_un, p_rg = S.ScratchRidge(0.0).fit(Za, y_reg[a]).predict(Zb), S.ScratchRidge(lam_r).fit(Za, y_reg[a]).predict(Zb)
    mc["mse_gain"].append(S.mse(y_reg[b], p_un) - S.mse(y_reg[b], p_rg)); mc["mae_gain"].append(S.mae(y_reg[b], p_un) - S.mae(y_reg[b], p_rg))
    lam_c = choose_lambda(Xpoly_all[a], y_clf[a], "logistic", StratifiedKFold(5, shuffle=True, random_state=rep), grid=LAM_COARSE)
    q_un, q_rg = S.ScratchLogRegNewton(1e-4).fit(Za, y_clf[a]).predict_proba(Zb), S.ScratchLogRegNewton(lam_c).fit(Za, y_clf[a]).predict_proba(Zb)
    mc["logloss_gain"].append(S.log_loss(y_clf[b], q_un) - S.log_loss(y_clf[b], q_rg)); mc["auc_gain"].append(S.roc_auc(y_clf[b], q_rg) - S.roc_auc(y_clf[b], q_un))
    mc["f1_gain"].append(S.f1(y_clf[b], yhard(q_rg)) - S.f1(y_clf[b], yhard(q_un))); mc["lam_ridge"].append(lam_r); mc["lam_logit"].append(lam_c)
    if (rep + 1) % 50 == 0: print(f"[hold-out study] {rep + 1}/{N_MC} splits  ({time.time() - t0:.0f}s)", flush=True)


def sign_test_p(x):
    x = np.asarray(x); x = x[np.abs(x) > 1e-12]; n, k = len(x), int((x > 0).sum())
    if n == 0: return 1.0
    tail = sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2.0 ** n
    return float(min(1.0, 2 * tail))


R["mc_holdout"] = {"n_splits": N_MC, "grid_points": len(LAM_COARSE)}
for k in ("mse_gain", "mae_gain", "logloss_gain", "auc_gain", "f1_gain"):
    v = np.array(mc[k]); se = v.std(ddof=1) / np.sqrt(len(v))
    R["mc_holdout"][k] = {"mean": float(v.mean()), "lo": float(v.mean() - 1.96 * se), "hi": float(v.mean() + 1.96 * se),
                          "frac_improved": float((v > 1e-12).mean()), "frac_worse": float((v < -1e-12).mean()), "sign_test_p": sign_test_p(v)}
R["mc_holdout"]["median_lambda_ridge"], R["mc_holdout"]["median_lambda_logit"] = float(np.median(mc["lam_ridge"])), float(np.median(mc["lam_logit"]))
fig, ax = plt.subplots(1, 5, figsize=(21, 4.2))
for a_, (k, lab) in zip(ax, (("mse_gain", "ridge: MSE reduction"), ("mae_gain", "ridge: MAE reduction"), ("logloss_gain", "logistic: log-loss reduction"),
                              ("auc_gain", "logistic: AUC gain"), ("f1_gain", "logistic: F1 gain"))):
    v = np.array(mc[k]); a_.hist(v, bins=30, color="#4C72B0"); a_.axvline(0, color="k", lw=1); a_.axvline(v.mean(), color="r", ls="--")
    a_.set_title(f"{lab}\nmean {v.mean():+.4f}, better in {100 * (v > 1e-12).mean():.0f}% of splits", fontsize=9)
plt.suptitle(f"Gain of CV-tuned λ over unregularized, poly2 features, {N_MC} random 80/20 splits (positive = regularization helps)")
plt.tight_layout(); plt.savefig("figures/11_holdout_study.png", dpi=130); plt.close()
save_partial("monte-carlo hold-out")

# =====================================================================
# Scaling benchmark: runtime of each solver as the number of rows grows (44 features)
# =====================================================================
SC_N, P_ = [1000, 3000, 10000, 30000, 100000], 44
rng_b = np.random.RandomState(0)
names_b = ["scratch ridge (closed form)", "sklearn Ridge", "scratch logistic Newton", "sklearn LogisticRegression (lbfgs)", "scratch logistic GD (200 it.)"]
times_b, newton_its = {k: [] for k in names_b}, []


def timeit(f, reps=3):
    ts = []
    for _ in range(reps):
        t0_ = time.perf_counter(); f(); ts.append(time.perf_counter() - t0_)
    return float(np.median(ts))


for n_ in SC_N:
    Xb_ = rng_b.randn(n_, P_); w_ = rng_b.randn(P_) * 0.3
    yreg_b, ycl_b = Xb_ @ w_ + rng_b.randn(n_), (Xb_ @ w_ + rng_b.randn(n_) > 0).astype(int)
    times_b[names_b[0]].append(timeit(lambda: S.ScratchRidge(1.0).fit(Xb_, yreg_b)))
    times_b[names_b[1]].append(timeit(lambda: Ridge(alpha=1.0).fit(Xb_, yreg_b)))
    nm = S.ScratchLogRegNewton(1.0).fit(Xb_, ycl_b); newton_its.append(len(nm.history) - 1)
    times_b[names_b[2]].append(timeit(lambda: S.ScratchLogRegNewton(1.0).fit(Xb_, ycl_b)))
    times_b[names_b[3]].append(timeit(lambda: LogisticRegression(C=1.0 / n_, max_iter=500).fit(Xb_, ycl_b)))
    times_b[names_b[4]].append(timeit(lambda: S.ScratchLogReg(1.0, n_iter=200, tol=0).fit(Xb_, ycl_b), reps=1))
    print(f"[scaling] n={n_:6d}  " + "  ".join(f"{k.split(' (')[0][:22]}={v[-1]:.3f}s" for k, v in times_b.items()), flush=True)
R["scaling"] = {"n": SC_N, "p": P_, "seconds": times_b, "newton_iterations": newton_its}
fig, ax = plt.subplots(figsize=(8.5, 5))
for k in names_b: ax.loglog(SC_N, times_b[k], "o-", label=k)
ax.set_xlabel("number of rows n"); ax.set_ylabel("seconds (median of 3)"); ax.set_title(f"Training time vs n ({P_} features)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/12_scaling.png", dpi=130); plt.close()
save_partial("scaling benchmark")

with open("results/results.json", "w") as fh:
    json.dump(R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else list(o))
print("Done. Figures in figures/, numbers in results/.")
subprocess.run([sys.executable, "make_report.py"], check=False)           # autosave: regenerate REPORT.md / REPORT.pdf

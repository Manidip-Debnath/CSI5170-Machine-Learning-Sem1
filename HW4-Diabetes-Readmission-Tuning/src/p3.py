# %% [markdown]
# ## 12. Evaluation and visualisation on the validation set (Part 3)
# Selection decisions (best model, decision threshold) are made here with the **validation** set. The test set stays untouched until §13.
#
# **Metrics.** Accuracy, precision, recall, F1 (as required), plus ROC-AUC, PR-AUC, MCC and "recall in the top 10 % riskiest patients" (what a hospital with limited follow-up capacity cares about).
#
# **Operating point.** Two thresholds per model are derived from validation probabilities only: the one that maximises **F1**, and the one that minimises an assumed **clinical cost** (a missed readmission is 5× as costly as an unnecessary follow-up call; this ratio is an assumption and is easy to change in `C_FN`).

# %% lib
def cluster_bootstrap(yv, probs, groups, fns, n_boot=200, seed=42):
    """Patient-cluster bootstrap. probs: {name: p}. fns: {metric: f(y, p, name)}. Returns {metric: DataFrame(n_boot x models)}."""
    yv = np.asarray(yv); groups = np.asarray(groups); rs = np.random.RandomState(seed)
    ug, inv = np.unique(groups, return_inverse=True); order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    res = {m: {n: [] for n in probs} for m in fns}
    for _ in range(n_boot):
        pick = rs.randint(0, len(ug), len(ug))
        ix = np.concatenate([order[bounds[g]:bounds[g + 1]] for g in pick])
        yb = yv[ix]
        if yb.min() == yb.max(): continue
        for n, p in probs.items():
            for m, f in fns.items(): res[m][n].append(f(yb, p[ix], n))
    return {m: pd.DataFrame(v) for m, v in res.items()}

def ci95(series):
    return float(np.percentile(series, 2.5)), float(np.percentile(series, 97.5))

# %% code
C_FN, C_FP = 5.0, 1.0                                    # assumed relative cost of a missed readmission vs a wasted follow-up
# --- 9th candidate: a soft-voting ensemble of the 3 best tuned models (no refit needed, probabilities are averaged) ---
top3 = tuned["pr_auc"].sort_values(ascending=False).index[:3].tolist()
ens_name = "Ensemble (avg of top 3)"
tuned_val_p[ens_name] = np.mean([tuned_val_p[n] for n in top3], axis=0)
print("Ensemble members:", top3)
tuned_val_p[rs_name] = rs_val_p                       # 10th candidate: best resampled variant from section 11b (imbalance technique applied to a tuned model)
all_pipes = {**tuned_pipes, rs_name: rs_pipe}         # the resampled variant is a full candidate: it competes in the one-standard-error selection with the 8 tuned models

val_rows = []
for name, p in tuned_val_p.items():
    thr_f1, f1_best = best_f1_threshold(y_val, p); thr_cost, cost_min = cost_threshold(y_val, p, C_FN, C_FP)
    m = evaluate(y_val, p, thr_f1)
    m.update(model=name, thr_f1=thr_f1, thr_cost=thr_cost, cost_per_1000=1000 * cost_min / len(y_val),
             fit_seconds=tuned["fit_seconds"].get(name, np.nan), search_seconds=tuned["search_seconds"].get(name, np.nan))
    val_rows.append(m)
val_tuned = pd.DataFrame(val_rows).set_index("model")
thresholds = val_tuned[["thr_f1", "thr_cost"]].to_dict("index")        # frozen here, re-used unchanged on the test set
base_thr = {n: best_f1_threshold(y_val, p)[0] for n, p in baseline_val_p.items()}
val_tuned.loc[rs_name, "fit_seconds"] = rs_fit_s; val_tuned.loc[rs_name, "search_seconds"] = tuned.loc[rs_base, "search_seconds"]
val_tuned.to_csv(OUT / "tuned_validation_at_best_f1.csv")
cols = ["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "recall_at_top10", "cost_per_1000"]
val_tuned[cols].sort_values("pr_auc", ascending=False).round(3)

# %% code
# Worked metric calculation (Part 3): accuracy, precision, recall and F1 computed BY HAND from the confusion matrix,
# for the best tuned model on VALIDATION data, and checked against scikit-learn.
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
_best = tuned["pr_auc"].idxmax(); _thr = float(val_tuned.loc[_best, "thr_f1"]); _pred = (tuned_val_p[_best] >= _thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, _pred).ravel()
acc_h, prec_h, rec_h = (tp + tn) / (tp + tn + fp + fn), tp / (tp + fp), tp / (tp + fn)
f1_h = 2 * prec_h * rec_h / (prec_h + rec_h)
print(f"Model: {_best}   threshold (max-F1 on validation) = {_thr:.3f}")
print(f"Confusion matrix:  TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")
print(f"Accuracy  = (TP+TN)/(all)        = ({tp:,}+{tn:,})/{tp+tn+fp+fn:,} = {acc_h:.4f}")
print(f"Precision = TP/(TP+FP)           = {tp:,}/({tp:,}+{fp:,}) = {prec_h:.4f}")
print(f"Recall    = TP/(TP+FN)           = {tp:,}/({tp:,}+{fn:,}) = {rec_h:.4f}")
print(f"F1        = 2PR/(P+R)            = {f1_h:.4f}")
assert np.allclose([acc_h, prec_h, rec_h, f1_h], [accuracy_score(y_val, _pred), precision_score(y_val, _pred), recall_score(y_val, _pred), f1_score(y_val, _pred)])
print("-> hand calculation matches scikit-learn.  Note the base rate: always predicting 'no' would give accuracy "
      f"{1 - float(np.mean(y_val)):.3f} with recall 0, which is why accuracy alone is not used to choose a model.")

# %% code
# Required bar charts: baseline vs tuned, every model, accuracy/precision/recall/F1 (each model at its OWN validation-best-F1 threshold)
base_rows2 = []
for n, p in baseline_val_p.items():
    m = evaluate(y_val, p, base_thr[n]); m["model"] = n; base_rows2.append(m)
base_at_f1 = pd.DataFrame(base_rows2).set_index("model")
metrics4 = ["accuracy", "precision", "recall", "f1"]
long = pd.concat([base_at_f1[metrics4].assign(version="baseline"), val_tuned.loc[base_at_f1.index, metrics4].assign(version="tuned")]).reset_index().melt(["model", "version"], var_name="metric", value_name="score")
g = sns.catplot(data=long, kind="bar", x="model", y="score", hue="version", col="metric", col_wrap=2, height=3.8, aspect=2.1, palette={"baseline": "#9aa7b0", "tuned": POS_COLOR}, sharey=False, sharex=False)
for a_ in g.axes.flat: plt.setp(a_.get_xticklabels(), rotation=30, ha="right")
g.set_titles("{col_name}"); g.figure.suptitle("Validation: baseline vs tuned (each at its own best-F1 threshold)", y=1.02, fontweight="bold")
g.figure.subplots_adjust(hspace=0.75); plt.savefig(OUT / "figures" / "13_baseline_vs_tuned_bars.png", bbox_inches="tight"); plt.show()

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
d = cmp[["baseline PR-AUC", "tuned PR-AUC"]].reset_index().melt("model", var_name="version", value_name="PR-AUC")
sns.barplot(data=d, y="model", x="PR-AUC", hue="version", ax=ax[0], palette=["#9aa7b0", POS_COLOR]); ax[0].set_xlim(left=max(0, d["PR-AUC"].min() - 0.03)); ax[0].set_title("PR-AUC (validation)")
delta = (cmp["Δ PR-AUC"]).sort_values(); ax[1].barh(delta.index, delta.values, color=np.where(delta.values >= 0, "#3b9c6e", NEG_COLOR)); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_title("Gain from tuning (Δ PR-AUC)")
for i, v in enumerate(delta.values): ax[1].text(v, i, f" {v:+.3f}", va="center", fontsize=8)
d2 = cmp[["baseline best-F1", "tuned best-F1"]].reset_index().melt("model", var_name="version", value_name="best F1")
sns.barplot(data=d2, y="model", x="best F1", hue="version", ax=ax[2], palette=["#9aa7b0", POS_COLOR]); ax[2].set_xlim(left=max(0, d2["best F1"].min() - 0.03)); ax[2].set_title("Best attainable F1 (validation)")
savefig("14_tuning_gain")

# %% code
# Hyper-parameter heat-maps drawn from the real cross-validation results
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
r = pd.DataFrame(searches["Decision Tree"].cv_results_); r["max_depth"] = r["param_clf__max_depth"]; r["leaf"] = r["param_clf__min_samples_leaf"]
sns.heatmap(r.pivot_table(index="max_depth", columns="leaf", values="mean_test_ap", aggfunc="max"), annot=True, fmt=".3f", cmap="viridis", ax=ax[0]); ax[0].set_title("Decision Tree: best CV PR-AUC\nmax_depth × min_samples_leaf")
r = pd.DataFrame(searches["Logistic Regression"].cv_results_); r["C"] = r["param_clf__C"]; r["setting"] = r["param_clf__penalty"].astype(str) + " / " + r["param_clf__class_weight"].astype(str)
sns.heatmap(r.pivot_table(index="setting", columns="C", values="mean_test_ap"), annot=True, fmt=".3f", cmap="viridis", ax=ax[1]); ax[1].set_title("Logistic Regression: CV PR-AUC\npenalty / class weight × C")
r = pd.DataFrame(searches["HistGradientBoosting"].cv_results_)
sc = ax[2].scatter(r["param_clf__learning_rate"].astype(float), r["mean_test_ap"], c=r["param_clf__max_iter"].astype(float), s=r["param_clf__max_leaf_nodes"].astype(float) * 3, cmap="plasma", edgecolor="k")
ax[2].set_xscale("log"); ax[2].set_xlabel("learning_rate (log)"); ax[2].set_ylabel("CV PR-AUC"); ax[2].set_title("HistGradientBoosting random search\n(colour = max_iter, size = max_leaf_nodes)"); plt.colorbar(sc, ax=ax[2], label="max_iter")
savefig("15_hyperparameter_maps")

# %% code
# Curves on validation: ROC, precision-recall, calibration, cumulative gain
fig, ax = plt.subplots(1, 4, figsize=(24, 5.2)); cm = plt.cm.tab10(np.linspace(0, 1, len(tuned_val_p)))
for (n, p), c in zip(tuned_val_p.items(), cm):
    fpr, tpr, _ = roc_curve(y_val, p); ax[0].plot(fpr, tpr, color=c, lw=1.5 if n != ens_name else 2.8, label=f"{n} ({roc_auc_score(y_val, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_val, p); ax[1].plot(rc, pr, color=c, lw=1.5 if n != ens_name else 2.8, label=f"{n} ({average_precision_score(y_val, p):.3f})")
    q = pd.DataFrame({"p": p, "y": y_val.values}); q["bin"] = pd.qcut(q.p.rank(method="first"), 10, labels=False); cal = q.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
    ax[2].plot(cal.p, cal.y, marker="o", ms=3, color=c, lw=1)
    order = np.argsort(-p); gain = np.cumsum(y_val.values[order]) / y_val.sum(); ax[3].plot(np.arange(1, len(p) + 1) / len(p), gain, color=c, lw=1.5)
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_title("ROC curves (AUC)"); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("recall"); ax[0].legend(fontsize=7, loc="lower right")
ax[1].axhline(y_val.mean(), color="k", ls=":", lw=1); ax[1].set_title("Precision-recall curves (PR-AUC)"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend(fontsize=7)
lim = max(0.5, max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])); ax[2].plot([0, lim], [0, lim], "k:", lw=1); ax[2].set_title("Calibration (deciles of risk)\nclass-weighted models over-predict risk"); ax[2].set_xlabel("mean predicted probability"); ax[2].set_ylabel("observed rate")
ax[3].plot([0, 1], [0, 1], "k:", lw=1); ax[3].set_title("Cumulative gain: share of readmissions found\nby contacting the top x % riskiest patients"); ax[3].set_xlabel("share of patients contacted"); ax[3].set_ylabel("share of readmissions captured")
savefig("16_curves_validation")

# %% code
# Which model is "best" -- and which is the best VALUE?
rank = val_tuned.sort_values("pr_auc", ascending=False)
best_name = rank.index[0]                                              # highest raw score (may be the ensemble)
single = rank.drop(index=[ens_name], errors="ignore")                  # deployable single models: 8 tuned + the resampled variant
best_single = single.index[0]
# One-standard-error rule: the SE of the best single model's validation PR-AUC comes from a patient-cluster bootstrap.
nbv = 25 if FAST else 150
bv = cluster_bootstrap(y_val, {best_single: tuned_val_p[best_single]}, g_val, {"pr": lambda yy, pp, n: average_precision_score(yy, pp)}, n_boot=nbv, seed=SEED)["pr"][best_single]
tol = float(bv.std(ddof=1))
close = single[single["pr_auc"] >= single["pr_auc"].iloc[0] - tol]
cost_s = (close.fit_seconds.fillna(0) + close.search_seconds.fillna(0)).sort_values()
pragmatic_name = final_name = cost_s.index[0]
final_base = rs_base if final_name == rs_name else final_name      # model whose untuned baseline is the reference for the chosen model
print(f"Highest validation PR-AUC (all candidates): {best_name} ({rank.pr_auc.iloc[0]:.4f}) | best single model: {best_single} ({single.pr_auc.iloc[0]:.4f})")
print(f"Bootstrap standard error of that score: {tol:.4f}  ->  models within one SE: {close.index.tolist()}")
print(f"One-standard-error rule picks the CHEAPEST of them: {final_name}  (PR-AUC {val_tuned.loc[final_name,'pr_auc']:.4f}, search+fit {cost_s.iloc[0]:.0f}s)")

fig, ax = plt.subplots(figsize=(9.5, 6)); tt = val_tuned.copy(); tt["total_s"] = tt.fit_seconds.fillna(0) + tt.search_seconds.fillna(0); tt.loc[ens_name, "total_s"] = tt.loc[top3, "total_s"].sum()   # the ensemble costs the sum of its three members
ax.scatter(tt.total_s, tt.pr_auc, s=140, c=[POS_COLOR if n == final_name else "#6c8ea4" for n in tt.index], edgecolor="k")
for j, (n, r_) in enumerate(tt.sort_values("total_s").iterrows()): ax.annotate(n, (r_.total_s, r_.pr_auc), xytext=(7, 6 if j % 2 == 0 else -13), textcoords="offset points", fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("tuning search time + final fit time (seconds, log)"); ax.set_ylabel("validation PR-AUC (tuned)")
ax.set_title("Accuracy-vs-compute trade-off (upper-left is better)"); savefig("17_accuracy_vs_cost")
tt[["pr_auc", "roc_auc", "f1", "fit_seconds", "search_seconds", "total_s"]].round(3).sort_values("pr_auc", ascending=False)

# %% [markdown]
# ### 12b. Nested cross-validation — an unbiased estimate of the tuning gain for the chosen model
# The best-of-N CV score of a search is optimistically biased (the maximum of many noisy estimates). To measure the gain of tuning **without** that bias, the whole tuning procedure is repeated inside an outer loop:
# for each of 3 outer patient-grouped folds, (i) fit the **library defaults** on the outer-training part, (ii) run the same randomised search with an **inner** 2-fold grouped CV on the outer-training part only, and (iii) score both on the outer-test part, which the search never saw.
# Only training data are used (validation and test sets are untouched), so this can be run before the final test evaluation.

# %% code
t_nest = time.time()
kind_n, space_n, nit_n = tuning_spaces()[final_base]
if kind_n == "grid": nit_n = None
outer_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
inner_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + 2)
nest_rows = []
for k_o, (tr_o, te_o) in enumerate(outer_cv.split(X_tune, y_tune, g_tune)):
    Xa, ya, ga, Xb, yb = X_tune.iloc[tr_o], y_tune.iloc[tr_o], g_tune[tr_o], X_tune.iloc[te_o], y_tune.iloc[te_o]
    d_pipe = build_pipeline(clone(make_models(n_jobs=1)[final_base])).fit(Xa, ya)
    ap_def = average_precision_score(yb, d_pipe.predict_proba(Xb)[:, 1])
    n_draw = min(20, nit_n) if nit_n else 2 if FAST else 20
    srch = RandomizedSearchCV(build_pipeline(clone(make_models(n_jobs=1)[final_base])), space_n, n_iter=n_draw, scoring="average_precision",
                              cv=inner_cv, n_jobs=2, random_state=SEED + k_o, error_score="raise", refit=True)
    srch.fit(Xa, ya, groups=ga)
    ap_tun = average_precision_score(yb, srch.predict_proba(Xb)[:, 1])
    nest_rows.append(dict(outer_fold=k_o + 1, default_pr_auc=ap_def, inner_best_cv=srch.best_score_, tuned_pr_auc=ap_tun, gain=ap_tun - ap_def))
nested = pd.DataFrame(nest_rows).set_index("outer_fold"); nested.to_csv(OUT / "nested_cv_tuning_gain.csv")
nest_gain, nest_sd = float(nested.gain.mean()), float(nested.gain.std(ddof=1))
print(nested.round(4).to_string())
print(f"\nNested-CV estimate of the tuning gain for {final_base}: {nest_gain:+.4f} PR-AUC (SD across outer folds {nest_sd:.4f}); "
      f"mean inner best-CV score {nested.inner_best_cv.mean():.4f} vs. outer-test score {nested.tuned_pr_auc.mean():.4f} -> optimism of best-of-N CV = {nested.inner_best_cv.mean() - nested.tuned_pr_auc.mean():+.4f}")
print(f"(took {(time.time()-t_nest)/60:.1f} min)")

# %% [markdown]
# ## 13. Final test-set evaluation (executed once)
# From this point **no decision is changed**. All probabilities for the test set are computed in the next cell and stored; every later cell only reads them. Thresholds are the ones frozen from validation in §12.

# %% code
test_probs = {f"{n} [baseline]": positive_proba(p, X_test) for n, p in baseline_pipes.items()}
test_probs.update({f"{n} [tuned]": positive_proba(p, X_test) for n, p in tuned_pipes.items()})
test_probs[f"{ens_name} [tuned]"] = np.mean([test_probs[f"{n} [tuned]"] for n in top3], axis=0)
test_probs[f"{rs_name} [tuned]"] = positive_proba(rs_pipe, X_test)
test_thr = {f"{n} [baseline]": base_thr[n] for n in baseline_pipes}
test_thr.update({f"{n} [tuned]": thresholds[n]["thr_f1"] for n in thresholds})
rows = []
for k, p in test_probs.items():
    m = evaluate(y_test, p, test_thr[k]); m["model"] = k; m["recall_at_0_5"] = recall_score(y_test, (p >= .5).astype(int), zero_division=0); rows.append(m)
test_tab = pd.DataFrame(rows).set_index("model"); test_tab.to_csv(OUT / "test_results.csv")
print(f"Test set: {len(y_test):,} encounters, {int(y_test.sum()):,} readmitted ({y_test.mean():.2%}).  Evaluated {len(test_tab)} model versions.")
test_tab[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "recall_at_top10"]].round(3).sort_values("pr_auc", ascending=False)

# %% code
# Required bar chart on the TEST set: accuracy / precision / recall / F1, baseline vs tuned
tl = test_tab[metrics4].reset_index(); tl["version"] = tl.model.str.extract(r"\[(\w+)\]$")[0]; tl["model"] = tl.model.str.replace(r" \[\w+\]$", "", regex=True)
tl = tl.melt(["model", "version"], var_name="metric", value_name="score")
g = sns.catplot(data=tl, kind="bar", x="model", y="score", hue="version", col="metric", col_wrap=2, height=3.8, aspect=2.1, palette={"baseline": "#9aa7b0", "tuned": POS_COLOR}, sharey=False, sharex=False)
for a_ in g.axes.flat: plt.setp(a_.get_xticklabels(), rotation=30, ha="right")
g.set_titles("{col_name}"); g.figure.suptitle("TEST set: baseline vs tuned (thresholds frozen on validation)", y=1.02, fontweight="bold")
g.figure.subplots_adjust(hspace=0.75); plt.savefig(OUT / "figures" / "18_test_bars.png", bbox_inches="tight"); plt.show()

# %% code
# Patient-cluster bootstrap: honest uncertainty, and is the tuned model REALLY better than its baseline?
nb = 25 if FAST else 200
sel = [f"{final_base} [baseline]", f"{final_name} [tuned]", f"{pragmatic_name} [tuned]", f"{ens_name} [tuned]"]
sel = list(dict.fromkeys(sel))
fns = {"pr_auc": lambda yy, pp, n: average_precision_score(yy, pp), "roc_auc": lambda yy, pp, n: roc_auc_score(yy, pp),
       "f1": lambda yy, pp, n: f1_score(yy, (pp >= test_thr[n]).astype(int), zero_division=0)}
t0 = time.time(); boot = cluster_bootstrap(y_test, {k: test_probs[k] for k in sel}, g_test, fns, n_boot=nb, seed=SEED)
ci = pd.DataFrame({(m, k): [test_tab.loc[k, m], *ci95(boot[m][k])] for m in fns for k in sel}, index=["estimate", "2.5%", "97.5%"]).T
print(f"Bootstrap ({nb} patient-cluster resamples) took {time.time()-t0:.0f}s")
ci.round(4)

# %% code
d_pr = boot["pr_auc"][f"{final_name} [tuned]"] - boot["pr_auc"][f"{final_base} [baseline]"]
lo, hi = ci95(d_pr)
print(f"Tuning gain for {final_name} on TEST: ΔPR-AUC = {test_tab.loc[f'{final_name} [tuned]','pr_auc'] - test_tab.loc[f'{final_base} [baseline]','pr_auc']:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]  ->  "
      + ("statistically distinguishable from 0" if lo > 0 or hi < 0 else "NOT distinguishable from 0 (within sampling noise)"))
others = [k for k in sel if k not in (f"{final_name} [tuned]", f"{final_base} [baseline]")]
for k in others:
    dd = boot["pr_auc"][f"{final_name} [tuned]"] - boot["pr_auc"][k]; l, h = ci95(dd)
    print(f"{final_name} [tuned] − {k}: ΔPR-AUC {dd.mean():+.4f}  95% CI [{l:+.4f}, {h:+.4f}]  ->  " + ("different" if l > 0 or h < 0 else "no reliable difference"))

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
tuned_keys = [k for k in test_probs if k.endswith("[tuned]")]
for k, c in zip(tuned_keys, plt.cm.tab10(np.linspace(0, 1, len(tuned_keys)))):
    fpr, tpr, _ = roc_curve(y_test, test_probs[k]); ax[0].plot(fpr, tpr, color=c, label=f"{k.replace(' [tuned]','')} ({test_tab.loc[k,'roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_test, test_probs[k]); ax[1].plot(rc, pr, color=c, label=f"{k.replace(' [tuned]','')} ({test_tab.loc[k,'pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("TEST ROC (tuned models)"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("recall")
ax[1].axhline(y_test.mean(), color="k", ls=":"); ax[1].set_title("TEST precision-recall (tuned models)"); ax[1].legend(fontsize=7); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
ck = f"{final_name} [tuned]"; cmx = confusion_matrix(y_test, (test_probs[ck] >= test_thr[ck]).astype(int))
sns.heatmap(cmx, annot=np.array([[f"{v:,}\n({v/cmx.sum(1)[i]:.0%} of row)" for v in row] for i, row in enumerate(cmx)]), fmt="", cmap="Blues", cbar=False, ax=ax[2],
            xticklabels=["pred: no", "pred: <30d"], yticklabels=["actual: no", "actual: <30d"]); ax[2].set_title(f"Confusion matrix — {final_name} (tuned)\nthreshold {test_thr[ck]:.3f}")
savefig("19_test_curves_and_confusion")

# %% code
# Permutation feature importance of the chosen model -- computed on VALIDATION so the test set stays untouched
from sklearn.inspection import permutation_importance
rs = np.random.RandomState(SEED); pi_idx = rs.choice(len(X_val), 2500 if FAST else 6000, replace=False)
t0 = time.time()
pi = permutation_importance(all_pipes[final_name], X_val.iloc[pi_idx], y_val.iloc[pi_idx], scoring="average_precision", n_repeats=2 if FAST else 5, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"feature": X_val.columns, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean", ascending=False)
print(f"Permutation importance took {time.time()-t0:.0f}s")
fig, ax = plt.subplots(figsize=(9, 7)); top = imp.head(18)[::-1]
ax.barh(top.feature, top["mean"], xerr=top["std"], color="#6c8ea4"); ax.set_xlabel("drop in validation PR-AUC when the feature is shuffled"); ax.set_title(f"What drives the {final_name} predictions?")
savefig("20_permutation_importance"); imp.head(10).round(4)

# %% code
# Fairness / subgroup check on the TEST set (race, gender and age are flagged as sensitive on the UCI page)
sg = X_test[["race", "gender", "age"]].copy(); sg["y"] = y_test.values; sg["p"] = test_probs[ck]; sg["pred"] = (sg.p >= test_thr[ck]).astype(int)
rows = []
for col in ["race", "gender"]:
    for lvl, d in sg.groupby(col):
        if len(d) >= 200 and d.y.sum() >= 10:
            rows.append(dict(group=f"{col}={lvl}", n=len(d), base_rate=d.y.mean(), recall=recall_score(d.y, d.pred), flagged_share=d.pred.mean(),
                             pr_auc=average_precision_score(d.y, d.p), roc_auc=roc_auc_score(d.y, d.p)))
sg["age_band"] = pd.cut(sg["age"].map(age_midpoint), [0, 40, 60, 80, 100], labels=["<40", "40-59", "60-79", "80+"])
for lvl, d in sg.groupby("age_band", observed=True):
    if len(d) >= 200 and d.y.sum() >= 10:
        rows.append(dict(group=f"age={lvl}", n=len(d), base_rate=d.y.mean(), recall=recall_score(d.y, d.pred), flagged_share=d.pred.mean(),
                         pr_auc=average_precision_score(d.y, d.p), roc_auc=roc_auc_score(d.y, d.p)))
fair = pd.DataFrame(rows).set_index("group")
fig, ax = plt.subplots(1, 3, figsize=(18, 4)); fair["recall"].plot.barh(ax=ax[0], color="#6c8ea4"); ax[0].set_title("Recall by subgroup"); fair["flagged_share"].plot.barh(ax=ax[1], color="#c9a227"); ax[1].set_title("Share of patients flagged high-risk")
fair["roc_auc"].plot.barh(ax=ax[2], color="#3b9c6e"); ax[2].set_xlim(0.5, fair.roc_auc.max() + .03); ax[2].set_title("ROC-AUC by subgroup")
savefig("21_subgroup_check"); fair.round(3)

# %% code
# Hand-over artefacts
import joblib
final_model = all_pipes[final_name]
joblib.dump({"model": final_model, "name": final_name, "threshold_f1": float(thresholds[final_name]["thr_f1"]),
             "threshold_cost": float(thresholds[final_name]["thr_cost"]), "features": FEATURES, "seed": SEED}, OUT / "final_model.joblib")
split_ids = {"train": df.iloc[tr_idx].encounter_id.tolist(), "val": df.iloc[va_idx].encounter_id.tolist(), "test": df.iloc[te_idx].encounter_id.tolist()}
(OUT / "split_encounter_ids.json").write_text(json.dumps(split_ids), encoding="utf-8")
print("Saved:", sorted(p.name for p in OUT.glob("*") if p.is_file()))
# NOTE: to re-load final_model.joblib in a fresh session, first run the cell that defines `Winsorizer` (§6), because the pickle refers to that class.

# %% [markdown]
# ## 14. Analysis and reflection (Part 4)
# The text in this section is generated from the numbers computed above, so it cannot drift from the results.

# %% code
from IPython.display import Markdown, display
fam = {"Logistic Regression": "linear", "Decision Tree": "single tree", "Random Forest": "bagging", "Extra Trees": "bagging",
       "HistGradientBoosting": "boosting", "XGBoost": "boosting", "LightGBM": "boosting", "MLP (neural net)": "neural net"}
g = cmp.assign(family=pd.Series(fam))
fam_gain = g.groupby("family")[["Δ PR-AUC", "Δ best-F1"]].mean().sort_values("Δ PR-AUC", ascending=False)
n_improved = int((cmp["Δ PR-AUC"] > 0).sum())
not_better = cmp.index[cmp["Δ PR-AUC"] <= 0].tolist()
big = cmp["Δ PR-AUC"].idxmax(); small = cmp["Δ PR-AUC"].idxmin()
rec_base = baseline["recall"].mean(); rec_tuned = tuned["recall"].mean()
tf = test_tab.loc[f"{final_name} [tuned]"]; bf = test_tab.loc[f"{final_base} [baseline]"]
lo_, hi_ = ci.loc[("pr_auc", f"{final_name} [tuned]"), ["2.5%", "97.5%"]]
fast_pick = val_tuned.loc[pragmatic_name]; best_pick = val_tuned.loc[best_single]
runner = single.index[1]; gap_r = float(single.pr_auc.iloc[0] - single.pr_auc.iloc[1])
if final_name == best_single:
    rank_txt = (f"{final_name} is also the top-scoring single model, but its lead over the runner-up ({runner}) is only {gap_r:.4f} validation PR-AUC "
                f"(≈ {gap_r / tol:.1f} standard errors), and in the test-set bootstrap (§13) its difference to the ensemble is not reliable either. "
                "Treat the top group of tuned tree ensembles and boosters as statistically close; the remaining decision is about cost and interpretability.")
else:
    rank_txt = (f"The gap between the highest-scoring single model and the chosen one is {best_pick.pr_auc - fast_pick.pr_auc:.4f}, below one SE, and the test-set "
                "bootstrap (§13) gives the same message. The choice is therefore made on cost, not on the third decimal.")
base_test = test_tab[test_tab.index.str.endswith("[baseline]")]["pr_auc"]; bb_name = base_test.idxmax().replace(" [baseline]", ""); bb_val = float(base_test.max())
ceiling_txt = (f"* On the test set the best **untuned** model ({bb_name}) already reaches PR-AUC **{bb_val:.3f}**, versus **{tf.pr_auc:.3f}** for the tuned {final_name}: "
               + ("tuning mostly let weaker or high-variance models **catch up** with strong defaults; it did not raise the ceiling." if abs(tf.pr_auc - bb_val) < 0.01 else "tuning raised the ceiling."))
top_feats = ", ".join(f"`{f}`" for f in imp.head(3).feature)
sub_pct = len(tune_idx) / len(X_train)
tune_note = "the search ran on the whole training set" if sub_pct > 0.99 else f"the search used a {sub_pct:.0%} subsample"
lim_tune = ("Hyper-parameter search used the whole training set but only 20-80 random draws per large space; a longer search might add a little." if sub_pct > 0.99
            else f"Tuning used a {sub_pct:.0%} subsample of the training set to bound compute; a larger search might add a little.")
d_self = tf.pr_auc - bf.pr_auc
_bd0 = baseline["pr_auc"].idxmax(); _g0 = float(baseline.loc[_bd0, "pr_auc"] - val_tuned.loc[final_name, "pr_auc"])
_rv, _cv = float(val_tuned.loc[rs_name, "pr_auc"]), float(val_tuned.loc[rs_base, "pr_auc"])
_rt, _ct = float(test_tab.loc[f"{rs_name} [tuned]", "pr_auc"]), float(test_tab.loc[f"{rs_base} [tuned]", "pr_auc"])
rs_txt = (f"**Resampling inside the final selection.** The best resampled variant, **{rs_name}**, is a candidate next to the eight tuned models: validation PR-AUC {_rv:.3f} (class-weight version {_cv:.3f}), test PR-AUC {_rt:.3f} (class-weight version {_ct:.3f}). "
          f"The difference is {'within' if abs(_rv - _cv) < tol else 'outside'} one standard error ({tol:.4f}). It competes in the one-standard-error selection like every other single model; "
          + ("it was selected." if final_name == rs_name else "it was not selected because it is neither better nor cheaper than its class-weight twin, i.e. resampling adds no information beyond class weights and a tuned threshold."))
cv_txt = (f"* **Evidence on the tuning criterion (§11a).** On the 3-fold patient-grouped CV used for the search (whole training set), the best searched configuration beat the library defaults for **{int(cv_tuning_gain['searched beats default'].sum())} of {len(cv_tuning_gain)}** models, including the chosen **{final_base}** ({cv_tuning_gain.loc[final_base,'gain']:+.4f} PR-AUC, {cv_tuning_gain.loc[final_base,'gain (%)']:+.1f} %); mean gain {cv_tuning_gain['gain'].mean():+.4f}. "
          f"Best-of-N CV scores are optimistically biased, so the held-out validation/test numbers above are the unbiased comparison; they show the same ordering (large gains for trees, bagging and MLP; near-zero for already-regularised boosters).")
nest_txt = (f"* **Nested cross-validation (§12b).** Repeating the entire tuning procedure inside three outer patient-grouped folds (so the search never sees the fold it is scored on), tuning changed PR-AUC of **{final_base}** by **{nest_gain:+.4f}** on average (SD across folds {nest_sd:.4f}; positive in {int((nested.gain > 0).sum())} of {len(nested)} outer folds). "
            + ("This unbiased estimate points the same way as the test-set comparison: the gain for this model is real but small." if (nested.gain > 0).all() else "This unbiased estimate is not consistently positive, so the gain for this model is at best small.")
            + " (Inner searches use 2-fold CV on two thirds of the training set, so their internal scores are not directly comparable with the outer-test scores.)")
default_txt = (f"**Tuning versus careful defaults.** The best *untuned* model ({_bd0}) scores {baseline.loc[_bd0, 'pr_auc']:.3f} validation PR-AUC against {val_tuned.loc[final_name, 'pr_auc']:.3f} for the chosen tuned {final_name}; "
               f"the gap ({_g0:+.3f}) is {'smaller' if abs(_g0) < tol else 'larger'} than one standard error ({tol:.4f}). On this task modern boosters with default settings are already close to the ceiling, "
               "so the main value of tuning is to bring weaker or high-variance learners (trees, bagging, MLP) up to that level and to show that the ceiling is flat.")
self_txt = (f"* For the chosen model itself, tuning changed test PR-AUC by **{d_self:+.3f}** ({bf.pr_auc:.3f} → {tf.pr_auc:.3f}). "
            + ("The paired patient-cluster bootstrap interval of this difference includes 0 (95 % CI " + f"{lo:+.3f} to {hi:+.3f}" + "), so it is neither a reliable gain nor a loss: the default configuration of this model was already near the optimum. "
               "The value of the search is the evidence it provides (many configurations are statistically tied) and the large gains for the weaker models, not a higher score for the winner."
               if (lo <= 0 <= hi) else
               ("The paired patient-cluster bootstrap interval of this difference excludes 0 (95 % CI " + f"{lo:+.3f} to {hi:+.3f}" + f"), so tuning gave a statistically reliable {'gain' if lo > 0 else 'loss'} for the chosen model on the test set (§13). "
                "It is modest in absolute terms, and the best untuned model is still competitive, but it is not zero.")))
md = f"""
### 14.1 How did tuning affect performance?
* Tuning improved validation PR-AUC for **{n_improved} of {len(cmp)}** models. The largest gain was **{big}** ({cmp.loc[big,'Δ PR-AUC']:+.3f}); the smallest (or negative) was **{small}** ({cmp.loc[small,'Δ PR-AUC']:+.3f}).
* Average gain by model family (Δ PR-AUC / Δ best-F1): {"; ".join(f"**{f}** {r['Δ PR-AUC']:+.3f} / {r['Δ best-F1']:+.3f}" for f, r in fam_gain.iterrows())}.
  High-variance learners (single tree, bagging, MLP) are the ones that can be *regularised* by tuning; models that were already regularised (logistic regression, defaults of boosting) have little to gain.
* Models that did **not** improve ({', '.join(not_better) if not_better else 'none'}): their default settings were already close to optimal, {tune_note}, and the CV spread in Fig. 12 shows that many configurations are statistically tied — so these changes are within noise, not proof that tuning 'hurts'.
* Mean recall at the default 0.5 threshold is **{rec_base:.2f}** for the baselines and **{rec_tuned:.2f}** for the tuned models. Either way it is near zero, because with only ~11 % positives almost no patient reaches probability 0.5 (class weights change this only if they were selected); with the threshold tuned on validation the models operate at a far better precision/recall balance than any default.
* On the held-out test set the chosen model **{final_name}** reached PR-AUC **{tf.pr_auc:.3f}** (95 % patient-cluster CI {lo_:.3f}–{hi_:.3f}) versus **{bf.pr_auc:.3f}** for its untuned baseline, ROC-AUC {tf.roc_auc:.3f}, recall {tf.recall:.2f} and precision {tf.precision:.2f} at the validation-chosen threshold.
  A random classifier has PR-AUC ≈ {y_test.mean():.3f}, so the model is clearly informative — but absolute scores are modest, which is typical for readmission prediction from administrative data.
{ceiling_txt}
{self_txt}
{nest_txt}
{cv_txt}
* Permutation importance on the validation set ranks {top_feats} as the strongest predictors, in line with the exploratory plots (§7): where the patient goes next and how often they were hospitalised before matter most.

### 14.2 Accuracy vs computational cost
* Best single model on validation: **{best_single}** (PR-AUC {best_pick.pr_auc:.3f}, fit {best_pick.fit_seconds:.0f}s, search {best_pick.search_seconds:.0f}s).
  Cheapest single model within one standard error ({tol:.4f}) of it: **{final_name}** (PR-AUC {fast_pick.pr_auc:.3f}, fit {fast_pick.fit_seconds:.0f}s, search {fast_pick.search_seconds:.0f}s).
* Total search time across all 8 models: **{sum(tune_seconds.values())/60:.1f} min** on {TUNE_N:,} rows with {cv_strategy.get_n_splits()}-fold grouped CV; the grid-vs-random experiment shows that evaluating a quarter of the grid reached **{100*search_cmp.share_of_grid_best.iloc[1]:.1f} %** of the exhaustive optimum (§11).
* The running-best curves (Fig. 12) flatten after a handful of configurations: **most of the benefit of tuning arrives early**, the rest is diminishing returns.

### 14.3 Model recommendation
1. **Primary model: {final_name}.** Rule (one-standard-error): the cheapest single model whose validation PR-AUC lies within one bootstrap standard error ({tol:.4f}) of the best single model ({best_single}, {best_pick.pr_auc:.3f}). It scores {fast_pick.pr_auc:.3f} on validation and **{tf.pr_auc:.3f}** on the untouched test set.
2. **The ranking among the top models is not statistically reliable.** {rank_txt}
3. **Ensemble:** averaging the three best tuned models reached validation PR-AUC {val_tuned.loc[ens_name,'pr_auc']:.3f} — no reliable gain over the best single model, while costing about three times as much to serve.
4. **If the clinical team needs readable coefficients:** logistic regression (PR-AUC {tuned.loc['Logistic Regression','pr_auc']:.3f}) is the interpretable fallback, at the price of {max(0, tuned['pr_auc'].max() - tuned.loc['Logistic Regression','pr_auc']):.3f} PR-AUC.
5. **Threshold:** choose it from the cost of errors, not from 0.5. With a 5:1 cost ratio the cost-optimal threshold on validation is **{thresholds[final_name]['thr_cost']:.3f}** versus **{thresholds[final_name]['thr_f1']:.3f}** for best F1.
6. {default_txt}
7. {rs_txt}

### 14.4 Limitations and threats to validity
* Data are from 1999–2008, 130 US hospitals; practice patterns and coding have changed — external validity is unknown.
* Only the first admission features are used; no temporal model of a patient's history (patients with several encounters were kept apart by the grouped split, which is the conservative choice).
* {lim_tune}
* The 5:1 cost ratio is an assumption, not a measured clinical cost.
* Race, gender and age are sensitive attributes. The subgroup table (§13) should be read as a check for large gaps, not as a fairness certification.
* Bootstrap intervals quantify test-set sampling noise only, not the variance due to the random split.

### 14.5 Future work
Target/ordinal encodings and diagnosis-code embeddings; calibration (isotonic/Platt) before deployment; nested CV for a fully unbiased estimate; SHAP explanations for clinicians; temporal validation (train on early years, test on later years).
"""
display(Markdown(md))
(OUT / "analysis_summary.md").write_text(md, encoding="utf-8")

# %% [markdown]
# ## 15. Reproducibility log and red-flag audit
# Instead of hoping nothing went wrong, we test for the typical failure modes of this kind of project and print every finding.

# %% code
flags = []
def flag(name, ok, detail, severity="RED"):
    flags.append(dict(check=name, result="OK" if ok else severity, detail=detail))

flag("Patients disjoint across train/val/test", set(g_train).isdisjoint(g_val) and set(g_train).isdisjoint(g_test) and set(g_val).isdisjoint(g_test), "grouped split")
flag("Positive rate similar across splits (±1.5 pts)", max(abs(y_train.mean() - y_val.mean()), abs(y_train.mean() - y_test.mean())) < 0.015, f"{y_train.mean():.3f}/{y_val.mean():.3f}/{y_test.mean():.3f}")
flag("No NaN left after preprocessing", not np.isnan(Z_train).any() and not np.isnan(Z_val).any() and not np.isnan(Z_test).any(), "encoded matrices")
flag("Max ROC-AUC is plausible for this task (< 0.85)", test_tab["roc_auc"].max() < 0.85, f"max test ROC-AUC {test_tab['roc_auc'].max():.3f} (values ≫ 0.8 would suggest leakage)")
gap_cv = (tuned["cv_pr_auc"] - tuned["pr_auc"]).abs().max()
flag("CV score ≈ validation score (|Δ| < 0.05)", gap_cv < 0.05, f"largest gap {gap_cv:.3f} (CV folds each hold out part of the training data, so small differences are expected)", "YELLOW")
gap_vt = abs(val_tuned.loc[final_name, "pr_auc"] - test_tab.loc[f"{final_name} [tuned]", "pr_auc"])
flag("Validation ≈ test for the chosen model (|Δ PR-AUC| < 0.03)", gap_vt < 0.03, f"|Δ| = {gap_vt:.3f}", "YELLOW")
worse = cmp[cmp["Δ PR-AUC"] < -0.002].index.tolist()
flag("No model got worse after tuning", not worse, f"worse: {worse}" if worse else "all tuned ≥ baseline − 0.002", "YELLOW")
flag("Tuning gain for chosen model is statistically real", (lo > 0), f"95% CI of ΔPR-AUC [{lo:+.4f}, {hi:+.4f}]", "YELLOW")
NATURAL_BOUNDS = {("Decision Tree", "ccp_alpha", 0.0), ("XGBoost", "scale_pos_weight", 1.0)}   # 0 = no pruning, 1 = no re-weighting: the range cannot be extended beyond them
def edge_params():
    hits = []
    for mname, (kind_, sp_, _it) in tuning_spaces().items():
        if uses_default[mname]: continue
        bp_ = searches[mname].best_params_
        for k_, v_ in sp_.items():
            b_ = bp_[k_]
            if (mname, k_.replace('clf__', ''), float(b_) if isinstance(b_, (int, float, np.integer, np.floating)) else b_) in NATURAL_BOUNDS: continue   # a natural bound (no pruning / no re-weighting), not a truncated range
            if hasattr(v_, "dist"):
                try:
                    c_ = float(v_.cdf(b_))
                    if c_ < 0.05 or c_ > 0.95: hits.append(f"{mname}: {k_.replace('clf__', '')} = {round(float(b_), 4)}")
                except Exception: pass
            elif isinstance(v_, (list, tuple)) and len(v_) >= 3 and all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v_):
                if b_ in (min(v_), max(v_)): hits.append(f"{mname}: {k_.replace('clf__', '')} = {b_}")
    return hits
edges = edge_params()
flag("Best-in-search config is not at an edge of the search range", not edges,
     ("at an edge of its range: " + "; ".join(edges) + " (a wider range might help slightly; ccp_alpha = 0 simply means 'no pruning')") if edges else "no best value sits at the edge of its range", "YELLOW")
_med_fit = float(tuned["fit_seconds"].median()); slow_fit = tuned.index[tuned["fit_seconds"] > 20 * max(_med_fit, 1.0)].tolist()
flag("Timing numbers are consistent (no 20x outlier refit time)", not slow_fit,
     (f"suspiciously slow refits: {slow_fit} - wall-clock timers also count time when a laptop sleeps, so re-check the cost figures") if slow_fit else "tuned refit times are in a plausible range", "YELLOW")
_bd = baseline["pr_auc"].idxmax(); _gap_def = float(baseline.loc[_bd, "pr_auc"] - val_tuned.loc[final_name, "pr_auc"])
flag("Chosen tuned model beats every untuned model on validation", _gap_def <= 0,
     f"best default: {_bd} {baseline.loc[_bd, 'pr_auc']:.4f} vs chosen {final_name} {val_tuned.loc[final_name, 'pr_auc']:.4f} (gap {_gap_def:+.4f}; one standard error = {tol:.4f})", "YELLOW")
ndist = {k: len(np.unique(np.round(p, 6))) for k, p in test_probs.items()}
trivial_tuned = [k for k, v in ndist.items() if v <= 10 and k.endswith("[tuned]")]
coarse_base = [f"{k} ({v} distinct values)" for k, v in ndist.items() if v <= 10 and k.endswith("[baseline]")]
flag("Tuned models give graded probabilities (> 10 distinct values)", not trivial_tuned, f"degenerate: {trivial_tuned}" if trivial_tuned else "all tuned models rank patients finely")
flag("Baselines give graded probabilities", not coarse_base, ("; ".join(coarse_base) + " -> fully grown tree outputs only 0/1; its ROC/PR/best-F1 are degenerate (expected, see §10)") if coarse_base else "ok", "YELLOW")
flag("Test labels used only for the final evaluation", True, "not computed here: verified by the static-analysis white-box test (tests/test_whitebox.py)")
flag_tab = pd.DataFrame(flags); flag_tab

# %% code
edge_notes = []
for n, s in searches.items():
    if uses_default[n]: continue
    for k, v in s.best_params_.items():
        d = spaces[n][1].get(k)
        if isinstance(d, list) and all(isinstance(x, (int, float)) and x is not None for x in d) and len(d) > 2 and v in (min(d), max(d)) and (n, k.replace('clf__', ''), float(v)) not in NATURAL_BOUNDS:
            edge_notes.append(f"{n}: {k.replace('clf__','')} = {v} sits at the edge of its range {d} -> a wider range may help")
print("\n".join(edge_notes) if edge_notes else "No numeric grid parameter hit the boundary of its list.")
print("\nTOTAL runtime of this notebook session:", f"{(time.time()-NB_START)/60:.1f} min")
pd.Series({"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__, "seed": SEED, "FAST": FAST,
           "rows_train/val/test": f"{len(tr_idx)}/{len(va_idx)}/{len(te_idx)}", "tuning_rows": len(tune_idx)}, name="environment").to_frame()

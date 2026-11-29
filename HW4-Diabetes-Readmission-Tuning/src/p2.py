# %% [markdown]
# ## 8. Handling the class imbalance (Part 1B)
# Only 11.2 % of encounters are positive. We compare four ways of preparing the *training* data (never validation/test) using two very different learners — logistic regression and gradient boosting — and judge them on the **validation** set with imbalance-aware metrics.
#
# | Strategy | What it does | Known cost |
# |---|---|---|
# | none | train on the data as is | model under-predicts the minority class |
# | class weights | penalise minority errors more, no data change | none (free) |
# | random under-sampling to 1:2 | throws away majority rows | information loss |
# | SMOTE to 1:2 (Chawla et al., 2002) | synthesises minority points between neighbours | slow; blind to categorical meaning (applied after one-hot) |
#
# Resampling happens **inside an `imblearn` pipeline**, i.e. only on the training part of each fit.

# %% lib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

def build_pipeline(clf, sampler=None):
    """preprocessing -> (optional resampler, active only during fit) -> classifier."""
    if sampler is None:
        return Pipeline([("pre", make_preprocessor()), ("clf", clf)])
    return ImbPipeline([("pre", make_preprocessor()), ("samp", sampler), ("clf", clf)])

def positive_proba(model, X):
    return model.predict_proba(X)[:, 1]

def best_f1_threshold(yv, p):
    """Threshold that maximises F1 on (yv, p). Returns (threshold, f1)."""
    prec, rec, thr = precision_recall_curve(yv, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return (float(thr[i]) if len(thr) else 0.5), float(f1[i] if len(thr) else 0.0)

def cost_threshold(yv, p, c_fn=5.0, c_fp=1.0):
    """Threshold minimising  c_fn * FN + c_fp * FP  on (yv, p)."""
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.01, 0.99, 197)), 6))
    yv = np.asarray(yv)
    costs = [c_fn * np.sum((p < t) & (yv == 1)) + c_fp * np.sum((p >= t) & (yv == 0)) for t in grid]
    return float(grid[int(np.argmin(costs))]), float(np.min(costs))

def evaluate(yv, p, thr=0.5):
    """All metrics for one set of probabilities at one threshold."""
    yv = np.asarray(yv); p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7); pred = (p >= thr).astype(int)
    k = max(1, int(round(0.10 * len(p)))); top = np.argsort(-p)[:k]
    return dict(threshold=float(thr), accuracy=accuracy_score(yv, pred), precision=precision_score(yv, pred, zero_division=0),
                recall=recall_score(yv, pred, zero_division=0), f1=f1_score(yv, pred, zero_division=0),
                specificity=float(np.mean(pred[yv == 0] == 0)) if (yv == 0).any() else np.nan,
                balanced_acc=balanced_accuracy_score(yv, pred), mcc=matthews_corrcoef(yv, pred),
                roc_auc=roc_auc_score(yv, p), pr_auc=average_precision_score(yv, p),
                log_loss=log_loss(yv, p, labels=[0, 1]), brier=brier_score_loss(yv, p),
                recall_at_top10=float(yv[top].sum() / max(1, yv.sum())), lift_at_top10=float(yv[top].mean() / max(1e-12, yv.mean())))

# %% code
t_all = time.time()
sub = slice(None) if not FAST else slice(0, 6000)                  # FAST mode keeps the imbalance demo tiny
Xs, ys = X_train.iloc[sub], y_train.iloc[sub]
strategies = {"none": (None, None), "class weights": (None, "balanced"),
              "under-sample 1:2": (RandomUnderSampler(sampling_strategy=0.5, random_state=SEED), None),
              "SMOTE 1:2": (SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED), None)}
learners = {"LogReg": lambda cw: LogisticRegression(max_iter=2000, class_weight=cw),
            "HistGB": lambda cw: HistGradientBoostingClassifier(class_weight=cw, random_state=SEED)}
rows = []
for lname, mk in learners.items():
    for sname, (sampler, cw) in strategies.items():
        t0 = time.time()
        pipe = build_pipeline(mk(cw), clone(sampler) if sampler is not None else None).fit(Xs, ys)
        fit_s = time.time() - t0
        p = positive_proba(pipe, X_val)
        thr_best, f1_best = best_f1_threshold(y_val, p)
        m = evaluate(y_val, p, 0.5)
        rows.append(dict(learner=lname, strategy=sname, pr_auc=m["pr_auc"], roc_auc=m["roc_auc"], recall_at_0_5=m["recall"],
                         precision_at_0_5=m["precision"], f1_at_0_5=m["f1"], best_f1=f1_best, best_threshold=thr_best, fit_seconds=fit_s))
        print(f"{lname:7s} {sname:18s} PR-AUC {m['pr_auc']:.3f}  recall@0.5 {m['recall']:.3f}  F1@0.5 {m['f1']:.3f}  bestF1 {f1_best:.3f}  ({fit_s:.1f}s)")
imb = pd.DataFrame(rows); imb.to_csv(OUT / "imbalance_study.csv", index=False)
print(f"\nImbalance study finished in {time.time()-t_all:.0f}s")
imb.round(3)

# %% code
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for a, (metric, title) in zip(ax[:2], [("recall_at_0_5", "Recall at threshold 0.5 (validation)"), ("pr_auc", "PR-AUC (validation) — threshold-free")]):
    sns.barplot(data=imb, x="strategy", y=metric, hue="learner", ax=a); a.set_title(title); a.set_xlabel(""); a.tick_params(axis="x", rotation=15); a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
Zt = pre_demo.transform(X_train.iloc[sub]); counts = {"original": np.bincount(y_train.iloc[sub]), }
counts["under-sample 1:2"] = np.bincount(RandomUnderSampler(sampling_strategy=0.5, random_state=SEED).fit_resample(Zt, ys)[1])
counts["SMOTE 1:2"] = np.bincount(SMOTE(sampling_strategy=0.5, random_state=SEED).fit_resample(Zt, ys)[1])
cdf = pd.DataFrame(counts, index=["not readmitted", "readmitted"]).T
cdf.plot.bar(stacked=True, ax=ax[2], color=[NEG_COLOR, POS_COLOR]); ax[2].set_title("Training class counts before / after resampling"); ax[2].tick_params(axis="x", rotation=15)
savefig("10_imbalance_study")

# %% code
winner = imb.sort_values("pr_auc", ascending=False).groupby("learner").head(1)[["learner", "strategy", "pr_auc"]]
print("Best strategy per learner by validation PR-AUC:\n", winner.to_string(index=False))
gain = (imb.pivot(index="strategy", columns="learner", values="recall_at_0_5").round(3))
print("\nRecall at the default 0.5 threshold:\n", gain.to_string())

# %% [markdown]
# **What the imbalance study tells us** (numbers above are computed, text below is the interpretation to check against them):
#
# * Without any treatment the models are *accurate but blind*: recall at threshold 0.5 is tiny because always predicting "no" is the cheapest way to be right 89 % of the time.
# * Class weights and under-sampling move the operating point toward the minority class and raise recall at 0.5 for both learners. SMOTE helped logistic regression but barely changed HistGradientBoosting's recall at 0.5.
# * The **threshold-free PR-AUC barely changes** between strategies, and the **best attainable F1 is almost identical (≈ 0.28) for every strategy** — they mainly shift the decision threshold; they add no information. Choosing the threshold on the validation set (done in §12) achieves the same effect with no data manipulation.
# * Class weights are free and fast; SMOTE is slowest and, because it interpolates one-hot columns, produces fractional "dummy" values that real patients never have.
# * **Decision for the rest of the notebook:** class weighting is treated as one more hyperparameter in each model's search space (`none` vs `balanced`), and the decision threshold is tuned afterwards on the validation set.

# %% [markdown]
# ## 9. Model selection (Part 2A) — eight classifiers from five families
#
# | # | Model | Family | Why it is here | Main knobs we will tune |
# |---|---|---|---|---|
# | 1 | **Logistic Regression** | linear | interpretable reference; shows how far a linear boundary goes | `C`, penalty (L1/L2), class weight |
# | 2 | **Decision Tree** | single tree | high variance → makes over-fitting and pruning visible | depth, leaf size, `ccp_alpha` |
# | 3 | **Random Forest** | bagging | strong, robust, little tuning needed (Breiman, 2001) | trees, depth, leaf size, `max_features` |
# | 4 | **Extra-Trees** | randomised bagging | even lower variance, faster (Geurts et al., 2006) | same as RF |
# | 5 | **HistGradientBoosting** | boosting (sklearn) | modern histogram boosting, native class weights | learning rate, iterations, leaves, L2 |
# | 6 | **XGBoost** | boosting | industry standard (Chen & Guestrin, 2016) | depth, learning rate, subsampling, `scale_pos_weight` |
# | 7 | **LightGBM** | boosting | leaf-wise growth, very fast (Ke et al., 2017) | leaves, learning rate, subsampling |
# | 8 | **MLP (neural net)** | neural network | non-linear function approximator, needs scaled inputs | hidden layers, `alpha`, learning rate |
#
# Different bias/variance profiles are deliberate: the comparison is only informative if the models disagree about *why* they work.

# %% lib
def make_models(n_jobs=2):
    """Eight classifiers with library-default hyper-parameters (only seeds / threads / iteration caps are set)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
        "Extra Trees": ExtraTreesClassifier(random_state=SEED, n_jobs=n_jobs),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(random_state=SEED, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss", verbosity=0),
        "LightGBM": LGBMClassifier(random_state=SEED, n_jobs=n_jobs, verbose=-1),
        "MLP (neural net)": MLPClassifier(random_state=SEED, max_iter=200),
    }

# %% [markdown]
# ## 10. Baseline models with default hyper-parameters (Part 2B)
# Every model is trained on the full training set inside the same preprocessing pipeline and scored on the **validation** set. We report threshold-dependent metrics at the default 0.5 *and* threshold-free metrics, plus fit time and the train-vs-validation gap (over-fitting indicator).

# %% code
baseline_pipes, baseline_val_p, base_rows = {}, {}, []
rs = np.random.RandomState(SEED); tr_probe = rs.choice(len(X_train), min(15000, len(X_train)), replace=False)
t_all = time.time()
for name, clf in make_models().items():
    t0 = time.time(); pipe = build_pipeline(clf).fit(X_train, y_train); fit_s = time.time() - t0
    t1 = time.time(); p_val = positive_proba(pipe, X_val); pred_s = time.time() - t1
    p_tr = positive_proba(pipe, X_train.iloc[tr_probe])
    m = evaluate(y_val, p_val, 0.5); thr_b, f1_b = best_f1_threshold(y_val, p_val)
    m.update(model=name, fit_seconds=fit_s, predict_seconds=pred_s, best_f1=f1_b, best_threshold=thr_b,
             train_pr_auc=average_precision_score(y_train.iloc[tr_probe], p_tr))
    m["overfit_gap"] = m["train_pr_auc"] - m["pr_auc"]
    base_rows.append(m); baseline_pipes[name] = pipe; baseline_val_p[name] = p_val
    print(f"{name:22s} acc {m['accuracy']:.3f} | prec {m['precision']:.3f} | rec {m['recall']:.3f} | F1 {m['f1']:.3f} | ROC {m['roc_auc']:.3f} | PR {m['pr_auc']:.3f} | gap {m['overfit_gap']:+.3f} | {fit_s:.1f}s")
baseline = pd.DataFrame(base_rows).set_index("model"); baseline.to_csv(OUT / "baseline_validation.csv")
print(f"\nAll 8 baselines trained in {(time.time()-t_all)/60:.1f} min")
show = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "best_f1", "overfit_gap", "fit_seconds"]
baseline[show].round(3).sort_values("pr_auc", ascending=False)

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
bm = baseline[["accuracy", "precision", "recall", "f1"]].reset_index().melt("model", var_name="metric", value_name="score")
sns.barplot(data=bm, y="model", x="score", hue="metric", ax=ax[0]); ax[0].set_title("Baselines @ threshold 0.5: accuracy hides low recall"); ax[0].legend(fontsize=8, loc="lower right")
b2 = baseline[["roc_auc", "pr_auc"]].sort_values("pr_auc").reset_index().melt("model", var_name="metric", value_name="score")
sns.barplot(data=b2, y="model", x="score", hue="metric", ax=ax[1]); ax[1].set_title("Threshold-free quality (validation)"); ax[1].axvline(y_val.mean(), color="k", ls=":", lw=1); ax[1].text(y_val.mean() + .005, -0.45, "PR-AUC of a random model", fontsize=7)
sc = ax[2].scatter(baseline["fit_seconds"], baseline["pr_auc"], s=120, c=baseline["overfit_gap"], cmap="coolwarm", edgecolor="k")
for k_, (n, r) in enumerate(baseline.iterrows()): ax[2].annotate(n, (r.fit_seconds, r.pr_auc), fontsize=8, xytext=(5, 5 if k_ % 2 == 0 else -12), textcoords="offset points")
ax[2].set_xscale("log"); ax[2].set_xlabel("fit time (s, log)"); ax[2].set_ylabel("validation PR-AUC"); ax[2].set_title("Cost vs quality (colour = train-val gap)"); plt.colorbar(sc, ax=ax[2], label="over-fit gap")
savefig("11_baseline_comparison")

# %% code
def verdict(r):
    notes = []
    if r.recall < 0.10: notes.append("misses almost every readmission at 0.5")
    if r.overfit_gap > 0.25: notes.append("severe over-fitting")
    elif r.overfit_gap > 0.10: notes.append("over-fits")
    elif r.overfit_gap < 0.03: notes.append("well generalised")
    if r.fit_seconds > 60: notes.append("slow to train")
    elif r.fit_seconds < 5: notes.append("very fast")
    return "; ".join(notes) or "balanced"
summary = baseline[["pr_auc", "roc_auc", "recall", "f1", "overfit_gap", "fit_seconds"]].copy()
summary["strengths / weaknesses (computed)"] = baseline.apply(verdict, axis=1)
summary.sort_values("pr_auc", ascending=False).round(3)

# %% [markdown]
# ### Baseline findings — the reference point for tuning
# * **Accuracy is ≈ 0.89 for six of the eight models** (the single tree and the MLP are lower only because they over-predict the minority class), so it is useless for selection; precision/recall/PR-AUC separate the models.
# * With default settings, no model reaches useful **recall at the 0.5 threshold** — they are tuned for accuracy, and "no readmission" is the safe answer.
# * A fully grown **Decision Tree** outputs only 0/1 "probabilities" (every leaf is pure), so its ranking metrics are close to random and its best-F1 threshold degenerates to *"flag every patient"* — a useful warning about reading default-tree numbers.
# * Unpruned **Decision Tree**, **Random Forest** and **Extra-Trees** memorise the training data (large train-vs-validation gap), the classic high-variance signature. The boosted models and logistic regression generalise better with defaults.
# * Boosting libraries (HistGB, LightGBM, XGBoost) are expected to lead on PR-AUC at low cost; the **MLP** is typically the slowest and not better on tabular data.
# * These numbers (and the table above) are what the tuned models must beat in §11.

# %% [markdown]
# ## 11. Hyper-parameter tuning (Part 2C)
#
# **Protocol**
#
# | Item | Choice | Reason |
# |---|---|---|
# | Search | `GridSearchCV` for the two small spaces (Logistic Regression, Decision Tree); `RandomizedSearchCV` for the six large ones (Bergstra & Bengio, 2012) | exhaustive search is wasteful in 6–8 dimensions |
# | Data | the **whole training set** (validation and test are never used); every winner is then **refitted on the whole training set** | no subsampling shortcut; search time is reported in the compute-cost analysis (in FAST test mode only a small subsample is used) |
# | CV | **3-fold `StratifiedGroupKFold`** grouped by patient | stratified (11 % positives in every fold) *and* no patient in two folds |
# | Preprocessing | inside the pipeline, refitted in every fold | no leakage into the folds |
# | Metrics tracked | PR-AUC (`average_precision`, **used to select**), ROC-AUC, F1 | F1 at 0.5 is not comparable across class-weighted and unweighted models, so it is only recorded; the threshold is tuned afterwards |
# | Candidates | the search samples configurations **and the library-default configuration is scored as one more candidate** with the same folds; the winner of the two is refitted | tuning can never end up worse than the defaults in CV |
# | Imbalance | `class_weight` / `scale_pos_weight` are part of the search space | follows the §8 decision |

# %% lib
def tuning_spaces():
    """Return {model name: (search kind, param space, n_iter)}. Parameter names use the pipeline prefix 'clf__'."""
    it = (lambda n: 2) if FAST else (lambda n: n)
    return {
        "Logistic Regression": ("grid", {"clf__C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"], "clf__class_weight": [None, "balanced"], "clf__solver": ["liblinear"]}, None),
        "Decision Tree": ("grid", {"clf__max_depth": [3, 5, 8, 12, 20], "clf__min_samples_leaf": [1, 20, 100, 300, 600], "clf__class_weight": [None, "balanced"], "clf__ccp_alpha": [0.0, 0.0001, 0.0005, 0.002, 0.005, 0.01]}, None),
        "Random Forest": ("random", {"clf__n_estimators": randint(100, 260), "clf__max_depth": [6, 10, 14, 20, 30], "clf__min_samples_leaf": randint(1, 40),
                                      "clf__max_features": ["sqrt", "log2", 0.3], "clf__class_weight": [None, "balanced_subsample"]}, it(28)),
        "Extra Trees": ("random", {"clf__n_estimators": randint(100, 300), "clf__max_depth": [8, 12, 18, None], "clf__min_samples_leaf": randint(1, 40),
                                    "clf__max_features": ["sqrt", "log2", 0.3], "clf__class_weight": [None, "balanced_subsample"]}, it(28)),
        "HistGradientBoosting": ("random", {"clf__learning_rate": loguniform(0.02, 0.3), "clf__max_iter": randint(100, 400), "clf__max_depth": [None, 3, 5, 8],
                                             "clf__max_leaf_nodes": randint(15, 64), "clf__l2_regularization": loguniform(1e-3, 10),
                                             "clf__min_samples_leaf": randint(20, 200), "clf__class_weight": [None, "balanced"]}, it(80)),
        "XGBoost": ("random", {"clf__n_estimators": randint(100, 400), "clf__learning_rate": loguniform(0.02, 0.3), "clf__max_depth": randint(3, 9),
                                "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 10),
                                "clf__reg_lambda": loguniform(1e-2, 10), "clf__scale_pos_weight": [1, 2, 3, 6, 10, 15]}, it(80)),
        "LightGBM": ("random", {"clf__n_estimators": randint(100, 400), "clf__learning_rate": loguniform(0.02, 0.3), "clf__num_leaves": randint(15, 100),
                                 "clf__min_child_samples": randint(10, 150), "clf__subsample": uniform(0.6, 0.4), "clf__subsample_freq": [1],
                                 "clf__colsample_bytree": uniform(0.5, 0.5), "clf__reg_lambda": loguniform(1e-2, 10), "clf__class_weight": [None, "balanced"]}, it(80)),
        "MLP (neural net)": ("random", {"clf__hidden_layer_sizes": [(64,), (128,), (64, 32)], "clf__alpha": loguniform(1e-5, 1e-1),
                                         "clf__learning_rate_init": loguniform(1e-4, 1e-2), "clf__batch_size": [128, 256], "clf__early_stopping": [True]}, it(20)),
    }

def grouped_subsample(n_rows, grp, seed=42):
    """Indices of ~n_rows rows made of WHOLE patients (keeps group structure intact)."""
    grp = np.asarray(grp); rs = np.random.RandomState(seed)
    uniq = rs.permutation(np.unique(grp)); size = pd.Series(grp).value_counts()
    chosen, tot = set(), 0
    for g in uniq:
        if tot >= n_rows: break
        chosen.add(g); tot += int(size[g])
    return np.flatnonzero(np.isin(grp, list(chosen)))

# %% code
# Part 2C: the hyper-parameter spaces and ranges, in one table
def _fmt(v):
    if hasattr(v, "dist"):
        a = v.args
        return f"{v.dist.name}({', '.join(str(round(float(x), 4)) for x in a)})"
    return str(list(v)) if isinstance(v, (list, tuple)) else str(v)
space_rows = []
for _m, (_kind, _sp, _it) in tuning_spaces().items():
    for _k, _v in _sp.items():
        space_rows.append(dict(model=_m, search=_kind if _kind == "grid" else f"random ({_it} draws)", parameter=_k.replace("clf__", ""), range=_fmt(_v)))
space_table = pd.DataFrame(space_rows); space_table.to_csv(OUT / "search_spaces.csv", index=False)
print("Notes: randint(a, b) = integer uniform on [a, b);  loguniform(a, b) = log-uniform;  uniform(loc, scale) = uniform on [loc, loc+scale]")
space_table

# %% code
TUNE_N = 3000 if FAST else len(X_train)          # the real run tunes on the WHOLE training set (patient-grouped CV folds)
tune_idx = grouped_subsample(TUNE_N, g_train, SEED)
X_tune, y_tune, g_tune = X_train.iloc[tune_idx], y_train.iloc[tune_idx], g_train[tune_idx]
print(f"Tuning data: {len(tune_idx):,} rows ({len(tune_idx)/len(X_train):.0%} of the training set), {len(set(g_tune)):,} patients, positive rate {y_tune.mean():.2%}")
assert set(g_tune) <= set(g_train)

SCORING = {"ap": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}
cv_strategy = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
searches, tune_seconds, default_cv, uses_default = {}, {}, {}, {}
spaces = tuning_spaces()
t_all = time.time()
for name, clf in make_models(n_jobs=1).items():
    kind, space, n_iter = spaces[name]
    pipe = build_pipeline(clf)
    common = dict(scoring=SCORING, refit="ap", cv=cv_strategy, n_jobs=2, error_score="raise", return_train_score=False)
    s = GridSearchCV(pipe, space, **common) if kind == "grid" else RandomizedSearchCV(pipe, space, n_iter=n_iter, random_state=SEED, **common)
    t0 = time.time(); s.fit(X_tune, y_tune, groups=g_tune); tune_seconds[name] = time.time() - t0
    searches[name] = s; n_cfg = len(s.cv_results_["params"])
    # the library-default configuration is one more candidate (it is a point of the search space): it is scored with the SAME folds and metric
    t1 = time.time(); dcv = cross_validate(build_pipeline(clone(clf)), X_tune, y_tune, groups=g_tune, cv=cv_strategy, scoring=SCORING, n_jobs=2)
    default_cv[name] = (float(np.mean(dcv["test_ap"])), float(np.std(dcv["test_ap"]))); uses_default[name] = default_cv[name][0] >= s.best_score_
    tune_seconds[name] += time.time() - t1
    print(f"{name:22s} {kind:6s} {n_cfg:3d} configs x 3 folds = {n_cfg*3:4d} fits | best searched CV PR-AUC {s.best_score_:.4f} | default CV PR-AUC {default_cv[name][0]:.4f} -> " + ("DEFAULT kept" if uses_default[name] else "searched config wins") + f" | {tune_seconds[name]:6.0f}s")
print(f"\nTotal tuning time: {(time.time()-t_all)/60:.1f} min")

# %% code
best_params = pd.DataFrame({n: ({"configuration": "library defaults (beat every searched configuration in CV)"} if uses_default[n] else {k.replace("clf__", ""): (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}) for n, s in searches.items()})
best_params.to_csv(OUT / "best_hyperparameters.csv")
pd.Series({n: ("library defaults" if uses_default[n] else json.dumps({k.replace("clf__", ""): (round(float(v), 5) if isinstance(v, (float, np.floating)) else (list(v) if isinstance(v, tuple) else v)) for k, v in s.best_params_.items()}, default=str))
           for n, s in searches.items()}, name="best hyper-parameters").to_frame()

# %% code
# Refit every winning configuration on the WHOLE training set, then score on validation
tuned_pipes, tuned_val_p, tuned_rows = {}, {}, []
t_all = time.time()
for name, s in searches.items():
    est = build_pipeline(clone(make_models(n_jobs=1)[name])) if uses_default[name] else clone(s.best_estimator_)   # winner of {default, searched configurations}
    if "clf__n_jobs" in est.get_params() and est.get_params().get("clf__solver") != "liblinear": est.set_params(clf__n_jobs=2)
    t0 = time.time(); est.fit(X_train, y_train); fit_s = time.time() - t0
    p_val = positive_proba(est, X_val); thr_b, f1_b = best_f1_threshold(y_val, p_val)
    m = evaluate(y_val, p_val, 0.5)
    m.update(model=name, fit_seconds=fit_s, search_seconds=tune_seconds[name], best_f1=f1_b, best_threshold=thr_b, cv_pr_auc=max(s.best_score_, default_cv[name][0]), chosen="defaults" if uses_default[name] else "searched")
    tuned_rows.append(m); tuned_pipes[name] = est; tuned_val_p[name] = p_val
    print(f"{name:22s} PR-AUC {m['pr_auc']:.4f} (CV {max(s.best_score_, default_cv[name][0]):.4f}, {m['chosen']}) | ROC {m['roc_auc']:.4f} | best-F1 {f1_b:.4f} @thr {thr_b:.3f} | refit {fit_s:.1f}s")
tuned = pd.DataFrame(tuned_rows).set_index("model"); tuned.to_csv(OUT / "tuned_validation.csv")
print(f"\nRefits done in {(time.time()-t_all)/60:.1f} min")

# %% code
cmp = pd.DataFrame({
    "baseline PR-AUC": baseline["pr_auc"], "tuned PR-AUC": tuned["pr_auc"], "Δ PR-AUC": tuned["pr_auc"] - baseline["pr_auc"],
    "baseline ROC-AUC": baseline["roc_auc"], "tuned ROC-AUC": tuned["roc_auc"],
    "baseline best-F1": baseline["best_f1"], "tuned best-F1": tuned["best_f1"], "Δ best-F1": tuned["best_f1"] - baseline["best_f1"],
    "baseline recall@0.5": baseline["recall"], "tuned recall@0.5": tuned["recall"],
    "baseline fit s": baseline["fit_seconds"], "tuned fit s": tuned["fit_seconds"], "search s": tuned["search_seconds"]})
cmp.to_csv(OUT / "baseline_vs_tuned_validation.csv")
cmp.round(4).sort_values("tuned PR-AUC", ascending=False)

# %% [markdown]
# ### 11b. Resampling applied to the tuned models (Part 1B, imbalance)
# §8 compared resampling on two default learners. Here the same two techniques — **random under-sampling** and **SMOTE** (both to a 1:2 minority:majority ratio) — are applied to the **tuned** configurations of the three best models and compared with the class-weight / threshold approach used so far.
# Class weights are switched off in the resampled variants so that the imbalance is not corrected twice. Resampling happens inside an `imblearn` pipeline, so only the training data are resampled; validation data are never touched. The test set is not used here.

# %% code
Z_tr = pre_demo.transform(X_train)
n_neg, n_pos = np.bincount(y_train)
us_ds, us_y = RandomUnderSampler(sampling_strategy=0.5, random_state=SEED).fit_resample(Z_tr, y_train)
sm_ds, sm_y = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED).fit_resample(Z_tr, y_train)
counts_tbl = pd.DataFrame({"not readmitted": [n_neg, int((us_y == 0).sum()), int((sm_y == 0).sum())],
                           "readmitted": [n_pos, int((us_y == 1).sum()), int((sm_y == 1).sum())]},
                          index=["original training set", "after under-sampling 1:2", "after SMOTE 1:2"])
counts_tbl["positive share"] = (counts_tbl["readmitted"] / counts_tbl.sum(axis=1)).round(3)
counts_tbl

# %% code
def neutral_clf(clf):
    """Copy of a classifier with its own class-imbalance weighting switched off."""
    c = clone(clf); p = c.get_params()
    if "class_weight" in p: c.set_params(class_weight=None)
    if "scale_pos_weight" in p: c.set_params(scale_pos_weight=1)
    return c

rs_rows, rs_pipes = [], {}
for name in tuned["pr_auc"].sort_values(ascending=False).index[:3]:
    base_clf = tuned_pipes[name].named_steps["clf"]
    thr0, f10 = best_f1_threshold(y_val, tuned_val_p[name]); m0 = evaluate(y_val, tuned_val_p[name], thr0)
    rs_rows.append(dict(model=name, strategy="class weights / threshold (as tuned)", pr_auc=m0["pr_auc"], roc_auc=m0["roc_auc"], best_f1=f10, recall_at_best_f1=m0["recall"], fit_seconds=tuned.loc[name, "fit_seconds"]))
    for sname, sampler in [("+ under-sampling 1:2", RandomUnderSampler(sampling_strategy=0.5, random_state=SEED)), ("+ SMOTE 1:2", SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED))]:
        t0 = time.time(); pipe = build_pipeline(neutral_clf(base_clf), sampler).fit(X_train, y_train); fs = time.time() - t0
        p = positive_proba(pipe, X_val); thr, f1b = best_f1_threshold(y_val, p); m = evaluate(y_val, p, thr); rs_pipes[(name, sname)] = (pipe, p, fs)
        rs_rows.append(dict(model=name, strategy=sname, pr_auc=m["pr_auc"], roc_auc=m["roc_auc"], best_f1=f1b, recall_at_best_f1=m["recall"], fit_seconds=fs))
        print(f"{name:22s} {sname:22s} PR-AUC {m['pr_auc']:.4f} | best-F1 {f1b:.4f} | {fs:.0f}s")
rs = pd.DataFrame(rs_rows); rs.to_csv(OUT / "resampling_on_tuned.csv", index=False)
# the best resampled variant (by validation PR-AUC) joins the main model comparison in sections 12-13 as an extra candidate
_rs_key = max(rs_pipes, key=lambda k: average_precision_score(y_val, rs_pipes[k][1]))
rs_base, rs_strategy = _rs_key; rs_name = f"{rs_base} {rs_strategy}"; rs_pipe, rs_val_p, rs_fit_s = rs_pipes[_rs_key]
print(f"Best resampled variant: {rs_name} (it is carried into the main comparison in sections 12-13)")

fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
for a_, metric, title in zip(ax, ["pr_auc", "best_f1"], ["PR-AUC (validation)", "Best attainable F1 (validation)"]):
    sns.barplot(data=rs, x="model", y=metric, hue="strategy", ax=a_, palette=["#9aa7b0", "#6c8ea4", POS_COLOR]); a_.set_title(title); a_.set_xlabel("")
    a_.set_ylim(max(0, rs[metric].min() - 0.03), rs[metric].max() + 0.015); a_.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.suptitle("Imbalance handling on the tuned models: class weights vs resampling", fontweight="bold"); fig.tight_layout(); savefig("12c_resampling_on_tuned")

piv = rs.pivot(index="model", columns="strategy", values="best_f1"); base_col = "class weights / threshold (as tuned)"
spread = float((piv.max(axis=1) - piv.min(axis=1)).max()); best_rs = float((piv.drop(columns=base_col).max(axis=1) - piv[base_col]).max())
print(f"\nLargest best-F1 difference between strategies for any model: {spread:.4f}")
print("DECISION: " + ("resampling brings no meaningful gain over class weights + a tuned threshold (best-F1 differences < 0.01), so the main pipeline keeps class weights as a tunable hyper-parameter and the threshold tuned on validation; resampling is reported here as evidence."
                       if best_rs < 0.01 else "resampling beats class weights for at least one model by >= 0.01 best-F1; see the table and consider it for deployment."))
rs.round(4)

# %% code
# Search-strategy experiment on ONE model: exhaustive Grid vs Randomized over the SAME Decision-Tree space
kind, space, _ = spaces["Decision Tree"]
n_grid = len(searches["Decision Tree"].cv_results_["params"])
rand_dt = RandomizedSearchCV(build_pipeline(DecisionTreeClassifier(random_state=SEED)), space, n_iter=max(2, n_grid // 4), random_state=SEED,
                             scoring=SCORING, refit="ap", cv=cv_strategy, n_jobs=2)
t0 = time.time(); rand_dt.fit(X_tune, y_tune, groups=g_tune); t_rand = time.time() - t0
search_cmp = pd.DataFrame([
    dict(search="GridSearchCV (all combinations)", configs=n_grid, best_cv_pr_auc=searches["Decision Tree"].best_score_, seconds=tune_seconds["Decision Tree"]),
    dict(search="RandomizedSearchCV (25 % of the grid)", configs=len(rand_dt.cv_results_["params"]), best_cv_pr_auc=rand_dt.best_score_, seconds=t_rand)])
search_cmp["share_of_grid_best"] = search_cmp.best_cv_pr_auc / search_cmp.best_cv_pr_auc.iloc[0]
search_cmp.round(4)

# %% code
# Diminishing returns: running-best CV score as more configurations are evaluated
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
for name, s in searches.items():
    sc = np.asarray(s.cv_results_["mean_test_ap"]); ax[0].plot(np.arange(1, len(sc) + 1), np.maximum.accumulate(sc), marker="o", ms=3, label=name)
ax[0].set_xlabel("configurations evaluated"); ax[0].set_ylabel("best CV PR-AUC so far"); ax[0].set_title("Diminishing returns of hyper-parameter search"); ax[0].legend(fontsize=7, ncol=2)
data = pd.concat([pd.DataFrame({"model": n, "cv_pr_auc": s.cv_results_["mean_test_ap"]}) for n, s in searches.items()])
sns.stripplot(data=data, y="model", x="cv_pr_auc", ax=ax[1], size=4, alpha=.7, color="#6c8ea4")
sns.boxplot(data=data, y="model", x="cv_pr_auc", ax=ax[1], whis=(0, 100), fill=False, color="k", width=.5, linewidth=.8)
ax[1].set_title("Spread of CV PR-AUC over all tried configurations\n(wide spread = the model is sensitive to tuning)")
savefig("12_search_diagnostics")


# %% code
# Part 3: bar charts comparing DIFFERENT PARAMETER CONFIGURATIONS (top 8 per model, mean +- std over the 3 CV folds)
top_rows = []
fig, axes = plt.subplots(2, 4, figsize=(22, 8.5)); axes = axes.ravel()
for ax_, (name, s) in zip(axes, searches.items()):
    r = pd.DataFrame(s.cv_results_); r["config"] = r["params"].apply(lambda d: ", ".join(f"{k.replace('clf__','')}={(round(v,3) if isinstance(v,float) else v)}" for k, v in d.items()))
    r = r.sort_values("mean_test_ap", ascending=False).head(8).reset_index(drop=True)
    r = pd.concat([r, pd.DataFrame([{"config": "library defaults", "mean_test_ap": default_cv[name][0], "std_test_ap": default_cv[name][1], "mean_test_roc_auc": np.nan, "mean_test_f1": np.nan, "mean_fit_time": np.nan}])], ignore_index=True)   # (concat, not .loc: avoids a pandas 3 dtype warning)
    top_rows.append(r.assign(model=name)[["model", "config", "mean_test_ap", "std_test_ap", "mean_test_roc_auc", "mean_test_f1", "mean_fit_time"]])
    ax_.barh([f"#{i+1}" for i in range(len(r) - 1)][::-1] + ["default"], list(r["mean_test_ap"][:-1][::-1]) + [r["mean_test_ap"].iloc[-1]], xerr=list(r["std_test_ap"][:-1][::-1]) + [r["std_test_ap"].iloc[-1]], color=[POS_COLOR] * (len(r) - 1) + ["#9aa7b0"], alpha=.85, capsize=3)
    lo = max(0, (r["mean_test_ap"] - r["std_test_ap"]).min() - 0.01); ax_.set_xlim(lo, r["mean_test_ap"].max() + r["std_test_ap"].max() + 0.01)
    ax_.set_title(f"{name}\n(top 8 of {len(s.cv_results_['params'])} configurations + defaults)", fontsize=10); ax_.set_xlabel("CV PR-AUC")
for ax_ in axes[len(searches):]: ax_.axis("off")
fig.suptitle("Different hyper-parameter configurations compared (3-fold grouped CV; #1 = best searched, grey = library defaults)", fontweight="bold")
fig.tight_layout(); savefig("12b_top_configurations")
top_configs = pd.concat(top_rows); top_configs.to_csv(OUT / "top_configurations.csv", index=False)
top_configs.groupby("model", sort=False).head(3).round(4)


# %% [markdown]
# ### 11a. Does tuning help *every* model? Evidence on the tuning criterion (CV PR-AUC)
# The validation-set comparison in §10 is a single noisy draw of ~20 k patients. The hyper-parameter search itself uses 3-fold patient-grouped CV on the **whole training set** (~60 k rows), which is the more precise measurement of "tuned vs default". The table below compares, for **all 8 models including the final one (LightGBM)**, the library-default configuration with the best searched configuration, scored on identical folds and metric.

# %% code
_rows = []
for _m, _g in top_configs.groupby("model", sort=False):
    _d = _g[_g["config"] == "library defaults"].iloc[0]
    _b = _g[_g["config"] != "library defaults"].sort_values("mean_test_ap", ascending=False).iloc[0]
    _rows.append({"model": _m, "default CV PR-AUC": _d.mean_test_ap, "best searched CV PR-AUC": _b.mean_test_ap,
                  "gain": _b.mean_test_ap - _d.mean_test_ap, "gain (%)": 100 * (_b.mean_test_ap / _d.mean_test_ap - 1),
                  "fold-SD of best": _b.std_test_ap, "searched beats default": bool(_b.mean_test_ap > _d.mean_test_ap)})
cv_tuning_gain = pd.DataFrame(_rows).set_index("model")
cv_tuning_gain.to_csv(OUT / "cv_default_vs_tuned.csv")
print(f"Tuning beat the library defaults on the CV criterion for {int(cv_tuning_gain['searched beats default'].sum())} of {len(cv_tuning_gain)} models "
      f"(mean gain {cv_tuning_gain['gain'].mean():+.4f} PR-AUC; LightGBM {cv_tuning_gain.loc['LightGBM','gain']:+.4f}).")
print("Note: the best-of-N searched score is optimistically biased (winner's curse); the validation/test comparisons in sections 10 and 13 are the unbiased view.")
cv_tuning_gain.round(4)

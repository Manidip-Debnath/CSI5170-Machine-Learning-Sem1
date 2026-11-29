"""Experiments 18, 20 and 22."""
import ast
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler

import experiments as ex

warnings.filterwarnings("ignore")
NOTEBOOK = ex.ROOT / "submission/CSI5170_HW1_Manidip_Debnath.ipynb"
CUTOFFS = (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01)


def submitted_scratch():
    """The from-scratch logistic regression, loaded from the submitted notebook itself."""
    wanted = {"sigmoid", "objective", "gradient", "hessian", "LogisticRegressionScratch"}
    nodes = []
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class LogisticRegressionScratch" in source:
            nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) in wanted]
    scope = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), scope)
    return scope


def pick_cutoff(y, p, max_error_rate):
    """The cut-off that decides most cases while the error rate among decided cases stays within the limit."""
    for t in CUTOFFS:
        r = ex.abstain(y, p, t)
        decided = round(r["coverage"] * len(y))
        if decided and r["errors"] / decided <= max_error_rate:
            return t
    return CUTOFFS[-1]


def nested_choices(X, y):
    """18: choose thresholds inside each training fold, score them on the held-out fold."""
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=ex.SEED)
    inner = StratifiedKFold(10, shuffle=True, random_state=ex.SEED)
    thresholds, deferrals = [], []
    for i, (tr, te) in enumerate(outer.split(X, y)):
        Xtr, ytr, yte = X.iloc[tr], np.asarray(y.iloc[tr]), np.asarray(y.iloc[te])
        oof = cross_val_predict(ex.lr(), Xtr, ytr, cv=inner, method="predict_proba")[:, 1]
        p = ex.lr().fit(Xtr, ytr).predict_proba(X.iloc[te])[:, 1]
        for target in ("default 0.5", 0.95, 0.98, 0.99, 1.0):
            t = 0.5 if target == "default 0.5" else ex.recall_threshold(ytr, oof, target)
            m = ex.metrics(yte, p, t)
            thresholds.append({"repeat": i // 5, "target": str(target), "threshold": t, "false_neg": m["false_neg"],
                               "false_pos": m["false_pos"], "malignant": int(yte.sum()), "n": len(yte)})
        for limit in (0.02, 0.01, 0.005, 0.0):
            t = pick_cutoff(ytr, oof, limit)
            r = ex.abstain(yte, p, t)
            deferrals.append({"repeat": i // 5, "limit": limit, "cutoff": t, "errors": r["errors"],
                              "deferred": r["deferred"], "n": len(yte)})
    # one row per repeat: every patient is held out exactly once in each
    thr = pd.DataFrame(thresholds).groupby(["target", "repeat"], sort=False).agg(
        threshold=("threshold", "mean"), false_neg=("false_neg", "sum"), false_pos=("false_pos", "sum"),
        malignant=("malignant", "sum"), n=("n", "sum")).reset_index()
    thr["recall"] = 1 - thr.false_neg / thr.malignant
    dfr = pd.DataFrame(deferrals).groupby(["limit", "repeat"], sort=False).agg(
        cutoff=("cutoff", "mean"), errors=("errors", "sum"), deferred=("deferred", "sum"), n=("n", "sum")).reset_index()
    dfr["error_rate"] = dfr.errors / (dfr.n - dfr.deferred)
    dfr["deferred_share"] = dfr.deferred / dfr.n
    return thr, dfr


def explanation_stability(Xtr, ytr, Xte, reps=500):
    """20: do the explained cases keep the same reasons when the model is refit on resampled training data?"""
    shown = pd.read_csv(ex.ROOT / "results/11_explanations.csv")
    rng = np.random.default_rng(ex.SEED)
    ytr = np.asarray(ytr)
    classes = [np.flatnonzero(ytr == c) for c in (0, 1)]
    contrib, probs = [], []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(c, len(c)) for c in classes])
        model = ex.lr().fit(Xtr.iloc[idx], ytr[idx])
        cases = Xte.loc[shown.row.unique()]
        contrib.append(model[0].transform(cases) * model[-1].coef_[0])
        probs.append(model.predict_proba(cases)[:, 1])
    contrib, probs = np.array(contrib), np.array(probs)
    top = np.argsort(-np.abs(contrib), axis=2)[:, :, :6]
    rows = []
    for k, row in enumerate(shown.row.unique()):
        for r in shown[shown.row == row].itertuples():
            j = list(Xtr.columns).index(r.feature)
            rows.append({"case": r.case, "row": row, "feature": r.feature, "contribution": r.contribution,
                         "same_sign": float((np.sign(contrib[:, k, j]) == np.sign(r.contribution)).mean()),
                         "still_top6": float((top[:, k] == j).any(axis=1).mean()),
                         "p_low": float(np.quantile(probs[:, k], 0.05)), "p_high": float(np.quantile(probs[:, k], 0.95)),
                         "share_called_malignant": float((probs[:, k] > 0.5).mean())})
    return rows


def training_curves(Xtr, ytr, max_iter=20000, gap=1e-4):
    """22: gradient descent from the submission, across learning rates, with and without scaling."""
    s = submitted_scratch()
    y = np.asarray(ytr, dtype=float)
    data = {"standardized": StandardScaler().fit_transform(Xtr), "raw": Xtr.to_numpy()}
    rows, curves = [], []
    for scaling, X in data.items():
        best = s["LogisticRegressionScratch"](C=0.1, solver="newton", max_iter=200).fit(X, y)
        optimum = s["objective"](best.theta_, np.c_[np.ones(len(y)), X], y, best.lam_)
        for lr in (1e-7, 1e-6, 1e-5, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0):
            with np.errstate(all="ignore"):
                m = s["LogisticRegressionScratch"](C=0.1, solver="gd", lr=lr, max_iter=max_iter, tol=1e-9).fit(X, y)
            h = np.asarray(m.history_) - optimum
            hit = np.flatnonzero(h <= gap)
            rows.append({"scaling": scaling, "learning_rate": lr, "iterations_to_gap": int(hit[0]) if len(hit) else None,
                         "final_gap": float(h[-1]), "loss_increased": bool((np.diff(m.history_) > 1e-12).any()),
                         "train_accuracy": float((m.predict(X) == y).mean())})
            keep = np.unique(np.geomspace(1, len(h), 150).astype(int)) - 1
            curves += [{"scaling": scaling, "learning_rate": lr, "iteration": int(i + 1), "gap": float(h[i])} for i in keep]
    return rows, curves


def main():
    X, y = ex.load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=ex.SEED)
    thr, dfr = nested_choices(X, y)
    thr.to_csv(ex.ROOT / "results/18_nested_threshold.csv", index=False)
    dfr.to_csv(ex.ROOT / "results/18_nested_deferral.csv", index=False)
    ex.save("20_explanation_stability", explanation_stability(Xtr, ytr, Xte))
    rows, curves = training_curves(Xtr, ytr)
    ex.save("22_learning_rates", rows)
    ex.save("22_curves", curves)


if __name__ == "__main__":
    main()

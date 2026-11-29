"""HW1 extensions: 17 experiments on Logistic Regression vs Decision Tree (Wisconsin Diagnostic data).

Usage: python src/experiments.py
Baseline settings match the HW1 submission. Everything is coursework; nothing here is a clinical tool.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 42
NAMES = ["Logistic Regression", "Decision Tree"]


def load():
    bc = load_breast_cancer(as_frame=True)
    return bc.data, (bc.target == 0).astype(int)  # malignant = 1


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def tree(seed=SEED):
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=16, random_state=seed)


def models():
    return {NAMES[0]: lr(), NAMES[1]: tree()}


def metrics(y, p, threshold=0.5):
    pred = (p > threshold).astype(int) if threshold == 0.5 else (p >= threshold).astype(int)
    y = np.asarray(y)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, p),
            "false_neg": int(((y == 1) & (pred == 0)).sum()), "false_pos": int(((y == 0) & (pred == 1)).sum())}


def prob_quality(y, p, bins=10):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    which = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any())
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]), "ece": float(ece)}


def recall_threshold(y, p, target):
    """Highest threshold whose recall on (y, p) is at least target."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    return float(pos[int(np.ceil(target * len(pos) - 1e-9)) - 1])


def abstain(y, p, t):
    """Decide only when p <= t or p >= 1 - t; t = 0.5 means always decide."""
    y, p = np.asarray(y), np.asarray(p)
    decided = (p <= t) | (p >= 1 - t) if t < 0.5 else np.ones(len(p), bool)
    pred = (p > 0.5).astype(int)
    return {"t": t, "coverage": float(decided.mean()), "errors": int((pred[decided] != y[decided]).sum()),
            "missed_cancers": int(((y == 1) & (pred == 0) & decided).sum()), "deferred": int((~decided).sum())}


def conformal_sets(p_cal, y_cal, p_test, alpha):
    """Class-conditional split conformal. Returns an (n, 2) boolean array: is class 0 / class 1 in the set."""
    p_cal, y_cal, p_test = np.asarray(p_cal), np.asarray(y_cal), np.asarray(p_test)
    sets = np.zeros((len(p_test), 2), bool)
    for c in (0, 1):
        scores = np.sort(1 - (p_cal if c == 1 else 1 - p_cal)[y_cal == c])
        k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
        q = scores[k - 1] if k <= len(scores) else np.inf
        sets[:, c] = 1 - (p_test if c == 1 else 1 - p_test) <= q
    return sets


def net_benefit(y, p, t):
    y, treat = np.asarray(y), np.asarray(p) >= t
    return float(((treat & (y == 1)).sum() - (treat & (y == 0)).sum() * t / (1 - t)) / len(y))


def counterfactual(coef, z, zmin, zmax):
    """Smallest single-feature change (in SDs) that moves a linear score to zero, staying in the training range."""
    coef, score, x = coef[0], float(coef[0] @ z + coef[1]), np.asarray(z)
    best = (None, np.inf)
    for j in np.flatnonzero(coef):
        delta = -score / coef[j]
        if zmin[j] - 1e-9 <= x[j] + delta <= zmax[j] + 1e-9 and abs(delta) < abs(best[1]):
            best = (int(j), float(delta))
    return best


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print("done", name, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    fitted = {n: m.fit(Xtr, ytr) for n, m in models().items()}
    P = {n: m.predict_proba(Xte)[:, 1] for n, m in fitted.items()}
    save("baseline", [{"model": n, **metrics(yte, p)} for n, p in P.items()])
    pd.DataFrame({"label": yte.to_numpy(), **P}).to_csv(OUT / "test_scores.csv", index=False)
    info = {"n": len(y), "malignant": int(y.sum()), "n_train": len(ytr), "n_test": len(yte), "test_malignant": int(yte.sum())}

    # 1 + 5: repeated nested cross-validation over six families
    def scaled(est):
        return make_pipeline(StandardScaler(), est)
    families = {
        NAMES[0]: (scaled(LogisticRegression(max_iter=5000)), {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        NAMES[1]: (DecisionTreeClassifier(random_state=SEED), {"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [1, 4, 16]}),
        "SVM (RBF)": (scaled(SVC()), {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]}),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=SEED), {"max_features": ["sqrt", 0.3]}),
        "k-NN": (scaled(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [3, 7, 15]}),
        "Naive Bayes": (GaussianNB(), {}),
    }
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    rows = []
    for name, (est, grid) in families.items():
        search = GridSearchCV(est, grid, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        s = cross_validate(search, X, y, cv=outer, scoring=["roc_auc", "accuracy", "recall"], n_jobs=-1)
        rows += [{"model": name, "fold": i, "auc": s["test_roc_auc"][i], "accuracy": s["test_accuracy"][i],
                  "recall": s["test_recall"][i]} for i in range(50)]
    save("01_nested_cv", rows)

    # 2: recall-first threshold chosen on out-of-fold training probabilities
    cv10 = StratifiedKFold(10, shuffle=True, random_state=SEED)
    oof = {n: cross_val_predict(m, Xtr, ytr, cv=cv10, method="predict_proba")[:, 1] for n, m in models().items()}
    rows = []
    for n in NAMES:
        for target in (None, 0.95, 0.98, 0.99, 1.0):
            t = 0.5 if target is None else recall_threshold(ytr, oof[n], target)
            rows.append({"model": n, "target_recall": "default 0.5" if target is None else f"{target:.2f}", "threshold": t,
                         **metrics(yte, P[n], t)})
    save("02_recall_threshold", rows)

    # 3: few features, selected inside each fold
    rows = []
    cv55 = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    for k in (1, 2, 3, 5, 8, 10, 15, 20, 30):
        m = make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        s = cross_validate(m, Xtr, ytr, cv=cv55, scoring=["roc_auc", "accuracy"])
        rows.append({"k": k, "cv_auc": s["test_roc_auc"].mean(), "cv_accuracy": s["test_accuracy"].mean(),
                     **{f"test_{a}": b for a, b in metrics(yte, m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]).items()}})
    save("03_few_features", rows)

    # 4: calibration over 50 splits
    rows = []
    for i, (a, b) in enumerate(StratifiedShuffleSplit(50, test_size=0.2, random_state=SEED).split(X, y)):
        for n, m in models().items():
            for method in ("none", "sigmoid", "isotonic"):
                est = m if method == "none" else CalibratedClassifierCV(m, method=method, cv=5)
                p = est.fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
                rows.append({"split": i, "model": n, "method": method, **prob_quality(y.iloc[b], p)})
    save("04_calibration", rows)

    # 6: split lottery
    rows = []
    for i, (a, b) in enumerate(StratifiedShuffleSplit(200, test_size=0.2, random_state=SEED).split(X, y)):
        for n, m in models().items():
            rows.append({"split": i, "model": n, **metrics(y.iloc[b], m.fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1])})
    save("06_split_lottery", rows)

    # 7 + 8: smaller training sets and noisy labels, 50 splits each
    size_rows, noise_rows = [], []
    rng = np.random.default_rng(SEED)
    for i, (a, b) in enumerate(StratifiedShuffleSplit(50, test_size=0.2, random_state=SEED).split(X, y)):
        for size in (30, 50, 100, 200, 300, len(a)):
            sub = a if size == len(a) else train_test_split(a, train_size=size, stratify=y.iloc[a], random_state=i)[0]
            for n, m in models().items():
                r = metrics(y.iloc[b], m.fit(X.iloc[sub], y.iloc[sub]).predict_proba(X.iloc[b])[:, 1])
                size_rows.append({"split": i, "size": size, "model": n, **r})
        for noise in (0, 0.05, 0.1, 0.2, 0.3):
            noisy = y.iloc[a].to_numpy().copy()
            flip = rng.choice(len(noisy), int(round(noise * len(noisy))), replace=False)
            noisy[flip] = 1 - noisy[flip]
            for n, m in models().items():
                r = metrics(y.iloc[b], m.fit(X.iloc[a], noisy).predict_proba(X.iloc[b])[:, 1])
                noise_rows.append({"split": i, "noise": noise, "model": n, **r})
    save("07_training_size", size_rows)
    save("08_label_noise", noise_rows)

    # 9: measurement noise on the test set only
    rows, std = [], Xtr.std().to_numpy()
    for level in (0, 0.05, 0.1, 0.25, 0.5):
        for rep in range(100):
            noisy = (Xte + rng.normal(0, 1, Xte.shape) * std * level).clip(lower=0)
            for n, m in fitted.items():
                rows.append({"level": level, "rep": rep, "model": n, **metrics(yte, m.predict_proba(noisy)[:, 1])})
    save("09_measurement_noise", rows)

    # 10: tree stability under bootstrap resampling
    rows = []
    for rep in range(500):
        idx = rng.integers(0, len(ytr), len(ytr))
        t = tree().fit(Xtr.iloc[idx], ytr.iloc[idx]).tree_
        used = sorted({X.columns[f] for f in t.feature if f >= 0})
        rows.append({"rep": rep, "root": X.columns[t.feature[0]], "features": ";".join(used)})
    save("10_tree_stability", rows)

    # 11, 12, 13: explanations, errors, counterfactuals for the linear model
    scaler, clf = (s for _, s in fitted[NAMES[0]].steps)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    coef = (clf.coef_[0], float(clf.intercept_[0]))
    contrib = Zte * coef[0]
    p = P[NAMES[0]]
    picks = {"most confident malignant": int(np.argmax(p)), "most confident benign": int(np.argmin(p)),
             "closest to the boundary": int(np.argmin(np.abs(p - 0.5)))}
    rows = []
    for label, i in picks.items():
        for j in np.argsort(-np.abs(contrib[i]))[:6]:
            rows.append({"case": label, "row": int(Xte.index[i]), "probability": p[i], "truth": int(yte.iloc[i]),
                         "feature": X.columns[j], "contribution": contrib[i, j], "z": Zte[i, j]})
    save("11_explanations", rows)
    rows = []
    for n in NAMES:
        for i in np.flatnonzero((P[n] > 0.5).astype(int) != yte.to_numpy()):
            top = np.argsort(-np.abs(Zte[i]))[:3]
            rows.append({"model": n, "row": int(Xte.index[i]), "truth": "malignant" if yte.iloc[i] else "benign",
                         "probability": P[n][i], "worst radius": Xte.iloc[i]["worst radius"],
                         "worst concave points": Xte.iloc[i]["worst concave points"],
                         "most unusual features": "; ".join(f"{X.columns[j]} ({Zte[i, j]:+.1f} SD)" for j in top)})
    save("12_errors", rows)
    rows = []
    for i in range(len(yte)):
        j, delta = counterfactual(coef, Zte[i], Ztr.min(0), Ztr.max(0))
        rows.append({"row": int(Xte.index[i]), "probability": p[i], "feature": X.columns[j] if j is not None else "none",
                     "change_sd": delta if j is not None else np.nan,
                     "change_units": delta * scaler.scale_[j] if j is not None else np.nan})
    save("13_counterfactuals", rows)

    # 14: "not sure" option
    rows = []
    for t in (0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02):
        rows += [{"data": "train (out-of-fold)", **abstain(ytr, oof[NAMES[0]], t)}, {"data": "test", **abstain(yte, p, t)}]
    save("14_not_sure", rows)

    # 15: conformal prediction over 200 splits (60% fit, 20% calibrate, 20% test)
    rows = []
    for i, (a, b) in enumerate(StratifiedShuffleSplit(200, test_size=0.2, random_state=SEED).split(X, y)):
        fit_i, cal_i = train_test_split(a, test_size=0.25, stratify=y.iloc[a], random_state=i)
        m = lr().fit(X.iloc[fit_i], y.iloc[fit_i])
        p_cal, p_new = m.predict_proba(X.iloc[cal_i])[:, 1], m.predict_proba(X.iloc[b])[:, 1]
        truth = y.iloc[b].to_numpy()
        for alpha in (0.1, 0.05, 0.02):
            s = conformal_sets(p_cal, y.iloc[cal_i], p_new, alpha)
            hit = s[np.arange(len(truth)), truth]
            size = s.sum(1)
            rows.append({"split": i, "alpha": alpha, "coverage_malignant": hit[truth == 1].mean(), "coverage_benign": hit[truth == 0].mean(),
                         "single": (size == 1).mean(), "both": (size == 2).mean(), "empty": (size == 0).mean()})
    save("15_conformal", rows)

    # 16: decision curves
    rows = []
    for t in np.round(np.arange(0.01, 0.61, 0.01), 2):
        rows.append({"threshold": t, **{n: net_benefit(yte, P[n], t) for n in NAMES},
                     "treat all": net_benefit(yte, np.ones(len(yte)), t), "treat none": 0.0})
    save("16_decision_curve", rows)

    # 17: small model for the demo page
    top = list(X.columns[np.argsort(-f_classif(Xtr, ytr)[0])[:6]])
    small = lr().fit(Xtr[top], ytr)
    sc, cl = (s for _, s in small.steps)
    info["demo"] = {"features": top, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": cl.coef_[0].tolist(),
                    "intercept": float(cl.intercept_[0]), "min": Xtr[top].min().tolist(), "max": Xtr[top].max().tolist(),
                    "median": Xtr[top].median().tolist(), "test": metrics(yte, small.predict_proba(Xte[top])[:, 1])}
    (OUT / "summary.json").write_text(json.dumps(info, indent=1))
    print("done all")


if __name__ == "__main__":
    main()

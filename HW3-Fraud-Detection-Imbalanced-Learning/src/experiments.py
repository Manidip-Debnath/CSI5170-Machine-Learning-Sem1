"""HW3 extensions: reproduction, time-ordered split, repeated splits, alert budgets.

Usage: python src/experiments.py path/to/creditcard.csv
Model settings match the original HW3 submission. Finished runs are cached in results/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED, TEST_SIZE, N_TREES = 42, 0.25, 100
SCALE_COLS = ["Time", "Amount", "LogAmount", "Hour"]
BUDGETS = [50, 100, 200, 500]
MODELS = ["LogReg", "SMOTE + LogReg", "Random Forest"]


def load(path):
    d = pd.read_csv(path)
    return d.assign(LogAmount=np.log1p(d["Amount"]), Hour=((d["Time"] // 3600) % 24).astype(float))


def make_model(name, seed=SEED):
    prep = ColumnTransformer([("scale", RobustScaler(), SCALE_COLS)], remainder="passthrough",
                             verbose_feature_names_out=False)
    prep.set_output(transform="pandas")
    steps = [("prep", prep)]
    if name == "SMOTE + LogReg":
        steps.append(("smote", SMOTE(random_state=seed)))
    if name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=seed)
    else:
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    return Pipeline(steps + [("clf", clf)])


def random_split(d, seed):
    return train_test_split(d, test_size=TEST_SIZE, stratify=d["Class"], random_state=seed)


def time_split(d, test_size=TEST_SIZE):
    """Earliest rows train, latest rows test. Rows sharing the boundary time go to test."""
    d = d.sort_values("Time", kind="stable")
    cut = d["Time"].iloc[int(round(len(d) * (1 - test_size)))]
    return d[d["Time"] < cut], d[d["Time"] >= cut]


def alert_budget(y, score, amount, k):
    """Review only the k highest-scored transactions."""
    y, score, amount = map(np.asarray, (y, score, amount))
    top = np.argsort(-score, kind="stable")[:k]
    hits = y[top].sum()
    total_amount = amount[y == 1].sum()
    return {"budget": int(k), "frauds_caught": int(hits), "precision": float(hits / len(top)),
            "recall": float(hits / y.sum()) if y.sum() else 0.0,
            "amount_recall": float((amount[top] * y[top]).sum() / total_amount) if total_amount else 0.0}


def evaluate(y, score):
    pred = (score > 0.5).astype(int)  # same tie rule as predict()
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "auprc": average_precision_score(y, score),
            "roc_auc": roc_auc_score(y, score)}


def run(train, test, name, seed):
    t0 = time.time()
    m = make_model(name, seed).fit(train.drop(columns="Class"), train["Class"])
    score = m.predict_proba(test.drop(columns="Class"))[:, 1]
    y = test["Class"].to_numpy()
    out = evaluate(y, score)
    out["budgets"] = [alert_budget(y, score, test["Amount"], k) for k in BUDGETS]
    out.update(n_train=len(train), n_test=len(test), train_frauds=int(train["Class"].sum()),
               test_frauds=int(y.sum()), seconds=round(time.time() - t0, 1))
    return out


def main(path, seeds=(42, 0, 1, 2, 3, 4, 5, 6, 7, 8)):
    RESULTS.mkdir(exist_ok=True)
    cache_file = RESULTS / "runs.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    d = load(path)
    jobs = [("time", SEED, time_split(d))] + [("random", s, None) for s in seeds]
    for kind, seed, split in jobs:
        split = split or random_split(d, seed)
        for name in MODELS:
            key = f"{kind}|{seed}|{name}"
            if key in cache:
                continue
            cache[key] = run(*split, name, seed)
            cache_file.write_text(json.dumps(cache, indent=1))
            print(key, {k: round(cache[key][k], 4) for k in ("precision", "recall", "f1", "auprc")}, flush=True)
    summarize(cache)


def summarize(cache):
    rows, budgets = [], []
    for key, r in cache.items():
        kind, seed, model = key.split("|")
        base = {"split": kind, "seed": int(seed), "model": model}
        rows.append({**base, **{k: v for k, v in r.items() if k != "budgets"}})
        budgets += [{**base, **b} for b in r["budgets"]]
    runs, budgets = pd.DataFrame(rows), pd.DataFrame(budgets)
    runs.to_csv(RESULTS / "all_runs.csv", index=False)
    budgets.to_csv(RESULTS / "alert_budgets.csv", index=False)
    metrics = ["precision", "recall", "f1", "auprc", "roc_auc"]
    rep = runs[runs.split == "random"].groupby("model")[metrics].agg(["mean", "std", "min", "max"])
    rep.columns = ["_".join(c) for c in rep.columns]
    rep.to_csv(RESULTS / "repeated_splits_summary.csv")


if __name__ == "__main__":
    main(sys.argv[1])

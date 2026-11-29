"""HW2 extensions: reproduction, ham-word removal, calibration, near-duplicate-aware splits.

Usage: python src/experiments.py path/to/enron_spam_data.csv
Cleaning and model settings match the HW2 submission.
"""
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
URL = re.compile(r"(https?://\S+|www\.\S+)")
# Hand-picked company, system and employee words (a judgement call, not exhaustive)
COMPANY_WORDS = ["enron", "enronxgate", "ect", "hou", "hpl", "corp", "vince", "kaminski", "daren", "louise",
                 "sitara", "mmbtu", "houston", "farmer", "melissa", "shirley", "stinson", "kevin"]


def clean(s):
    s = URL.sub(" ", s.lower())
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return " ".join(t for t in s.split() if len(t) > 1 and t not in ENGLISH_STOP_WORDS)


def load(path):
    d = pd.read_csv(path)
    d["text"] = (d["Subject"].fillna("") + " " + d["Message"].fillna("")).str.strip()
    d = d[d["text"].str.len() > 0].copy()
    d["clean"] = d["text"].map(clean)
    d = d[d["clean"].str.len() > 0].drop_duplicates("clean")
    d["label"] = (d["Spam/Ham"] == "spam").astype(int)
    return d[["clean", "label"]].reset_index(drop=True)


def model():
    return make_pipeline(CountVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2), MultinomialNB(alpha=0.01))


def ece(y, p, bins=10):
    """Expected calibration error of P(spam) over equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def metrics(y, p):
    pred = (p > 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]), "ece": ece(y, p), "errors": int((pred != np.asarray(y)).sum())}


def fit_score(est, tr, te):
    p = est.fit(tr["clean"], tr["label"]).predict_proba(te["clean"])[:, 1]
    return metrics(te["label"].to_numpy(), p), p


def drop_words(texts, words):
    words = set(words)
    return texts.map(lambda s: " ".join(t for t in s.split() if t not in words))


def top_ham_words(tr, n):
    """Unigrams most indicative of ham, chosen on training data only (by log-ratio, in at least 20 emails)."""
    vec = CountVectorizer(min_df=20)
    X = vec.fit_transform(tr["clean"])
    nb = MultinomialNB(alpha=0.01).fit(X, tr["label"])
    order = np.argsort(nb.feature_log_prob_[0] - nb.feature_log_prob_[1])[::-1]
    return list(vec.get_feature_names_out()[order[:n]])


def minhash_groups(texts, threshold=0.8, n_hash=64, rows=4, k=5):
    """Group emails whose word k-shingle Jaccard similarity is >= threshold (MinHash LSH + exact check)."""
    rng = np.random.default_rng(0)
    prime = (1 << 31) - 1
    a = rng.integers(1, prime, n_hash, dtype=np.int64)
    b = rng.integers(0, prime, n_hash, dtype=np.int64)
    shingles, buckets = [], defaultdict(list)
    for i, text in enumerate(texts):
        t = text.split()
        s = {zlib.crc32(" ".join(t[j:j + k]).encode()) % prime for j in range(max(1, len(t) - k + 1))}
        shingles.append(s)
        h = np.fromiter(s, np.int64, len(s))
        sig = ((a[:, None] * h[None, :] + b[:, None]) % prime).min(axis=1)
        for band in range(0, n_hash, rows):
            buckets[(band, sig[band:band + rows].tobytes())].append(i)
    parent = list(range(len(shingles)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for members in buckets.values():
        reps = []  # one entry per distinct group seen in this bucket
        for i in members:
            for j in reps:
                if find(i) == find(j):
                    break
                inter = len(shingles[i] & shingles[j])
                if inter / (len(shingles[i]) + len(shingles[j]) - inter) >= threshold:
                    parent[find(i)] = find(j)
                    break
            else:
                reps.append(i)
    return np.array([find(i) for i in range(len(shingles))])


def random_split(d, seed):
    return train_test_split(d, test_size=0.2, stratify=d["label"], random_state=seed)


def grouped_split(d, groups, seed):
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, d["label"], groups))
    return d.iloc[tr], d.iloc[te]


def main(path):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    d = load(path)
    tr, te = random_split(d, SEED)
    base, p = fit_score(model(), tr, te)
    pred = (p > 0.5).astype(int)
    y = te["label"].to_numpy()
    info = {"n": len(d), "spam": int(d.label.sum()), "baseline": base,
            "confusion": {"tn": int(((y == 0) & (pred == 0)).sum()), "fp": int(((y == 0) & (pred == 1)).sum()),
                          "fn": int(((y == 1) & (pred == 0)).sum()), "tp": int(((y == 1) & (pred == 1)).sum())}}
    print("baseline", info["confusion"], flush=True)

    rows = [{"removed": "nothing", "n_words": 0, **base}]
    variants = [("hand-picked company words", COMPANY_WORDS)]
    variants += [(f"top {n} ham words", top_ham_words(tr, n)) for n in (50, 100, 500, 1000)]
    for name, words in variants:
        m, _ = fit_score(model(), tr.assign(clean=drop_words(tr["clean"], words)),
                         te.assign(clean=drop_words(te["clean"], words)))
        rows.append({"removed": name, "n_words": len(words), **m})
    pd.DataFrame(rows).to_csv(out / "word_removal.csv", index=False)
    (out / "removed_top100.txt").write_text("\n".join(top_ham_words(tr, 100)) + "\n")

    rows, curves = [{"method": "uncalibrated", **base}], {"uncalibrated": p}
    for method in ("sigmoid", "isotonic"):
        m, curves[method] = fit_score(CalibratedClassifierCV(model(), method=method, cv=5), tr, te)
        rows.append({"method": method, **m})
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame({"label": y, **curves}).to_csv(out / "calibration_scores.csv", index=False)

    groups = minhash_groups(d["clean"])
    sizes = pd.Series(groups).value_counts()
    info["near_duplicates"] = {"groups_with_2plus": int((sizes > 1).sum()), "emails_in_them": int(sizes[sizes > 1].sum()),
                               "largest_group": int(sizes.max())}
    rows = []
    for seed in (42, 0, 1, 2, 3):
        for kind in ("random", "grouped"):
            a, b = random_split(d, seed) if kind == "random" else grouped_split(d, groups, seed)
            shared = float(np.isin(groups[b.index], groups[a.index]).mean())
            m, _ = fit_score(model(), a, b)
            rows.append({"split": kind, "seed": seed, "n_test": len(b), "test_with_twin_in_train": shared, **m})
        print("seed", seed, "done", flush=True)
    pd.DataFrame(rows).to_csv(out / "near_duplicate_splits.csv", index=False)
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1])

"""RANDOM / FUZZ tests: 100,000 random corrupted patient records through the full pipeline, plus 100,000 random ICD codes and 100,000 random age strings."""
import math, numpy as np, pandas as pd, pytest

N_BATCH, BATCH = 10, 10_000                                   # 10 x 10,000 = 100,000 random records
POOL = np.array([np.nan, "?", "GARBAGE", 1e9, -7, "999", "", None, "Missing", 0], dtype=object)

def corrupt(df, rng, rate=0.08):
    d = df.copy().astype(object); n = len(d)
    for c in d.columns:
        if c in ("encounter_id", "patient_nbr"): continue
        m = rng.random(n) < rate; k = int(m.sum())
        if k: d.loc[m, c] = POOL[rng.integers(0, len(POOL), k)]
    return d

@pytest.mark.parametrize("batch", range(N_BATCH))
def test_100k_random_records_through_pipeline(lib, bundle, raw, batch):
    rng = np.random.default_rng(1000 + batch)
    base = raw.sample(BATCH, replace=True, random_state=batch).reset_index(drop=True)
    d = corrupt(base, rng, rate=[0.0, 0.02, 0.05, 0.08, 0.15][batch % 5])
    X = lib.engineer(d)
    assert list(X.columns) == lib.FEATURES and len(X) == BATCH
    assert not np.isinf(X[lib.NUM_COLS].to_numpy(dtype=float)).any()
    p = bundle["model"].predict_proba(X)[:, 1]
    assert p.shape == (BATCH,) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1

def test_100k_random_icd_codes_never_crash(lib):
    rng = np.random.default_rng(5); valid = {"Missing", "Diabetes", "Circulatory", "Respiratory", "Digestive", "Injury", "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"}
    alphabet = list("0123456789.VEve -+?xXN"); specials = [None, np.nan, "", "inf", "-inf", "nan", "1e999", "250.", ".5", "0", 10 ** 30, -1, 3.5e10, True]
    for i in range(100_000):
        r = rng.random()
        if r < .35: code = "".join(rng.choice(alphabet, rng.integers(0, 8)))
        elif r < .7: code = round(float(rng.uniform(-50, 1100)), int(rng.integers(0, 4)))
        elif r < .9: code = int(rng.integers(0, 1200))
        else: code = specials[int(rng.integers(0, len(specials)))]
        assert lib.icd9_group(code) in valid, code

def test_100k_random_age_strings(lib):
    rng = np.random.default_rng(6); alphabet = list("[]()-0123456789 ab")
    for i in range(100_000):
        a = "".join(rng.choice(alphabet, rng.integers(0, 9))) if i % 2 else f"[{int(rng.integers(0, 100))}-{int(rng.integers(0, 120))})"
        r = lib.age_midpoint(a); assert isinstance(r, float) and (math.isnan(r) or 0 <= r <= 120)

def test_random_metric_inputs_stay_in_bounds(lib):
    rng = np.random.default_rng(8)
    for _ in range(3000):
        n = int(rng.integers(30, 400)); y = (rng.random(n) < rng.uniform(.05, .5)).astype(int)
        if y.min() == y.max(): continue
        p = rng.random(n); m = lib.evaluate(y, p, float(rng.random()))
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_acc", "recall_at_top10"): assert 0 <= m[k] <= 1, (k, m[k])
        assert -1 <= m["mcc"] <= 1 and m["log_loss"] >= 0

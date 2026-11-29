"""BLACK-BOX tests: only the public contract is used - raw patient rows in, risk probabilities out."""
import json, numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score, average_precision_score

@pytest.fixture(scope="module")
def sample(raw):
    return raw.sample(3000, random_state=7).reset_index(drop=True)

def score(lib, bundle, df):
    return bundle["model"].predict_proba(lib.engineer(df))[:, 1]

def test_probabilities_valid(lib, bundle, sample):
    p = score(lib, bundle, sample); assert p.shape == (3000,) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() and p.std() > 0.01

def test_deterministic_and_order_independent(lib, bundle, sample):
    p1 = score(lib, bundle, sample); p2 = score(lib, bundle, sample); assert np.allclose(p1, p2, rtol=0, atol=1e-12)   # parallel tree summation may differ at ~1e-17
    perm = np.random.RandomState(0).permutation(len(sample)); p3 = score(lib, bundle, sample.iloc[perm]); assert np.allclose(p3, p1[perm])

def test_single_row_equals_batch(lib, bundle, sample):
    p = score(lib, bundle, sample.head(25))
    for i in (0, 7, 24): assert score(lib, bundle, sample.iloc[[i]])[0] == pytest.approx(p[i], abs=1e-9)

def test_unseen_category_and_garbage_do_not_crash(lib, bundle, sample):
    d = sample.head(200).copy().astype(object); d["race"] = "Martian"; d["medical_specialty"] = "Quantum-Surgery"; d["diag_1"] = "ZZZ"; d["time_in_hospital"] = "not a number"
    p = score(lib, bundle, d); assert np.isfinite(p).all()

def test_extreme_numeric_inputs_are_bounded(lib, bundle, sample):
    d = sample.head(200).copy(); base = score(lib, bundle, d)
    for c in ["num_medications", "number_emergency", "num_lab_procedures"]: d[c] = 10 ** 9
    p = score(lib, bundle, d); assert np.isfinite(p).all() and (p <= 1).all() and np.abs(p - base).max() < 1.0

def test_all_missing_row_scores(lib, bundle, raw):
    r = raw.head(1).copy().astype(object)
    for c in r.columns:
        if c not in ("encounter_id", "patient_nbr"): r[c] = np.nan
    assert np.isfinite(score(lib, bundle, r)).all()

def test_missing_column_is_rejected_loudly(lib, bundle, sample):
    with pytest.raises(Exception): score(lib, bundle, sample.drop(columns=["number_inpatient"]))

def test_more_prior_inpatient_visits_means_higher_average_risk(lib, bundle, sample):
    lo = sample.copy(); lo["number_inpatient"] = 0; hi = sample.copy(); hi["number_inpatient"] = 6
    assert score(lib, bundle, hi).mean() > score(lib, bundle, lo).mean()          # the strongest driver found in the EDA

def test_model_quality_floor_on_held_out_test_split(lib, bundle, raw):
    from conftest import RUN_OUT
    ids = set(json.load(open(RUN_OUT / "split_encounter_ids.json"))["test"]); t = raw[raw.encounter_id.isin(ids)]
    y = (t.readmitted == "<30").astype(int); p = score(lib, bundle, t)
    assert len(t) > 1000 and roc_auc_score(y, p) > 0.58 and average_precision_score(y, p) > 1.3 * y.mean()
    assert roc_auc_score(y, p) < 0.85, "suspiciously good for readmission data -> look for leakage"

def test_decision_thresholds_in_range(bundle):
    assert 0 < bundle["threshold_f1"] < 1 and 0 < bundle["threshold_cost"] < 1 and bundle["threshold_cost"] <= bundle["threshold_f1"] + 0.5

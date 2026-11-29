"""UNIT tests: each helper function in isolation, including edge cases."""
import math, numpy as np, pandas as pd, pytest
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

@pytest.mark.parametrize("code,expected", [
    ("250.83", "Diabetes"), ("250", "Diabetes"), ("250.99", "Diabetes"), ("251", "Other"), ("249.9", "Other"),
    ("390", "Circulatory"), ("459.9", "Circulatory"), ("428", "Circulatory"), ("785", "Circulatory"),
    ("460", "Respiratory"), ("486", "Respiratory"), ("786", "Respiratory"),
    ("520", "Digestive"), ("578", "Digestive"), ("787", "Digestive"),
    ("800", "Injury"), ("999", "Injury"), ("710", "Musculoskeletal"), ("739", "Musculoskeletal"),
    ("580", "Genitourinary"), ("599", "Genitourinary"), ("788", "Genitourinary"),
    ("140", "Neoplasms"), ("239", "Neoplasms"), ("V57", "Other"), ("E909", "Other"), ("v10", "Other"),
    ("?", "Missing"), ("", "Missing"), (None, "Missing"), (float("nan"), "Missing"), ("nan", "Missing"),
    ("abc", "Other"), ("inf", "Other"), ("-inf", "Other"), (" 428 ", "Circulatory"), (428, "Circulatory"), (250.1, "Diabetes")])
def test_icd9_group(lib, code, expected):
    assert lib.icd9_group(code) == expected

@pytest.mark.parametrize("a,exp", [("[70-80)", 75.0), ("[0-10)", 5.0), ("[90-100)", 95.0), ("bad", np.nan), (None, np.nan), (np.nan, np.nan), ("Missing", np.nan)])
def test_age_midpoint(lib, a, exp):
    r = lib.age_midpoint(a)
    assert (math.isnan(r) and math.isnan(exp)) or r == exp

@pytest.mark.parametrize("v,exp", [(1, "1"), (1.0, "1"), (22, "22"), (np.nan, "Missing"), (None, "Missing")])
def test_id_to_str(lib, v, exp):
    assert lib._id_to_str(v) == exp

def test_clean_raw_converts_placeholders(lib, raw):
    d = raw.head(5).copy().astype(object); d.loc[0, "race"] = "?"; d.loc[1, "time_in_hospital"] = "?"; d.loc[2, "time_in_hospital"] = "7"
    c = lib.clean_raw(d)
    assert pd.isna(c.loc[0, "race"]) and pd.isna(c.loc[1, "time_in_hospital"]) and c.loc[2, "time_in_hospital"] == 7

def test_engineer_columns_and_values(lib, raw):
    d = raw.head(6).copy().astype(object)
    for m in lib.MED_COLS: d[m] = "No"
    d.loc[0, "insulin"] = "Up"; d.loc[0, "metformin"] = "Steady"; d.loc[1, "time_in_hospital"] = 0; d.loc[1, "num_lab_procedures"] = 40
    d.loc[2, ["number_outpatient", "number_emergency", "number_inpatient"]] = [1, 2, 3]
    d.loc[3, "diag_1"] = "250.1"; d.loc[3, "diag_2"] = "250.8"; d.loc[3, "diag_3"] = "401"
    X = lib.engineer(d)
    assert list(X.columns) == lib.FEATURES and len(X) == 6
    assert X.loc[0, "n_meds_active"] == 2 and X.loc[0, "n_meds_changed"] == 1
    assert X.loc[1, "lab_per_day"] == 40            # days clipped to 1 -> no division by zero
    assert X.loc[2, "total_prior_visits"] == 6
    assert X.loc[3, "diag_count_diabetes"] == 2 and X.loc[3, "diag_1_grp"] == "Diabetes"
    assert not np.isinf(X[lib.NUM_COLS].to_numpy(dtype=float)).any()

def test_engineer_does_not_mutate_input(lib, raw):
    d = raw.head(20).copy(); before = d.copy(deep=True); lib.engineer(d); pd.testing.assert_frame_equal(d, before)

def test_filter_rows_and_target(lib, raw):
    d = raw.head(10).copy(); d.loc[0, "discharge_disposition_id"] = 11; d.loc[1, "gender"] = "Unknown/Invalid"
    d = pd.concat([d, d.iloc[[5]]])                  # duplicate encounter
    f = lib.filter_rows(d); assert len(f) == 8 and 11 not in set(f.discharge_disposition_id) and "Unknown/Invalid" not in set(f.gender)
    t = lib.make_target(pd.DataFrame({"readmitted": ["<30", ">30", "NO"]}));  assert t.tolist() == [1, 0, 0]

def test_winsorizer(lib):
    A = np.array([[1.0], [2.0], [3.0], [np.nan], [1000.0], [np.inf], [-np.inf], [2.5]])
    w = lib.Winsorizer(0.0, 0.5).fit(A[:5]); out = w.transform(A)
    assert np.isnan(out[3, 0]) and np.isfinite(out[[0, 1, 2, 4, 5, 6, 7], 0]).all() and np.nanmax(out) <= w.hi_[0] and np.nanmin(out) >= w.lo_[0]

def test_evaluate_matches_sklearn(lib):
    rs = np.random.RandomState(0); y = rs.binomial(1, .2, 3000); p = np.clip(0.2 * y + rs.rand(3000) * .6, 0, 1)
    m = lib.evaluate(y, p, 0.4)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p)) and m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["f1"] == pytest.approx(f1_score(y, p >= 0.4)) and 0 <= m["recall_at_top10"] <= 1 and m["lift_at_top10"] > 1

def test_evaluate_handles_extreme_probabilities(lib):
    y = np.array([0, 1, 0, 1]); m = lib.evaluate(y, np.array([0.0, 1.0, 0.0, 1.0]), 0.5)
    assert np.isfinite(m["log_loss"]) and m["f1"] == 1.0

def test_thresholds(lib):
    y = np.array([0] * 50 + [1] * 50); p = np.r_[np.linspace(0, .4, 50), np.linspace(.6, 1, 50)]
    thr, f1 = lib.best_f1_threshold(y, p); assert f1 == pytest.approx(1.0) and 0.4 <= thr <= 0.6
    rs = np.random.RandomState(1); y2 = rs.binomial(1, .2, 4000); p2 = np.clip(.15 + .25 * y2 + rs.randn(4000) * .12, .001, .999)
    assert lib.cost_threshold(y2, p2, c_fn=10, c_fp=1)[0] < lib.cost_threshold(y2, p2, c_fn=1, c_fp=10)[0]

def test_grouped_split_properties(lib):
    rs = np.random.RandomState(3); n = 12000; grp = rs.randint(0, 4000, n); y = (rs.rand(n) < .11).astype(int)
    tr, va, te = lib.grouped_three_way_split(y, grp, 1)
    assert set(grp[tr]).isdisjoint(grp[va]) and set(grp[tr]).isdisjoint(grp[te]) and set(grp[va]).isdisjoint(grp[te])
    assert len(set(tr) | set(va) | set(te)) == n
    for idx, share in ((tr, .6), (va, .2), (te, .2)): assert abs(len(idx) / n - share) < 0.03
    assert max(abs(y[i].mean() - y.mean()) for i in (tr, va, te)) < 0.015

def test_grouped_subsample_keeps_whole_patients(lib):
    grp = np.repeat(np.arange(500), np.random.RandomState(0).randint(1, 6, 500)); idx = lib.grouped_subsample(300, grp, 1)
    chosen = set(grp[idx]); assert all((grp == g).sum() == (grp[idx] == g).sum() for g in chosen) and len(idx) >= 300

def test_health_report_detects_problems(lib):
    X = pd.DataFrame({"a": [1, 2, np.nan, 4], "b": [1, 1, 1, 1], "c": [0.1, np.inf, 3, 4]}); r = lib.health_report(X, [0, 0, 0, 0], ids=[1, 1, 2, 3], groups=[1, 1, 2, 3])
    st = dict(zip(r.check, r.status))
    assert st["missing cells"] == "WARN" and st["infinite values"] == "FAIL" and st["constant columns"] == "WARN"
    assert st["duplicate encounter ids"] == "FAIL" and st["minority class share"] == "WARN"
    with pytest.raises(AssertionError): lib.assert_no_failures(r)
    ok = lib.health_report(pd.DataFrame({"a": [1., 2, 3, 4]}), [0, 1, 0, 1]); lib.assert_no_failures(ok); assert (ok.status == "PASS").all()

def test_cluster_bootstrap_shapes(lib):
    rs = np.random.RandomState(0); y = rs.binomial(1, .3, 600); p = np.clip(.3 * y + rs.rand(600) * .7, 0, 1); g = rs.randint(0, 150, 600)
    res = lib.cluster_bootstrap(y, {"m": p}, g, {"pr": lambda yy, pp, n: average_precision_score(yy, pp)}, n_boot=40, seed=0)
    assert res["pr"].shape == (40, 1); lo, hi = lib.ci95(res["pr"]["m"]); assert lo < average_precision_score(y, p) < hi + 0.05

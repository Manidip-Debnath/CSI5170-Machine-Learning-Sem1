"""WHITE-BOX tests: we look inside the implementation - leakage guards, pipeline structure, search spaces, test-set isolation."""
import re, numpy as np, pandas as pd, pytest
from sklearn.compose import ColumnTransformer

def test_feature_lists_consistent(lib, raw):
    assert len(lib.FEATURES) == len(set(lib.FEATURES))
    assert set(lib.NUM_COLS).isdisjoint(lib.CAT_COLS)
    assert set(lib.MED_KEEP) <= set(lib.CAT_COLS) and set(lib.NEAR_CONST_COLS).isdisjoint(lib.MED_KEEP)
    assert set(lib.MED_COLS) <= set(raw.columns) and set(lib.RAW_NUM) <= set(raw.columns)
    assert not ({"encounter_id", "patient_nbr", "readmitted", "weight"} & set(lib.FEATURES)), "identifier / target / dropped column leaked into the features"
    assert list(lib.engineer(raw.head(50)).columns) == lib.FEATURES

def test_near_constant_list_matches_data(lib, raw):
    comp = sorted(c for c in lib.MED_COLS if raw[c].value_counts(normalize=True, dropna=False).iloc[0] > 0.99)
    assert comp == sorted(lib.NEAR_CONST_COLS)

def test_preprocessor_is_fitted_on_training_data_only(lib, raw):
    d = lib.filter_rows(raw).reset_index(drop=True); X = lib.engineer(d); A, B = X.iloc[:20000], X.iloc[40000:60000]
    pre = lib.make_preprocessor().fit(A); ZA, ZB = pre.transform(A), pre.transform(B); names = list(pre.get_feature_names_out())
    k = [names.index(n) for n in lib.RAW_NUM]
    assert np.abs(ZA[:, k].mean(0)).max() < 1e-6, "numeric columns must be centred on the FIT data"
    assert np.abs(ZB[:, k].mean(0)).max() > 1e-4, "a different sample should NOT be exactly centred (it would mean it was fitted on)"
    lo = np.nanquantile(A[lib.RAW_NUM].to_numpy(dtype=float), 0.001, axis=0)
    win = pre.named_transformers_["num"].named_steps["winsor"]; assert np.allclose(win.lo_[:len(lib.RAW_NUM)], lo)

def test_pipeline_structure_and_seeds(lib):
    models = lib.make_models()
    assert len(models) >= 8
    for name, clf in models.items():
        pipe = lib.build_pipeline(clf)
        assert isinstance(pipe.steps[0][1], ColumnTransformer) and pipe.steps[-1][0] == "clf", name
        params = clf.get_params()
        if "random_state" in params: assert params["random_state"] == lib.SEED, f"{name} has no fixed seed"

def test_tuning_space_parameter_names_exist(lib):
    spaces = lib.tuning_spaces(); models = lib.make_models()
    assert set(spaces) == set(models)
    for name, (kind, space, n_iter) in spaces.items():
        valid = set(lib.build_pipeline(models[name]).get_params())
        for k, v in space.items():
            assert k in valid, f"{name}: {k} is not a pipeline parameter"
            if isinstance(v, list): assert len(v) >= 1
        assert kind in ("grid", "random") and (kind == "grid" or n_iter >= 1)

def test_imbalance_resamplers_only_inside_pipeline(lib):
    from imblearn.pipeline import Pipeline as Imb
    p = lib.build_pipeline(lib.LogisticRegression(), lib.SMOTE())
    assert isinstance(p, Imb) and [n for n, _ in p.steps] == ["pre", "samp", "clf"]
    X = lib.engineer(pd.DataFrame({c: ["No"] for c in []})) if False else None

# ---------- static analysis of the notebook source ----------
def _final_idx(code_cells):
    return next(i for i, s in code_cells if 'test_probs = {f"{n} [baseline]"' in s)

def test_test_set_not_touched_before_final_evaluation(code_cells):
    fin = _final_idx(code_cells); allowed = ["X_test,  y_test, g_test", "split_table", "sp = pd.DataFrame", "Z_train, Z_val, Z_test", "drift = pd.DataFrame"]
    offenders = [i for i, s in code_cells if i < fin and re.search(r"\b(y_test|X_test|g_test|Z_test|test_probs)\b", s) and not any(a in s for a in allowed)]
    assert not offenders, f"cells {offenders} use the test set before the final evaluation"

def test_labels_of_test_set_never_used_for_fitting_or_thresholds(code_cells):
    fin = _final_idx(code_cells)
    for i, s in code_cells:
        assert not re.search(r"\.fit(_transform|_resample)?\(\s*[^)]*(X_val|X_test|Z_val|Z_test|y_val|y_test)", s), f"cell {i} fits on validation/test data"
        if i < fin: assert not re.search(r"(threshold|best_f1|cost_threshold)\w*\([^)]*y_test", s), f"cell {i} picks a threshold on test labels"

def test_every_search_is_grouped_by_patient(code_cells):
    src = "\n".join(s for _, s in code_cells)
    assert src.count("groups=g_tune") >= 2 and "StratifiedGroupKFold" in src
    assert "cv=cv_strategy" in src and "refit=\"ap\"" in src

def test_section_order(code_cells):
    def first(pat): return next(i for i, s in code_cells if pat in s)
    order = [first("grouped_three_way_split(y, groups"), first("pre_demo = make_preprocessor"), first("for lname, mk in learners.items()"),
             first("for name, clf in make_models().items()"), first("searches, tune_seconds"), first("test_probs = {f"), first("joblib.dump")]
    assert order == sorted(order)

def test_thresholds_frozen_on_validation(code_cells):
    s = next(s for _, s in code_cells if "thresholds = val_tuned" in s)
    assert "y_val" in s and "y_test" not in s

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments as ex
from sklearn.model_selection import train_test_split


def test_baseline_matches_submission():
    X, y = ex.load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=ex.SEED)
    got = {n: ex.metrics(yte, m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]) for n, m in ex.models().items()}
    assert (got["Logistic Regression"]["false_neg"], got["Logistic Regression"]["false_pos"]) == (2, 0)
    assert (got["Decision Tree"]["false_neg"], got["Decision Tree"]["false_pos"]) == (4, 3)


def test_recall_threshold_reaches_target():
    y, p = [1, 1, 1, 1, 0], [.9, .7, .4, .2, .8]
    assert ex.recall_threshold(y, p, .75) == .4
    assert ex.recall_threshold(y, p, 1.0) == .2


def test_abstain_counts():
    r = ex.abstain([1, 0, 1, 0], [.95, .05, .4, .6], .1)
    assert (r["coverage"], r["errors"], r["deferred"]) == (.5, 0, 2)
    assert ex.abstain([1, 0, 1, 0], [.95, .05, .4, .6], .5)["errors"] == 2


def test_conformal_covers_each_class_on_exchangeable_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)
    s = ex.conformal_sets(p[:10000], y[:10000], p[10000:], .1)
    hit = s[np.arange(10000), y[10000:]]
    for c in (0, 1):
        assert abs(hit[y[10000:] == c].mean() - .9) < .02


def test_net_benefit_by_hand():
    assert ex.net_benefit([1, 0, 0, 1], [.9, .9, .1, .1], .5) == 0


def test_counterfactual_reaches_boundary_and_respects_range():
    coef = (np.array([2.0, 0.5]), 1.0)
    j, delta = ex.counterfactual(coef, np.array([1.0, 0.0]), np.array([-3, -3]), np.array([3, 3]))
    assert j == 0 and abs(delta + 1.5) < 1e-12
    assert ex.counterfactual(coef, np.array([1.0, 0.0]), np.array([0, 0]), np.array([1, 1]))[0] is None


def test_submitted_scratch_class_matches_sklearn():
    import experiments_more as more
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X, y = ex.load()
    Z = StandardScaler().fit_transform(X)
    ours = more.submitted_scratch()["LogisticRegressionScratch"](C=0.1, solver="newton").fit(Z, y.to_numpy(dtype=float))
    lib = LogisticRegression(C=0.1, tol=1e-10, max_iter=100000).fit(Z, y)
    assert np.abs(ours.coef_ - lib.coef_[0]).max() < 1e-4


def test_pick_cutoff_defers_only_when_needed():
    import experiments_more as more
    y, p = [1, 0, 1, 0], [.95, .05, .4, .6]
    assert more.pick_cutoff(y, p, 0.5) == 0.5
    assert more.pick_cutoff(y, p, 0.0) == 0.3  # at 0.4 the two wrong cases are still decided

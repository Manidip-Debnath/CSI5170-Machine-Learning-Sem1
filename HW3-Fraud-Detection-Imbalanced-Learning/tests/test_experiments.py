import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments as ex


def frame(n=400):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(n, 3)), columns=["V1", "V2", "V3"])
    d["Time"] = np.repeat(np.arange(n // 2), 2) * 600.0
    d["Amount"] = rng.uniform(1, 100, n)
    d["Class"] = (np.arange(n) % 10 == 0).astype(int)
    d["LogAmount"] = np.log1p(d.Amount)
    d["Hour"] = (d.Time // 3600) % 24
    return d


def test_time_split_never_trains_on_the_future():
    train, test = ex.time_split(frame().sample(frac=1, random_state=1))
    assert train.Time.max() < test.Time.min()
    assert len(train) + len(test) == 400


def test_alert_budget_by_hand():
    b = ex.alert_budget([1, 0, 1, 0], [.9, .8, .1, .2], [10, 5, 30, 1], 2)
    assert (b["frauds_caught"], b["precision"], b["recall"], b["amount_recall"]) == (1, .5, .5, .25)


def test_budget_larger_than_data_catches_everything():
    assert ex.alert_budget([1, 0, 1], [.1, .2, .3], [1, 1, 1], 99)["recall"] == 1


def test_random_split_is_stratified_and_disjoint():
    train, test = ex.random_split(frame(), 3)
    assert not set(train.index) & set(test.index)
    assert abs(train.Class.mean() - test.Class.mean()) < .01


def test_every_model_runs_end_to_end():
    train, test = ex.random_split(frame(), 0)
    for name in ex.MODELS:
        r = ex.run(train, test, name, 0)
        assert 0 <= r["auprc"] <= 1 and len(r["budgets"]) == len(ex.BUDGETS)

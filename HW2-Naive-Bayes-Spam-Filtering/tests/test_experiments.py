import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments as ex


def test_clean_strips_urls_digits_and_stop_words():
    assert ex.clean("Visit http://x.example NOW, the 100 <b>offer</b>!") == "visit offer"


def test_drop_words_removes_whole_words_only():
    assert ex.drop_words(pd.Series(["ect select ect"]), ["ect"]).iloc[0] == "select"


def test_ece_is_zero_when_calibrated_and_one_when_inverted():
    assert ex.ece([0, 1], [0.0, 1.0]) == 0
    assert ex.ece([0, 1], [1.0, 0.0]) == 1


def test_near_duplicates_share_a_group_and_grouped_split_keeps_them_together():
    rng = np.random.default_rng(0)
    base = [" ".join(f"w{x}" for x in rng.integers(0, 5000, 60)) for _ in range(40)]
    texts = [t for b in base for t in (b, b + " extra")]
    groups = ex.minhash_groups(texts)
    assert all(groups[i] == groups[i + 1] for i in range(0, 80, 2))
    assert len(set(groups)) == 40
    d = pd.DataFrame({"clean": texts, "label": np.repeat(np.arange(40) % 2, 2)})
    tr, te = ex.grouped_split(d, groups, 0)
    assert not set(groups[tr.index]) & set(groups[te.index])

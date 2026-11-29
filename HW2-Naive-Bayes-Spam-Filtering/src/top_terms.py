"""Most spam- and ham-indicative terms of the baseline model -> results/top_terms.csv."""
import sys
import numpy as np
import pandas as pd
import experiments as ex

tr, _ = ex.random_split(ex.load(sys.argv[1]), ex.SEED)
vec, nb = (step for _, step in ex.model().fit(tr["clean"], tr["label"]).steps)
ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
names = vec.get_feature_names_out()
order = np.argsort(ratio, kind="stable")
rows = [{"class": c, "term": names[i], "log_ratio": abs(ratio[i])}
        for c, idx in [("spam", order[::-1][:12]), ("ham", order[:12])] for i in idx]
pd.DataFrame(rows).to_csv(ex.ROOT / "results/top_terms.csv", index=False)

"""Checks for advanced.py outputs (run after `python advanced.py`). Exit code 1 on any failure."""
import json, sys
r = json.load(open("results/advanced.json")); bad = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name); (not ok) and bad.append(name)
check("elastic net matches sklearn (<1e-9)", r["enet_max_coef_gap_vs_sklearn"] < 1e-9)
for t, c in r["conformal"].items():
    t = float(t)
    check(f"conformal overall coverage within 2.5pts of {t}", abs(c["coverage"] - t) < 0.025)
    check(f"Mondrian coverage per group within 3pts of {t}", all(abs(c[k] - t) < 0.03 for k in ("mondrian_smoker_cov", "mondrian_nonsmoker_cov")))
check("marginal conformal under-covers smokers at 80%", r["conformal"]["0.8"]["smoker_cov"] < 0.70)
check("penalised models within 3% test MSE of ridge", max(r["enet_best"]["test_mse"], r["lasso_test_mse"]) < 1.03 * r["ridge_test_mse"])
check("stability: age, bmi, children, smoker always selected", all(r["selection_freq"][m][f] >= 0.99 for m in r["selection_freq"] for f in ("age", "bmi", "children", "smoker_yes")))
sg = r["subgroup_audit"]; check("audit covers 4 group variables", set(sg) == {"sex", "smoker", "region", "age_band"})
check("smoker group has the largest MAE", sg["smoker"]["yes"]["mae"] == max(v["mae"] for g in sg.values() for v in g.values()))
sys.exit(1 if bad else 0)

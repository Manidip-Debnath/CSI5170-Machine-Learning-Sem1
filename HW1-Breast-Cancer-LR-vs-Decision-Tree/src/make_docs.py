"""Report, slides and README, with numbers read from results/."""
import json
import pandas as pd
from style import ROOT, Deck, md_table, report

R = lambda n: pd.read_csv(ROOT / "results" / f"{n}.csv")
info = json.loads((ROOT / "results/summary.json").read_text())
LR, DT = "Logistic Regression", "Decision Tree"
f3 = lambda v: f"{v:.3f}"
pc = lambda v: f"{v:.0%}"

base = R("baseline").set_index("model")
nested = R("01_nested_cv")
nm = nested.groupby("model")[["auc", "accuracy", "recall"]].mean().sort_values("auc", ascending=False)
piv = nested.pivot(index="fold", columns="model", values="auc")
lr_folds = int((piv[LR] > piv[DT]).sum())
lot = R("06_split_lottery").pivot(index="split", columns="model", values="accuracy")
wins, ties, losses = int((lot[LR] > lot[DT]).sum()), int((lot[LR] == lot[DT]).sum()), int((lot[LR] < lot[DT]).sum())
lm = R("06_split_lottery").groupby("model")[["accuracy", "recall"]].agg(["mean", "std"])
size = R("07_training_size").groupby(["size", "model"]).accuracy.mean().unstack()
noise = R("08_label_noise").groupby(["noise", "model"]).accuracy.mean().unstack()
mnoise = R("09_measurement_noise").groupby(["level", "model"]).accuracy.mean().unstack()
root = R("10_tree_stability").root.value_counts(normalize=True)
err = R("12_errors")
cf = R("13_counterfactuals")
no_flip = int((cf.feature == "none").sum())
rt = R("02_recall_threshold")
zero = rt[(rt.model == LR) & (rt.false_neg == 0)].iloc[0]
few = R("03_few_features").set_index("k")
cal = R("04_calibration").groupby(["model", "method"])[["brier", "log_loss", "ece"]].mean()
ns = R("14_not_sure")
d10 = ns[(ns.data == "test") & (ns.t == 0.1)].iloc[0]
conf = R("15_conformal").groupby("alpha")[["coverage_malignant", "coverage_benign", "single", "both", "empty"]].mean()
dc = R("16_decision_curve")
demo = info["demo"]
nt = R("18_nested_threshold").groupby("target", sort=False)[["recall", "false_neg", "false_pos"]].mean()
nd = R("18_nested_deferral").groupby("limit", sort=False)[["errors", "error_rate", "deferred_share"]].mean()
es = R("20_explanation_stability")
edge = es[es.case == "closest to the boundary"].iloc[0]
rates = R("22_learning_rates")
std = rates[rates.scaling == "standardized"].set_index("learning_rate")
raw = rates[rates.scaling == "raw"]
benign = info["n"] - info["malignant"]

# slide titles state findings, so fail loudly if a rerun stops supporting them
assert lr_folds == 50 and (size[LR] > size[DT]).all() and (noise[LR] > noise[DT]).all()
assert nt.false_neg.min() > 0 and nd.errors.min() > 0 and es.same_sign.min() == 1 and raw.iterations_to_gap.isna().all()
assert (dc[LR] >= dc[[DT, "treat all"]].max(axis=1) - 1e-12).all() and d10.errors == 0

# (heading, slide title, bullets, table or None, figures)
ITEMS = [
    ("1 and 5. Nested cross-validation, six model families", f"Logistic Regression beat the tree in {lr_folds} of 50 folds",
     ["5 folds repeated 10 times, tuning inside each training fold.", f"SVM and Logistic Regression are level; the tree is last."],
     [["Model", "AUC", "Accuracy", "Recall"]] + [[m, f3(r.auc), f3(r.accuracy), f3(r.recall)] for m, r in nm.iterrows()], ["01_nested_cv.png"]),
    ("6. Split lottery", f"It also won {wins} of 200 random splits",
     [f"Accuracy {lm.loc[LR, ('accuracy', 'mean')]:.3f} ± {lm.loc[LR, ('accuracy', 'std')]:.3f} against {lm.loc[DT, ('accuracy', 'mean')]:.3f} ± {lm.loc[DT, ('accuracy', 'std')]:.3f} for the tree.",
      f"Logistic Regression won {wins}, tied {ties} and lost {losses}."], None, ["06_split_lottery.png"]),
    ("7. Smaller training sets", "It leads at every training size tested",
     [f"At 100 samples: {size.loc[100, LR]:.3f} against {size.loc[100, DT]:.3f}.",
      "At 30 samples the tree cannot split (each leaf needs 16 samples), so that point reflects the setting."], None, ["07_training_size.png"]),
    ("8. Label noise", "It also copes better with wrong labels",
     [f"With 30% of training labels flipped: {noise.loc[0.3, LR]:.3f} against {noise.loc[0.3, DT]:.3f}."], None, ["08_label_noise.png"]),
    ("9. Measurement noise", "Small measurement errors matter little",
     [f"Noise of 0.1 SD: Logistic Regression {mnoise.loc[0.1, LR]:.3f}. At 0.5 SD: {mnoise.loc[0.5, LR]:.3f}, tree {mnoise.loc[0.5, DT]:.3f}.",
      "Gaussian noise added to test measurements only; negative values clipped to zero."], None, ["09_measurement_noise.png"]),
    ("10. Tree stability", "The tree's first split often changes",
     [f"The most common first split, {root.index[0]}, appears in only {pc(root.iloc[0])} of 500 bootstrap trees."], None, ["10_tree_stability.png"]),
    ("11. Per-patient explanation", "Each prediction can be broken into pushes",
     ["Coefficient times standardized value, for three test cases.", "Correlated features share credit, so single bars should not be read as causes."], None, ["11_explanations.png"]),
    ("12. Error analysis", f"Logistic Regression missed {int((err.model == LR).sum())} cancers",
     [f"The tree made {int((err.model == DT).sum())} errors. Case 73 was missed by both models."],
     [["Model", "Row", "Truth", "P(malignant)"]] + [[r.model, str(r.row), r.truth, f"{r.probability:.2f}"] for r in err.itertuples()], []),
    ("13. Counterfactuals", f"No single change flips {no_flip} of 114 predictions",
     ["Changes are limited to the range seen in training.",
      f"Where one exists, the median change is {cf.change_sd.abs().median():.1f} standard deviations.",
      "Changing one measurement alone is unrealistic when features are correlated."], None, ["13_counterfactuals.png"]),
    ("2. Recall-first threshold", f"Catching every test cancer cost {int(zero.false_pos)} false alarms",
     [f"Thresholds were set on training data. At {zero.threshold:.2f} (target recall {zero.target_recall}), no test cancer was missed.",
      "That target was picked out here after seeing test results; the 0.98 target still missed one.",
      "The tree has few distinct probabilities, so high recall targets make it flag almost everything."], None, ["02_recall_threshold.png"]),
    ("3. Small feature set", "Twenty features nearly match all thirty",
     [f"Cross-validation AUC: 3 features {few.loc[3, 'cv_auc']:.3f}, 20 features {few.loc[20, 'cv_auc']:.3f}, all 30 {few.loc[30, 'cv_auc']:.3f}.",
      "Features were selected inside each training fold."], None, ["03_few_features.png"]),
    ("4. Probability calibration", "Isotonic calibration lowers the Brier score",
     [f"Logistic Regression: {cal.loc[(LR, 'none'), 'brier']:.4f} to {cal.loc[(LR, 'isotonic'), 'brier']:.4f}, mean of 50 splits.",
      "Sigmoid calibration did not help Logistic Regression."], None, ["04_calibration.png"]),
    ("14. A 'not sure' option", f"Deferring {int(d10.deferred)} cases left no test errors",
     ["Decide only when the probability is at most 0.10 or at least 0.90.",
      "This cut-off is picked from seven after seeing results, so it is illustrative.",
      f"{pc(d10.coverage)} of test cases were decided. The out-of-fold training data still had 1 error."], None, ["14_not_sure.png"]),
    ("15. Conformal prediction", f"95% sets give one diagnosis in {pc(conf.loc[0.05, 'single'])} of cases",
     ["Class-conditional split conformal, 200 splits.",
      f"Coverage at the 95% target: malignant {conf.loc[0.05, 'coverage_malignant']:.1%}, benign {conf.loc[0.05, 'coverage_benign']:.1%}.",
      "At 98% there are too few calibration cancers, so malignant is always included."], None, ["15_conformal.png"]),
    ("16. Decision curve analysis", "Logistic Regression's net benefit is never lower",
     ["Compared with the tree, treating everyone and treating no one, for risk thresholds 0.01 to 0.60 on the test set."], None, ["16_decision_curve.png"]),
    ("17. Interactive demo", "A six-feature demo page",
     [f"docs/demo.html: download and open in a browser. Test accuracy {demo['test']['accuracy']:.3f}, {demo['test']['false_neg']} cancers missed.",
      "Teaching demo only. Not a medical tool."], None, []),
    ("18. Settings chosen inside nested cross-validation", "No recall target removed every missed cancer",
     [f"Thresholds were chosen inside each training fold and scored on the held-out fold, over all {info['n']} cases, 10 repeats.",
      f"Target 0.99: recall {nt.loc['0.99', 'recall']:.3f}, {nt.loc['0.99', 'false_neg']:.1f} missed, {nt.loc['0.99', 'false_pos']:.1f} false alarms of {benign}.",
      f"Target 1.00: still {nt.loc['1.0', 'false_neg']:.1f} missed, with {nt.loc['1.0', 'false_pos']:.0f} false alarms.",
      f"Deferral with no training errors allowed: {pc(nd.loc[0.0, 'deferred_share'])} deferred and {nd.loc[0.0, 'errors']:.1f} errors per pass."],
     [["Training error limit", "Deferred", "Errors", "Error rate"]] +
     [[f"{k:.1%}", pc(r.deferred_share), f"{r.errors:.1f}", f"{r.error_rate:.2%}"] for k, r in nd.iterrows()], ["18_nested_threshold.png"]),
    ("20. Stability of the explanations", "Directions are stable; the top six are not",
     ["500 stratified bootstraps of the training set; the same three test cases as experiment 11.",
      "Every listed contribution kept its sign in every refit.",
      f"Membership of a case's six largest ranged from {pc(es.still_top6.min())} to {pc(es.still_top6.max())} of refits.",
      f"The borderline case was called malignant in {pc(edge.share_called_malignant)} of refits (90% range of probability {edge.p_low:.2f} to {edge.p_high:.2f}).",
      "This extends the submission's coefficient stability study to individual cases."], None, ["20_explanation_stability.png"]),
    ("22. From-scratch training curves", "Scaling decides whether gradient descent arrives",
     ["The class is loaded from the submitted notebook, C = 0.1, at most 20,000 iterations.",
      f"Standardized: iterations to within 0.0001 of the optimum fall from {std.loc[0.01, 'iterations_to_gap']:.0f} (rate 0.01) to {std.loc[1.0, 'iterations_to_gap']:.0f} (rate 1).",
      f"Raw features: none of the {len(raw)} rates tested got that close; large rates ended far from the optimum.",
      "Raw and standardized fits have different optima, so each is compared with its own."], None, ["22_learning_rates.png"]),
    ("29. Model card", "A model card states the limits",
     ["docs/MODEL_CARD.md: intended use, data, measured performance and prohibited uses."], None, []),
]
method = [f"{info['n']} biopsies, {info['malignant']} malignant; stratified 80/20 split, seed 42.",
          "Logistic Regression: scaled features, C = 0.1. Tree: Gini, depth 4, at least 16 samples per leaf.",
          f"Reproduced: {base.loc[LR, 'accuracy']:.3f} and {base.loc[DT, 'accuracy']:.3f} test accuracy.",
          "The submission's abstract and conclusion give 0.983 for Logistic Regression; its tables give 0.982 (112 of 114 = 0.9825)."]
covered = ["The submission already reports a 0.98 recall threshold, a cost-ratio view and an error analysis; experiments 2 and 12 overlap with these.",
           "It also has coefficient stability, bootstrap and exact confidence intervals, McNemar's test, permutation importance by group and from-scratch solver checks."]
limits = ["Coursework on a small research dataset from one source. Not for clinical use.",
          f"The test set has {info['test_malignant']} malignant cases, so one case moves recall by about 0.024.",
          "The submission opened the test set once. These extensions reuse it, so their test results are exploratory.",
          "Many comparisons, no correction for multiple testing. Repeated splits overlap."]
concl = ["Logistic Regression's lead over the tree held across splits, training sizes and label noise.",
         "An SVM matched it; more complex models did not improve on it.",
         f"The test set's zero-miss result did not carry over: nested CV still missed about {nt.loc['1.0', 'false_neg']:.0f} of {info['malignant']} cancers.",
         "None of this shows the model is ready for patients."]

CAPTION = {
    "07_training_size.png": f"At 100 samples: {size.loc[100, LR]:.3f} against {size.loc[100, DT]:.3f}. At 30, the tree cannot split (16 samples per leaf).",
    "02_recall_threshold.png": f"Thresholds set on training data; the {zero.target_recall} recall target was picked after seeing test results (see 18).",
    "13_counterfactuals.png": "One feature at a time, within training range. Unrealistic when features are correlated.",
    "14_not_sure.png": "Cut-off 0.10 / 0.90, picked from seven after seeing results: illustrative only (see 18).",
    "18_nested_threshold.png": f"Chosen inside each training fold; mean of 10 passes over all {info['n']} cases.",
    "20_explanation_stability.png": f"All signs held in 500 refits. Borderline case called malignant in {pc(edge.share_called_malignant)} of them.",
    "22_learning_rates.png": "The from-scratch class from the submission, C = 0.1, at most 20,000 iterations.",
    "15_conformal.png": "200 splits. At 98%, too few calibration cancers: malignant is always included.",
    "11_explanations.png": "Coefficient times standardized value. Correlated features share credit; not causes.",
}
d = Deck()
d.title_slide("Extension of CSI 5170/4170 Homework 1  |  Manidip Debnath  |  Not for clinical use")
d.bullets("Does the winner stay the winner?", ["Is the result reliable?", "Can a prediction be explained?", "What would help in practice?"],
          [(str(info["n"]), "biopsies"), (str(info["malignant"]), "malignant"), ("20", "experiments")])
d.image("One baseline, three groups of tests", ROOT / "assets/pipeline.png")
d.bullets("The baseline is reproduced", method)
for heading, title, items, rows, figs in ITEMS:
    for name in figs:
        d.chart(title, name, CAPTION.get(name, items[0]))
    if rows and not figs:
        d.table(title, rows, items[0])
    elif not figs:
        d.bullets(title, items)
d.bullets("What the submission already covered", covered)
d.bullets("What these tests cannot show", limits)
d.bullets("Logistic Regression's lead holds up", concl,
          [(f"{lr_folds}/50", "folds ahead of the tree"), (f"{wins}/200", "splits won"), (f"{nt.loc['0.99', 'recall']:.1%}", "recall at the 0.99 target, nested CV")])
d.save(ROOT / "docs/HW1_Extension_Slides.pptx")

SECTIONS = [("Method and reproduction", method, None, [])] + [(h, b, r, f) for h, _, b, r, f in ITEMS] + [
    ("Overlap with the submission", covered, None, []), ("Limitations", limits, None, []), ("Conclusion", concl, None, [])]
report(ROOT / "docs/HW1_Extension_Report.pdf", "How far does the breast cancer model comparison hold?",
       "Manidip Debnath, Oakland University, manidipdeb@oakland.edu<br/>CSI 5170/4170 HW1 extension (student coursework, not for clinical use)", SECTIONS)

summary = md_table([["Experiment", "Finding"]] + [[h, t] for h, t, *_ in ITEMS])
parts = []
for heading, items, rows, figs in SECTIONS:
    part = f"### {heading}\n" + "\n".join(f"- {i}" for i in items)
    if rows:
        part += "\n\n" + md_table(rows)
    part += "".join(f"\n\n![{heading}](figures/{n})" for n in figs)
    parts.append(part)
(ROOT / "README.md").write_text(f"""<p align="center"><img src="assets/banner.png" alt="Oakland University student course project banner" width="100%"></p>

# Logistic Regression vs Decision Tree for Breast Cancer Diagnosis

Oakland University, CSI 5170/4170 Machine Learning, Fall 2026, Homework 1. Author: **Manidip Debnath** (manidipdeb@oakland.edu).

> **Student coursework. Not a medical tool and not for clinical use.** Not an official Oakland University publication; the OU name and logos identify the course only and remain the university's trademarks.

The submission compares Logistic Regression and a Decision Tree, each with scikit-learn and from scratch, on the Wisconsin Diagnostic data. This repository adds 20 experiments and a [model card](docs/MODEL_CARD.md). Some overlap with the submission; see "Overlap with the submission" below.

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | The files in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: extension experiments, code, notebook, report, slides, tests and documentation |

## Pipeline
![Pipeline](assets/pipeline.png)

## Findings at a glance
{summary}

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original HW1 files: notebook, reports, figures |
| `src/` | Experiments and generators |
| `notebooks/HW1_extensions.ipynb` | Executed extension notebook |
| `results/`, `figures/` | Numbers and plots |
| `docs/` | Report, slides, demo page, scope, project map, brainstorm, test report, model card |
| `tests/` | Tests of the experiment logic |

## Run
The dataset ships with scikit-learn.
```
pip install -r requirements.txt
python src/experiments.py
python src/experiments_more.py
python src/make_figures.py
pytest -q tests
```

## Details
""" + "\n\n".join(parts) + "\n\nAI assistance (Claude) was used to build the extension.\n")

t = base.loc[LR]
(ROOT / "docs/MODEL_CARD.md").write_text(f"""# Model card: HW1 logistic regression

**Status: student coursework. Not a medical device.**

## Model
Logistic regression with L2 penalty (C = 0.1) on 30 standardized measurements. Output: a score for "malignant".

## Intended use
Learning and demonstrating classification methods.

## Do not use for
Diagnosis, screening, triage, reassurance, or any decision about a real person.

## Data
Breast Cancer Wisconsin (Diagnostic): {info['n']} cases, {info['malignant']} malignant, measurements computed from digitized fine needle aspirate images. One historical source. No external validation. The data used here has no age, ancestry or other patient attributes, so performance across groups is unknown.

## Performance
| Measure | Value |
|---|---|
| Test accuracy ({info['n_test']} cases) | {t.accuracy:.3f} |
| Test recall ({info['test_malignant']} malignant) | {t.recall:.3f} |
| Test precision | {t.precision:.3f} |
| Test ROC-AUC | {t.auc:.3f} |
| Nested CV recall at threshold 0.5 | {nt.loc['default 0.5', 'recall']:.3f} |
| Nested CV recall, 0.99 target | {nt.loc['0.99', 'recall']:.3f}, with {nt.loc['0.99', 'false_pos']:.1f} false alarms of {benign} |

Nested CV here fixes C = 0.1, which the submission chose using its training split, so it may be slightly optimistic.

## Known limits
- It misses cancers. No tested threshold target removed all misses in nested cross-validation.
- Features are strongly correlated, so single coefficients and contributions are not causes.
- Performance on other scanners, laboratories or populations is unknown.
- The six-feature demo page is a different, smaller model (test recall {demo['test']['recall']:.3f}).
""")

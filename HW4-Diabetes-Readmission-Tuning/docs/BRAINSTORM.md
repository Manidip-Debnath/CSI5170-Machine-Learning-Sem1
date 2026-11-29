# Brainstorm — what this repository should be

> Written *before* the repository was assembled. It records the ideas considered, what was kept, and what was left out, so the structure in [`PROJECT_MAP.md`](PROJECT_MAP.md) and the limits in [`SCOPE.md`](SCOPE.md) have a visible reason.

## 1. Who will open this repository?

| Reader | What they want in the first 60 seconds | Where we put it |
|---|---|---|
| Course instructor / grader | The deliverables, and proof each rubric item is met | `README.md` rubric table → notebook §-map |
| A classmate or future student | How to run it and what to expect | `docs/REPRODUCE.md`, `requirements.txt` |
| A recruiter or reviewer | A readable story with numbers and honest caveats | `README.md` results table, `slides/`, `paper/` |
| Future me | Why each decision was taken | `docs/METHODOLOGY.md`, this file |

## 2. Core idea

One public dataset (Diabetes 130-US Hospitals), one question — **does hyperparameter tuning really help, and for whom?** — answered with a protocol that does not flatter the result: patient-grouped splits, leak-free pipelines, a test set used once within this extension, patient-cluster bootstrap intervals, and a nested-CV check of the tuning gain.

## 3. Ideas considered

| # | Idea | Decision | Why |
|---|------|----------|-----|
| 1 | Ship only the notebook | Rejected | Graders and readers also need the report, the figures, a slide deck and a map of the files |
| 2 | Ship notebook + executed notebook + outputs + IEEE paper + slides + docs | **Kept** | Everything needed to read, verify and reproduce the work |
| 3 | Commit the raw dataset | **Kept (revised)** | First rejected to keep the repo light, then included: 18 MB, CC BY 4.0 allows redistribution with attribution, and the notebook runs without a download |
| 4 | Commit `final_model.joblib` | Rejected | Pickles are version-fragile and unsafe to load from unknown sources; the notebook rebuilds it in minutes |
| 5 | Public repository | **Kept (owner's decision)** | Published as a public coursework portfolio; the README states it is coursework and not an official OU repository |
| 6 | OU banner with the supplied logos | **Kept** | Marks it clearly as an Oakland University course project. A disclaimer says it is not an official OU repository |
| 7 | Slide deck as `.pptx` | **Kept** | Editable, 15 slides, same numbers as the paper |
| 8 | Hide the weak spots (tiny gains, resampling not chosen) | Rejected | They are part of the finding; the docs state them plainly |
| 9 | A web demo / dashboard app | Out of scope (see future work) | The static EDA dashboard (`outputs/dashboard_eda.html`) covers the course need |
| 10 | CI that re-runs the 90-minute notebook | Rejected | Too slow; instead a fast smoke test (`HW4_FAST=1`, ~6 min) is documented |

## 4. Structure decided

```
README.md  ·  LICENSE  ·  requirements.txt  ·  .gitignore
assets/     OU logos (as supplied) + generated banner
docs/       BRAINSTORM · PROJECT_MAP · SCOPE · METHODOLOGY · RESULTS · REPRODUCE
notebooks/  clean source · executed (with outputs) · HTML copy
src/        the notebook as one script + the notebook builder
scripts/    run the notebook · build the PDF report · build the slide deck
tests/      unit, white-box, black-box and fuzz tests that exec the notebook's own code
outputs/    CSV tables, figures, EDA dashboard, analysis summary of the final run
paper/      IEEE-format LaTeX source + figures (compile on Overleaf)
slides/     PowerPoint deck
data/       where to put the dataset (+ download instructions)
```

## 5. Extension ideas for later (not built, listed honestly)

1. Nested cross-validation for **all** eight models, not only the chosen one.
2. Probability calibration (isotonic / Platt) before any deployment claim.
3. SHAP explanations for the chosen boosted model.
4. Temporal validation (train on early years, test on later ones) — the data span 1999–2008.
5. Fairness audit with confidence intervals per subgroup, not only point estimates.
6. Bayesian optimisation (Optuna) versus random search at equal budgets.
7. A tiny Streamlit app that scores a synthetic patient (with a clear "not clinical advice" banner).

## 6. Risks and how the repository handles them

| Risk | Handling |
|---|---|
| Looks like an official university repository | Disclaimer in the README and `assets/README.md`; logos used as supplied for identification only |
| Academic-integrity concerns for a graded assignment | The repository is public; the README states it is coursework by its author, with sources and licence. Later students should write their own solution |
| Numbers drifting between paper, slides and notebook | All three were generated from the same run (`full_run12`, seed 42); `docs/RESULTS.md` is the single numeric source |
| Someone treats the model as clinical software | Scope document says: research/education only |


---

# Part II — Advanced brainstorm (research directions)

> Part I was about *packaging* the work. Part II asks *what a stronger study would do next*. Every idea has a hypothesis, a test that could prove it wrong, a rough cost and the result that would change the conclusions. Nothing here is claimed as a result.

## 7. What the current results leave open

| Observation (from `docs/RESULTS.md`) | Open question |
|---|---|
| Tuned test PR-AUC is about 0.23 against a 0.114 base rate | Is the ceiling set by the features, the labels or the models? |
| Tuning gain is positive but small, and the XGBoost / LightGBM pick flips between runs | Is the gain real once search noise is controlled? Is the tie-break rule itself a source of variance? |
| SMOTE and under-sampling lowered PR-AUC in 6 of 6 cases | Is that specific to this data, or to PR-AUC as the selection metric? |
| Threshold chosen with an assumed 5:1 cost ratio | How sensitive is the operating point to that assumption? |
| Subgroup check is descriptive | Do performance gaps survive confidence intervals? |

## 8. Idea bank, scored

Scores are 1 (low) to 5 (high) and are planning estimates, not measurements.

| # | Idea | Hypothesis (falsifiable) | Value | Effort | Risk of null result |
|---|------|--------------------------|:--:|:--:|:--:|
| A | **Search-noise study**: repeat the whole tuning with 10 seeds | The XGBoost vs LightGBM ranking is within seed noise (rank-flip rate above 20%) | 5 | 2 | 2 |
| B | **Equal-budget comparison**: random search vs Optuna (TPE) vs successive halving at the same wall-clock | Model-based search beats random search by under 0.005 PR-AUC | 4 | 3 | 4 |
| C | **Nested CV for all eight models** | Nested estimates are 0.005 to 0.02 lower than the tuning-CV scores for the booster family | 4 | 4 | 2 |
| D | **Calibration**: isotonic vs Platt, report Brier, ECE and reliability curves | Boosters with `scale_pos_weight` above 1 are badly calibrated; calibrating improves Brier without changing PR-AUC | 5 | 2 | 1 |
| E | **Decision-curve analysis** and a cost-ratio sweep (1:1 to 20:1) | The model beats "flag everyone" and "flag no one" only in a narrow band of thresholds | 5 | 2 | 2 |
| F | **Temporal validation** by admission period | Performance drops when training on early and testing on late encounters | 3 | 3 | 3 |
| G | **Leakage stress test**: drop discharge-disposition-derived features, then repeat | Most of the signal comes from prior-utilisation counts, not from the current stay | 4 | 2 | 2 |
| H | **SHAP** global and local explanations, compared with permutation importance | The two rankings agree on the top 5 features; they disagree for correlated pairs | 3 | 3 | 3 |
| I | **Subgroup CIs**: bootstrap by patient within race, gender, age band | At least one gap is not significant once intervals are shown | 4 | 2 | 3 |
| J | **Stacking** with out-of-fold predictions instead of soft voting | Stacking adds under 0.005 PR-AUC over the soft-vote ensemble | 3 | 3 | 4 |
| K | **Target variants**: 30-day vs any readmission vs early (under 30 d) only | Task difficulty (not the model) explains the low PR-AUC | 3 | 2 | 2 |
| L | **Learning curves**: PR-AUC vs training size | The curve is still rising at 60k rows, so more data would help | 3 | 1 | 2 |
| M | **Cost-sensitive learning** instead of resampling | Class weights match the best resampling without synthetic rows | 3 | 2 | 3 |
| N | **Streamlit demo** on synthetic patients | Not a science question; a communication aid only | 2 | 3 | 1 |

## 9. Recommended order (a realistic next release)

1. **A, D, E first.** They are cheap and they change what a reader can safely conclude (is the winner real, are the probabilities usable, does a threshold help at all).
2. **G, I, K next.** They test whether the signal is what we think it is and whether fairness claims hold.
3. **B and C** need long compute; run them over a weekend and report budgets.
4. **Leave out for now:** N (demo) and J (stacking), unless the earlier steps show headroom.

## 10. Experiment cards (how each would be run)

**A: Search-noise study.** Re-run `run_notebook.py` with seeds 1 to 10 (about 90 min each, so one machine-day). Record the chosen model, its validation PR-AUC and its test PR-AUC. Report mean, SD, and how often each model is chosen. *Would change my mind:* if one model is chosen in at least 9 of 10 seeds, the near-tie noted in the paper is not a concern.

**D: Calibration.** Fit isotonic and sigmoid calibrators on the validation fold only, evaluate on test. Report Brier, ECE (10 equal-mass bins) and reliability plots, with and without `scale_pos_weight`. *Would change my mind:* if calibration does not improve Brier, the raw scores are already usable.

**E: Decision curves.** Net benefit across thresholds 0.01 to 0.5, plus the cost-ratio sweep. *Would change my mind:* if net benefit is positive over a wide threshold band, a screening use is more plausible than the current reading.

**G: Leakage stress test.** Remove disposition and prior-visit features in groups, re-tune with a small fixed budget, compare. *Would change my mind:* if performance collapses when one group is removed, the model leans on a proxy that may not exist at prediction time.

**I: Subgroup CIs.** Patient-cluster bootstrap inside each subgroup, 1,000 resamples, report the difference with a 95% interval and add a multiple-comparison note.

## 11. Threats to validity to keep visible

- **Label noise.** A 30-day readmission depends on events the data do not record (outpatient care, social factors).
- **Single hospital-system period.** 1999 to 2008 in 130 US hospitals; practice patterns have changed.
- **Metric choice.** PR-AUC rewards ranking at low recall; a clinical use might need a fixed-recall operating point.
- **Assumed costs.** The 5:1 cost ratio is an assumption. Idea E exists to stop depending on it.
- **Multiple comparisons.** Eight models, hundreds of configurations. The nested CV and the one-SE rule reduce, but do not remove, selection optimism.

## 12. What would make this a stronger portfolio piece

1. A single `make` target per experiment card, each writing one CSV into `outputs/`.
2. A "claims table" in the README: each claim, the file that supports it, and the experiment that could overturn it.
3. A short release note per experiment (`CHANGELOG.md`) so readers see the study improve over time.
4. Keep negative results. A null result for ideas B, J or M is still a result.

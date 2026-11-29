# Scope

## Goal
Compare eight classifiers on 30-day readmission prediction, with default and tuned hyper-parameters, under an evaluation protocol that avoids leakage and optimism, and report honestly whether tuning helped.

## In scope
- One dataset: Diabetes 130-US Hospitals, 1999–2008 (UCI #296); target = readmitted within 30 days.
- Data audit, cleaning, feature engineering, patient-grouped 60/20/20 split, leak-free preprocessing.
- Eight models from five families, library defaults and tuned versions; grid search (LR, DT) and randomised search (others) with 3-fold patient-grouped CV, PR-AUC as criterion.
- Class-imbalance handling: class weights, under-sampling, SMOTE; threshold tuning on validation (max-F1 and 5:1 cost).
- Selection by the one-standard-error rule; soft-vote ensemble; nested CV for the chosen model.
- One test-set evaluation within this extension (the same test set the submission had already scored), with patient-cluster bootstrap intervals, permutation importance and a subgroup check.
- Deliverables: executed notebook, outputs, IEEE-format paper, slide deck, documentation.

## Out of scope (listed, not hidden)
- Clinical deployment, calibration, decision-curve analysis, SHAP explanations.
- Temporal validation (train early / test late) and external validation on other hospitals.
- Nested CV for every model (only the chosen model is nested).
- Free-text or longitudinal patient models; deep-learning architectures beyond one MLP.
- A fairness certification — the subgroup table is a coarse screen only.

## Assumptions
- A 5 : 1 false-negative : false-positive cost ratio (not a measured clinical cost).
- ICD-9 codes mapped to eight clinical groups; encounters ending in death / hospice removed (cannot be readmitted).
- Single random seed (42); intervals capture test-set sampling noise, not split-to-split variance.

## Known limitations
- Absolute performance is modest (PR-AUC 0.231 vs. base rate 0.114; ROC-AUC 0.67), typical for administrative readmission data.
- XGBoost and LightGBM are practically tied; the one-SE rule breaks ties by measured run time, so the pick can flip between runs.
- One optimum (logistic regression C = 100) sits at the edge of its range (no effect on validation PR-AUC).
- Data are from 1999–2008 and 130 US hospitals: external validity unknown.

## Ethics and use
Public, de-identified data. Race, gender and age are sensitive attributes. Models are for education only and must not be used for clinical decisions. The repository is student coursework, not an official OU product.

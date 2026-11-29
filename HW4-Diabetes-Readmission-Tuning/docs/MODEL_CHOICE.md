# How robust is the model choice?

Short answer: **the choice among the top boosted/tree models is a near-tie, and none of the study's conclusions depend on it.** All figures below come from `outputs/tuned_validation.csv`, `outputs/test_results.csv` and `docs/RESULTS.md` (one run, seed 42).

## What was chosen, and by what rule
Rule (fixed before looking at test data): take every model whose validation PR-AUC is within one standard error (0.0093) of the best single model, then pick the one with the shortest measured run time.

| Model | Validation PR-AUC | Test PR-AUC (tuned) |
|---|---|---|
| Extra Trees | 0.2326 | 0.228 |
| XGBoost (**chosen**) | 0.2321 | 0.231 |
| LightGBM | 0.2302 | 0.231 |
| HistGradientBoosting | 0.2251 | 0.228 |
| Random Forest | 0.2233 | 0.225 |
| Soft-vote ensemble (top 3) | 0.2365 | 0.235 |

## Why this is a near-tie
- On validation the best single model leads XGBoost by 0.0005, about 5 % of one standard error (0.0093).
- XGBoost and LightGBM differ on test by less than 0.001. The chosen model's 95 % patient-cluster interval on test is 0.214 to 0.253, which contains every tuned tree/boosted model above.
- XGBoost won the tie-break by about 26 s of wall-clock time (564 s vs 590 s). Run time varies with machine load, so an earlier full run of the same code picked LightGBM. The tie-break is therefore not reproducible to the second.

## What is *not* a tie
- The soft-vote ensemble scores higher than XGBoost on test by +0.0036 (paired 95 % CI +0.0006 to +0.0065). That is statistically distinguishable from zero but small, and the ensemble costs three models at inference time, so it was not chosen. A reader who values the last 0.004 PR-AUC could reasonably pick it.
- Decision tree, MLP and logistic regression are clearly lower (test 0.195 to 0.206).

## What would settle it
A seed-noise study (repeat the full tuning with 10 seeds and count how often each model is picked). It costs about one machine-day and is listed as idea A in `BRAINSTORM.md`. Until it is run, treat "XGBoost" as "one of four equivalent models".

## Does the headline conclusion depend on the pick?
No. The tuning gain was positive for seven of eight models on validation (logistic regression: -0.0002), and the nested-CV gain for the chosen model was positive in 3 of 3 outer folds. Swapping XGBoost for LightGBM or Extra Trees would change the reported test PR-AUC by at most 0.003.

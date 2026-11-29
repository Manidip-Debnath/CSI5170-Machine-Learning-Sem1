
### 14.1 How did tuning affect performance?
* Tuning improved validation PR-AUC for **7 of 8** models. The largest gain was **Decision Tree** (+0.078); the smallest (or negative) was **Logistic Regression** (-0.000).
* Average gain by model family (Δ PR-AUC / Δ best-F1): **single tree** +0.078 / +0.071; **neural net** +0.051 / +0.046; **bagging** +0.034 / +0.022; **boosting** +0.011 / +0.009; **linear** -0.000 / -0.001.
  High-variance learners (single tree, bagging, MLP) are the ones that can be *regularised* by tuning; models that were already regularised (logistic regression, defaults of boosting) have little to gain.
* Models that did **not** improve (Logistic Regression): their default settings were already close to optimal, the search ran on the whole training set, and the CV spread in Fig. 12 shows that many configurations are statistically tied — so these changes are within noise, not proof that tuning 'hurts'.
* Mean recall at the default 0.5 threshold is **0.04** for the baselines and **0.01** for the tuned models. Either way it is near zero, because with only ~11 % positives almost no patient reaches probability 0.5 (class weights change this only if they were selected); with the threshold tuned on validation the models operate at a far better precision/recall balance than any default.
* On the held-out test set the chosen model **XGBoost** reached PR-AUC **0.231** (95 % patient-cluster CI 0.214–0.253) versus **0.205** for its untuned baseline, ROC-AUC 0.670, recall 0.37 and precision 0.22 at the validation-chosen threshold.
  A random classifier has PR-AUC ≈ 0.114, so the model is clearly informative — but absolute scores are modest, which is typical for readmission prediction from administrative data.
* On the test set the best **untuned** model (HistGradientBoosting) already reaches PR-AUC **0.226**, versus **0.231** for the tuned XGBoost: tuning mostly let weaker or high-variance models **catch up** with strong defaults; it did not raise the ceiling.
* For the chosen model itself, tuning changed test PR-AUC by **+0.026** (0.205 → 0.231). The paired patient-cluster bootstrap interval of this difference excludes 0 (95 % CI +0.018 to +0.036), so tuning gave a statistically reliable gain for the chosen model on the test set (§13). It is modest in absolute terms, and the best untuned model is still competitive, but it is not zero.
* **Nested cross-validation (§12b).** Repeating the entire tuning procedure inside three outer patient-grouped folds (so the search never sees the fold it is scored on), tuning changed PR-AUC of **XGBoost** by **+0.0270** on average (SD across folds 0.0040; positive in 3 of 3 outer folds). This unbiased estimate points the same way as the test-set comparison: the gain for this model is real but small. (Inner searches use 2-fold CV on two thirds of the training set, so their internal scores are not directly comparable with the outer-test scores.)
* **Evidence on the tuning criterion (§11a).** On the 3-fold patient-grouped CV used for the search (whole training set), the best searched configuration beat the library defaults for **8 of 8** models, including the chosen **XGBoost** (+0.0304 PR-AUC, +15.5 %); mean gain +0.0298. Best-of-N CV scores are optimistically biased, so the held-out validation/test numbers above are the unbiased comparison; they show the same ordering (large gains for trees, bagging and MLP; near-zero for already-regularised boosters).
* Permutation importance on the validation set ranks `discharge_disposition_id`, `number_inpatient`, `payer_code` as the strongest predictors, in line with the exploratory plots (§7): where the patient goes next and how often they were hospitalised before matter most.

### 14.2 Accuracy vs computational cost
* Best single model on validation: **Extra Trees** (PR-AUC 0.233, fit 30s, search 765s).
  Cheapest single model within one standard error (0.0093) of it: **XGBoost** (PR-AUC 0.232, fit 4s, search 559s).
* Total search time across all 8 models: **79.0 min** on 59,605 rows with 3-fold grouped CV; the grid-vs-random experiment shows that evaluating a quarter of the grid reached **99.1 %** of the exhaustive optimum (§11).
* The running-best curves (Fig. 12) flatten after a handful of configurations: **most of the benefit of tuning arrives early**, the rest is diminishing returns.

### 14.3 Model recommendation
1. **Primary model: XGBoost.** Rule (one-standard-error): the cheapest single model whose validation PR-AUC lies within one bootstrap standard error (0.0093) of the best single model (Extra Trees, 0.233). It scores 0.232 on validation and **0.231** on the untouched test set.
2. **The ranking among the top models is not statistically reliable.** The gap between the highest-scoring single model and the chosen one is 0.0006, below one SE, and the test-set bootstrap (§13) gives the same message. The choice is therefore made on cost, not on the third decimal.
3. **Ensemble:** averaging the three best tuned models reached validation PR-AUC 0.236 — no reliable gain over the best single model, while costing about three times as much to serve.
4. **If the clinical team needs readable coefficients:** logistic regression (PR-AUC 0.202) is the interpretable fallback, at the price of 0.031 PR-AUC.
5. **Threshold:** choose it from the cost of errors, not from 0.5. With a 5:1 cost ratio the cost-optimal threshold on validation is **0.180** versus **0.155** for best F1.
6. **Tuning versus careful defaults.** The best *untuned* model (LightGBM) scores 0.229 validation PR-AUC against 0.232 for the chosen tuned XGBoost; the gap (-0.003) is smaller than one standard error (0.0093). On this task modern boosters with default settings are already close to the ceiling, so the main value of tuning is to bring weaker or high-variance learners (trees, bagging, MLP) up to that level and to show that the ceiling is flat.
7. **Resampling inside the final selection.** The best resampled variant, **LightGBM + SMOTE 1:2**, is a candidate next to the eight tuned models: validation PR-AUC 0.220 (class-weight version 0.230), test PR-AUC 0.224 (class-weight version 0.231). The difference is outside one standard error (0.0093). It competes in the one-standard-error selection like every other single model; it was not selected because it is neither better nor cheaper than its class-weight twin, i.e. resampling adds no information beyond class weights and a tuned threshold.

### 14.4 Limitations and threats to validity
* Data are from 1999–2008, 130 US hospitals; practice patterns and coding have changed — external validity is unknown.
* Only the first admission features are used; no temporal model of a patient's history (patients with several encounters were kept apart by the grouped split, which is the conservative choice).
* Hyper-parameter search used the whole training set but only 20-80 random draws per large space; a longer search might add a little.
* The 5:1 cost ratio is an assumption, not a measured clinical cost.
* Race, gender and age are sensitive attributes. The subgroup table (§13) should be read as a check for large gaps, not as a fairness certification.
* Bootstrap intervals quantify test-set sampling noise only, not the variance due to the random split.

### 14.5 Future work
Target/ordinal encodings and diagnosis-code embeddings; calibration (isotonic/Platt) before deployment; nested CV for a fully unbiased estimate; SHAP explanations for clinicians; temporal validation (train on early years, test on later years).

# Methodology — decisions and reasons

| Step | Decision | Why |
|---|---|---|
| Target | `readmitted == "<30"` (11.4 % positive) | Standard quality indicator; strongly imbalanced |
| Rows | Remove 2,426 encounters ending in death / hospice | These patients cannot be readmitted (label impossible) |
| Columns | Drop `weight` (96.9 % missing); "Missing" level for `medical_specialty` (49 %), `payer_code` (40 %), `race` | Missingness is informative; dropping rows would bias |
| Near-constant | 15 medication columns >99 % identical → two counts (active, changed) | Removes noise, keeps the signal |
| Diagnoses | ICD-9 (≈ 700 codes per column) → 8 clinical groups | Cardinality control |
| Outliers / skew | Winsorise at train 0.1 / 99.9 pct, then Yeo–Johnson | Heavy-tailed counts (e.g. skew 22.9) |
| Split | `StratifiedGroupKFold` on `patient_nbr` → 60/20/20 | 46 % of encounters belong to repeat patients — a row split would leak |
| Preprocessing | sklearn `Pipeline` / `ColumnTransformer`, fitted on training folds only | No leakage, also inside CV |
| Metric | PR-AUC (average precision); ROC-AUC, F1, MCC as support | Accuracy is uninformative at 89 % negatives |
| Imbalance | Class weights as a hyper-parameter; resampling (under, SMOTE 1:2) studied separately and on the tuned top-3 | Resampling only inside training folds (imblearn pipelines) |
| Search | Grid (LR 28, DT 300), random (RF/ET 28, MLP 20, boosters 80); 3-fold grouped CV on the whole training set; `refit="ap"` | Random search spends compute efficiently (25 % of the DT grid reached 99.1 % of the optimum) |
| Defaults | Scored as an extra candidate in every search | A "tuned" model can never look better only because defaults were not tried |
| Thresholds | Chosen on validation (max-F1; or cost 5 : 1), then frozen | Never 0.5; the test set cannot influence them |
| Selection | One-standard-error rule: cheapest single model within 1 SE (0.0093) of the best | The ranking inside the band is not statistically reliable |
| Nested CV | 3 outer grouped folds; inner random search (20 draws, 2-fold) | Unbiased estimate of the tuning gain for the chosen model |
| Test | Scored once in this extension (the submission had scored the same set); 200 patient-cluster bootstrap resamples; paired bootstrap for tuning gain | Encounters of one patient are resampled together |
| Interpretation | Permutation importance on validation; subgroup recall / ROC by race, gender, age | Coarse check, not a fairness certification |

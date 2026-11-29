# Results — the single numeric source

All numbers come from **one executed run** (`notebooks/HW4_Manidip_Debnath_executed.ipynb`, seed 42, Python 3.13, pandas 3.0, scikit-learn 1.9, 93.5 min, 0 errors). The paper, the slides and the README quote these tables. CSV originals are in [`../outputs/`](../outputs/).

## Data
101,766 encounters (71,518 patients) → 99,340 after removing 2,426 expired / hospice discharges · 38 features (159 after encoding) · positive rate 11.4 % · split 59,605 / 19,868 / 19,867, patient-disjoint.

## 1. Defaults vs tuned — validation set (`baseline_vs_tuned_validation.csv`)
| model | baseline PR-AUC | tuned PR-AUC | Δ PR-AUC | baseline best-F1 | tuned best-F1 | search s |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.2019 | 0.2016 | -0.0002 | 0.2826 | 0.2819 | 292 |
| Decision Tree | 0.1216 | 0.1997 | 0.0782 | 0.2045 | 0.2758 | 1109 |
| Random Forest | 0.1963 | 0.2233 | 0.0270 | 0.2653 | 0.2866 | 544 |
| Extra Trees | 0.1914 | 0.2326 | 0.0412 | 0.2649 | 0.2879 | 765 |
| HistGradientBoosting | 0.2237 | 0.2251 | 0.0014 | 0.2849 | 0.2841 | 635 |
| XGBoost | 0.2020 | 0.2321 | 0.0301 | 0.2670 | 0.2867 | 559 |
| LightGBM | 0.2295 | 0.2302 | 0.0007 | 0.2812 | 0.2884 | 586 |
| MLP (neural net) | 0.1500 | 0.2006 | 0.0506 | 0.2285 | 0.2747 | 249 |

Seven of eight models improved on validation; logistic regression changed by −0.0002. Tuning time: 79 min in total.

## 2. Searched vs default on the CV used for the search (`cv_default_vs_tuned.csv`)
| model | default CV PR-AUC | best searched CV PR-AUC | gain |
|---|---|---|---|
| Logistic Regression | 0.1894 | 0.1898 | 0.0004 |
| Decision Tree | 0.1212 | 0.2032 | 0.0820 |
| Random Forest | 0.1987 | 0.2236 | 0.0249 |
| Extra Trees | 0.1874 | 0.2238 | 0.0363 |
| HistGradientBoosting | 0.2217 | 0.2225 | 0.0007 |
| XGBoost | 0.1960 | 0.2265 | 0.0304 |
| LightGBM | 0.2203 | 0.2268 | 0.0066 |
| MLP (neural net) | 0.1446 | 0.2014 | 0.0568 |

Best-of-N CV scores are optimistically biased (winner's curse); validation / test are the unbiased comparison.

## 3. Selection (validation)
Highest validation PR-AUC: soft-vote ensemble 0.2365; best single model: Extra Trees 0.2326. One-standard-error band (SE 0.0093): Extra Trees, XGBoost, LightGBM, HistGradientBoosting → cheapest = **XGBoost** (search + fit 564 s; LightGBM 590 s is practically tied).
Chosen XGBoost parameters: `max_depth=5, n_estimators=199, learning_rate=0.0448, colsample_bytree=0.6948, subsample=0.9389, min_child_weight=1, reg_lambda=0.0108, scale_pos_weight=1`.

## 4. Test set (`test_results.csv`, thresholds frozen on validation)

Scored once within this extension. The submission had already scored the same test set, so this is a second look.

| model | threshold | precision | recall | f1 | roc_auc | pr_auc | mcc |
|---|---|---|---|---|---|---|---|
| Logistic Regression [baseline] | 0.1310 | 0.1860 | 0.5030 | 0.2710 | 0.6530 | 0.1940 | 0.1510 |
| Decision Tree [baseline] | 0.0000 | 0.1140 | 1.0000 | 0.2050 | 0.5300 | 0.1220 | 0.0000 |
| Random Forest [baseline] | 0.1600 | 0.1890 | 0.4370 | 0.2640 | 0.6440 | 0.2020 | 0.1420 |
| Extra Trees [baseline] | 0.1600 | 0.1860 | 0.4440 | 0.2620 | 0.6350 | 0.1890 | 0.1390 |
| HistGradientBoosting [baseline] | 0.1470 | 0.2140 | 0.3960 | 0.2780 | 0.6620 | 0.2260 | 0.1630 |
| XGBoost [baseline] | 0.1110 | 0.1790 | 0.5650 | 0.2710 | 0.6550 | 0.2050 | 0.1530 |
| LightGBM [baseline] | 0.1400 | 0.2060 | 0.4300 | 0.2780 | 0.6640 | 0.2250 | 0.1610 |
| MLP (neural net) [baseline] | 0.0150 | 0.1330 | 0.6130 | 0.2180 | 0.5710 | 0.1440 | 0.0620 |
| Logistic Regression [tuned] | 0.1340 | 0.1880 | 0.4940 | 0.2720 | 0.6530 | 0.1950 | 0.1520 |
| Decision Tree [tuned] | 0.1610 | 0.2060 | 0.3780 | 0.2670 | 0.6460 | 0.2060 | 0.1500 |
| Random Forest [tuned] | 0.1380 | 0.2070 | 0.4360 | 0.2800 | 0.6610 | 0.2250 | 0.1640 |
| Extra Trees [tuned] | 0.1410 | 0.2050 | 0.4470 | 0.2810 | 0.6640 | 0.2280 | 0.1650 |
| HistGradientBoosting [tuned] | 0.1410 | 0.2080 | 0.4150 | 0.2770 | 0.6650 | 0.2280 | 0.1610 |
| XGBoost [tuned] | 0.1550 | 0.2220 | 0.3660 | 0.2770 | 0.6700 | 0.2310 | 0.1640 |
| LightGBM [tuned] | 0.1490 | 0.2150 | 0.3880 | 0.2760 | 0.6700 | 0.2310 | 0.1620 |
| MLP (neural net) [tuned] | 0.1350 | 0.1840 | 0.4690 | 0.2640 | 0.6530 | 0.1990 | 0.1410 |
| Ensemble (avg of top 3) [tuned] | 0.1300 | 0.2020 | 0.4980 | 0.2870 | 0.6710 | 0.2350 | 0.1730 |
| LightGBM + SMOTE 1:2 [tuned] | 0.1430 | 0.2010 | 0.4660 | 0.2810 | 0.6660 | 0.2240 | 0.1650 |

**Chosen model (XGBoost, tuned):** PR-AUC 0.231 (95 % patient-cluster CI 0.214–0.253), ROC-AUC 0.670, precision 0.222, recall 0.366 at threshold 0.155 (base rate 0.114). Untuned XGBoost: 0.205 [0.190, 0.220].
**Tuning gain on test:** +0.0261, paired 95 % CI [+0.0175, +0.0359]. **Ensemble − XGBoost:** +0.0036 [+0.0006, +0.0065].
Cost-optimal threshold (5:1) 0.180 vs. best-F1 0.155; cost per 1000 patients 495–503 across the top models.

## 5. Nested cross-validation of the chosen model (`nested_cv_tuning_gain.csv`)
| outer_fold | default_pr_auc | inner_best_cv | tuned_pr_auc | gain |
|---|---|---|---|---|
| 1.0000 | 0.1973 | 0.2212 | 0.2220 | 0.0248 |
| 2.0000 | 0.1920 | 0.2105 | 0.2165 | 0.0245 |
| 3.0000 | 0.1931 | 0.2114 | 0.2247 | 0.0316 |

Mean gain **+0.0270** (SD 0.0040), positive in 3 / 3 outer folds.

## 6. Resampling on the tuned top-3 (`resampling_on_tuned.csv`)
| model | strategy | pr_auc | best_f1 |
|---|---|---|---|
| Extra Trees | class weights / threshold (as tuned) | 0.2326 | 0.2879 |
| Extra Trees | + under-sampling 1:2 | 0.2192 | 0.2864 |
| Extra Trees | + SMOTE 1:2 | 0.2103 | 0.2834 |
| XGBoost | class weights / threshold (as tuned) | 0.2321 | 0.2867 |
| XGBoost | + under-sampling 1:2 | 0.2179 | 0.2872 |
| XGBoost | + SMOTE 1:2 | 0.2178 | 0.2854 |
| LightGBM | class weights / threshold (as tuned) | 0.2302 | 0.2884 |
| LightGBM | + under-sampling 1:2 | 0.2159 | 0.2879 |
| LightGBM | + SMOTE 1:2 | 0.2195 | 0.2863 |

Resampling lowered PR-AUC in 6 / 6 cases; the largest best-F1 difference was 0.0045.

## 7. Search effort
Decision-tree grid: 300 configurations, best CV PR-AUC 0.2032 in 1109 s; a random 25 % (75 configurations) reached 0.2013 (99.1 %) in 290 s.

## 8. Interpretation
Permutation importance (validation, PR-AUC drop): `discharge_disposition_id` 0.061, `number_inpatient` 0.038, `payer_code` 0.010, `medical_specialty` 0.006.
Subgroups (test): recall men 0.379 vs. women 0.355; Caucasian 0.371 vs. African American 0.381; ROC-AUC 0.743 (age < 40) vs. 0.621 (age 80+); "race missing" recall 0.108 (n = 463).

## 9. Red-flag audit (§15)
12 of 14 checks OK, 2 YELLOW, both honest notes: logistic regression C = 100 at the edge of its range; the baseline decision tree outputs only two distinct probabilities.

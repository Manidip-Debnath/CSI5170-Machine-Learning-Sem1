<p align="center"><img src="assets/banner_animated.gif" alt="Oakland University student course project banner" width="100%"></p>

# Logistic Regression vs Decision Tree for Breast Cancer Diagnosis

<p align="center"><img src="assets/animation.gif" alt="Moving the decision threshold changes missed cancers and false alarms" width="85%"></p>

Oakland University, CSI 5170/4170 Machine Learning, Fall 2026, Homework 1. Author: **Manidip Debnath** (manidipdeb@oakland.edu).

> **Student coursework. Not a medical tool and not for clinical use.** Not an official Oakland University publication; the OU name and logos identify the course only and remain the university's trademarks.

The submission compares Logistic Regression and a Decision Tree, each with scikit-learn and from scratch, on the Wisconsin Diagnostic data. This repository adds 20 experiments and a [model card](docs/MODEL_CARD.md). Some overlap with the submission; see "Overlap with the submission" below.

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | The files in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: extension experiments, code, notebook, report, slides, tests and documentation |

## Pipeline
![Pipeline](assets/animated/pipeline.gif)

## Findings at a glance
| Experiment | Finding |
| --- | --- |
| 1 and 5. Nested cross-validation, six model families | Logistic Regression beat the tree in 50 of 50 folds |
| 6. Split lottery | It also won 198 of 200 random splits |
| 7. Smaller training sets | It leads at every training size tested |
| 8. Label noise | It also copes better with wrong labels |
| 9. Measurement noise | Small measurement errors matter little |
| 10. Tree stability | The tree's first split often changes |
| 11. Per-patient explanation | Each prediction can be broken into pushes |
| 12. Error analysis | Logistic Regression missed 2 cancers |
| 13. Counterfactuals | No single change flips 64 of 114 predictions |
| 2. Recall-first threshold | Catching every test cancer cost 7 false alarms |
| 3. Small feature set | Twenty features nearly match all thirty |
| 4. Probability calibration | Isotonic calibration lowers the Brier score |
| 14. A 'not sure' option | Deferring 25 cases left no test errors |
| 15. Conformal prediction | 95% sets give one diagnosis in 97% of cases |
| 16. Decision curve analysis | Logistic Regression's net benefit is never lower |
| 17. Interactive demo | A six-feature demo page |
| 18. Settings chosen inside nested cross-validation | No recall target removed every missed cancer |
| 20. Stability of the explanations | Directions are stable; the top six are not |
| 22. From-scratch training curves | Scaling decides whether gradient descent arrives |
| 29. Model card | A model card states the limits |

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
### Method and reproduction
- 569 biopsies, 212 malignant; stratified 80/20 split, seed 42.
- Logistic Regression: scaled features, C = 0.1. Tree: Gini, depth 4, at least 16 samples per leaf.
- Reproduced: 0.982 and 0.939 test accuracy.
- The submission's abstract and conclusion give 0.983 for Logistic Regression; its tables give 0.982 (112 of 114 = 0.9825).

### 1 and 5. Nested cross-validation, six model families
- 5 folds repeated 10 times, tuning inside each training fold.
- SVM and Logistic Regression are level; the tree is last.

| Model | AUC | Accuracy | Recall |
| --- | --- | --- | --- |
| SVM (RBF) | 0.995 | 0.975 | 0.953 |
| Logistic Regression | 0.995 | 0.976 | 0.948 |
| k-NN | 0.990 | 0.959 | 0.902 |
| Random Forest | 0.990 | 0.959 | 0.934 |
| Naive Bayes | 0.987 | 0.939 | 0.890 |
| Decision Tree | 0.964 | 0.922 | 0.881 |

![1 and 5. Nested cross-validation, six model families](figures/animated/01_nested_cv.gif)

### 6. Split lottery
- Accuracy 0.976 ± 0.013 against 0.926 ± 0.023 for the tree.
- Logistic Regression won 198, tied 2 and lost 0.

![6. Split lottery](figures/animated/06_split_lottery.gif)

### 7. Smaller training sets
- At 100 samples: 0.954 against 0.901.
- At 30 samples the tree cannot split (each leaf needs 16 samples), so that point reflects the setting.

![7. Smaller training sets](figures/animated/07_training_size.gif)

### 8. Label noise
- With 30% of training labels flipped: 0.916 against 0.814.

![8. Label noise](figures/animated/08_label_noise.gif)

### 9. Measurement noise
- Noise of 0.1 SD: Logistic Regression 0.980. At 0.5 SD: 0.960, tree 0.868.
- Gaussian noise added to test measurements only; negative values clipped to zero.

![9. Measurement noise](figures/animated/09_measurement_noise.gif)

### 10. Tree stability
- The most common first split, worst perimeter, appears in only 52% of 500 bootstrap trees.

![10. Tree stability](figures/animated/10_tree_stability.gif)

### 11. Per-patient explanation
- Coefficient times standardized value, for three test cases.
- Correlated features share credit, so single bars should not be read as causes.

![11. Per-patient explanation](figures/animated/11_explanations.gif)

### 12. Error analysis
- The tree made 7 errors. Case 73 was missed by both models.

| Model | Row | Truth | P(malignant) |
| --- | --- | --- | --- |
| Logistic Regression | 73 | malignant | 0.16 |
| Logistic Regression | 205 | malignant | 0.43 |
| Decision Tree | 375 | benign | 0.63 |
| Decision Tree | 73 | malignant | 0.00 |
| Decision Tree | 86 | malignant | 0.28 |
| Decision Tree | 100 | malignant | 0.28 |
| Decision Tree | 347 | benign | 0.63 |
| Decision Tree | 385 | malignant | 0.00 |
| Decision Tree | 440 | benign | 0.62 |

### 13. Counterfactuals
- Changes are limited to the range seen in training.
- Where one exists, the median change is 4.7 standard deviations.
- Changing one measurement alone is unrealistic when features are correlated.

![13. Counterfactuals](figures/animated/13_counterfactuals.gif)

### 2. Recall-first threshold
- Thresholds were set on training data. At 0.15 (target recall 0.99), no test cancer was missed.
- That target was picked out here after seeing test results; the 0.98 target still missed one.
- The tree has few distinct probabilities, so high recall targets make it flag almost everything.

![2. Recall-first threshold](figures/animated/02_recall_threshold.gif)

### 3. Small feature set
- Cross-validation AUC: 3 features 0.982, 20 features 0.993, all 30 0.994.
- Features were selected inside each training fold.

![3. Small feature set](figures/animated/03_few_features.gif)

### 4. Probability calibration
- Logistic Regression: 0.0236 to 0.0196, mean of 50 splits.
- Sigmoid calibration did not help Logistic Regression.

![4. Probability calibration](figures/animated/04_calibration.gif)

### 14. A 'not sure' option
- Decide only when the probability is at most 0.10 or at least 0.90.
- This cut-off is picked from seven after seeing results, so it is illustrative.
- 78% of test cases were decided. The out-of-fold training data still had 1 error.

![14. A 'not sure' option](figures/animated/14_not_sure.gif)

### 15. Conformal prediction
- Class-conditional split conformal, 200 splits.
- Coverage at the 95% target: malignant 95.2%, benign 96.0%.
- At 98% there are too few calibration cancers, so malignant is always included.

![15. Conformal prediction](figures/animated/15_conformal.gif)

### 16. Decision curve analysis
- Compared with the tree, treating everyone and treating no one, for risk thresholds 0.01 to 0.60 on the test set.

![16. Decision curve analysis](figures/animated/16_decision_curve.gif)

### 17. Interactive demo
- docs/demo.html: download and open in a browser. Test accuracy 0.947, 4 cancers missed.
- Teaching demo only. Not a medical tool.

### 18. Settings chosen inside nested cross-validation
- Thresholds were chosen inside each training fold and scored on the held-out fold, over all 569 cases, 10 repeats.
- Target 0.99: recall 0.991, 2.0 missed, 47.7 false alarms of 357.
- Target 1.00: still 1.2 missed, with 156 false alarms.
- Deferral with no training errors allowed: 47% deferred and 1.0 errors per pass.

| Training error limit | Deferred | Errors | Error rate |
| --- | --- | --- | --- |
| 2.0% | 3% | 8.7 | 1.58% |
| 1.0% | 9% | 5.9 | 1.14% |
| 0.5% | 18% | 2.1 | 0.45% |
| 0.0% | 47% | 1.0 | 0.33% |

![18. Settings chosen inside nested cross-validation](figures/animated/18_nested_threshold.gif)

### 20. Stability of the explanations
- 500 stratified bootstraps of the training set; the same three test cases as experiment 11.
- Every listed contribution kept its sign in every refit.
- Membership of a case's six largest ranged from 23% to 100% of refits.
- The borderline case was called malignant in 75% of refits (90% range of probability 0.45 to 0.64).
- This extends the submission's coefficient stability study to individual cases.

![20. Stability of the explanations](figures/animated/20_explanation_stability.gif)

### 22. From-scratch training curves
- The class is loaded from the submitted notebook, C = 0.1, at most 20,000 iterations.
- Standardized: iterations to within 0.0001 of the optimum fall from 6161 (rate 0.01) to 64 (rate 1).
- Raw features: none of the 9 rates tested got that close; large rates ended far from the optimum.
- Raw and standardized fits have different optima, so each is compared with its own.

![22. From-scratch training curves](figures/animated/22_learning_rates.gif)

### 29. Model card
- docs/MODEL_CARD.md: intended use, data, measured performance and prohibited uses.

### Overlap with the submission
- The submission already reports a 0.98 recall threshold, a cost-ratio view and an error analysis; experiments 2 and 12 overlap with these.
- It also has coefficient stability, bootstrap and exact confidence intervals, McNemar's test, permutation importance by group and from-scratch solver checks.

### Limitations
- Coursework on a small research dataset from one source. Not for clinical use.
- The test set has 42 malignant cases, so one case moves recall by about 0.024.
- The submission opened the test set once. These extensions reuse it, so their test results are exploratory.
- Many comparisons, no correction for multiple testing. Repeated splits overlap.

### Conclusion
- Logistic Regression's lead over the tree held across splits, training sizes and label noise.
- An SVM matched it; more complex models did not improve on it.
- The test set's zero-miss result did not carry over: nested CV still missed about 1 of 212 cancers.
- None of this shows the model is ready for patients.

AI assistance (Claude) was used to build the extension.

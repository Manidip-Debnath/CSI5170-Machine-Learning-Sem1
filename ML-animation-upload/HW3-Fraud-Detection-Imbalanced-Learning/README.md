<p align="center"><img src="assets/banner_animated.gif" alt="Oakland University student course project banner" width="100%"></p>

# Credit-Card Fraud Detection under Extreme Class Imbalance

<p align="center"><img src="assets/animation.gif" alt="SMOTE raises recall and lowers precision" width="85%"></p>

Oakland University, CSI 5170/4170 Machine Learning, Fall 2026, Homework 3. Author: **Manidip Debnath** (manidipdeb@oakland.edu).

> Student coursework, not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

Only 492 of 284,807 transactions (0.173%) are fraud. The submission compares Logistic Regression, SMOTE + Logistic Regression and Random Forest. The extension tests whether those conclusions hold up.

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | The files in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: extension experiments, code, notebook, report, slides, tests and documentation |

## Pipeline
![Pipeline](assets/animated/pipeline.gif)

## Repeated splits (mean ± standard deviation)
- Random Forest had the highest AUPRC in 10 of 10 splits.
- SMOTE raised Logistic Regression's AUPRC in only 1 of 10.

| Model | Precision | Recall | F1 | AUPRC |
| --- | --- | --- | --- | --- |
| LogReg | 0.891 ± 0.028 | 0.650 ± 0.056 | 0.750 ± 0.039 | 0.765 ± 0.039 |
| SMOTE + LogReg | 0.058 ± 0.002 | 0.920 ± 0.019 | 0.109 ± 0.004 | 0.750 ± 0.037 |
| Random Forest | 0.945 ± 0.021 | 0.782 ± 0.041 | 0.855 ± 0.024 | 0.854 ± 0.022 |

![Repeated splits (mean ± standard deviation)](figures/animated/repeated_splits.gif)

## Time-ordered split
- 94 frauds in the test period. This is a single split.
- Random Forest and Logistic Regression lose recall and F1 compared with the seed-42 split.
- SMOTE + Logistic Regression has a higher AUPRC than plain Logistic Regression here, unlike most random splits.

| Model | Precision | Recall | F1 | AUPRC |
| --- | --- | --- | --- | --- |
| LogReg | 0.877 | 0.532 | 0.662 | 0.725 |
| SMOTE + LogReg | 0.058 | 0.883 | 0.109 | 0.779 |
| Random Forest | 0.985 | 0.681 | 0.805 | 0.786 |

![Time-ordered split](figures/animated/time_vs_random.gif)

## Alert budget: top 100 transactions
- Only the highest-scored transactions are reviewed. Random-split values are means over ten splits.

| Model | Random: recall | Random: precision | Time: recall | Time: precision |
| --- | --- | --- | --- | --- |
| LogReg | 0.694 | 0.854 | 0.734 | 0.690 |
| SMOTE + LogReg | 0.717 | 0.882 | 0.755 | 0.710 |
| Random Forest | 0.772 | 0.950 | 0.787 | 0.740 |

![Alert budget: top 100 transactions](figures/animated/alert_100.gif)

![Alert budget: top 100 transactions](figures/animated/alert_budget.gif)

## Limitations
- The data covers about two days, so this is not a test of long-term drift.
- One time split, with no significance test.
- Random splits overlap, so their standard deviation is not a confidence interval.
- No retuning. Exact duplicate rows are kept, as in the submission.

## Conclusion
- Random Forest remains the strongest model across random splits.
- Its AUPRC margin over SMOTE + Logistic Regression is much smaller on the time split.
- SMOTE's value depends on the split and on whether alerts are ranked or thresholded at 0.5.

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original HW3 files: notebook, IEEE paper, outputs |
| `src/` | Experiments and generators for figures, notebook, report, slides, banner |
| `notebooks/HW3_extensions.ipynb` | Executed extension notebook |
| `results/`, `figures/` | Numbers and plots |
| `docs/` | Report, slides, scope, project map, brainstorm, test report |
| `tests/` | Tests on synthetic data |

## Run
The dataset is not stored here. Get `creditcard.csv` from [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and check its terms of use.
```
pip install -r requirements.txt
python src/experiments.py path/to/creditcard.csv
python src/make_figures.py
pytest -q tests
```
Saved runs in `results/runs.json` are reused; delete that file to recompute. The extension runs used a public GitHub copy of the CSV whose row, fraud and duplicate counts match the submission.

AI assistance (Claude) was used to build the extension.

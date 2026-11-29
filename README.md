<p align="center"><img src="assets/banner.png" alt="Oakland University student course projects banner" width="100%"></p>

# CSI 5170/4170 Machine Learning, Semester 1 (Fall 2026)

Oakland University. Author: **Manidip Debnath** (manidipdeb@oakland.edu).

Five homework projects in one folder. Each has its own README with methods, results and limits, and says what was submitted and what was added later.

## Summary
| HW | Dataset | Methods | Main result | Main limit |
|---|---|---|---|---|
| [1](HW1-Breast-Cancer-LR-vs-Decision-Tree/) | Wisconsin breast cancer, 569 cases | Logistic Regression and Decision Tree, library and from scratch | Test accuracy 0.982 against 0.939 | 114 test cases, one source |
| [2](HW2-Naive-Bayes-Spam-Filtering/) | Wine (178); Enron-Spam (28,936 emails) | Gaussian and Multinomial Naive Bayes | Spam test accuracy 0.987 | Only Enron mail |
| [3](HW3-Fraud-Detection-Imbalanced-Learning/) | 284,807 card transactions, 0.173% fraud | Logistic Regression, SMOTE, Random Forest | Random Forest AUPRC 0.837 | About two days of data |
| [4](HW4-Diabetes-Readmission-Tuning/) | Diabetes hospital encounters | Hyperparameter tuning across model families | Submitted test PR-AUC 0.228 (base rate 0.114) | Weak predictive signal |
| [5](HW5-Regularized-Regression-CV/) | Medical insurance costs, 1,337 rows | Ridge and L2 logistic regression, library and from scratch | Ridge with degree-2 features: test R² 0.829 | One 268-row test split |

Results are from the submitted settings. The projects measure different things, so the numbers cannot be compared across rows.

## More
- [Concept map](docs/CONCEPT_MAP.md): which homework uses which topic
- [Overview slides](docs/Course_Overview.pptx)
- [What I learned](LEARNING.md): a page to fill in
- [HW1 demo page](docs/hw1-demo.html): teaching only, not a medical tool

## Standalone repositories
[HW1](https://github.com/Manidip-Debnath/OU-CSI5170-Breast-Cancer-LR-vs-Decision-Tree) · [HW2](https://github.com/Manidip-Debnath/OU-CSI5170-Naive-Bayes-Spam-Filtering) · [HW3](https://github.com/Manidip-Debnath/OU-CSI5170-Fraud-Detection-Imbalanced-Learning) · [HW4](https://github.com/Manidip-Debnath/diabetes-readmission-hyperparameter-tuning) · [HW5](https://github.com/Manidip-Debnath/OU-CSI5170-Regularized-Regression-CV)

The folders here are copies. Run a project from inside its own folder, using its own `requirements.txt`.

Student coursework. Not an official Oakland University publication; the OU name and logos identify the course only and remain the university's trademarks. Nothing here is for clinical or other real-world decisions.

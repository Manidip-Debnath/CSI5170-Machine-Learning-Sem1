# Mutation testing report

Mutants killed so far: **23 / 23** of 23

| # | Injected bug | Result | Caught by | Time |
|---:|---|---|---|---:|
| 1 | ridge penalizes the bias term | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |
| 2 | ridge: lambda divided by n | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |
| 3 | logistic GD: bias gets penalized | KILLED | L1 logistic gradient check, L2 logistic fit: finite / monotone / vs sklearn, N2 Newton vs gradient descent agree | 4s |
| 4 | logistic GD: fixed step size 0.5 (the original divergence bug) | KILLED | L2 logistic fit: finite / monotone / vs sklearn, L3 logistic shrinkage over lambda grid, N2 Newton vs gradient descent agree | 9s |
| 5 | sigmoid without overflow protection | KILLED | U1 sigmoid | 5s |
| 6 | standardizer uses ddof=1 | KILLED | U3 standardizer, I2 cv_evaluate vs sklearn pipelines | 6s |
| 7 | F1 formula missing factor 2 | KILLED | U2 metrics vs sklearn | 7s |
| 8 | MSE computed as MAE | KILLED | U2 metrics vs sklearn, I2 cv_evaluate vs sklearn pipelines | 6s |
| 9 | accuracy off by one sample | KILLED | U2 metrics vs sklearn | 7s |
| 10 | lasso threshold doubled | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT | 6s |
| 11 | soft-threshold without dead zone | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT, K2 soft-threshold operator | 10s |
| 12 | AUC ignores ties (max rank) | KILLED | A1 ROC-AUC vs sklearn (with ties) | 7s |
| 13 | AUC reversed | KILLED | A1 ROC-AUC vs sklearn (with ties) | 6s |
| 14 | CV leakage: scaler fitted on ALL rows | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |
| 15 | Newton gradient missing 1/n on penalty | KILLED | I2 cv_evaluate vs sklearn pipelines, N1 Newton logistic vs sklearn / KKT, N2 Newton vs gradient descent agree | 22s |
| 16 | one-SE rule picks smallest instead of largest lambda | KILLED | O1 one-standard-error rule | 6s |
| 17 | polynomial features drop the top degree | KILLED | P1 polynomial features vs sklearn | 6s |
| 18 | bootstrap not reproducible (breaks pairing) | KILLED | B1 bootstrap CI properties | 6s |
| 19 | ridge: lambda=0 fallback removed | KILLED | R1 ridge vs sklearn | 6s |
| 20 | effective df uses s instead of s^2 | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 21 | LOOCV without leverage correction | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 22 | SVD path loses intercept recentering | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |
| 23 | log-loss sign error | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |
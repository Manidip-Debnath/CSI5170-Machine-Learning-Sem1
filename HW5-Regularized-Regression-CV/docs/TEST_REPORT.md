# Test report (FINAL)

- Checks executed: **310,406** (target 300,000)
- Failures: **0**
- Elapsed: 240s

| Block | Type | Checks | Failures | Pass rate |
|---|---|---:|---:|---:|
| U1 sigmoid | unit / white-box | 60,000 | 0 | 100.00% |
| U2 metrics vs sklearn | unit / black-box | 45,000 | 0 | 100.00% |
| U3 standardizer | unit / white-box | 24,000 | 0 | 100.00% |
| R1 ridge vs sklearn | black-box | 18,000 | 0 | 100.00% |
| R2 ridge properties | white-box | 16,800 | 0 | 100.00% |
| L1 logistic gradient check | white-box | 6,000 | 0 | 100.00% |
| L2 logistic fit: finite / monotone / vs sklearn | black-box + white-box | 7,500 | 0 | 100.00% |
| L3 logistic shrinkage over lambda grid | white-box | 3,600 | 0 | 100.00% |
| I1 CV splits & no-leakage | integration | 12,000 | 0 | 100.00% |
| I2 cv_evaluate vs sklearn pipelines | integration | 6,000 | 0 | 100.00% |
| N1 Newton logistic vs sklearn / KKT | black-box + white-box | 6,000 | 0 | 100.00% |
| N2 Newton vs gradient descent agree | black-box | 900 | 0 | 100.00% |
| K1 lasso (coordinate descent) vs sklearn / KKT | black-box + white-box | 10,500 | 0 | 100.00% |
| K2 soft-threshold operator | unit / white-box | 9,000 | 0 | 100.00% |
| A1 ROC-AUC vs sklearn (with ties) | unit / black-box | 24,000 | 0 | 100.00% |
| P1 polynomial features vs sklearn | unit / black-box | 9,000 | 0 | 100.00% |
| B1 bootstrap CI properties | unit / white-box | 3,601 | 0 | 100.00% |
| O1 one-standard-error rule | unit / white-box | 18,000 | 0 | 100.00% |
| X1 API contracts & edge cases | unit / white-box | 7,000 | 0 | 100.00% |
| V1 ridge SVD path / df / LOOCV / GCV | white-box + black-box | 23,324 | 0 | 100.00% |
| I3 real-data pipeline sanity | integration / black-box | 181 | 0 | 100.00% |
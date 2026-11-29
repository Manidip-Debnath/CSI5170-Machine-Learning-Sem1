# Test report (FINAL)

- Checks executed: **100,647** (target 100,000)
- Failures: **2,852**
- Elapsed: 83s

| Block | Type | Checks | Failures | Pass rate |
|---|---|---:|---:|---:|
| U1 sigmoid | unit / white-box | 31,000 | 0 | 100.00% |
| U2 metrics vs sklearn | unit / black-box | 25,000 | 0 | 100.00% |
| U3 standardizer | unit / white-box | 12,000 | 0 | 100.00% |
| R1 ridge vs sklearn | black-box | 7,949 | 81 | 98.98% |
| R2 ridge properties | white-box | 8,000 | 0 | 100.00% |
| L1 logistic gradient check | white-box | 3,000 | 833 | 72.23% |
| L2 logistic fit: finite / monotone / vs sklearn | black-box + white-box | 4,002 | 257 | 93.58% |
| L3 logistic shrinkage over lambda grid | white-box | 1,665 | 1,665 | 0.00% |
| I1 CV splits & no-leakage | integration | 5,000 | 10 | 99.80% |
| I2 scratch pipeline vs library pipeline | integration | 3,000 | 0 | 100.00% |
| I3 real-data pipeline sanity | integration / black-box | 31 | 6 | 80.65% |

## Red flags (first examples per block)

**R1 ridge vs sklearn**
- `max diff 0.17 lam=0.0`
- `LinAlgError: Singular matrix`
- `LinAlgError: Singular matrix`
- `max diff 0.3 lam=0.0`

**L1 logistic gradient check**
- `bias gradient picked up a penalty`
- `bias gradient picked up a penalty`
- `bias gradient picked up a penalty`
- `bias gradient picked up a penalty`

**L2 logistic fit: finite / monotone / vs sklearn**
- `RuntimeWarning: overflow encountered in square`
- `RuntimeWarning: overflow encountered in scalar multiply`
- `RuntimeWarning: overflow encountered in scalar multiply`
- `RuntimeWarning: overflow encountered in scalar multiply`

**L3 logistic shrinkage over lambda grid**
- `RuntimeWarning: overflow encountered in square`
- `fit failed`
- `fit failed`
- `fit failed`

**I1 CV splits & no-leakage**
- `stratification drifted`
- `stratification drifted`
- `stratification drifted`
- `stratification drifted`

**I3 real-data pipeline sanity**
- `1 duplicate row(s) in pipeline input (train/test leakage risk)`
- `pipeline did not report de-duplicated row count`
- `[Library (best λ)] test MSE 0.559 vs mean-baseline 0.843: model barely beats baseline (missing key predictor?)`
- `[Scratch (best λ)] test MSE 0.559 vs mean-baseline 0.843: model barely beats baseline (missing key predictor?)`

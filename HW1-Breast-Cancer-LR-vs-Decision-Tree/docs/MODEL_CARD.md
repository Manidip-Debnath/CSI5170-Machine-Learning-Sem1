# Model card: HW1 logistic regression

**Status: student coursework. Not a medical device.**

## Model
Logistic regression with L2 penalty (C = 0.1) on 30 standardized measurements. Output: a score for "malignant".

## Intended use
Learning and demonstrating classification methods.

## Do not use for
Diagnosis, screening, triage, reassurance, or any decision about a real person.

## Data
Breast Cancer Wisconsin (Diagnostic): 569 cases, 212 malignant, measurements computed from digitized fine needle aspirate images. One historical source. No external validation. The data used here has no age, ancestry or other patient attributes, so performance across groups is unknown.

## Performance
| Measure | Value |
|---|---|
| Test accuracy (114 cases) | 0.982 |
| Test recall (42 malignant) | 0.952 |
| Test precision | 1.000 |
| Test ROC-AUC | 0.998 |
| Nested CV recall at threshold 0.5 | 0.943 |
| Nested CV recall, 0.99 target | 0.991, with 47.7 false alarms of 357 |

Nested CV here fixes C = 0.1, which the submission chose using its training split, so it may be slightly optimistic.

## Known limits
- It misses cancers. No tested threshold target removed all misses in nested cross-validation.
- Features are strongly correlated, so single coefficients and contributions are not causes.
- Performance on other scanners, laboratories or populations is unknown.
- The six-feature demo page is a different, smaller model (test recall 0.905).

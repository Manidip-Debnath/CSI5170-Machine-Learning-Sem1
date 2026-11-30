<p align="center"><img src="assets/banner_animated.gif" alt="Oakland University student course project banner" width="100%"></p>

# Naive Bayes on Wine and Enron-Spam

<p align="center"><img src="assets/animation.gif" alt="Words that point most strongly to spam and to ham" width="85%"></p>

Oakland University, CSI 5170/4170 Machine Learning, Fall 2026, Homework 2. Author: **Manidip Debnath** (manidipdeb@oakland.edu).

> Student coursework, not an official Oakland University publication. The OU name and logos identify the course only and remain the university's trademarks.

The submission builds Gaussian Naive Bayes (scikit-learn and from scratch) on Wine and a Multinomial Naive Bayes spam filter on Enron-Spam. The extension below tests the spam filter.

## Submitted and added later
| | What |
|---|---|
| **Submitted homework** | The files in [`submission/`](submission/), unchanged |
| **Added later** | Everything outside `submission/`: extension experiments, code, notebook, report, slides, tests and documentation |

## Pipeline
![Pipeline](assets/animated/pipeline.gif)

## Method and reproduction
- Same cleaning and settings as the HW2 submission: 1-2 grams, 50,000 terms, alpha 0.01, 28,936 emails, 80/20 split.
- This run: 30 false positives and 41 false negatives. Submission: 30 and 43.
- The split is the same; many terms tie at the vocabulary cut-off, and the kept terms can differ between computers.

![Method and reproduction](figures/animated/confusion.gif)

## What the filter relies on
- Terms with the largest class log-probability ratio in the baseline model.

![What the filter relies on](figures/animated/top_terms.gif)

## Removing ham-indicative words
- Words were ranked on training data only.
- Removing the top 500 raises errors from 71 to 75.
- Removing 1,000 raises them to 109.

| Words removed | Count | F1 | Recall | Errors |
| --- | --- | --- | --- | --- |
| nothing | 0 | 0.9877 | 0.9859 | 71 |
| hand-picked company words | 18 | 0.9865 | 0.9817 | 78 |
| top 50 ham words | 50 | 0.9870 | 0.9845 | 75 |
| top 100 ham words | 100 | 0.9870 | 0.9848 | 75 |
| top 500 ham words | 500 | 0.9870 | 0.9831 | 75 |
| top 1000 ham words | 1,000 | 0.9810 | 0.9710 | 109 |

![Removing ham-indicative words](figures/animated/word_removal.gif)

## Probability calibration
- Platt (sigmoid) and isotonic calibration, 5-fold on training data.
- Each calibrated model averages five fold models, so F1 and error changes are not due to calibration alone.

| Method | F1 | Brier | Log loss | ECE | Errors |
| --- | --- | --- | --- | --- | --- |
| uncalibrated | 0.9877 | 0.0107 | 0.1345 | 0.0100 | 71 |
| sigmoid | 0.9891 | 0.0093 | 0.0461 | 0.0055 | 63 |
| isotonic | 0.9902 | 0.0086 | 0.0361 | 0.0025 | 57 |

![Probability calibration](figures/animated/calibration_bars.gif)

![Probability calibration](figures/animated/calibration.gif)

## Near-duplicate-aware split
- MinHash plus an exact check (Jaccard 0.8 or higher) found 887 groups covering 2,342 emails.
- Keeping each group on one side of the split changed mean F1 very little.

| Split (mean of 5 seeds) | Test emails with a twin in train | F1 | Errors |
| --- | --- | --- | --- |
| random | 7.2% | 0.9886 | 66.2 |
| grouped | 0.0% | 0.9878 | 69.8 |

![Near-duplicate-aware split](figures/animated/near_duplicates.gif)

## Limitations
- All tests use Enron mail, so performance on other mailboxes is unknown.
- Word removal cannot remove every company-specific cue.
- MinHash is approximate; looser rewrites are missed.
- Settings were not retuned. Calibration and word removal use one split.

## Conclusion
- The score does not rest on a small set of company words.
- Near-duplicates did not materially inflate it.
- Isotonic calibration gave much better probabilities on this split.
- None of this establishes performance outside Enron.

## Repository
| Path | Contents |
|---|---|
| `submission/` | Original HW2 files: notebook, reports, figures |
| `src/` | Experiments and generators |
| `notebooks/HW2_extensions.ipynb` | Executed extension notebook |
| `results/`, `figures/` | Numbers and plots |
| `docs/` | Report, slides, scope, project map, brainstorm, test report |
| `tests/` | Tests on synthetic data |

## Run
The dataset is not stored here. Get `enron_spam_data.csv` from [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data), which the extension used.
```
pip install -r requirements.txt
python src/experiments.py path/to/enron_spam_data.csv
python src/make_figures.py
pytest -q tests
```

AI assistance (Claude) was used to build the extension.

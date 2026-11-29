# Project map

*Author: Manidip Debnath - CSI 5170/4170, Oakland University*

```
.
├── README.md                    <- start here
├── HW5.ipynb                    <- executed master notebook (Parts 1-5 + advanced analyses)
├── HW5.html                     <- the same notebook rendered, with all outputs/plots
├── scratch.py                   <- from-scratch NumPy code (ridge, logistic GD/Newton, lasso, CV, metrics)
├── hw5.py                       <- full pipeline script: regenerates figures/ and results/
├── run_tests.py                 <- randomized test suite (310,406 checks)
├── mutation_test.py             <- injects 23 bugs; the suite must fail on each
├── make_ieee.py                 <- builds the IEEE report (LaTeX -> PDF) from results/
├── make_report.py               <- builds the extended technical notes from results/
├── build_notebook.py            <- builds HW5.ipynb from hw5.py sections
├── requirements.txt  LICENSE  .gitignore
├── .github/workflows/ci.yml     <- CI: quick tests + mutation testing
├── data/
│   ├── insurance.csv            <- raw data (Lantz)
│   └── insurance_clean.csv      <- after de-duplication
├── results/
│   ├── results.json             <- every number quoted in the reports
│   └── cv_{linear,logistic}_{base,poly2}.csv   <- full CV tables
├── figures/                     <- 01_eda ... 16_calibration_threshold (PNG)
├── assets/                      <- banner, logos, pipeline diagram (PNG/SVG/DOT)
└── docs/
    ├── IEEE_Report.pdf / .tex   <- main report (IEEE two-column)
    ├── Extended_Technical_Notes.pdf / .md
    ├── HW5_Slides.pptx          <- presentation
    ├── BRAINSTORM.md            <- design thinking, decisions, red flags
    ├── SCOPE.md                 <- in/out of scope, acceptance criteria
    ├── PROJECT_MAP.md           <- this file
    └── TEST_REPORT.md, MUTATION_REPORT.md, TEST_REPORT_baseline_before_fixes.md
```

## How the pieces connect
```
data/insurance.csv --hw5.py (imports scratch.py)--> results/*.json|csv + figures/*.png
                                                         |
         build_notebook.py -> HW5.ipynb -> HW5.html      +--> make_ieee.py   -> docs/IEEE_Report.pdf
         run_tests.py / mutation_test.py -> docs/*_REPORT.md   +--> make_report.py -> docs/Extended_Technical_Notes.pdf
```

## Where to find each assignment part
| Part | Notebook section | Code | Figure |
|---|---|---|---|
| 1 Data / EDA / preprocessing | 1 | `hw5.py` | `01_eda` |
| 2 Library + grid search + CV | 2 | `hw5.py` | `02_cv_curves`, `03_f1_vs_lambda` |
| 3 From scratch | 2 (scratch path), `%%writefile scratch.py` cell | `scratch.py` | `10_solvers` |
| 4 Metrics + bar charts | 3-4 | `hw5.py` | `04_bars_linear`, `05_bars_logistic`, `08_roc_confusion` |
| 5 Effect of lambda | 5-9 (incl. 8b, 8c) | `hw5.py` | `06`, `07`, `09`, `11`-`16` |
| v2 Elastic net, conformal, stability, audit | - | `advanced.py`, `test_advanced.py` | `17`-`20` |

# Project map

```
diabetes-readmission-hyperparameter-tuning/
├── README.md                      ← start here (banner, headline results, rubric map)
├── LICENSE · CITATION.cff · requirements.txt · .gitignore
├── assets/
│   ├── banner.png                 README banner ("An Oakland University Project")
│   ├── pipeline.png / .svg        pipeline diagram (rendered from docs/diagrams/pipeline.dot)
│   └── ou_*.png                   OU logos as supplied (see assets/README.md)
├── docs/
│   ├── BRAINSTORM.md              ideas considered before building the repo
│   ├── PROJECT_MAP.md             this file
│   ├── SCOPE.md                   what is in / out of scope, assumptions, limitations
│   ├── METHODOLOGY.md             every design decision and why
│   ├── RESULTS.md                 the single numeric source (all tables)
│   ├── MODEL_CHOICE.md            robustness of the final model pick (near-tie analysis)
│   ├── REPRODUCE.md               how to run, time budget, troubleshooting
│   └── diagrams/pipeline.dot      Graphviz source of the pipeline diagram
├── notebooks/
│   ├── HW4_Manidip_Debnath_source.ipynb     clean, runnable (93 cells)
│   ├── HW4_Manidip_Debnath_executed.ipynb   same notebook with all outputs (run: 93.5 min, 0 errors)
│   └── HW4_Manidip_Debnath_executed.html    read-only copy
├── outputs/                       results of the executed run
│   ├── *.csv                      validation / test / CV / nested-CV / search tables
│   ├── analysis_summary.md        auto-generated §14 text
│   ├── dashboard_eda.html         interactive EDA dashboard (open in a browser)
│   └── figures/                   23 PNG figures (01 … 21)
├── paper/                         IEEE-format report: main.tex + figures/ (compile on Overleaf)
├── slides/                        PowerPoint deck (+ builder script in scripts/)
├── src/
│   ├── hw4_diabetes_readmission.py   the whole notebook as one script
│   ├── p1.py p2.py p3.py             notebook parts (setup+data, models+tuning, evaluation+analysis)
│   └── build_nb.py                   assembles p1–p3 into the notebook
├── scripts/
│   ├── run_notebook.py            executes a notebook cell by cell, logs time per cell
│   ├── make_report.py             builds the PDF report from a run's outputs
│   └── make_slides.py             builds the slide deck from the run's outputs
├── tests/                         85 tests that exec the notebook's own `lib` cells
└── data/                          original UCI CSVs (CC BY 4.0) + notes
```

## Notebook section map

| § | Topic | Rubric part | Figures |
|---|---|---|---|
| 0 | Environment setup (self-installing) | — | |
| 1 | Dataset selection and justification | 1A | |
| 2–4 | Data postmortem, cleaning, feature engineering, health checks | 1A/1B | 02 |
| 5–6 | Patient-grouped split, leak-free preprocessing | 1B | 08 |
| 7 | Visualisation and interactive dashboard | 1C | 01–09 |
| 8 | Class-imbalance study | 1B | 10 |
| 9–10 | Eight models, baselines with defaults | 2A/2B | 11 |
| 11 | Hyper-parameter tuning (grid / random, grouped CV) | 2C | 12–15 |
| 11b | Resampling on the tuned models | 1B | 12c |
| 11a | CV evidence: tuned vs library defaults | 2C | |
| 12 | Validation evaluation, thresholds, one-SE selection | 3 | 16–17 |
| 12b | Nested CV for the chosen model | 3 | |
| 13 | Final test evaluation (once), CIs, importance, subgroups | 3 | 18–21 |
| 14 | Analysis and reflection | 4 | |
| 15 | Reproducibility log and red-flag audit | — | |

## How the pieces relate

`src/p1–p3` → (`build_nb.py`) → source notebook → (`run_notebook.py`) → executed notebook + `outputs/` → `paper/`, `slides/`, `RESULTS.md`.
All numbers in the paper, the slides and `RESULTS.md` come from the same executed run (seed 42).

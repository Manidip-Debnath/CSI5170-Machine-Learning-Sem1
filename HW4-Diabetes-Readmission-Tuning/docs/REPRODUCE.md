# Reproduce the results

## 1. Environment
Python 3.10+ (tested 3.13). `pip install -r requirements.txt`. On macOS LightGBM / XGBoost need OpenMP: `brew install libomp`. The notebook's first code cell checks and installs missing packages itself.

## 2. Data
Download *Diabetes 130-US hospitals for years 1999–2008* (UCI #296) and put `diabetic_data.csv` (and `IDS_mapping.csv`) in `data/` — details in [`../data/README.md`](../data/README.md). The notebook also searches `~/Downloads` and the working folder.

## 3. Run
- **VS Code / Jupyter:** open `notebooks/HW4_Manidip_Debnath_source.ipynb`, select a Python kernel, *Run All*.
- **Command line:** `python scripts/run_notebook.py notebooks/HW4_Manidip_Debnath_source.ipynb executed.ipynb --cwd .`
- **Fast smoke test (≈ 6 min):** `HW4_FAST=1 python scripts/run_notebook.py …` (subsampled; numbers differ).

Time: ≈ 90 min on two CPU cores for the full run (tuning ≈ 79 min). Outputs are written to `./outputs/`.

## 4. Tests
`pytest tests -q --ignore=tests/test_fuzz_100k.py` — 85 tests, ≈ 10 s (they need `data/diabetic_data.csv`; set `HW4_DATA` to use another folder).

## 5. Report and slides
- PDF report from a run's outputs: `python scripts/make_report.py outputs executed.ipynb report.pdf` (needs `reportlab`).
- IEEE paper: in `paper/`, run `latexmk -pdf main.tex` (needs `texlive-publishers`) or use Overleaf. The built copy is `paper/HW4_readmission_paper.pdf`.
- Slides: `python scripts/make_slide_figures.py`, then `python scripts/make_slides.py` (needs `python-pptx`).

## Expected variation
Same seed, same code: tables reproduce to within run-to-run noise. The one-standard-error rule breaks ties by measured wall-clock time, so a near-tie (XGBoost vs. LightGBM) can resolve differently on another machine; the conclusions do not depend on it.

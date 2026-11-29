"""Build and execute the extensions notebook. Needs DATA=path/to/enron_spam_data.csv."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

R = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# HW2 extensions: word removal, calibration, near-duplicates\n**Manidip Debnath** - Oakland University, CSI 5170/4170\n\nThe original submission is unchanged in `submission/`. The baseline is rerun live; other results are read from `results/`, produced by `src/experiments.py`."),
    code("import os, sys, warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '../src')\nimport pandas as pd\nfrom IPython.display import Image\nimport experiments as ex\nd = ex.load(os.environ.get('DATA', '../enron_spam_data.csv'))\nprint(len(d), 'emails,', int(d.label.sum()), 'spam')"),
    md("## Baseline"),
    code("tr, te = ex.random_split(d, ex.SEED)\nm, p = ex.fit_score(ex.model(), tr, te)\npd.Series(m).round(4)"),
    md("## 1. Removing ham-indicative words"),
    code("pd.read_csv('../results/word_removal.csv')[['removed', 'n_words', 'f1', 'recall', 'errors']].round(4)"),
    code("print(open('../results/removed_top100.txt').read().split()[:40])"),
    code("Image('../figures/word_removal.png')"),
    md("## 2. Calibration"),
    code("pd.read_csv('../results/calibration.csv')[['method', 'f1', 'brier', 'log_loss', 'ece', 'errors']].round(4)"),
    code("Image('../figures/calibration.png')"),
    md("## 3. Near-duplicate-aware splits"),
    code("n = pd.read_csv('../results/near_duplicate_splits.csv')\nn.groupby('split')[['test_with_twin_in_train', 'f1', 'errors']].agg(['mean', 'std']).round(4)"),
    code("Image('../figures/near_duplicates.png')"),
]
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=1200, resources={"metadata": {"path": str(R / "notebooks")}}).execute()
nbf.write(nb, R / "notebooks/HW2_extensions.ipynb")

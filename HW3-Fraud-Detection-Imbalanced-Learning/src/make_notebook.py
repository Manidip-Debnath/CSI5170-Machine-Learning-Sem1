"""Build and execute the extensions notebook. Needs DATA=path/to/creditcard.csv."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# HW3 extensions: time order, repeated splits, alert budgets\n**Manidip Debnath** - Oakland University, CSI 5170/4170\n\n"
       "The original submission is unchanged in `submission/`. The time-ordered split is rerun live below; "
       "the 10-seed results are read from `results/`, produced by `src/experiments.py`."),
    code("import os, sys, warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '../src')\nimport pandas as pd\n"
         "from IPython.display import Image\nimport experiments as ex\n"
         "d = ex.load(os.environ.get('DATA', '../creditcard.csv'))\nprint(d.shape, 'frauds:', int(d.Class.sum()), 'duplicates kept:', int(d.iloc[:, :31].duplicated().sum()))"),
    md("## 1. Time-ordered split\nTrain on the earliest transactions, test on the later ones."),
    code("train, test = ex.time_split(d)\nfor n, s in [('train', train), ('test', test)]:\n    print(f'{n}: {len(s):,} rows, {int(s.Class.sum())} frauds, time {s.Time.min():.0f}-{s.Time.max():.0f} s')"),
    code("live = {m: ex.run(train, test, m, ex.SEED) for m in ex.MODELS}\n"
         "pd.DataFrame(live).T[['precision', 'recall', 'f1', 'auprc', 'seconds']]"),
    code("Image('../figures/time_vs_random.png')"),
    md("## 2. Repeated stratified splits"),
    code("runs = pd.read_csv('../results/all_runs.csv')\nr = runs[runs.split == 'random']\n"
         "r.groupby('model')[['precision', 'recall', 'f1', 'auprc']].agg(['mean', 'std']).round(3)"),
    code("p = r.pivot(index='seed', columns='model', values='auprc')\nprint(p.round(3))\nprint(p.idxmax(axis=1).value_counts())"),
    code("Image('../figures/repeated_splits.png')"),
    md("## 3. Alert budgets\nOnly the top-scored transactions are reviewed."),
    code("b = pd.read_csv('../results/alert_budgets.csv')\n"
         "b.groupby(['split', 'budget', 'model'])[['precision', 'recall', 'amount_recall']].mean().round(3)"),
    code("Image('../figures/alert_budget.png')"),
]
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=1200, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/HW3_extensions.ipynb")

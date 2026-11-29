"""Build and execute the extensions notebook."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

R = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("# HW1 extensions: 20 experiments\n**Manidip Debnath** - Oakland University, CSI 5170/4170\n\n**Coursework only, not for clinical use.** The submission is unchanged in `submission/`. The baseline runs live; other results are read from `results/`, produced by `src/experiments.py` and `src/experiments_more.py`."),
         code("import sys, warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '../src')\nimport pandas as pd\nfrom IPython.display import Image\nfrom sklearn.model_selection import train_test_split\nimport experiments as ex\nX, y = ex.load()\nXtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=ex.SEED)\npd.DataFrame({n: ex.metrics(yte, m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]) for n, m in ex.models().items()}).T")]
for f in sorted((R / "results").glob("[0-9]*.csv")):
    name = f.stem
    cells.append(md("## " + name.replace("_", " ")))
    group = {"01_nested_cv": "['model']", "04_calibration": "['model', 'method']", "06_split_lottery": "['model']",
             "07_training_size": "['size', 'model']", "08_label_noise": "['noise', 'model']",
             "09_measurement_noise": "['level', 'model']", "15_conformal": "['alpha']", "18_nested_threshold": "['target']", "18_nested_deferral": "['limit']"}.get(name)
    show = f".groupby({group}).mean(numeric_only=True).round(4)" if group else ".head(20)"
    if name == "10_tree_stability":
        show = ".root.value_counts(normalize=True)"
    cells.append(code(f"pd.read_csv('../results/{f.name}'){show}"))
    if (R / "figures" / f"{name}.png").exists():
        cells.append(code(f"Image('../figures/{name}.png')"))
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(R / "notebooks")}}).execute()
nbf.write(nb, R / "notebooks/HW1_extensions.ipynb")

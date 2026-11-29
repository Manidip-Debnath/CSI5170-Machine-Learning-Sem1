"""SMOKE tests: does everything start, run end-to-end (FAST mode) and produce the deliverables?"""
import os, subprocess, sys, pathlib, json, pytest
from conftest import ROOT, DATA_DIR, NB_PATH

def test_notebook_structure(nb):
    text = "\n".join(c.source for c in nb.cells); heads = [c.source for c in nb.cells if c.cell_type == "markdown"]
    assert "Manidip Debnath" in text and "Oakland University" in text
    for sec in ["## 1.", "## 2.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.", "## 9.", "## 10.", "## 11.", "## 12.", "## 13.", "## 14.", "## 15."]:
        assert any(h.lstrip().startswith(sec) for h in heads), f"missing section {sec}"
    assert sum("lib" in c.metadata.get("tags", []) for c in nb.cells if c.cell_type == "code") >= 8

def test_lib_cells_execute(lib):
    assert callable(lib.engineer) and callable(lib.make_models) and len(lib.make_models()) == 8

@pytest.mark.skipif(os.environ.get("SKIP_E2E") == "1", reason="end-to-end smoke disabled")
def test_notebook_runs_end_to_end_fast(tmp_path):
    env = dict(os.environ, HW4_FAST="1", HW4_DATA=str(DATA_DIR), HW4_OUT=str(tmp_path / "outputs"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_notebook.py"), str(NB_PATH), str(tmp_path / "out.ipynb"), "--cwd", str(tmp_path)], env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    out = tmp_path / "outputs"
    assert len(list((out / "figures").glob("*.png"))) >= 20
    for f in ["dashboard_eda.html", "baseline_validation.csv", "tuned_validation.csv", "test_results.csv", "final_model.joblib", "analysis_summary.md", "best_hyperparameters.csv"]: assert (out / f).exists(), f
    import nbformat; nb = nbformat.read(tmp_path / "out.ipynb", 4)
    assert not [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]

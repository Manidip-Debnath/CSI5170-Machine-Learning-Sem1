"""Shared fixtures. The tests import the REAL code from the notebook: every cell tagged 'lib' is exec'd into one namespace."""
import os, sys, json, types, pathlib
import numpy as np, pandas as pd, pytest, nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB_PATH = pathlib.Path(os.environ.get("HW4_NB", ROOT / "notebooks" / "HW4_Manidip_Debnath_source.ipynb"))
DATA_DIR = pathlib.Path(os.environ.get("HW4_DATA", ROOT / "data"))
RUN_OUT = pathlib.Path(os.environ.get("HW4_RUN_OUT", ROOT / "outputs"))

@pytest.fixture(scope="session")
def nb():
    return nbformat.read(NB_PATH, as_version=4)

@pytest.fixture(scope="session")
def code_cells(nb):
    return [(i, c.source) for i, c in enumerate(nb.cells) if c.cell_type == "code"]

@pytest.fixture(scope="session")
def lib(nb, tmp_path_factory):
    os.environ["HW4_OUT"] = str(tmp_path_factory.mktemp("lib_out")); os.environ["HW4_FAST"] = "0"
    ns = {"__name__": "hw4_lib"}
    for c in nb.cells:
        if c.cell_type == "code" and "lib" in c.metadata.get("tags", []):
            exec(compile(c.source, f"<lib cell>", "exec"), ns)
    return types.SimpleNamespace(**ns)

@pytest.fixture(scope="session")
def raw():
    return pd.read_csv(DATA_DIR / "diabetic_data.csv", na_values=["?", "", "NA"], keep_default_na=False, low_memory=False)

@pytest.fixture(scope="session")
def bundle(lib):
    import joblib
    path = RUN_OUT / "final_model.joblib"
    if not path.exists():
        pytest.skip(f"{path} not found - run the notebook first")
    main = sys.modules["__main__"]; main.Winsorizer = lib.Winsorizer      # the pickle refers to __main__.Winsorizer (defined in the notebook)
    return joblib.load(path)

# %% [markdown]
# # Homework 4 — Model Selection and Hyperparameter Tuning
# ## Predicting 30-day hospital readmission of diabetic patients
#
# | | |
# |---|---|
# | **Student** | Manidip Debnath |
# | **University** | Oakland University — School of Engineering and Computer Science |
# | **Course** | CSI 5170/4170 Machine Learning, Fall 2026 |
# | **Assignment** | Homework 4 (due Fri Nov 13, 2026, 11:59 pm) |
# | **Dataset** | Diabetes 130-US Hospitals for Years 1999-2008 (UCI ML Repository, ID 296, CC BY 4.0) |
# | **Task** | Binary classification: is a patient readmitted **within 30 days** (`readmitted == "<30"`)? |
#
# ### How this notebook is organised
#
# | Part | Section | Content |
# |---|---|---|
# | 1A | §1–§2 | Dataset choice, justification, **data postmortem** |
# | 1B | §3–§6, §8 | Cleaning, feature engineering, health checks, grouped train/validation/test split, leak-free preprocessing, imbalance study |
# | 1C | §7 | Visualisation and an interactive dashboard |
# | 2A/2B | §9–§10 | Eight models, default-hyperparameter baselines |
# | 2C | §11 | Hyperparameter tuning (Grid and Randomized search, grouped stratified CV) |
# | 3 | §12–§13 | Metrics, charts, threshold and cost analysis, final test evaluation |
# | 4 | §14 | Analysis, trade-offs, model recommendation, limitations |
# | – | §15 | Reproducibility log and red-flag audit |
#
# **Design principles** (each one is verified by code in this notebook, not just claimed):
# 1. *Split by patient, not by row* — the same patient appears in up to 40 encounters, so a random row split leaks information.
# 2. *Everything that learns from data is fitted on the training set only* (outlier bounds, imputers, scalers, encoders), inside scikit-learn pipelines.
# 3. *Three roles for three sets*: cross-validation on train tunes hyper-parameters, the validation set selects models and decision thresholds, and the test set is evaluated **once**, in the last results cell.
# 4. Accuracy is *not* used to pick models (a model that always says "no readmission" scores about 89 %). We use PR-AUC, recall, F1 and ROC-AUC.

# %% [markdown]
# ### Requirements checklist — every bullet of the assignment and where it is satisfied
#
# | Assignment requirement | Where | Evidence in this notebook |
# |---|---|---|
# | **1A** Choose an online dataset and justify it | §1 | UCI ID 296, 101,766 rows, table of reasons |
# | **1B** Handle missing values | §2, §3, §6 | audit table; `weight`, `payer_code`, `medical_specialty` handled explicitly; median imputation + missing-indicators / "Missing" category inside the pipeline |
# | **1B** Normalise / standardise | §6 | Winsorising + Yeo-Johnson power transform + standardisation (fitted on train only) |
# | **1B** Handle class imbalance (over-/under-sampling, synthetic data) | §8, §11b | none vs class weights vs random under-sampling vs **SMOTE** on default learners (§8), then applied again to the three best **tuned** models (§11b) with before/after class counts; the best resampled model is also a full candidate in the validation selection and the **test** comparison (§12-§13) |
# | **1C** Visualise the data | §7 | 9 static figures + interactive Plotly dashboard (`outputs/dashboard_eda.html`) |
# | **Note** Dataset free of major issues before proceeding | §4 | automated health report with pass/fail assertions |
# | **Note** Train / validation / test split | §5 | 60 / 20 / 20, stratified, grouped by patient, leakage proofs |
# | **2A** At least three models | §9 | eight models + a soft-vote ensemble |
# | **2B** Baselines with default hyper-parameters, accuracy / precision / recall | §10 | baseline table (plus F1, ROC-AUC, PR-AUC), strengths / weaknesses table, reference point |
# | **2C** GridSearchCV / RandomizedSearchCV | §11 | both used, plus a Grid-vs-Random experiment |
# | **2C** Define hyper-parameter spaces and ranges | §11 | printed search-space table (`outputs/search_spaces.csv`) |
# | **2C** Cross-validation | §11 | 3-fold StratifiedGroupKFold (grouped by patient) on the whole training set |
# | **2C** Optimal hyper-parameters and improvement | §11 | best-parameter table; baseline-vs-tuned table; discussion of the effect of tuning |
# | **3** Accuracy, F1, precision, recall | §12–§13 | metric tables on validation and test, worked calculation from the confusion matrix |
# | **3** Bar charts comparing configurations and methods | §12 | figure 12b (top configurations per model), 13 (baseline vs tuned), 14 (tuning gain), 15+ |
# | **4** Impact of tuning | §11, §14 | per-model Δ PR-AUC, diminishing-returns plot |
# | **4** Accuracy vs computational cost | §12, §14 | fit / search seconds vs score chart |
# | **4** Quantitative and qualitative model justification | §14 | one-standard-error rule, bootstrap CIs, written analysis |

# %% [markdown]
# ## 0. Setup
# Install hint (only needed on a fresh machine or Colab): `pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm matplotlib seaborn plotly scipy joblib`
#
# `HW4_FAST=1` runs a tiny version of the whole notebook (used for smoke tests). Leave it unset for the real run.

# %% [markdown]
# ### 0. Environment setup (runs once, safe to re-run)
# On a fresh VS Code / fresh Python (Mac, Windows or Linux) this cell checks every package the notebook needs and installs whatever is missing **into the kernel you selected**. If anything had to be installed, nothing else is needed: just continue with the next cell. Only if a message below tells you to, restart the kernel.

# %% code
import sys, subprocess, importlib.util, platform
_REQUIRED = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn", "matplotlib": "matplotlib",
             "seaborn": "seaborn", "jinja2": "jinja2", "joblib": "joblib", "lightgbm": "lightgbm", "xgboost": "xgboost",
             "imblearn": "imbalanced-learn", "IPython": "ipython", "plotly": "plotly", "nbformat": "nbformat", "ipykernel": "ipykernel"}
_missing = [pip_name for mod, pip_name in _REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _missing:
    print("Installing missing packages into this kernel:", ", ".join(_missing))
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], capture_output=True, text=True)
    if _r.returncode != 0:
        print(_r.stdout[-800:], _r.stderr[-1500:])
        raise RuntimeError("Automatic install failed. In a terminal run:  " + sys.executable + " -m pip install " + " ".join(_missing)
                           + "   (if pip says 'externally-managed-environment', create a venv: python3 -m venv .venv && source .venv/bin/activate, then select it as the kernel)")
    print("Installed. Continue with the next cell.")
else:
    print("All required packages are already installed.")
try:
    import lightgbm, xgboost                                        # on a Mac these need the OpenMP library
except Exception as _e:                                             # pragma: no cover
    if platform.system() == "Darwin":
        raise RuntimeError("LightGBM/XGBoost could not load (" + str(_e)[:120] + "). In a terminal run:  brew install libomp   then restart the kernel and run again.")
    raise
print("Python", platform.python_version(), "|", platform.system(), platform.machine(), "|", sys.executable)

# %% lib
import os, sys, time, json, math, random, re, platform, warnings, itertools
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))   # silences a Windows-only joblib message
os.environ["PYTHONWARNINGS"] = "ignore"      # also silences the worker processes used by the searches (they inherit the environment)
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as st

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, PowerTransformer
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, balanced_accuracy_score,
                             log_loss, brier_score_loss, precision_recall_curve, roc_curve,
                             confusion_matrix)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*penalty.*")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
warnings.filterwarnings("ignore", message=".*n_jobs.*")
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import OptimizeWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message=".*Unknown solver options.*")
warnings.filterwarnings("ignore", message=".*physical cores.*")

NB_START = time.time()
SEED = 42
FAST = os.environ.get("HW4_FAST", "0") == "1"
OUT = Path(os.environ.get("HW4_OUT", "outputs"))
(OUT / "figures").mkdir(parents=True, exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.titleweight": "bold", "axes.titlesize": 12})
POS_COLOR, NEG_COLOR = "#d1495b", "#2e86ab"

def savefig(name):
    """Save the current matplotlib figure into outputs/figures and show it."""
    plt.tight_layout()
    plt.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight")
    plt.show()

# %% code
print("Python", platform.python_version(), "|", platform.platform())
import sklearn
print("pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__)
for lib in ["imblearn", "xgboost", "lightgbm", "plotly"]:
    try:
        mod = __import__(lib); print(lib, mod.__version__)
    except ImportError:
        print(f"!! {lib} is missing -> pip install {'imbalanced-learn' if lib=='imblearn' else lib}")
print("FAST mode:", FAST, "| outputs ->", OUT.resolve())

# %% [markdown]
# ## 1. Dataset selection and justification (Part 1A)
#
# **Chosen dataset:** *Diabetes 130-US Hospitals for Years 1999-2008* — 101,766 hospital encounters of diabetic patients from 130 US hospitals, UCI Machine Learning Repository (ID 296), CC BY 4.0.
# Citation: Clore, Cios, DeShazo & Strack (2014), doi:10.24432/C5230J; Strack et al. (2014), *BioMed Research International*, Article ID 781670.
#
# **Why it is suitable**
#
# | Requirement of the assignment | How this dataset satisfies it |
# |---|---|
# | Real missing values to handle | `weight` 97 %, `medical_specialty` 49 %, `payer_code` 40 %, `race` 2 %, `diag_3` 1.4 % (coded as `?`); plus `max_glu_serum` (95 %) and `A1Cresult` (83 %) whose value `None` means *test not performed* |
# | Real class imbalance | Only 11.2 % of encounters are readmitted within 30 days |
# | Normalisation / encoding needed | 13 numeric + 37 categorical columns with heavy right-skew in the count features |
# | Enough rows to be credible, few enough to tune | 101,766 rows; each model can be tuned in minutes on a laptop (the whole notebook takes roughly 30 minutes to 3 hours, depending on the CPU) |
# | Meaningful trade-off discussion | A missed high-risk patient (false negative) is much more costly than an unnecessary follow-up call (false positive) |
# | Recommended split | The UCI page itself recommends a train/validation/test hold-out for model selection |
#
# **Hidden trap that makes it a good test of care:** the same patient appears in several rows (71,518 patients for 101,766 encounters). A naive random split puts one patient's encounters in both train and test. We split **by patient** to prevent this leak.

# %% code
import zipfile
# 1) Where is the data?  The notebook looks, in this order, in: $HW4_DATA, the notebook folder, ./data, and finally
#    unzips the UCI download (diabetes+130-us+hospitals+for+years+1999-2008.zip) if it finds it in the notebook folder or in ~/Downloads.
ZIP_NAME = "diabetes+130-us+hospitals+for+years+1999-2008.zip"
ZIP_CANDIDATES = [Path(os.environ.get("HW4_ZIP", "")) if os.environ.get("HW4_ZIP") else None,
                  Path(r"C:\Users\manid\Downloads") / ZIP_NAME, Path.home() / "Downloads" / ZIP_NAME, Path(ZIP_NAME)]
EXTRACT_DIR = Path("data")
_DL = Path.home() / "Downloads"                      # Mac: /Users/<you>/Downloads, Windows: C:\\Users\\<you>\\Downloads
CANDIDATE_DIRS = [os.environ.get("HW4_DATA", ""), ".", "data", EXTRACT_DIR, "diabetes+130-us+hospitals+for+years+1999-2008",
                  str(_DL), str(_DL / "diabetes+130-us+hospitals+for+years+1999-2008"), str(_DL / "diabetes"), str(_DL / "dataset"), str(_DL / "data")]
ZIP_CANDIDATES += sorted(_DL.glob("*diabet*.zip")) + sorted(_DL.glob("*130*.zip"))     # any renamed / "(1)" copy of the UCI zip

def find_data_file():
    for d in CANDIDATE_DIRS:
        if d != "" and (Path(d) / "diabetic_data.csv").exists():
            return Path(d) / "diabetic_data.csv"
    return None

DATA_FILE = find_data_file()
if DATA_FILE is None and _DL.exists():                  # last resort: look one or two folders deep inside Downloads
    _hits = [h for pat in ("*/diabetic_data.csv", "*/*/diabetic_data.csv") for h in _DL.glob(pat)]
    DATA_FILE = _hits[0] if _hits else None
if DATA_FILE is None:
    zip_path = next((z for z in ZIP_CANDIDATES if z is not None and z.exists()), None)
    if zip_path is not None:
        EXTRACT_DIR.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(EXTRACT_DIR)
        hits = list(EXTRACT_DIR.rglob("diabetic_data.csv"))
        DATA_FILE = hits[0] if hits else None
        print(f"Unzipped {zip_path} -> {EXTRACT_DIR.resolve()}")
if DATA_FILE is None:
    raise FileNotFoundError(f"diabetic_data.csv not found (current folder: {Path.cwd()}). Put the UCI ZIP "
                            f"({ZIP_NAME}) or diabetic_data.csv next to this notebook, or set HW4_DATA / HW4_ZIP.")
MAP_FILE = DATA_FILE.with_name("IDS_mapping.csv")

# Missing values are coded as '?'.  NOTE: the literal text "None" in max_glu_serum / A1Cresult means
# "test not performed" -- a real category -- so pandas' default NA parsing must be switched off.
raw = pd.read_csv(DATA_FILE, na_values=["?", "", "NA"], keep_default_na=False, low_memory=False)
print(f"Loaded {DATA_FILE}  ->  {raw.shape[0]:,} rows x {raw.shape[1]} columns")
raw.head(3).T.head(12)

# %% [markdown]
# ## 2. Data postmortem (Part 1A/1B) — what is wrong with this data, and what do we do about it?
# A column-by-column audit before touching anything. Each flag becomes a documented decision in §3.

# %% code
def audit_columns(df):
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        vc = s.value_counts(dropna=True)
        top_share = (vc.iloc[0] / s.notna().sum()) if len(vc) else np.nan
        flags = []
        miss = s.isna().mean()
        if miss > 0.5: flags.append("HIGH-MISSING")
        elif miss > 0: flags.append("some-missing")
        if top_share > 0.99: flags.append("NEAR-CONSTANT")
        if (not pd.api.types.is_numeric_dtype(s)) and s.nunique() > 50: flags.append("HIGH-CARDINALITY")
        if c in ("encounter_id", "patient_nbr"): flags.append("ID")
        if pd.api.types.is_numeric_dtype(s) and s.skew() > 3: flags.append("SKEWED")
        rows.append(dict(column=c, dtype=str(s.dtype), missing_pct=round(100 * miss, 1), n_unique=s.nunique(),
                         top_value=str(vc.index[0]) if len(vc) else None, top_share_pct=round(100 * top_share, 1),
                         flags=", ".join(flags)))
    return pd.DataFrame(rows)

audit = audit_columns(raw)
audit.to_csv(OUT / "postmortem_columns.csv", index=False)
print("Columns with at least one flag:", (audit["flags"] != "").sum(), "of", len(audit))
audit[audit["flags"].str.contains("HIGH|NEAR|ID|SKEWED")].reset_index(drop=True)

# %% code
# Row-level findings
disp = raw["discharge_disposition_id"]
EXPIRED_HOSPICE = {11, 13, 14, 19, 20, 21}          # expired / hospice (see IDS_mapping.csv)
findings = pd.DataFrame([
    ("Rows / columns", f"{raw.shape[0]:,} / {raw.shape[1]}", "-"),
    ("Duplicate encounter_id", int(raw.encounter_id.duplicated().sum()), "none to drop"),
    ("Unique patients", f"{raw.patient_nbr.nunique():,}", "repeat patients -> must split by patient"),
    ("Rows from patients with >1 encounter", int(raw.patient_nbr.duplicated(keep=False).sum()), "leak risk with random split"),
    ("Max encounters of one patient", int(raw.patient_nbr.value_counts().max()), "-"),
    ("Expired / hospice discharges", int(disp.isin(EXPIRED_HOSPICE).sum()), "exclude: cannot be readmitted"),
    ("Readmitted <30 among them", int(((raw.readmitted == '<30') & disp.isin(EXPIRED_HOSPICE)).sum()), "almost never positive"),
    ("gender == Unknown/Invalid", int((raw.gender == "Unknown/Invalid").sum()), "drop"),
    ("Positive rate (<30 days)", f"{(raw.readmitted == '<30').mean():.2%}", "imbalance -> study techniques"),
    ("Cells with missing values", f"{raw.drop(columns=['readmitted']).isna().mean().mean():.2%}", "impute / category"),
], columns=["finding", "value", "decision"])
findings

# %% code
# Which diagnosis codes / specialties explode the dimensionality?
print("diag_1 distinct codes:", raw.diag_1.nunique(), "| diag_2:", raw.diag_2.nunique(), "| diag_3:", raw.diag_3.nunique())
print("medical_specialty distinct:", raw.medical_specialty.nunique(), "| payer_code distinct:", raw.payer_code.nunique())
num_raw = raw.select_dtypes("number").drop(columns=["encounter_id", "patient_nbr", "admission_type_id",
                                                    "discharge_disposition_id", "admission_source_id"])
pd.DataFrame({"skew": num_raw.skew().round(2), "max": num_raw.max(),
              "p99": num_raw.quantile(0.99), "n_above_p99x3": (num_raw > 3 * num_raw.quantile(0.99).clip(lower=1)).sum()})

# %% [markdown]
# ### Postmortem summary — decisions taken
#
# | # | Finding | Decision | Reason |
# |---|---|---|---|
# | 1 | `?` placeholders | converted to `NaN` on load | they are missing data, not a category |
# | 2 | `weight` 97 % missing | **drop** | cannot be imputed credibly |
# | 3 | `max_glu_serum` 95 %, `A1Cresult` 83 % "missing" are really **"None" = test not done** | keep as an explicit category | whether a test was ordered carries clinical information |
# | 4 | `medical_specialty` 49 %, `payer_code` 40 % missing | `"Missing"` category + rare-level grouping inside the encoder | avoids 73 sparse dummy columns |
# | 5 | `race`, `diag_2`, `diag_3` < 3 % missing | `"Missing"` category | tiny gaps, informative enough |
# | 6 | 15 near-constant medication columns (> 99 % one value) | drop (kept only as inputs to count features) | no signal, add noise |
# | 7 | 700+ ICD-9 codes in `diag_1/2/3` | map to 8 clinical groups (Strack et al. 2014 scheme) | tames cardinality, keeps meaning |
# | 8 | Expired / hospice discharges | **exclude** | they cannot be readmitted |
# | 9 | 3 `Unknown/Invalid` genders | drop | negligible |
# | 10 | Heavy right-skew in counts (up to 76 emergency visits) | winsorise at train 0.1/99.9 %, Yeo-Johnson, standardise | needed for linear/NN models, harmless for trees |
# | 11 | Repeat patients | **grouped split + grouped CV** | prevents leakage |
# | 12 | Imbalance 1:8 | compare none / class-weight / under-sampling / SMOTE; tune class weights | PR-AUC and recall, not accuracy |

# %% [markdown]
# ## 3. Cleaning and feature engineering (Part 1B)
# All functions below are **pure** (no global state, nothing fitted) so the identical code runs at training time and when scoring a brand-new patient. Cells tagged `lib` are also re-used verbatim by the automated test-suite.

# %% lib
EXPIRED_HOSPICE = {11, 13, 14, 19, 20, 21}
MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
            "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
# columns where >99 % of encounters share one value (verified against the data in the audit cell below)
NEAR_CONST_COLS = ["nateglinide", "chlorpropamide", "acetohexamide", "tolbutamide", "acarbose", "miglitol",
                   "troglitazone", "tolazamide", "examide", "citoglipton", "glyburide-metformin",
                   "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
                   "metformin-pioglitazone"]
MED_KEEP = [c for c in MED_COLS if c not in NEAR_CONST_COLS]
RAW_NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
ID_LIKE = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
NUM_COLS = RAW_NUM + ["age_mid", "total_prior_visits", "n_meds_active", "n_meds_changed",
                      "lab_per_day", "meds_per_day", "diag_count_diabetes"]
CAT_COLS = (["race", "gender", "age"] + ID_LIKE + ["payer_code", "medical_specialty", "max_glu_serum",
            "A1Cresult", "change", "diabetesMed", "diag_1_grp", "diag_2_grp", "diag_3_grp"] + MED_KEEP)
FEATURES = NUM_COLS + CAT_COLS

def icd9_group(code):
    """Map an ICD-9 code to one of 8 clinical groups (scheme of Strack et al., 2014). Never raises."""
    if code is None:
        return "Missing"
    try:
        if isinstance(code, float) and math.isnan(code):
            return "Missing"
    except Exception:
        pass
    s = str(code).strip()
    if s in ("", "?", "nan", "NaN", "None", "<NA>"):
        return "Missing"
    if s[0] in "VvEe":
        return "Other"
    try:
        x = float(s)
    except ValueError:
        return "Other"
    if not math.isfinite(x):
        return "Other"
    i = int(x)
    if 250 <= x < 251:                       return "Diabetes"
    if 390 <= i <= 459 or i == 785:           return "Circulatory"
    if 460 <= i <= 519 or i == 786:           return "Respiratory"
    if 520 <= i <= 579 or i == 787:           return "Digestive"
    if 800 <= i <= 999:                       return "Injury"
    if 710 <= i <= 739:                       return "Musculoskeletal"
    if 580 <= i <= 629 or i == 788:           return "Genitourinary"
    if 140 <= i <= 239:                       return "Neoplasms"
    return "Other"

_AGE_RE = re.compile(r"\[(\d+)-(\d+)\)")
def age_midpoint(a):
    """'[70-80)' -> 75.0 ; anything unparsable -> NaN."""
    m = _AGE_RE.match(str(a))
    return (int(m.group(1)) + int(m.group(2))) / 2 if m else np.nan

def _id_to_str(v):
    return "Missing" if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)

def clean_raw(df):
    """Normalise placeholders and dtypes. Safe to call on a single new record."""
    d = df.copy()
    d = d.replace({"?": np.nan, "": np.nan})
    for c in RAW_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ID_LIKE:
        d[c] = pd.to_numeric(d[c], errors="coerce").map(_id_to_str)
    return d

def engineer(df):
    """Raw dataframe -> model feature frame (columns == FEATURES). No fitting, no target, no row removal."""
    d = clean_raw(df)
    d["age_mid"] = d["age"].map(age_midpoint)
    d["total_prior_visits"] = d[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1, min_count=1)
    meds = d[MED_COLS].astype(object)
    d["n_meds_active"] = meds.apply(lambda col: col.notna() & (col != "No")).sum(axis=1)
    d["n_meds_changed"] = meds.apply(lambda col: col.isin(["Up", "Down"])).sum(axis=1)
    days = d["time_in_hospital"].clip(lower=1)
    d["lab_per_day"] = d["num_lab_procedures"] / days
    d["meds_per_day"] = d["num_medications"] / days
    for k in (1, 2, 3):
        d[f"diag_{k}_grp"] = d[f"diag_{k}"].map(icd9_group)
    d["diag_count_diabetes"] = (d[["diag_1_grp", "diag_2_grp", "diag_3_grp"]] == "Diabetes").sum(axis=1)
    for c in ["race", "gender", "age", "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + MED_KEEP:
        d[c] = d[c].astype(object).where(d[c].notna(), "Missing").astype(str)
    return d[FEATURES].copy()

def filter_rows(df):
    """Training-time row removal (never applied to a new patient we must score)."""
    d = df.drop_duplicates("encounter_id")
    d = d[d["gender"] != "Unknown/Invalid"]
    d = d[~d["discharge_disposition_id"].isin(EXPIRED_HOSPICE)]
    return d

def make_target(df):
    return (df["readmitted"] == "<30").astype(int)

# %% code
# Verify the hard-coded near-constant list against the data (label-free check)
dominant = {c: raw[c].value_counts(normalize=True, dropna=False).iloc[0] for c in MED_COLS}
computed_nc = sorted([c for c, v in dominant.items() if v > 0.99])
assert computed_nc == sorted(NEAR_CONST_COLS), (computed_nc, NEAR_CONST_COLS)
print(f"OK: {len(NEAR_CONST_COLS)} near-constant medication columns confirmed; {len(MED_KEEP)} medication columns kept.")

df = filter_rows(raw)
if FAST:                                    # smoke-test mode: a 20k-row sample keeps every code path but runs in minutes
    df = df.sample(20000, random_state=SEED)
df = df.reset_index(drop=True)
y = make_target(df)
groups = df["patient_nbr"].to_numpy()
X = engineer(df)
print(f"Rows kept: {len(df):,} of {len(raw):,}  (removed {len(raw)-len(df):,})")
print(f"Feature matrix: {X.shape[0]:,} x {X.shape[1]}  ({len(NUM_COLS)} numeric, {len(CAT_COLS)} categorical)")
print(f"Positive rate: {y.mean():.2%}")
X.head(3).T.head(18)

# %% [markdown]
# ## 4. Is the dataset ready? Automated health checks (Part 1 note)
# The assignment asks us to *"ensure the dataset is free of major issues (e.g. missing values or imbalance) before proceeding"*. Instead of just asserting this, we compute it. `health_report` is run on the **raw** data (to show the problems exist) and again on the **cleaned, preprocessed** data (to prove they are resolved or consciously mitigated).

# %% lib
def health_report(Xf, yv, ids=None, groups=None, min_minority=0.20, stage=""):
    """Return a DataFrame of PASS / WARN / FAIL checks. Works on raw or encoded numeric data."""
    Xd = pd.DataFrame(Xf)
    num = Xd.select_dtypes("number")
    miss_cells = Xd.isna().mean().mean()
    col_miss = Xd.isna().mean()
    rows = []
    def add(check, value, rule, status): rows.append(dict(stage=stage, check=check, value=value, rule=rule, status=status))
    add("missing cells", f"{miss_cells:.2%}", "== 0 %", "PASS" if miss_cells == 0 else "WARN")
    add("columns > 50 % missing", int((col_miss > .5).sum()), "== 0", "PASS" if (col_miss > .5).sum() == 0 else "FAIL")
    add("infinite values", int(np.isinf(num.to_numpy(dtype=float)).sum()) if num.shape[1] else 0, "== 0",
        "PASS" if (num.shape[1] == 0 or not np.isinf(num.to_numpy(dtype=float)).any()) else "FAIL")
    nconst = int((Xd.nunique(dropna=False) <= 1).sum())
    add("constant columns", nconst, "== 0", "PASS" if nconst == 0 else "WARN")
    if ids is not None:
        nd = int(pd.Series(ids).duplicated().sum()); add("duplicate encounter ids", nd, "== 0", "PASS" if nd == 0 else "FAIL")
    if groups is not None:
        rep = float(pd.Series(groups).duplicated(keep=False).mean())
        add("rows from repeat patients", f"{rep:.1%}", "needs grouped split", "WARN" if rep > 0 else "PASS")
    yv = np.asarray(yv)
    ok = set(np.unique(yv)) <= {0, 1}
    add("target is binary 0/1", str([int(v) for v in np.unique(yv)]), "subset of {0,1}", "PASS" if ok else "FAIL")
    minority = min(yv.mean(), 1 - yv.mean())
    add("minority class share", f"{minority:.1%}", f">= {min_minority:.0%} balanced", "PASS" if minority >= min_minority else "WARN")
    return pd.DataFrame(rows)

def assert_no_failures(report):
    bad = report[report.status == "FAIL"]
    assert bad.empty, f"Health check FAILED:\n{bad}"

# %% code
raw_report = health_report(raw.drop(columns=["readmitted"]), make_target(raw), ids=raw.encounter_id, groups=raw.patient_nbr, stage="RAW")
raw_report

# %% [markdown]
# On the raw data the checks flag exactly what the postmortem found: heavy missingness, repeat patients and imbalance. The same report is re-run after preprocessing in §6.

# %% [markdown]
# ## 5. Train / validation / test split (Part 1)
# *Grouped and stratified*: `StratifiedGroupKFold` on `patient_nbr` keeps every patient entirely inside one subset **and** keeps the positive rate similar. Target proportions: 60 % train, 20 % validation, 20 % test.

# %% lib
def grouped_three_way_split(yv, grp, seed=42):
    """Return (train_idx, val_idx, test_idx) ~ 60/20/20, disjoint by group, approximately stratified."""
    yv = np.asarray(yv); grp = np.asarray(grp); idx = np.arange(len(yv))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest, test = next(outer.split(idx, yv, grp))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(inner.split(rest, yv[rest], grp[rest]))
    return rest[tr_rel], rest[va_rel], test

# %% code
tr_idx, va_idx, te_idx = grouped_three_way_split(y, groups, SEED)
X_train, y_train, g_train = X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx].reset_index(drop=True), groups[tr_idx]
X_val,   y_val,   g_val   = X.iloc[va_idx].reset_index(drop=True), y.iloc[va_idx].reset_index(drop=True), groups[va_idx]
X_test,  y_test,  g_test  = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True), groups[te_idx]

split_table = pd.DataFrame({
    "subset": ["train", "validation", "test"],
    "rows": [len(tr_idx), len(va_idx), len(te_idx)],
    "share": [len(tr_idx) / len(y), len(va_idx) / len(y), len(te_idx) / len(y)],
    "patients": [len(set(g_train)), len(set(g_val)), len(set(g_test))],
    "positives": [int(y_train.sum()), int(y_val.sum()), int(y_test.sum())],
    "positive_rate": [y_train.mean(), y_val.mean(), y_test.mean()]})
display_fmt = split_table.style.format({"share": "{:.1%}", "positive_rate": "{:.2%}", "rows": "{:,}", "patients": "{:,}", "positives": "{:,}"})

# ---- leakage proof: no patient is shared between subsets ----
assert set(g_train).isdisjoint(g_val) and set(g_train).isdisjoint(g_test) and set(g_val).isdisjoint(g_test), "PATIENT LEAK between splits!"
assert len(set(tr_idx) | set(va_idx) | set(te_idx)) == len(y) and not (set(tr_idx) & set(va_idx)) and not (set(tr_idx) & set(te_idx)) and not (set(va_idx) & set(te_idx))
print("PASS: splits are disjoint by row AND by patient; they cover every row exactly once.")
display_fmt

# %% [markdown]
# ## 6. Leak-free preprocessing pipeline (Part 1B)
#
# | Step | Technique | Why this one |
# |---|---|---|
# | Outliers | **Winsorizer** (clip to the *training* 0.1 % / 99.9 % quantiles) | extreme counts (76 emergency visits) cannot dominate; also makes scoring robust to garbage input |
# | Missing numerics | median imputation **+ missing-indicator flags** | keeps the "was missing" signal |
# | Skew + scale | **Yeo-Johnson power transform + standardisation** | handles zeros (unlike Box-Cox), fixes skew, needed for logistic regression and the neural network |
# | Categoricals | `"Missing"` level + **one-hot with rare-level grouping** (levels under 0.5 % are pooled; unseen levels are tolerated) | bounded dimensionality, no crash on new categories |
# | Fitting | all of the above inside an sklearn `Pipeline` | statistics are learned on the training fold only (also inside every CV fold) |

# %% lib
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to [lower, upper] quantiles learned in fit(). NaN stays NaN; +-inf is clipped."""
    def __init__(self, lower=0.001, upper=0.999):
        self.lower = lower; self.upper = upper
    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        A = np.where(np.isfinite(A), A, np.nan)
        self.lo_ = np.nanquantile(A, self.lower, axis=0)
        self.hi_ = np.nanquantile(A, self.upper, axis=0)
        self.n_features_in_ = A.shape[1]
        return self
    def transform(self, X):
        A = np.asarray(X, dtype=float)
        return np.clip(A, self.lo_, self.hi_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

def make_preprocessor(num_cols=None, cat_cols=None, min_freq=0.005):
    num_cols = NUM_COLS if num_cols is None else num_cols
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    num_pipe = Pipeline([("winsor", Winsorizer()),
                         ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("power", PowerTransformer(method="yeo-johnson", standardize=True))])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq,
                                                  sparse_output=False, dtype=np.float32))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
                             remainder="drop", verbose_feature_names_out=False)

# %% code
t0 = time.time()
pre_demo = make_preprocessor().fit(X_train)                 # statistics from TRAIN only
Z_train, Z_val, Z_test = (pre_demo.transform(Z) for Z in (X_train, X_val, X_test))
feat_names = list(pre_demo.get_feature_names_out())
print(f"Encoded feature matrix: train {Z_train.shape}, val {Z_val.shape}, test {Z_test.shape}  ({time.time()-t0:.1f}s)")

after_report = health_report(pd.DataFrame(Z_train, columns=feat_names), y_train, ids=df.iloc[tr_idx].encounter_id.to_numpy(), groups=g_train, stage="CLEANED+ENCODED (train)")
assert_no_failures(after_report)
pd.concat([raw_report, after_report]).reset_index(drop=True)

# %% [markdown]
# **Reading the report.** After preprocessing there are **no missing cells, no infinities, no duplicate ids**, so the two hard requirements (missing values, data validity) are `PASS`. The two `WARN` rows that remain are *deliberate*: repeat patients are handled by the grouped split, and the 11 % minority class is handled by the imbalance study in the next section — we do not pretend the imbalance is gone.

# %% code
# Proof that preprocessing really learned from train only: the scaler mean on TRAIN is ~0, on validation it is not
num_names = [n for n in feat_names if n in NUM_COLS]
k = [feat_names.index(n) for n in num_names]
drift = pd.DataFrame({"train_mean": Z_train[:, k].mean(0), "val_mean": Z_val[:, k].mean(0), "test_mean": Z_test[:, k].mean(0)}, index=num_names).round(3)
print("max |train mean| =", np.abs(drift.train_mean).max(), "(≈0 by construction)  |  max |val mean| =", np.abs(drift.val_mean).max())
drift.head(8)

# %% [markdown]
# ## 7. Data visualisation and interactive dashboard (Part 1C)
# Exploratory plots use the **training set only**, so nothing about the test set can influence modelling choices.

# %% code
train_df = X_train.copy(); train_df["y"] = y_train.values
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
raw["readmitted"].value_counts().reindex(["NO", ">30", "<30"]).plot.bar(ax=ax[0], color=["#8fa3ad", "#8fa3ad", POS_COLOR]); ax[0].set_title("Original 3-class target"); ax[0].set_xlabel("")
for p in ax[0].patches: ax[0].annotate(f"{p.get_height():,.0f}\n({p.get_height()/len(raw):.1%})", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom", fontsize=9)
ax[0].set_ylim(0, 65000)
sp = pd.DataFrame({"train": y_train.value_counts(normalize=True), "validation": y_val.value_counts(normalize=True), "test": y_test.value_counts(normalize=True)}).T.rename(columns={0: "not readmitted <30d", 1: "readmitted <30d"})
sp.plot.bar(stacked=True, ax=ax[1], color=[NEG_COLOR, POS_COLOR]); ax[1].set_title("Binary target is stratified across splits"); ax[1].set_ylabel("share"); ax[1].legend(fontsize=8, loc="lower right"); ax[1].tick_params(axis="x", rotation=0)
cnt = raw.patient_nbr.value_counts().value_counts().sort_index()
ax[2].bar(cnt.index[:10].astype(str), cnt.values[:10], color="#8fa3ad"); ax[2].set_title("Encounters per patient (repeat patients)"); ax[2].set_xlabel("number of encounters"); ax[2].set_yscale("log"); ax[2].set_ylabel("patients (log)")
savefig("01_target_and_patients")

# %% code
miss = raw.isna().mean().mul(100).sort_values(ascending=False); miss = miss[miss > 0]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
sns.barplot(x=miss.values, y=miss.index, ax=ax[0], color="#c9a227"); ax[0].set_title("Missing values in the RAW data (%)"); ax[0].set_xlabel("% missing"); ax[0].set_ylabel("")
for i, v in enumerate(miss.values): ax[0].text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
ax[0].set_xlim(0, 115)
sample_cols = ["weight", "max_glu_serum", "A1Cresult", "medical_specialty", "payer_code", "race", "diag_3", "diag_2"]
sns.heatmap(raw[sample_cols].sample(300, random_state=SEED).isna().T, cbar=False, cmap=["#e6eef2", "#d1495b"], ax=ax[1], xticklabels=False); ax[1].set_title("Missingness pattern (300 random rows; red = missing)")
savefig("02_missing_values")

# %% code
cols = ["time_in_hospital", "num_lab_procedures", "num_medications", "number_inpatient", "number_diagnoses", "num_procedures"]
fig, axes = plt.subplots(2, 3, figsize=(16, 7))
for a, c in zip(axes.ravel(), cols):
    hi = train_df[c].quantile(.995)
    sns.histplot(data=train_df[train_df[c] <= hi], x=c, hue="y", stat="density", common_norm=False, element="step", bins=30, palette={0: NEG_COLOR, 1: POS_COLOR}, ax=a)
    a.set_title(c); a.legend_.remove() if a.legend_ else None
axes[0, 0].legend(["readmitted <30d", "not readmitted"], fontsize=8)
savefig("03_numeric_distributions_by_class")

# %% code
def rate_table(col, data=train_df, top=None, order=None):
    g = data.groupby(col)["y"].agg(["mean", "count"])
    g["se"] = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"]); g["ci"] = 1.96 * g["se"]
    if top: g = g.sort_values("count", ascending=False).head(top)
    return g.loc[order] if order is not None else g.sort_index()

panels = [("age", None, None), ("diag_1_grp", None, None), ("discharge_disposition_id", 8, None), ("admission_type_id", None, None),
          ("A1Cresult", None, None), ("change", None, None), ("diabetesMed", None, None), ("medical_specialty", 8, None)]
fig, axes = plt.subplots(2, 4, figsize=(20, 8)); base = y_train.mean()
for a, (c, top, order) in zip(axes.ravel(), panels):
    g = rate_table(c, top=top)
    a.barh(g.index.astype(str), g["mean"] * 100, xerr=g["ci"] * 100, color="#6c8ea4", ecolor="#444", capsize=2)
    a.axvline(base * 100, color=POS_COLOR, ls="--", lw=1); a.set_title(f"30-day readmission % by {c}"); a.set_xlabel("%")
fig.suptitle(f"Readmission rate by category (dashed = overall {base:.1%}; bars = 95% CI)", y=1.01, fontweight="bold")
savefig("04_rates_by_category")

# %% code
fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
g = rate_table("number_inpatient", data=train_df.assign(number_inpatient=train_df.number_inpatient.clip(upper=6)))
ax[0].errorbar(g.index, g["mean"] * 100, yerr=g["ci"] * 100, marker="o", color=POS_COLOR, capsize=3); ax[0].set_title("Rate vs prior inpatient visits (≥6 pooled)"); ax[0].set_xlabel("prior inpatient visits"); ax[0].set_ylabel("% readmitted <30d")
tp = train_df.groupby(pd.cut(train_df.total_prior_visits, [-1, 0, 1, 2, 4, 8, 1000]), observed=True)["y"].mean() * 100
tp.plot.bar(ax=ax[1], color="#6c8ea4"); ax[1].set_title("Rate vs total prior visits (outpatient+ER+inpatient)"); ax[1].set_xlabel("")
ax[1].tick_params(axis="x", rotation=30)
sns.boxplot(data=train_df, x="y", y="num_medications", hue="y", palette=[NEG_COLOR, POS_COLOR], legend=False, ax=ax[2], showfliers=False); ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["not readmitted", "readmitted <30d"]); ax[2].set_title("Medications per stay"); ax[2].set_xlabel("")
savefig("05_key_drivers")

# %% code
corr_cols = NUM_COLS
C = train_df[corr_cols].assign(target=train_df.y).corr(method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [1.5, 1]})
sns.heatmap(C, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax[0], cbar_kws={"shrink": .7}); ax[0].set_title("Spearman correlation (training set)")
tgt = C["target"].drop("target").sort_values()
ax[1].barh(tgt.index, tgt.values, color=np.where(tgt.values > 0, POS_COLOR, NEG_COLOR)); ax[1].set_title("Correlation with the target"); ax[1].axvline(0, color="k", lw=.8)
savefig("06_correlation")

# %% code
# Which features carry information about the target?  Mutual information on the training set (ordinal-coded categoricals)
from sklearn.feature_selection import mutual_info_classif
mi_X = X_train.copy()
for c in CAT_COLS: mi_X[c] = mi_X[c].astype("category").cat.codes
mi_X = mi_X.fillna(mi_X.median(numeric_only=True))
mi = pd.Series(mutual_info_classif(mi_X, y_train, discrete_features=[c in CAT_COLS for c in FEATURES], random_state=SEED),
               index=FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 6)); mi.head(20)[::-1].plot.barh(ax=ax, color="#6c8ea4"); ax.set_title("Top 20 features by mutual information with 30-day readmission"); ax.set_xlabel("mutual information (nats)")
savefig("07_mutual_information")
mi.head(10).round(4).to_frame("MI")

# %% code
# Effect of the preprocessing on the most skewed features: before vs after
sk = X_train[RAW_NUM].skew().sort_values(ascending=False).head(3).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(15, 6))
for j, c in enumerate(sk):
    kidx = feat_names.index(c)
    sns.histplot(X_train[c].clip(upper=X_train[c].quantile(.999)), bins=40, ax=axes[0, j], color="#8fa3ad"); axes[0, j].set_title(f"{c} — raw (skew {X_train[c].skew():.1f})")
    sns.histplot(Z_train[:, kidx], bins=40, ax=axes[1, j], color=NEG_COLOR); axes[1, j].set_title(f"{c} — winsorised + Yeo-Johnson + z-score (skew {st.skew(Z_train[:, kidx]):.1f})")
savefig("08_before_after_scaling")

# %% code
# 2-D projection of the encoded training data (PCA via TruncatedSVD) -- is the problem linearly separable?  (spoiler: no)
from sklearn.decomposition import TruncatedSVD
rs = np.random.RandomState(SEED); pick = rs.choice(len(Z_train), 6000, replace=False)
svd = TruncatedSVD(2, random_state=SEED).fit(Z_train); P = svd.transform(Z_train[pick])
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.scatter(P[y_train.values[pick] == 0, 0], P[y_train.values[pick] == 0, 1], s=6, alpha=.35, c=NEG_COLOR, label="not readmitted")
ax.scatter(P[y_train.values[pick] == 1, 0], P[y_train.values[pick] == 1, 1], s=8, alpha=.6, c=POS_COLOR, label="readmitted <30d")
ax.set_title(f"2-D projection (explains {svd.explained_variance_ratio_.sum():.1%} of variance)"); ax.legend(); savefig("09_projection")

# %% code
# ---------- Interactive dashboard (Plotly) -- saved as a stand-alone HTML file as well ----------
import plotly.graph_objects as go
from plotly.subplots import make_subplots

age_g = rate_table("age"); prior_g = rate_table("number_inpatient", data=train_df.assign(number_inpatient=train_df.number_inpatient.clip(upper=6)))
dx_g = rate_table("diag_1_grp").sort_values("mean"); dis_g = rate_table("discharge_disposition_id", top=8).sort_values("mean")
fig = make_subplots(rows=3, cols=3, specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
                                             [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
                                             [{"type": "xy"}, {"type": "xy"}, {"type": "heatmap"}]],
                    row_heights=[0.14, 0.43, 0.43], vertical_spacing=0.09,
                    subplot_titles=("", "", "", "Readmission % by age group", "Readmission % by prior inpatient visits", "Readmission % by primary diagnosis group",
                                    "Readmission % by discharge destination (top 8)", "Hospital days: readmitted vs not", "Correlation of numeric features"))
fig.add_trace(go.Indicator(mode="number", value=len(df), title={"text": "Encounters (after cleaning)"}), 1, 1)
fig.add_trace(go.Indicator(mode="number", value=100 * y.mean(), number={"suffix": " %", "valueformat": ".1f"}, title={"text": "Readmitted within 30 days"}), 1, 2)
fig.add_trace(go.Indicator(mode="number", value=df.patient_nbr.nunique(), title={"text": "Distinct patients"}), 1, 3)
fig.add_trace(go.Bar(x=age_g.index.astype(str), y=age_g["mean"] * 100, error_y=dict(type="data", array=age_g["ci"] * 100), marker_color="#6c8ea4", name="age"), 2, 1)
fig.add_trace(go.Scatter(x=prior_g.index, y=prior_g["mean"] * 100, error_y=dict(type="data", array=prior_g["ci"] * 100), mode="lines+markers", marker_color=POS_COLOR, name="prior inpatient"), 2, 2)
fig.add_trace(go.Bar(y=dx_g.index, x=dx_g["mean"] * 100, orientation="h", marker_color="#6c8ea4", name="diagnosis"), 2, 3)
fig.add_trace(go.Bar(y=dis_g.index.astype(str), x=dis_g["mean"] * 100, orientation="h", marker_color="#6c8ea4", name="discharge"), 3, 1)
for lab, col in [(0, NEG_COLOR), (1, POS_COLOR)]:
    fig.add_trace(go.Histogram(x=train_df.loc[train_df.y == lab, "time_in_hospital"], histnorm="probability density", opacity=.6, marker_color=col, name="readmitted" if lab else "not readmitted"), 3, 2)
fig.add_trace(go.Heatmap(z=C.values, x=C.columns, y=C.columns, colorscale="RdBu", zmid=0, showscale=False), 3, 3)
fig.update_layout(height=1000, width=1250, template="plotly_white", barmode="overlay", showlegend=False,
                  title_text="<b>Diabetes 130-US Hospitals — training-set dashboard</b>", font=dict(size=11))
fig.write_html(OUT / "dashboard_eda.html", include_plotlyjs=True)
print("Interactive dashboard saved to", OUT / "dashboard_eda.html")
try:
    fig.show()
except Exception as _e:                      # e.g. a missing notebook renderer: the dashboard is already saved as HTML
    print("Inline display skipped (" + str(_e)[:80] + "); open outputs/dashboard_eda.html in a browser instead.")
# %% [markdown]
# ## 8. Handling the class imbalance (Part 1B)
# Only 11.2 % of encounters are positive. We compare four ways of preparing the *training* data (never validation/test) using two very different learners — logistic regression and gradient boosting — and judge them on the **validation** set with imbalance-aware metrics.
#
# | Strategy | What it does | Known cost |
# |---|---|---|
# | none | train on the data as is | model under-predicts the minority class |
# | class weights | penalise minority errors more, no data change | none (free) |
# | random under-sampling to 1:2 | throws away majority rows | information loss |
# | SMOTE to 1:2 (Chawla et al., 2002) | synthesises minority points between neighbours | slow; blind to categorical meaning (applied after one-hot) |
#
# Resampling happens **inside an `imblearn` pipeline**, i.e. only on the training part of each fit.

# %% lib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

def build_pipeline(clf, sampler=None):
    """preprocessing -> (optional resampler, active only during fit) -> classifier."""
    if sampler is None:
        return Pipeline([("pre", make_preprocessor()), ("clf", clf)])
    return ImbPipeline([("pre", make_preprocessor()), ("samp", sampler), ("clf", clf)])

def positive_proba(model, X):
    return model.predict_proba(X)[:, 1]

def best_f1_threshold(yv, p):
    """Threshold that maximises F1 on (yv, p). Returns (threshold, f1)."""
    prec, rec, thr = precision_recall_curve(yv, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return (float(thr[i]) if len(thr) else 0.5), float(f1[i] if len(thr) else 0.0)

def cost_threshold(yv, p, c_fn=5.0, c_fp=1.0):
    """Threshold minimising  c_fn * FN + c_fp * FP  on (yv, p)."""
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.01, 0.99, 197)), 6))
    yv = np.asarray(yv)
    costs = [c_fn * np.sum((p < t) & (yv == 1)) + c_fp * np.sum((p >= t) & (yv == 0)) for t in grid]
    return float(grid[int(np.argmin(costs))]), float(np.min(costs))

def evaluate(yv, p, thr=0.5):
    """All metrics for one set of probabilities at one threshold."""
    yv = np.asarray(yv); p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7); pred = (p >= thr).astype(int)
    k = max(1, int(round(0.10 * len(p)))); top = np.argsort(-p)[:k]
    return dict(threshold=float(thr), accuracy=accuracy_score(yv, pred), precision=precision_score(yv, pred, zero_division=0),
                recall=recall_score(yv, pred, zero_division=0), f1=f1_score(yv, pred, zero_division=0),
                specificity=float(np.mean(pred[yv == 0] == 0)) if (yv == 0).any() else np.nan,
                balanced_acc=balanced_accuracy_score(yv, pred), mcc=matthews_corrcoef(yv, pred),
                roc_auc=roc_auc_score(yv, p), pr_auc=average_precision_score(yv, p),
                log_loss=log_loss(yv, p, labels=[0, 1]), brier=brier_score_loss(yv, p),
                recall_at_top10=float(yv[top].sum() / max(1, yv.sum())), lift_at_top10=float(yv[top].mean() / max(1e-12, yv.mean())))

# %% code
t_all = time.time()
sub = slice(None) if not FAST else slice(0, 6000)                  # FAST mode keeps the imbalance demo tiny
Xs, ys = X_train.iloc[sub], y_train.iloc[sub]
strategies = {"none": (None, None), "class weights": (None, "balanced"),
              "under-sample 1:2": (RandomUnderSampler(sampling_strategy=0.5, random_state=SEED), None),
              "SMOTE 1:2": (SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED), None)}
learners = {"LogReg": lambda cw: LogisticRegression(max_iter=2000, class_weight=cw),
            "HistGB": lambda cw: HistGradientBoostingClassifier(class_weight=cw, random_state=SEED)}
rows = []
for lname, mk in learners.items():
    for sname, (sampler, cw) in strategies.items():
        t0 = time.time()
        pipe = build_pipeline(mk(cw), clone(sampler) if sampler is not None else None).fit(Xs, ys)
        fit_s = time.time() - t0
        p = positive_proba(pipe, X_val)
        thr_best, f1_best = best_f1_threshold(y_val, p)
        m = evaluate(y_val, p, 0.5)
        rows.append(dict(learner=lname, strategy=sname, pr_auc=m["pr_auc"], roc_auc=m["roc_auc"], recall_at_0_5=m["recall"],
                         precision_at_0_5=m["precision"], f1_at_0_5=m["f1"], best_f1=f1_best, best_threshold=thr_best, fit_seconds=fit_s))
        print(f"{lname:7s} {sname:18s} PR-AUC {m['pr_auc']:.3f}  recall@0.5 {m['recall']:.3f}  F1@0.5 {m['f1']:.3f}  bestF1 {f1_best:.3f}  ({fit_s:.1f}s)")
imb = pd.DataFrame(rows); imb.to_csv(OUT / "imbalance_study.csv", index=False)
print(f"\nImbalance study finished in {time.time()-t_all:.0f}s")
imb.round(3)

# %% code
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for a, (metric, title) in zip(ax[:2], [("recall_at_0_5", "Recall at threshold 0.5 (validation)"), ("pr_auc", "PR-AUC (validation) — threshold-free")]):
    sns.barplot(data=imb, x="strategy", y=metric, hue="learner", ax=a); a.set_title(title); a.set_xlabel(""); a.tick_params(axis="x", rotation=15); a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
Zt = pre_demo.transform(X_train.iloc[sub]); counts = {"original": np.bincount(y_train.iloc[sub]), }
counts["under-sample 1:2"] = np.bincount(RandomUnderSampler(sampling_strategy=0.5, random_state=SEED).fit_resample(Zt, ys)[1])
counts["SMOTE 1:2"] = np.bincount(SMOTE(sampling_strategy=0.5, random_state=SEED).fit_resample(Zt, ys)[1])
cdf = pd.DataFrame(counts, index=["not readmitted", "readmitted"]).T
cdf.plot.bar(stacked=True, ax=ax[2], color=[NEG_COLOR, POS_COLOR]); ax[2].set_title("Training class counts before / after resampling"); ax[2].tick_params(axis="x", rotation=15)
savefig("10_imbalance_study")

# %% code
winner = imb.sort_values("pr_auc", ascending=False).groupby("learner").head(1)[["learner", "strategy", "pr_auc"]]
print("Best strategy per learner by validation PR-AUC:\n", winner.to_string(index=False))
gain = (imb.pivot(index="strategy", columns="learner", values="recall_at_0_5").round(3))
print("\nRecall at the default 0.5 threshold:\n", gain.to_string())

# %% [markdown]
# **What the imbalance study tells us** (numbers above are computed, text below is the interpretation to check against them):
#
# * Without any treatment the models are *accurate but blind*: recall at threshold 0.5 is tiny because always predicting "no" is the cheapest way to be right 89 % of the time.
# * Class weights and under-sampling move the operating point toward the minority class and raise recall at 0.5 for both learners. SMOTE helped logistic regression but barely changed HistGradientBoosting's recall at 0.5.
# * The **threshold-free PR-AUC barely changes** between strategies, and the **best attainable F1 is almost identical (≈ 0.28) for every strategy** — they mainly shift the decision threshold; they add no information. Choosing the threshold on the validation set (done in §12) achieves the same effect with no data manipulation.
# * Class weights are free and fast; SMOTE is slowest and, because it interpolates one-hot columns, produces fractional "dummy" values that real patients never have.
# * **Decision for the rest of the notebook:** class weighting is treated as one more hyperparameter in each model's search space (`none` vs `balanced`), and the decision threshold is tuned afterwards on the validation set.

# %% [markdown]
# ## 9. Model selection (Part 2A) — eight classifiers from five families
#
# | # | Model | Family | Why it is here | Main knobs we will tune |
# |---|---|---|---|---|
# | 1 | **Logistic Regression** | linear | interpretable reference; shows how far a linear boundary goes | `C`, penalty (L1/L2), class weight |
# | 2 | **Decision Tree** | single tree | high variance → makes over-fitting and pruning visible | depth, leaf size, `ccp_alpha` |
# | 3 | **Random Forest** | bagging | strong, robust, little tuning needed (Breiman, 2001) | trees, depth, leaf size, `max_features` |
# | 4 | **Extra-Trees** | randomised bagging | even lower variance, faster (Geurts et al., 2006) | same as RF |
# | 5 | **HistGradientBoosting** | boosting (sklearn) | modern histogram boosting, native class weights | learning rate, iterations, leaves, L2 |
# | 6 | **XGBoost** | boosting | industry standard (Chen & Guestrin, 2016) | depth, learning rate, subsampling, `scale_pos_weight` |
# | 7 | **LightGBM** | boosting | leaf-wise growth, very fast (Ke et al., 2017) | leaves, learning rate, subsampling |
# | 8 | **MLP (neural net)** | neural network | non-linear function approximator, needs scaled inputs | hidden layers, `alpha`, learning rate |
#
# Different bias/variance profiles are deliberate: the comparison is only informative if the models disagree about *why* they work.

# %% lib
def make_models(n_jobs=2):
    """Eight classifiers with library-default hyper-parameters (only seeds / threads / iteration caps are set)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
        "Extra Trees": ExtraTreesClassifier(random_state=SEED, n_jobs=n_jobs),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(random_state=SEED, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss", verbosity=0),
        "LightGBM": LGBMClassifier(random_state=SEED, n_jobs=n_jobs, verbose=-1),
        "MLP (neural net)": MLPClassifier(random_state=SEED, max_iter=200),
    }

# %% [markdown]
# ## 10. Baseline models with default hyper-parameters (Part 2B)
# Every model is trained on the full training set inside the same preprocessing pipeline and scored on the **validation** set. We report threshold-dependent metrics at the default 0.5 *and* threshold-free metrics, plus fit time and the train-vs-validation gap (over-fitting indicator).

# %% code
baseline_pipes, baseline_val_p, base_rows = {}, {}, []
rs = np.random.RandomState(SEED); tr_probe = rs.choice(len(X_train), min(15000, len(X_train)), replace=False)
t_all = time.time()
for name, clf in make_models().items():
    t0 = time.time(); pipe = build_pipeline(clf).fit(X_train, y_train); fit_s = time.time() - t0
    t1 = time.time(); p_val = positive_proba(pipe, X_val); pred_s = time.time() - t1
    p_tr = positive_proba(pipe, X_train.iloc[tr_probe])
    m = evaluate(y_val, p_val, 0.5); thr_b, f1_b = best_f1_threshold(y_val, p_val)
    m.update(model=name, fit_seconds=fit_s, predict_seconds=pred_s, best_f1=f1_b, best_threshold=thr_b,
             train_pr_auc=average_precision_score(y_train.iloc[tr_probe], p_tr))
    m["overfit_gap"] = m["train_pr_auc"] - m["pr_auc"]
    base_rows.append(m); baseline_pipes[name] = pipe; baseline_val_p[name] = p_val
    print(f"{name:22s} acc {m['accuracy']:.3f} | prec {m['precision']:.3f} | rec {m['recall']:.3f} | F1 {m['f1']:.3f} | ROC {m['roc_auc']:.3f} | PR {m['pr_auc']:.3f} | gap {m['overfit_gap']:+.3f} | {fit_s:.1f}s")
baseline = pd.DataFrame(base_rows).set_index("model"); baseline.to_csv(OUT / "baseline_validation.csv")
print(f"\nAll 8 baselines trained in {(time.time()-t_all)/60:.1f} min")
show = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "best_f1", "overfit_gap", "fit_seconds"]
baseline[show].round(3).sort_values("pr_auc", ascending=False)

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
bm = baseline[["accuracy", "precision", "recall", "f1"]].reset_index().melt("model", var_name="metric", value_name="score")
sns.barplot(data=bm, y="model", x="score", hue="metric", ax=ax[0]); ax[0].set_title("Baselines @ threshold 0.5: accuracy hides low recall"); ax[0].legend(fontsize=8, loc="lower right")
b2 = baseline[["roc_auc", "pr_auc"]].sort_values("pr_auc").reset_index().melt("model", var_name="metric", value_name="score")
sns.barplot(data=b2, y="model", x="score", hue="metric", ax=ax[1]); ax[1].set_title("Threshold-free quality (validation)"); ax[1].axvline(y_val.mean(), color="k", ls=":", lw=1); ax[1].text(y_val.mean() + .005, -0.45, "PR-AUC of a random model", fontsize=7)
sc = ax[2].scatter(baseline["fit_seconds"], baseline["pr_auc"], s=120, c=baseline["overfit_gap"], cmap="coolwarm", edgecolor="k")
for k_, (n, r) in enumerate(baseline.iterrows()): ax[2].annotate(n, (r.fit_seconds, r.pr_auc), fontsize=8, xytext=(5, 5 if k_ % 2 == 0 else -12), textcoords="offset points")
ax[2].set_xscale("log"); ax[2].set_xlabel("fit time (s, log)"); ax[2].set_ylabel("validation PR-AUC"); ax[2].set_title("Cost vs quality (colour = train-val gap)"); plt.colorbar(sc, ax=ax[2], label="over-fit gap")
savefig("11_baseline_comparison")

# %% code
def verdict(r):
    notes = []
    if r.recall < 0.10: notes.append("misses almost every readmission at 0.5")
    if r.overfit_gap > 0.25: notes.append("severe over-fitting")
    elif r.overfit_gap > 0.10: notes.append("over-fits")
    elif r.overfit_gap < 0.03: notes.append("well generalised")
    if r.fit_seconds > 60: notes.append("slow to train")
    elif r.fit_seconds < 5: notes.append("very fast")
    return "; ".join(notes) or "balanced"
summary = baseline[["pr_auc", "roc_auc", "recall", "f1", "overfit_gap", "fit_seconds"]].copy()
summary["strengths / weaknesses (computed)"] = baseline.apply(verdict, axis=1)
summary.sort_values("pr_auc", ascending=False).round(3)

# %% [markdown]
# ### Baseline findings — the reference point for tuning
# * **Accuracy is ≈ 0.89 for six of the eight models** (the single tree and the MLP are lower only because they over-predict the minority class), so it is useless for selection; precision/recall/PR-AUC separate the models.
# * With default settings, no model reaches useful **recall at the 0.5 threshold** — they are tuned for accuracy, and "no readmission" is the safe answer.
# * A fully grown **Decision Tree** outputs only 0/1 "probabilities" (every leaf is pure), so its ranking metrics are close to random and its best-F1 threshold degenerates to *"flag every patient"* — a useful warning about reading default-tree numbers.
# * Unpruned **Decision Tree**, **Random Forest** and **Extra-Trees** memorise the training data (large train-vs-validation gap), the classic high-variance signature. The boosted models and logistic regression generalise better with defaults.
# * Boosting libraries (HistGB, LightGBM, XGBoost) are expected to lead on PR-AUC at low cost; the **MLP** is typically the slowest and not better on tabular data.
# * These numbers (and the table above) are what the tuned models must beat in §11.

# %% [markdown]
# ## 11. Hyper-parameter tuning (Part 2C)
#
# **Protocol**
#
# | Item | Choice | Reason |
# |---|---|---|
# | Search | `GridSearchCV` for the two small spaces (Logistic Regression, Decision Tree); `RandomizedSearchCV` for the six large ones (Bergstra & Bengio, 2012) | exhaustive search is wasteful in 6–8 dimensions |
# | Data | the **whole training set** (validation and test are never used); every winner is then **refitted on the whole training set** | no subsampling shortcut; search time is reported in the compute-cost analysis (in FAST test mode only a small subsample is used) |
# | CV | **3-fold `StratifiedGroupKFold`** grouped by patient | stratified (11 % positives in every fold) *and* no patient in two folds |
# | Preprocessing | inside the pipeline, refitted in every fold | no leakage into the folds |
# | Metrics tracked | PR-AUC (`average_precision`, **used to select**), ROC-AUC, F1 | F1 at 0.5 is not comparable across class-weighted and unweighted models, so it is only recorded; the threshold is tuned afterwards |
# | Candidates | the search samples configurations **and the library-default configuration is scored as one more candidate** with the same folds; the winner of the two is refitted | tuning can never end up worse than the defaults in CV |
# | Imbalance | `class_weight` / `scale_pos_weight` are part of the search space | follows the §8 decision |

# %% lib
def tuning_spaces():
    """Return {model name: (search kind, param space, n_iter)}. Parameter names use the pipeline prefix 'clf__'."""
    it = (lambda n: 2) if FAST else (lambda n: n)
    return {
        "Logistic Regression": ("grid", {"clf__C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"], "clf__class_weight": [None, "balanced"], "clf__solver": ["liblinear"]}, None),
        "Decision Tree": ("grid", {"clf__max_depth": [3, 5, 8, 12, 20], "clf__min_samples_leaf": [1, 20, 100, 300, 600], "clf__class_weight": [None, "balanced"], "clf__ccp_alpha": [0.0, 0.0001, 0.0005, 0.002, 0.005, 0.01]}, None),
        "Random Forest": ("random", {"clf__n_estimators": randint(100, 260), "clf__max_depth": [6, 10, 14, 20, 30], "clf__min_samples_leaf": randint(1, 40),
                                      "clf__max_features": ["sqrt", "log2", 0.3], "clf__class_weight": [None, "balanced_subsample"]}, it(28)),
        "Extra Trees": ("random", {"clf__n_estimators": randint(100, 300), "clf__max_depth": [8, 12, 18, None], "clf__min_samples_leaf": randint(1, 40),
                                    "clf__max_features": ["sqrt", "log2", 0.3], "clf__class_weight": [None, "balanced_subsample"]}, it(28)),
        "HistGradientBoosting": ("random", {"clf__learning_rate": loguniform(0.02, 0.3), "clf__max_iter": randint(100, 400), "clf__max_depth": [None, 3, 5, 8],
                                             "clf__max_leaf_nodes": randint(15, 64), "clf__l2_regularization": loguniform(1e-3, 10),
                                             "clf__min_samples_leaf": randint(20, 200), "clf__class_weight": [None, "balanced"]}, it(80)),
        "XGBoost": ("random", {"clf__n_estimators": randint(100, 400), "clf__learning_rate": loguniform(0.02, 0.3), "clf__max_depth": randint(3, 9),
                                "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 10),
                                "clf__reg_lambda": loguniform(1e-2, 10), "clf__scale_pos_weight": [1, 2, 3, 6, 10, 15]}, it(80)),
        "LightGBM": ("random", {"clf__n_estimators": randint(100, 400), "clf__learning_rate": loguniform(0.02, 0.3), "clf__num_leaves": randint(15, 100),
                                 "clf__min_child_samples": randint(10, 150), "clf__subsample": uniform(0.6, 0.4), "clf__subsample_freq": [1],
                                 "clf__colsample_bytree": uniform(0.5, 0.5), "clf__reg_lambda": loguniform(1e-2, 10), "clf__class_weight": [None, "balanced"]}, it(80)),
        "MLP (neural net)": ("random", {"clf__hidden_layer_sizes": [(64,), (128,), (64, 32)], "clf__alpha": loguniform(1e-5, 1e-1),
                                         "clf__learning_rate_init": loguniform(1e-4, 1e-2), "clf__batch_size": [128, 256], "clf__early_stopping": [True]}, it(20)),
    }

def grouped_subsample(n_rows, grp, seed=42):
    """Indices of ~n_rows rows made of WHOLE patients (keeps group structure intact)."""
    grp = np.asarray(grp); rs = np.random.RandomState(seed)
    uniq = rs.permutation(np.unique(grp)); size = pd.Series(grp).value_counts()
    chosen, tot = set(), 0
    for g in uniq:
        if tot >= n_rows: break
        chosen.add(g); tot += int(size[g])
    return np.flatnonzero(np.isin(grp, list(chosen)))

# %% code
# Part 2C: the hyper-parameter spaces and ranges, in one table
def _fmt(v):
    if hasattr(v, "dist"):
        a = v.args
        return f"{v.dist.name}({', '.join(str(round(float(x), 4)) for x in a)})"
    return str(list(v)) if isinstance(v, (list, tuple)) else str(v)
space_rows = []
for _m, (_kind, _sp, _it) in tuning_spaces().items():
    for _k, _v in _sp.items():
        space_rows.append(dict(model=_m, search=_kind if _kind == "grid" else f"random ({_it} draws)", parameter=_k.replace("clf__", ""), range=_fmt(_v)))
space_table = pd.DataFrame(space_rows); space_table.to_csv(OUT / "search_spaces.csv", index=False)
print("Notes: randint(a, b) = integer uniform on [a, b);  loguniform(a, b) = log-uniform;  uniform(loc, scale) = uniform on [loc, loc+scale]")
space_table

# %% code
TUNE_N = 3000 if FAST else len(X_train)          # the real run tunes on the WHOLE training set (patient-grouped CV folds)
tune_idx = grouped_subsample(TUNE_N, g_train, SEED)
X_tune, y_tune, g_tune = X_train.iloc[tune_idx], y_train.iloc[tune_idx], g_train[tune_idx]
print(f"Tuning data: {len(tune_idx):,} rows ({len(tune_idx)/len(X_train):.0%} of the training set), {len(set(g_tune)):,} patients, positive rate {y_tune.mean():.2%}")
assert set(g_tune) <= set(g_train)

SCORING = {"ap": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}
cv_strategy = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
searches, tune_seconds, default_cv, uses_default = {}, {}, {}, {}
spaces = tuning_spaces()
t_all = time.time()
for name, clf in make_models(n_jobs=1).items():
    kind, space, n_iter = spaces[name]
    pipe = build_pipeline(clf)
    common = dict(scoring=SCORING, refit="ap", cv=cv_strategy, n_jobs=2, error_score="raise", return_train_score=False)
    s = GridSearchCV(pipe, space, **common) if kind == "grid" else RandomizedSearchCV(pipe, space, n_iter=n_iter, random_state=SEED, **common)
    t0 = time.time(); s.fit(X_tune, y_tune, groups=g_tune); tune_seconds[name] = time.time() - t0
    searches[name] = s; n_cfg = len(s.cv_results_["params"])
    # the library-default configuration is one more candidate (it is a point of the search space): it is scored with the SAME folds and metric
    t1 = time.time(); dcv = cross_validate(build_pipeline(clone(clf)), X_tune, y_tune, groups=g_tune, cv=cv_strategy, scoring=SCORING, n_jobs=2)
    default_cv[name] = (float(np.mean(dcv["test_ap"])), float(np.std(dcv["test_ap"]))); uses_default[name] = default_cv[name][0] >= s.best_score_
    tune_seconds[name] += time.time() - t1
    print(f"{name:22s} {kind:6s} {n_cfg:3d} configs x 3 folds = {n_cfg*3:4d} fits | best searched CV PR-AUC {s.best_score_:.4f} | default CV PR-AUC {default_cv[name][0]:.4f} -> " + ("DEFAULT kept" if uses_default[name] else "searched config wins") + f" | {tune_seconds[name]:6.0f}s")
print(f"\nTotal tuning time: {(time.time()-t_all)/60:.1f} min")

# %% code
best_params = pd.DataFrame({n: ({"configuration": "library defaults (beat every searched configuration in CV)"} if uses_default[n] else {k.replace("clf__", ""): (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}) for n, s in searches.items()})
best_params.to_csv(OUT / "best_hyperparameters.csv")
pd.Series({n: ("library defaults" if uses_default[n] else json.dumps({k.replace("clf__", ""): (round(float(v), 5) if isinstance(v, (float, np.floating)) else (list(v) if isinstance(v, tuple) else v)) for k, v in s.best_params_.items()}, default=str))
           for n, s in searches.items()}, name="best hyper-parameters").to_frame()

# %% code
# Refit every winning configuration on the WHOLE training set, then score on validation
tuned_pipes, tuned_val_p, tuned_rows = {}, {}, []
t_all = time.time()
for name, s in searches.items():
    est = build_pipeline(clone(make_models(n_jobs=1)[name])) if uses_default[name] else clone(s.best_estimator_)   # winner of {default, searched configurations}
    if "clf__n_jobs" in est.get_params() and est.get_params().get("clf__solver") != "liblinear": est.set_params(clf__n_jobs=2)
    t0 = time.time(); est.fit(X_train, y_train); fit_s = time.time() - t0
    p_val = positive_proba(est, X_val); thr_b, f1_b = best_f1_threshold(y_val, p_val)
    m = evaluate(y_val, p_val, 0.5)
    m.update(model=name, fit_seconds=fit_s, search_seconds=tune_seconds[name], best_f1=f1_b, best_threshold=thr_b, cv_pr_auc=max(s.best_score_, default_cv[name][0]), chosen="defaults" if uses_default[name] else "searched")
    tuned_rows.append(m); tuned_pipes[name] = est; tuned_val_p[name] = p_val
    print(f"{name:22s} PR-AUC {m['pr_auc']:.4f} (CV {max(s.best_score_, default_cv[name][0]):.4f}, {m['chosen']}) | ROC {m['roc_auc']:.4f} | best-F1 {f1_b:.4f} @thr {thr_b:.3f} | refit {fit_s:.1f}s")
tuned = pd.DataFrame(tuned_rows).set_index("model"); tuned.to_csv(OUT / "tuned_validation.csv")
print(f"\nRefits done in {(time.time()-t_all)/60:.1f} min")

# %% code
cmp = pd.DataFrame({
    "baseline PR-AUC": baseline["pr_auc"], "tuned PR-AUC": tuned["pr_auc"], "Δ PR-AUC": tuned["pr_auc"] - baseline["pr_auc"],
    "baseline ROC-AUC": baseline["roc_auc"], "tuned ROC-AUC": tuned["roc_auc"],
    "baseline best-F1": baseline["best_f1"], "tuned best-F1": tuned["best_f1"], "Δ best-F1": tuned["best_f1"] - baseline["best_f1"],
    "baseline recall@0.5": baseline["recall"], "tuned recall@0.5": tuned["recall"],
    "baseline fit s": baseline["fit_seconds"], "tuned fit s": tuned["fit_seconds"], "search s": tuned["search_seconds"]})
cmp.to_csv(OUT / "baseline_vs_tuned_validation.csv")
cmp.round(4).sort_values("tuned PR-AUC", ascending=False)

# %% [markdown]
# ### 11b. Resampling applied to the tuned models (Part 1B, imbalance)
# §8 compared resampling on two default learners. Here the same two techniques — **random under-sampling** and **SMOTE** (both to a 1:2 minority:majority ratio) — are applied to the **tuned** configurations of the three best models and compared with the class-weight / threshold approach used so far.
# Class weights are switched off in the resampled variants so that the imbalance is not corrected twice. Resampling happens inside an `imblearn` pipeline, so only the training data are resampled; validation data are never touched. The test set is not used here.

# %% code
Z_tr = pre_demo.transform(X_train)
n_neg, n_pos = np.bincount(y_train)
us_ds, us_y = RandomUnderSampler(sampling_strategy=0.5, random_state=SEED).fit_resample(Z_tr, y_train)
sm_ds, sm_y = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED).fit_resample(Z_tr, y_train)
counts_tbl = pd.DataFrame({"not readmitted": [n_neg, int((us_y == 0).sum()), int((sm_y == 0).sum())],
                           "readmitted": [n_pos, int((us_y == 1).sum()), int((sm_y == 1).sum())]},
                          index=["original training set", "after under-sampling 1:2", "after SMOTE 1:2"])
counts_tbl["positive share"] = (counts_tbl["readmitted"] / counts_tbl.sum(axis=1)).round(3)
counts_tbl

# %% code
def neutral_clf(clf):
    """Copy of a classifier with its own class-imbalance weighting switched off."""
    c = clone(clf); p = c.get_params()
    if "class_weight" in p: c.set_params(class_weight=None)
    if "scale_pos_weight" in p: c.set_params(scale_pos_weight=1)
    return c

rs_rows, rs_pipes = [], {}
for name in tuned["pr_auc"].sort_values(ascending=False).index[:3]:
    base_clf = tuned_pipes[name].named_steps["clf"]
    thr0, f10 = best_f1_threshold(y_val, tuned_val_p[name]); m0 = evaluate(y_val, tuned_val_p[name], thr0)
    rs_rows.append(dict(model=name, strategy="class weights / threshold (as tuned)", pr_auc=m0["pr_auc"], roc_auc=m0["roc_auc"], best_f1=f10, recall_at_best_f1=m0["recall"], fit_seconds=tuned.loc[name, "fit_seconds"]))
    for sname, sampler in [("+ under-sampling 1:2", RandomUnderSampler(sampling_strategy=0.5, random_state=SEED)), ("+ SMOTE 1:2", SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED))]:
        t0 = time.time(); pipe = build_pipeline(neutral_clf(base_clf), sampler).fit(X_train, y_train); fs = time.time() - t0
        p = positive_proba(pipe, X_val); thr, f1b = best_f1_threshold(y_val, p); m = evaluate(y_val, p, thr); rs_pipes[(name, sname)] = (pipe, p, fs)
        rs_rows.append(dict(model=name, strategy=sname, pr_auc=m["pr_auc"], roc_auc=m["roc_auc"], best_f1=f1b, recall_at_best_f1=m["recall"], fit_seconds=fs))
        print(f"{name:22s} {sname:22s} PR-AUC {m['pr_auc']:.4f} | best-F1 {f1b:.4f} | {fs:.0f}s")
rs = pd.DataFrame(rs_rows); rs.to_csv(OUT / "resampling_on_tuned.csv", index=False)
# the best resampled variant (by validation PR-AUC) joins the main model comparison in sections 12-13 as an extra candidate
_rs_key = max(rs_pipes, key=lambda k: average_precision_score(y_val, rs_pipes[k][1]))
rs_base, rs_strategy = _rs_key; rs_name = f"{rs_base} {rs_strategy}"; rs_pipe, rs_val_p, rs_fit_s = rs_pipes[_rs_key]
print(f"Best resampled variant: {rs_name} (it is carried into the main comparison in sections 12-13)")

fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
for a_, metric, title in zip(ax, ["pr_auc", "best_f1"], ["PR-AUC (validation)", "Best attainable F1 (validation)"]):
    sns.barplot(data=rs, x="model", y=metric, hue="strategy", ax=a_, palette=["#9aa7b0", "#6c8ea4", POS_COLOR]); a_.set_title(title); a_.set_xlabel("")
    a_.set_ylim(max(0, rs[metric].min() - 0.03), rs[metric].max() + 0.015); a_.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.suptitle("Imbalance handling on the tuned models: class weights vs resampling", fontweight="bold"); fig.tight_layout(); savefig("12c_resampling_on_tuned")

piv = rs.pivot(index="model", columns="strategy", values="best_f1"); base_col = "class weights / threshold (as tuned)"
spread = float((piv.max(axis=1) - piv.min(axis=1)).max()); best_rs = float((piv.drop(columns=base_col).max(axis=1) - piv[base_col]).max())
print(f"\nLargest best-F1 difference between strategies for any model: {spread:.4f}")
print("DECISION: " + ("resampling brings no meaningful gain over class weights + a tuned threshold (best-F1 differences < 0.01), so the main pipeline keeps class weights as a tunable hyper-parameter and the threshold tuned on validation; resampling is reported here as evidence."
                       if best_rs < 0.01 else "resampling beats class weights for at least one model by >= 0.01 best-F1; see the table and consider it for deployment."))
rs.round(4)

# %% code
# Search-strategy experiment on ONE model: exhaustive Grid vs Randomized over the SAME Decision-Tree space
kind, space, _ = spaces["Decision Tree"]
n_grid = len(searches["Decision Tree"].cv_results_["params"])
rand_dt = RandomizedSearchCV(build_pipeline(DecisionTreeClassifier(random_state=SEED)), space, n_iter=max(2, n_grid // 4), random_state=SEED,
                             scoring=SCORING, refit="ap", cv=cv_strategy, n_jobs=2)
t0 = time.time(); rand_dt.fit(X_tune, y_tune, groups=g_tune); t_rand = time.time() - t0
search_cmp = pd.DataFrame([
    dict(search="GridSearchCV (all combinations)", configs=n_grid, best_cv_pr_auc=searches["Decision Tree"].best_score_, seconds=tune_seconds["Decision Tree"]),
    dict(search="RandomizedSearchCV (25 % of the grid)", configs=len(rand_dt.cv_results_["params"]), best_cv_pr_auc=rand_dt.best_score_, seconds=t_rand)])
search_cmp["share_of_grid_best"] = search_cmp.best_cv_pr_auc / search_cmp.best_cv_pr_auc.iloc[0]
search_cmp.round(4)

# %% code
# Diminishing returns: running-best CV score as more configurations are evaluated
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
for name, s in searches.items():
    sc = np.asarray(s.cv_results_["mean_test_ap"]); ax[0].plot(np.arange(1, len(sc) + 1), np.maximum.accumulate(sc), marker="o", ms=3, label=name)
ax[0].set_xlabel("configurations evaluated"); ax[0].set_ylabel("best CV PR-AUC so far"); ax[0].set_title("Diminishing returns of hyper-parameter search"); ax[0].legend(fontsize=7, ncol=2)
data = pd.concat([pd.DataFrame({"model": n, "cv_pr_auc": s.cv_results_["mean_test_ap"]}) for n, s in searches.items()])
sns.stripplot(data=data, y="model", x="cv_pr_auc", ax=ax[1], size=4, alpha=.7, color="#6c8ea4")
sns.boxplot(data=data, y="model", x="cv_pr_auc", ax=ax[1], whis=(0, 100), fill=False, color="k", width=.5, linewidth=.8)
ax[1].set_title("Spread of CV PR-AUC over all tried configurations\n(wide spread = the model is sensitive to tuning)")
savefig("12_search_diagnostics")


# %% code
# Part 3: bar charts comparing DIFFERENT PARAMETER CONFIGURATIONS (top 8 per model, mean +- std over the 3 CV folds)
top_rows = []
fig, axes = plt.subplots(2, 4, figsize=(22, 8.5)); axes = axes.ravel()
for ax_, (name, s) in zip(axes, searches.items()):
    r = pd.DataFrame(s.cv_results_); r["config"] = r["params"].apply(lambda d: ", ".join(f"{k.replace('clf__','')}={(round(v,3) if isinstance(v,float) else v)}" for k, v in d.items()))
    r = r.sort_values("mean_test_ap", ascending=False).head(8).reset_index(drop=True)
    r = pd.concat([r, pd.DataFrame([{"config": "library defaults", "mean_test_ap": default_cv[name][0], "std_test_ap": default_cv[name][1], "mean_test_roc_auc": np.nan, "mean_test_f1": np.nan, "mean_fit_time": np.nan}])], ignore_index=True)   # (concat, not .loc: avoids a pandas 3 dtype warning)
    top_rows.append(r.assign(model=name)[["model", "config", "mean_test_ap", "std_test_ap", "mean_test_roc_auc", "mean_test_f1", "mean_fit_time"]])
    ax_.barh([f"#{i+1}" for i in range(len(r) - 1)][::-1] + ["default"], list(r["mean_test_ap"][:-1][::-1]) + [r["mean_test_ap"].iloc[-1]], xerr=list(r["std_test_ap"][:-1][::-1]) + [r["std_test_ap"].iloc[-1]], color=[POS_COLOR] * (len(r) - 1) + ["#9aa7b0"], alpha=.85, capsize=3)
    lo = max(0, (r["mean_test_ap"] - r["std_test_ap"]).min() - 0.01); ax_.set_xlim(lo, r["mean_test_ap"].max() + r["std_test_ap"].max() + 0.01)
    ax_.set_title(f"{name}\n(top 8 of {len(s.cv_results_['params'])} configurations + defaults)", fontsize=10); ax_.set_xlabel("CV PR-AUC")
for ax_ in axes[len(searches):]: ax_.axis("off")
fig.suptitle("Different hyper-parameter configurations compared (3-fold grouped CV; #1 = best searched, grey = library defaults)", fontweight="bold")
fig.tight_layout(); savefig("12b_top_configurations")
top_configs = pd.concat(top_rows); top_configs.to_csv(OUT / "top_configurations.csv", index=False)
top_configs.groupby("model", sort=False).head(3).round(4)


# %% [markdown]
# ### 11a. Does tuning help *every* model? Evidence on the tuning criterion (CV PR-AUC)
# The validation-set comparison in §10 is a single noisy draw of ~20 k patients. The hyper-parameter search itself uses 3-fold patient-grouped CV on the **whole training set** (~60 k rows), which is the more precise measurement of "tuned vs default". The table below compares, for **all 8 models including the final one (LightGBM)**, the library-default configuration with the best searched configuration, scored on identical folds and metric.

# %% code
_rows = []
for _m, _g in top_configs.groupby("model", sort=False):
    _d = _g[_g["config"] == "library defaults"].iloc[0]
    _b = _g[_g["config"] != "library defaults"].sort_values("mean_test_ap", ascending=False).iloc[0]
    _rows.append({"model": _m, "default CV PR-AUC": _d.mean_test_ap, "best searched CV PR-AUC": _b.mean_test_ap,
                  "gain": _b.mean_test_ap - _d.mean_test_ap, "gain (%)": 100 * (_b.mean_test_ap / _d.mean_test_ap - 1),
                  "fold-SD of best": _b.std_test_ap, "searched beats default": bool(_b.mean_test_ap > _d.mean_test_ap)})
cv_tuning_gain = pd.DataFrame(_rows).set_index("model")
cv_tuning_gain.to_csv(OUT / "cv_default_vs_tuned.csv")
print(f"Tuning beat the library defaults on the CV criterion for {int(cv_tuning_gain['searched beats default'].sum())} of {len(cv_tuning_gain)} models "
      f"(mean gain {cv_tuning_gain['gain'].mean():+.4f} PR-AUC; LightGBM {cv_tuning_gain.loc['LightGBM','gain']:+.4f}).")
print("Note: the best-of-N searched score is optimistically biased (winner's curse); the validation/test comparisons in sections 10 and 13 are the unbiased view.")
cv_tuning_gain.round(4)
# %% [markdown]
# ## 12. Evaluation and visualisation on the validation set (Part 3)
# Selection decisions (best model, decision threshold) are made here with the **validation** set. The test set stays untouched until §13.
#
# **Metrics.** Accuracy, precision, recall, F1 (as required), plus ROC-AUC, PR-AUC, MCC and "recall in the top 10 % riskiest patients" (what a hospital with limited follow-up capacity cares about).
#
# **Operating point.** Two thresholds per model are derived from validation probabilities only: the one that maximises **F1**, and the one that minimises an assumed **clinical cost** (a missed readmission is 5× as costly as an unnecessary follow-up call; this ratio is an assumption and is easy to change in `C_FN`).

# %% lib
def cluster_bootstrap(yv, probs, groups, fns, n_boot=200, seed=42):
    """Patient-cluster bootstrap. probs: {name: p}. fns: {metric: f(y, p, name)}. Returns {metric: DataFrame(n_boot x models)}."""
    yv = np.asarray(yv); groups = np.asarray(groups); rs = np.random.RandomState(seed)
    ug, inv = np.unique(groups, return_inverse=True); order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    res = {m: {n: [] for n in probs} for m in fns}
    for _ in range(n_boot):
        pick = rs.randint(0, len(ug), len(ug))
        ix = np.concatenate([order[bounds[g]:bounds[g + 1]] for g in pick])
        yb = yv[ix]
        if yb.min() == yb.max(): continue
        for n, p in probs.items():
            for m, f in fns.items(): res[m][n].append(f(yb, p[ix], n))
    return {m: pd.DataFrame(v) for m, v in res.items()}

def ci95(series):
    return float(np.percentile(series, 2.5)), float(np.percentile(series, 97.5))

# %% code
C_FN, C_FP = 5.0, 1.0                                    # assumed relative cost of a missed readmission vs a wasted follow-up
# --- 9th candidate: a soft-voting ensemble of the 3 best tuned models (no refit needed, probabilities are averaged) ---
top3 = tuned["pr_auc"].sort_values(ascending=False).index[:3].tolist()
ens_name = "Ensemble (avg of top 3)"
tuned_val_p[ens_name] = np.mean([tuned_val_p[n] for n in top3], axis=0)
print("Ensemble members:", top3)
tuned_val_p[rs_name] = rs_val_p                       # 10th candidate: best resampled variant from section 11b (imbalance technique applied to a tuned model)
all_pipes = {**tuned_pipes, rs_name: rs_pipe}         # the resampled variant is a full candidate: it competes in the one-standard-error selection with the 8 tuned models

val_rows = []
for name, p in tuned_val_p.items():
    thr_f1, f1_best = best_f1_threshold(y_val, p); thr_cost, cost_min = cost_threshold(y_val, p, C_FN, C_FP)
    m = evaluate(y_val, p, thr_f1)
    m.update(model=name, thr_f1=thr_f1, thr_cost=thr_cost, cost_per_1000=1000 * cost_min / len(y_val),
             fit_seconds=tuned["fit_seconds"].get(name, np.nan), search_seconds=tuned["search_seconds"].get(name, np.nan))
    val_rows.append(m)
val_tuned = pd.DataFrame(val_rows).set_index("model")
thresholds = val_tuned[["thr_f1", "thr_cost"]].to_dict("index")        # frozen here, re-used unchanged on the test set
base_thr = {n: best_f1_threshold(y_val, p)[0] for n, p in baseline_val_p.items()}
val_tuned.loc[rs_name, "fit_seconds"] = rs_fit_s; val_tuned.loc[rs_name, "search_seconds"] = tuned.loc[rs_base, "search_seconds"]
val_tuned.to_csv(OUT / "tuned_validation_at_best_f1.csv")
cols = ["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "recall_at_top10", "cost_per_1000"]
val_tuned[cols].sort_values("pr_auc", ascending=False).round(3)

# %% code
# Worked metric calculation (Part 3): accuracy, precision, recall and F1 computed BY HAND from the confusion matrix,
# for the best tuned model on VALIDATION data, and checked against scikit-learn.
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
_best = tuned["pr_auc"].idxmax(); _thr = float(val_tuned.loc[_best, "thr_f1"]); _pred = (tuned_val_p[_best] >= _thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, _pred).ravel()
acc_h, prec_h, rec_h = (tp + tn) / (tp + tn + fp + fn), tp / (tp + fp), tp / (tp + fn)
f1_h = 2 * prec_h * rec_h / (prec_h + rec_h)
print(f"Model: {_best}   threshold (max-F1 on validation) = {_thr:.3f}")
print(f"Confusion matrix:  TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")
print(f"Accuracy  = (TP+TN)/(all)        = ({tp:,}+{tn:,})/{tp+tn+fp+fn:,} = {acc_h:.4f}")
print(f"Precision = TP/(TP+FP)           = {tp:,}/({tp:,}+{fp:,}) = {prec_h:.4f}")
print(f"Recall    = TP/(TP+FN)           = {tp:,}/({tp:,}+{fn:,}) = {rec_h:.4f}")
print(f"F1        = 2PR/(P+R)            = {f1_h:.4f}")
assert np.allclose([acc_h, prec_h, rec_h, f1_h], [accuracy_score(y_val, _pred), precision_score(y_val, _pred), recall_score(y_val, _pred), f1_score(y_val, _pred)])
print("-> hand calculation matches scikit-learn.  Note the base rate: always predicting 'no' would give accuracy "
      f"{1 - float(np.mean(y_val)):.3f} with recall 0, which is why accuracy alone is not used to choose a model.")

# %% code
# Required bar charts: baseline vs tuned, every model, accuracy/precision/recall/F1 (each model at its OWN validation-best-F1 threshold)
base_rows2 = []
for n, p in baseline_val_p.items():
    m = evaluate(y_val, p, base_thr[n]); m["model"] = n; base_rows2.append(m)
base_at_f1 = pd.DataFrame(base_rows2).set_index("model")
metrics4 = ["accuracy", "precision", "recall", "f1"]
long = pd.concat([base_at_f1[metrics4].assign(version="baseline"), val_tuned.loc[base_at_f1.index, metrics4].assign(version="tuned")]).reset_index().melt(["model", "version"], var_name="metric", value_name="score")
g = sns.catplot(data=long, kind="bar", x="model", y="score", hue="version", col="metric", col_wrap=2, height=3.8, aspect=2.1, palette={"baseline": "#9aa7b0", "tuned": POS_COLOR}, sharey=False, sharex=False)
for a_ in g.axes.flat: plt.setp(a_.get_xticklabels(), rotation=30, ha="right")
g.set_titles("{col_name}"); g.figure.suptitle("Validation: baseline vs tuned (each at its own best-F1 threshold)", y=1.02, fontweight="bold")
g.figure.subplots_adjust(hspace=0.75); plt.savefig(OUT / "figures" / "13_baseline_vs_tuned_bars.png", bbox_inches="tight"); plt.show()

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
d = cmp[["baseline PR-AUC", "tuned PR-AUC"]].reset_index().melt("model", var_name="version", value_name="PR-AUC")
sns.barplot(data=d, y="model", x="PR-AUC", hue="version", ax=ax[0], palette=["#9aa7b0", POS_COLOR]); ax[0].set_xlim(left=max(0, d["PR-AUC"].min() - 0.03)); ax[0].set_title("PR-AUC (validation)")
delta = (cmp["Δ PR-AUC"]).sort_values(); ax[1].barh(delta.index, delta.values, color=np.where(delta.values >= 0, "#3b9c6e", NEG_COLOR)); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_title("Gain from tuning (Δ PR-AUC)")
for i, v in enumerate(delta.values): ax[1].text(v, i, f" {v:+.3f}", va="center", fontsize=8)
d2 = cmp[["baseline best-F1", "tuned best-F1"]].reset_index().melt("model", var_name="version", value_name="best F1")
sns.barplot(data=d2, y="model", x="best F1", hue="version", ax=ax[2], palette=["#9aa7b0", POS_COLOR]); ax[2].set_xlim(left=max(0, d2["best F1"].min() - 0.03)); ax[2].set_title("Best attainable F1 (validation)")
savefig("14_tuning_gain")

# %% code
# Hyper-parameter heat-maps drawn from the real cross-validation results
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
r = pd.DataFrame(searches["Decision Tree"].cv_results_); r["max_depth"] = r["param_clf__max_depth"]; r["leaf"] = r["param_clf__min_samples_leaf"]
sns.heatmap(r.pivot_table(index="max_depth", columns="leaf", values="mean_test_ap", aggfunc="max"), annot=True, fmt=".3f", cmap="viridis", ax=ax[0]); ax[0].set_title("Decision Tree: best CV PR-AUC\nmax_depth × min_samples_leaf")
r = pd.DataFrame(searches["Logistic Regression"].cv_results_); r["C"] = r["param_clf__C"]; r["setting"] = r["param_clf__penalty"].astype(str) + " / " + r["param_clf__class_weight"].astype(str)
sns.heatmap(r.pivot_table(index="setting", columns="C", values="mean_test_ap"), annot=True, fmt=".3f", cmap="viridis", ax=ax[1]); ax[1].set_title("Logistic Regression: CV PR-AUC\npenalty / class weight × C")
r = pd.DataFrame(searches["HistGradientBoosting"].cv_results_)
sc = ax[2].scatter(r["param_clf__learning_rate"].astype(float), r["mean_test_ap"], c=r["param_clf__max_iter"].astype(float), s=r["param_clf__max_leaf_nodes"].astype(float) * 3, cmap="plasma", edgecolor="k")
ax[2].set_xscale("log"); ax[2].set_xlabel("learning_rate (log)"); ax[2].set_ylabel("CV PR-AUC"); ax[2].set_title("HistGradientBoosting random search\n(colour = max_iter, size = max_leaf_nodes)"); plt.colorbar(sc, ax=ax[2], label="max_iter")
savefig("15_hyperparameter_maps")

# %% code
# Curves on validation: ROC, precision-recall, calibration, cumulative gain
fig, ax = plt.subplots(1, 4, figsize=(24, 5.2)); cm = plt.cm.tab10(np.linspace(0, 1, len(tuned_val_p)))
for (n, p), c in zip(tuned_val_p.items(), cm):
    fpr, tpr, _ = roc_curve(y_val, p); ax[0].plot(fpr, tpr, color=c, lw=1.5 if n != ens_name else 2.8, label=f"{n} ({roc_auc_score(y_val, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_val, p); ax[1].plot(rc, pr, color=c, lw=1.5 if n != ens_name else 2.8, label=f"{n} ({average_precision_score(y_val, p):.3f})")
    q = pd.DataFrame({"p": p, "y": y_val.values}); q["bin"] = pd.qcut(q.p.rank(method="first"), 10, labels=False); cal = q.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
    ax[2].plot(cal.p, cal.y, marker="o", ms=3, color=c, lw=1)
    order = np.argsort(-p); gain = np.cumsum(y_val.values[order]) / y_val.sum(); ax[3].plot(np.arange(1, len(p) + 1) / len(p), gain, color=c, lw=1.5)
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_title("ROC curves (AUC)"); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("recall"); ax[0].legend(fontsize=7, loc="lower right")
ax[1].axhline(y_val.mean(), color="k", ls=":", lw=1); ax[1].set_title("Precision-recall curves (PR-AUC)"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend(fontsize=7)
lim = max(0.5, max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])); ax[2].plot([0, lim], [0, lim], "k:", lw=1); ax[2].set_title("Calibration (deciles of risk)\nclass-weighted models over-predict risk"); ax[2].set_xlabel("mean predicted probability"); ax[2].set_ylabel("observed rate")
ax[3].plot([0, 1], [0, 1], "k:", lw=1); ax[3].set_title("Cumulative gain: share of readmissions found\nby contacting the top x % riskiest patients"); ax[3].set_xlabel("share of patients contacted"); ax[3].set_ylabel("share of readmissions captured")
savefig("16_curves_validation")

# %% code
# Which model is "best" -- and which is the best VALUE?
rank = val_tuned.sort_values("pr_auc", ascending=False)
best_name = rank.index[0]                                              # highest raw score (may be the ensemble)
single = rank.drop(index=[ens_name], errors="ignore")                  # deployable single models: 8 tuned + the resampled variant
best_single = single.index[0]
# One-standard-error rule: the SE of the best single model's validation PR-AUC comes from a patient-cluster bootstrap.
nbv = 25 if FAST else 150
bv = cluster_bootstrap(y_val, {best_single: tuned_val_p[best_single]}, g_val, {"pr": lambda yy, pp, n: average_precision_score(yy, pp)}, n_boot=nbv, seed=SEED)["pr"][best_single]
tol = float(bv.std(ddof=1))
close = single[single["pr_auc"] >= single["pr_auc"].iloc[0] - tol]
cost_s = (close.fit_seconds.fillna(0) + close.search_seconds.fillna(0)).sort_values()
pragmatic_name = final_name = cost_s.index[0]
final_base = rs_base if final_name == rs_name else final_name      # model whose untuned baseline is the reference for the chosen model
print(f"Highest validation PR-AUC (all candidates): {best_name} ({rank.pr_auc.iloc[0]:.4f}) | best single model: {best_single} ({single.pr_auc.iloc[0]:.4f})")
print(f"Bootstrap standard error of that score: {tol:.4f}  ->  models within one SE: {close.index.tolist()}")
print(f"One-standard-error rule picks the CHEAPEST of them: {final_name}  (PR-AUC {val_tuned.loc[final_name,'pr_auc']:.4f}, search+fit {cost_s.iloc[0]:.0f}s)")

fig, ax = plt.subplots(figsize=(9.5, 6)); tt = val_tuned.copy(); tt["total_s"] = tt.fit_seconds.fillna(0) + tt.search_seconds.fillna(0); tt.loc[ens_name, "total_s"] = tt.loc[top3, "total_s"].sum()   # the ensemble costs the sum of its three members
ax.scatter(tt.total_s, tt.pr_auc, s=140, c=[POS_COLOR if n == final_name else "#6c8ea4" for n in tt.index], edgecolor="k")
for j, (n, r_) in enumerate(tt.sort_values("total_s").iterrows()): ax.annotate(n, (r_.total_s, r_.pr_auc), xytext=(7, 6 if j % 2 == 0 else -13), textcoords="offset points", fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("tuning search time + final fit time (seconds, log)"); ax.set_ylabel("validation PR-AUC (tuned)")
ax.set_title("Accuracy-vs-compute trade-off (upper-left is better)"); savefig("17_accuracy_vs_cost")
tt[["pr_auc", "roc_auc", "f1", "fit_seconds", "search_seconds", "total_s"]].round(3).sort_values("pr_auc", ascending=False)

# %% [markdown]
# ### 12b. Nested cross-validation — an unbiased estimate of the tuning gain for the chosen model
# The best-of-N CV score of a search is optimistically biased (the maximum of many noisy estimates). To measure the gain of tuning **without** that bias, the whole tuning procedure is repeated inside an outer loop:
# for each of 3 outer patient-grouped folds, (i) fit the **library defaults** on the outer-training part, (ii) run the same randomised search with an **inner** 2-fold grouped CV on the outer-training part only, and (iii) score both on the outer-test part, which the search never saw.
# Only training data are used (validation and test sets are untouched), so this can be run before the final test evaluation.

# %% code
t_nest = time.time()
kind_n, space_n, nit_n = tuning_spaces()[final_base]
if kind_n == "grid": nit_n = None
outer_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
inner_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + 2)
nest_rows = []
for k_o, (tr_o, te_o) in enumerate(outer_cv.split(X_tune, y_tune, g_tune)):
    Xa, ya, ga, Xb, yb = X_tune.iloc[tr_o], y_tune.iloc[tr_o], g_tune[tr_o], X_tune.iloc[te_o], y_tune.iloc[te_o]
    d_pipe = build_pipeline(clone(make_models(n_jobs=1)[final_base])).fit(Xa, ya)
    ap_def = average_precision_score(yb, d_pipe.predict_proba(Xb)[:, 1])
    n_draw = min(20, nit_n) if nit_n else 2 if FAST else 20
    srch = RandomizedSearchCV(build_pipeline(clone(make_models(n_jobs=1)[final_base])), space_n, n_iter=n_draw, scoring="average_precision",
                              cv=inner_cv, n_jobs=2, random_state=SEED + k_o, error_score="raise", refit=True)
    srch.fit(Xa, ya, groups=ga)
    ap_tun = average_precision_score(yb, srch.predict_proba(Xb)[:, 1])
    nest_rows.append(dict(outer_fold=k_o + 1, default_pr_auc=ap_def, inner_best_cv=srch.best_score_, tuned_pr_auc=ap_tun, gain=ap_tun - ap_def))
nested = pd.DataFrame(nest_rows).set_index("outer_fold"); nested.to_csv(OUT / "nested_cv_tuning_gain.csv")
nest_gain, nest_sd = float(nested.gain.mean()), float(nested.gain.std(ddof=1))
print(nested.round(4).to_string())
print(f"\nNested-CV estimate of the tuning gain for {final_base}: {nest_gain:+.4f} PR-AUC (SD across outer folds {nest_sd:.4f}); "
      f"mean inner best-CV score {nested.inner_best_cv.mean():.4f} vs. outer-test score {nested.tuned_pr_auc.mean():.4f} -> optimism of best-of-N CV = {nested.inner_best_cv.mean() - nested.tuned_pr_auc.mean():+.4f}")
print(f"(took {(time.time()-t_nest)/60:.1f} min)")

# %% [markdown]
# ## 13. Final test-set evaluation (executed once)
# From this point **no decision is changed**. All probabilities for the test set are computed in the next cell and stored; every later cell only reads them. Thresholds are the ones frozen from validation in §12.

# %% code
test_probs = {f"{n} [baseline]": positive_proba(p, X_test) for n, p in baseline_pipes.items()}
test_probs.update({f"{n} [tuned]": positive_proba(p, X_test) for n, p in tuned_pipes.items()})
test_probs[f"{ens_name} [tuned]"] = np.mean([test_probs[f"{n} [tuned]"] for n in top3], axis=0)
test_probs[f"{rs_name} [tuned]"] = positive_proba(rs_pipe, X_test)
test_thr = {f"{n} [baseline]": base_thr[n] for n in baseline_pipes}
test_thr.update({f"{n} [tuned]": thresholds[n]["thr_f1"] for n in thresholds})
rows = []
for k, p in test_probs.items():
    m = evaluate(y_test, p, test_thr[k]); m["model"] = k; m["recall_at_0_5"] = recall_score(y_test, (p >= .5).astype(int), zero_division=0); rows.append(m)
test_tab = pd.DataFrame(rows).set_index("model"); test_tab.to_csv(OUT / "test_results.csv")
print(f"Test set: {len(y_test):,} encounters, {int(y_test.sum()):,} readmitted ({y_test.mean():.2%}).  Evaluated {len(test_tab)} model versions.")
test_tab[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "recall_at_top10"]].round(3).sort_values("pr_auc", ascending=False)

# %% code
# Required bar chart on the TEST set: accuracy / precision / recall / F1, baseline vs tuned
tl = test_tab[metrics4].reset_index(); tl["version"] = tl.model.str.extract(r"\[(\w+)\]$")[0]; tl["model"] = tl.model.str.replace(r" \[\w+\]$", "", regex=True)
tl = tl.melt(["model", "version"], var_name="metric", value_name="score")
g = sns.catplot(data=tl, kind="bar", x="model", y="score", hue="version", col="metric", col_wrap=2, height=3.8, aspect=2.1, palette={"baseline": "#9aa7b0", "tuned": POS_COLOR}, sharey=False, sharex=False)
for a_ in g.axes.flat: plt.setp(a_.get_xticklabels(), rotation=30, ha="right")
g.set_titles("{col_name}"); g.figure.suptitle("TEST set: baseline vs tuned (thresholds frozen on validation)", y=1.02, fontweight="bold")
g.figure.subplots_adjust(hspace=0.75); plt.savefig(OUT / "figures" / "18_test_bars.png", bbox_inches="tight"); plt.show()

# %% code
# Patient-cluster bootstrap: honest uncertainty, and is the tuned model REALLY better than its baseline?
nb = 25 if FAST else 200
sel = [f"{final_base} [baseline]", f"{final_name} [tuned]", f"{pragmatic_name} [tuned]", f"{ens_name} [tuned]"]
sel = list(dict.fromkeys(sel))
fns = {"pr_auc": lambda yy, pp, n: average_precision_score(yy, pp), "roc_auc": lambda yy, pp, n: roc_auc_score(yy, pp),
       "f1": lambda yy, pp, n: f1_score(yy, (pp >= test_thr[n]).astype(int), zero_division=0)}
t0 = time.time(); boot = cluster_bootstrap(y_test, {k: test_probs[k] for k in sel}, g_test, fns, n_boot=nb, seed=SEED)
ci = pd.DataFrame({(m, k): [test_tab.loc[k, m], *ci95(boot[m][k])] for m in fns for k in sel}, index=["estimate", "2.5%", "97.5%"]).T
print(f"Bootstrap ({nb} patient-cluster resamples) took {time.time()-t0:.0f}s")
ci.round(4)

# %% code
d_pr = boot["pr_auc"][f"{final_name} [tuned]"] - boot["pr_auc"][f"{final_base} [baseline]"]
lo, hi = ci95(d_pr)
print(f"Tuning gain for {final_name} on TEST: ΔPR-AUC = {test_tab.loc[f'{final_name} [tuned]','pr_auc'] - test_tab.loc[f'{final_base} [baseline]','pr_auc']:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]  ->  "
      + ("statistically distinguishable from 0" if lo > 0 or hi < 0 else "NOT distinguishable from 0 (within sampling noise)"))
others = [k for k in sel if k not in (f"{final_name} [tuned]", f"{final_base} [baseline]")]
for k in others:
    dd = boot["pr_auc"][f"{final_name} [tuned]"] - boot["pr_auc"][k]; l, h = ci95(dd)
    print(f"{final_name} [tuned] − {k}: ΔPR-AUC {dd.mean():+.4f}  95% CI [{l:+.4f}, {h:+.4f}]  ->  " + ("different" if l > 0 or h < 0 else "no reliable difference"))

# %% code
fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
tuned_keys = [k for k in test_probs if k.endswith("[tuned]")]
for k, c in zip(tuned_keys, plt.cm.tab10(np.linspace(0, 1, len(tuned_keys)))):
    fpr, tpr, _ = roc_curve(y_test, test_probs[k]); ax[0].plot(fpr, tpr, color=c, label=f"{k.replace(' [tuned]','')} ({test_tab.loc[k,'roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_test, test_probs[k]); ax[1].plot(rc, pr, color=c, label=f"{k.replace(' [tuned]','')} ({test_tab.loc[k,'pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("TEST ROC (tuned models)"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("recall")
ax[1].axhline(y_test.mean(), color="k", ls=":"); ax[1].set_title("TEST precision-recall (tuned models)"); ax[1].legend(fontsize=7); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
ck = f"{final_name} [tuned]"; cmx = confusion_matrix(y_test, (test_probs[ck] >= test_thr[ck]).astype(int))
sns.heatmap(cmx, annot=np.array([[f"{v:,}\n({v/cmx.sum(1)[i]:.0%} of row)" for v in row] for i, row in enumerate(cmx)]), fmt="", cmap="Blues", cbar=False, ax=ax[2],
            xticklabels=["pred: no", "pred: <30d"], yticklabels=["actual: no", "actual: <30d"]); ax[2].set_title(f"Confusion matrix — {final_name} (tuned)\nthreshold {test_thr[ck]:.3f}")
savefig("19_test_curves_and_confusion")

# %% code
# Permutation feature importance of the chosen model -- computed on VALIDATION so the test set stays untouched
from sklearn.inspection import permutation_importance
rs = np.random.RandomState(SEED); pi_idx = rs.choice(len(X_val), 2500 if FAST else 6000, replace=False)
t0 = time.time()
pi = permutation_importance(all_pipes[final_name], X_val.iloc[pi_idx], y_val.iloc[pi_idx], scoring="average_precision", n_repeats=2 if FAST else 5, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"feature": X_val.columns, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean", ascending=False)
print(f"Permutation importance took {time.time()-t0:.0f}s")
fig, ax = plt.subplots(figsize=(9, 7)); top = imp.head(18)[::-1]
ax.barh(top.feature, top["mean"], xerr=top["std"], color="#6c8ea4"); ax.set_xlabel("drop in validation PR-AUC when the feature is shuffled"); ax.set_title(f"What drives the {final_name} predictions?")
savefig("20_permutation_importance"); imp.head(10).round(4)

# %% code
# Fairness / subgroup check on the TEST set (race, gender and age are flagged as sensitive on the UCI page)
sg = X_test[["race", "gender", "age"]].copy(); sg["y"] = y_test.values; sg["p"] = test_probs[ck]; sg["pred"] = (sg.p >= test_thr[ck]).astype(int)
rows = []
for col in ["race", "gender"]:
    for lvl, d in sg.groupby(col):
        if len(d) >= 200 and d.y.sum() >= 10:
            rows.append(dict(group=f"{col}={lvl}", n=len(d), base_rate=d.y.mean(), recall=recall_score(d.y, d.pred), flagged_share=d.pred.mean(),
                             pr_auc=average_precision_score(d.y, d.p), roc_auc=roc_auc_score(d.y, d.p)))
sg["age_band"] = pd.cut(sg["age"].map(age_midpoint), [0, 40, 60, 80, 100], labels=["<40", "40-59", "60-79", "80+"])
for lvl, d in sg.groupby("age_band", observed=True):
    if len(d) >= 200 and d.y.sum() >= 10:
        rows.append(dict(group=f"age={lvl}", n=len(d), base_rate=d.y.mean(), recall=recall_score(d.y, d.pred), flagged_share=d.pred.mean(),
                         pr_auc=average_precision_score(d.y, d.p), roc_auc=roc_auc_score(d.y, d.p)))
fair = pd.DataFrame(rows).set_index("group")
fig, ax = plt.subplots(1, 3, figsize=(18, 4)); fair["recall"].plot.barh(ax=ax[0], color="#6c8ea4"); ax[0].set_title("Recall by subgroup"); fair["flagged_share"].plot.barh(ax=ax[1], color="#c9a227"); ax[1].set_title("Share of patients flagged high-risk")
fair["roc_auc"].plot.barh(ax=ax[2], color="#3b9c6e"); ax[2].set_xlim(0.5, fair.roc_auc.max() + .03); ax[2].set_title("ROC-AUC by subgroup")
savefig("21_subgroup_check"); fair.round(3)

# %% code
# Hand-over artefacts
import joblib
final_model = all_pipes[final_name]
joblib.dump({"model": final_model, "name": final_name, "threshold_f1": float(thresholds[final_name]["thr_f1"]),
             "threshold_cost": float(thresholds[final_name]["thr_cost"]), "features": FEATURES, "seed": SEED}, OUT / "final_model.joblib")
split_ids = {"train": df.iloc[tr_idx].encounter_id.tolist(), "val": df.iloc[va_idx].encounter_id.tolist(), "test": df.iloc[te_idx].encounter_id.tolist()}
(OUT / "split_encounter_ids.json").write_text(json.dumps(split_ids), encoding="utf-8")
print("Saved:", sorted(p.name for p in OUT.glob("*") if p.is_file()))
# NOTE: to re-load final_model.joblib in a fresh session, first run the cell that defines `Winsorizer` (§6), because the pickle refers to that class.

# %% [markdown]
# ## 14. Analysis and reflection (Part 4)
# The text in this section is generated from the numbers computed above, so it cannot drift from the results.

# %% code
from IPython.display import Markdown, display
fam = {"Logistic Regression": "linear", "Decision Tree": "single tree", "Random Forest": "bagging", "Extra Trees": "bagging",
       "HistGradientBoosting": "boosting", "XGBoost": "boosting", "LightGBM": "boosting", "MLP (neural net)": "neural net"}
g = cmp.assign(family=pd.Series(fam))
fam_gain = g.groupby("family")[["Δ PR-AUC", "Δ best-F1"]].mean().sort_values("Δ PR-AUC", ascending=False)
n_improved = int((cmp["Δ PR-AUC"] > 0).sum())
not_better = cmp.index[cmp["Δ PR-AUC"] <= 0].tolist()
big = cmp["Δ PR-AUC"].idxmax(); small = cmp["Δ PR-AUC"].idxmin()
rec_base = baseline["recall"].mean(); rec_tuned = tuned["recall"].mean()
tf = test_tab.loc[f"{final_name} [tuned]"]; bf = test_tab.loc[f"{final_base} [baseline]"]
lo_, hi_ = ci.loc[("pr_auc", f"{final_name} [tuned]"), ["2.5%", "97.5%"]]
fast_pick = val_tuned.loc[pragmatic_name]; best_pick = val_tuned.loc[best_single]
runner = single.index[1]; gap_r = float(single.pr_auc.iloc[0] - single.pr_auc.iloc[1])
if final_name == best_single:
    rank_txt = (f"{final_name} is also the top-scoring single model, but its lead over the runner-up ({runner}) is only {gap_r:.4f} validation PR-AUC "
                f"(≈ {gap_r / tol:.1f} standard errors), and in the test-set bootstrap (§13) its difference to the ensemble is not reliable either. "
                "Treat the top group of tuned tree ensembles and boosters as statistically close; the remaining decision is about cost and interpretability.")
else:
    rank_txt = (f"The gap between the highest-scoring single model and the chosen one is {best_pick.pr_auc - fast_pick.pr_auc:.4f}, below one SE, and the test-set "
                "bootstrap (§13) gives the same message. The choice is therefore made on cost, not on the third decimal.")
base_test = test_tab[test_tab.index.str.endswith("[baseline]")]["pr_auc"]; bb_name = base_test.idxmax().replace(" [baseline]", ""); bb_val = float(base_test.max())
ceiling_txt = (f"* On the test set the best **untuned** model ({bb_name}) already reaches PR-AUC **{bb_val:.3f}**, versus **{tf.pr_auc:.3f}** for the tuned {final_name}: "
               + ("tuning mostly let weaker or high-variance models **catch up** with strong defaults; it did not raise the ceiling." if abs(tf.pr_auc - bb_val) < 0.01 else "tuning raised the ceiling."))
top_feats = ", ".join(f"`{f}`" for f in imp.head(3).feature)
sub_pct = len(tune_idx) / len(X_train)
tune_note = "the search ran on the whole training set" if sub_pct > 0.99 else f"the search used a {sub_pct:.0%} subsample"
lim_tune = ("Hyper-parameter search used the whole training set but only 20-80 random draws per large space; a longer search might add a little." if sub_pct > 0.99
            else f"Tuning used a {sub_pct:.0%} subsample of the training set to bound compute; a larger search might add a little.")
d_self = tf.pr_auc - bf.pr_auc
_bd0 = baseline["pr_auc"].idxmax(); _g0 = float(baseline.loc[_bd0, "pr_auc"] - val_tuned.loc[final_name, "pr_auc"])
_rv, _cv = float(val_tuned.loc[rs_name, "pr_auc"]), float(val_tuned.loc[rs_base, "pr_auc"])
_rt, _ct = float(test_tab.loc[f"{rs_name} [tuned]", "pr_auc"]), float(test_tab.loc[f"{rs_base} [tuned]", "pr_auc"])
rs_txt = (f"**Resampling inside the final selection.** The best resampled variant, **{rs_name}**, is a candidate next to the eight tuned models: validation PR-AUC {_rv:.3f} (class-weight version {_cv:.3f}), test PR-AUC {_rt:.3f} (class-weight version {_ct:.3f}). "
          f"The difference is {'within' if abs(_rv - _cv) < tol else 'outside'} one standard error ({tol:.4f}). It competes in the one-standard-error selection like every other single model; "
          + ("it was selected." if final_name == rs_name else "it was not selected because it is neither better nor cheaper than its class-weight twin, i.e. resampling adds no information beyond class weights and a tuned threshold."))
cv_txt = (f"* **Evidence on the tuning criterion (§11a).** On the 3-fold patient-grouped CV used for the search (whole training set), the best searched configuration beat the library defaults for **{int(cv_tuning_gain['searched beats default'].sum())} of {len(cv_tuning_gain)}** models, including the chosen **{final_base}** ({cv_tuning_gain.loc[final_base,'gain']:+.4f} PR-AUC, {cv_tuning_gain.loc[final_base,'gain (%)']:+.1f} %); mean gain {cv_tuning_gain['gain'].mean():+.4f}. "
          f"Best-of-N CV scores are optimistically biased, so the held-out validation/test numbers above are the unbiased comparison; they show the same ordering (large gains for trees, bagging and MLP; near-zero for already-regularised boosters).")
nest_txt = (f"* **Nested cross-validation (§12b).** Repeating the entire tuning procedure inside three outer patient-grouped folds (so the search never sees the fold it is scored on), tuning changed PR-AUC of **{final_base}** by **{nest_gain:+.4f}** on average (SD across folds {nest_sd:.4f}; positive in {int((nested.gain > 0).sum())} of {len(nested)} outer folds). "
            + ("This unbiased estimate points the same way as the test-set comparison: the gain for this model is real but small." if (nested.gain > 0).all() else "This unbiased estimate is not consistently positive, so the gain for this model is at best small.")
            + " (Inner searches use 2-fold CV on two thirds of the training set, so their internal scores are not directly comparable with the outer-test scores.)")
default_txt = (f"**Tuning versus careful defaults.** The best *untuned* model ({_bd0}) scores {baseline.loc[_bd0, 'pr_auc']:.3f} validation PR-AUC against {val_tuned.loc[final_name, 'pr_auc']:.3f} for the chosen tuned {final_name}; "
               f"the gap ({_g0:+.3f}) is {'smaller' if abs(_g0) < tol else 'larger'} than one standard error ({tol:.4f}). On this task modern boosters with default settings are already close to the ceiling, "
               "so the main value of tuning is to bring weaker or high-variance learners (trees, bagging, MLP) up to that level and to show that the ceiling is flat.")
self_txt = (f"* For the chosen model itself, tuning changed test PR-AUC by **{d_self:+.3f}** ({bf.pr_auc:.3f} → {tf.pr_auc:.3f}). "
            + ("The paired patient-cluster bootstrap interval of this difference includes 0 (95 % CI " + f"{lo:+.3f} to {hi:+.3f}" + "), so it is neither a reliable gain nor a loss: the default configuration of this model was already near the optimum. "
               "The value of the search is the evidence it provides (many configurations are statistically tied) and the large gains for the weaker models, not a higher score for the winner."
               if (lo <= 0 <= hi) else
               ("The paired patient-cluster bootstrap interval of this difference excludes 0 (95 % CI " + f"{lo:+.3f} to {hi:+.3f}" + f"), so tuning gave a statistically reliable {'gain' if lo > 0 else 'loss'} for the chosen model on the test set (§13). "
                "It is modest in absolute terms, and the best untuned model is still competitive, but it is not zero.")))
md = f"""
### 14.1 How did tuning affect performance?
* Tuning improved validation PR-AUC for **{n_improved} of {len(cmp)}** models. The largest gain was **{big}** ({cmp.loc[big,'Δ PR-AUC']:+.3f}); the smallest (or negative) was **{small}** ({cmp.loc[small,'Δ PR-AUC']:+.3f}).
* Average gain by model family (Δ PR-AUC / Δ best-F1): {"; ".join(f"**{f}** {r['Δ PR-AUC']:+.3f} / {r['Δ best-F1']:+.3f}" for f, r in fam_gain.iterrows())}.
  High-variance learners (single tree, bagging, MLP) are the ones that can be *regularised* by tuning; models that were already regularised (logistic regression, defaults of boosting) have little to gain.
* Models that did **not** improve ({', '.join(not_better) if not_better else 'none'}): their default settings were already close to optimal, {tune_note}, and the CV spread in Fig. 12 shows that many configurations are statistically tied — so these changes are within noise, not proof that tuning 'hurts'.
* Mean recall at the default 0.5 threshold is **{rec_base:.2f}** for the baselines and **{rec_tuned:.2f}** for the tuned models. Either way it is near zero, because with only ~11 % positives almost no patient reaches probability 0.5 (class weights change this only if they were selected); with the threshold tuned on validation the models operate at a far better precision/recall balance than any default.
* On the held-out test set the chosen model **{final_name}** reached PR-AUC **{tf.pr_auc:.3f}** (95 % patient-cluster CI {lo_:.3f}–{hi_:.3f}) versus **{bf.pr_auc:.3f}** for its untuned baseline, ROC-AUC {tf.roc_auc:.3f}, recall {tf.recall:.2f} and precision {tf.precision:.2f} at the validation-chosen threshold.
  A random classifier has PR-AUC ≈ {y_test.mean():.3f}, so the model is clearly informative — but absolute scores are modest, which is typical for readmission prediction from administrative data.
{ceiling_txt}
{self_txt}
{nest_txt}
{cv_txt}
* Permutation importance on the validation set ranks {top_feats} as the strongest predictors, in line with the exploratory plots (§7): where the patient goes next and how often they were hospitalised before matter most.

### 14.2 Accuracy vs computational cost
* Best single model on validation: **{best_single}** (PR-AUC {best_pick.pr_auc:.3f}, fit {best_pick.fit_seconds:.0f}s, search {best_pick.search_seconds:.0f}s).
  Cheapest single model within one standard error ({tol:.4f}) of it: **{final_name}** (PR-AUC {fast_pick.pr_auc:.3f}, fit {fast_pick.fit_seconds:.0f}s, search {fast_pick.search_seconds:.0f}s).
* Total search time across all 8 models: **{sum(tune_seconds.values())/60:.1f} min** on {TUNE_N:,} rows with {cv_strategy.get_n_splits()}-fold grouped CV; the grid-vs-random experiment shows that evaluating a quarter of the grid reached **{100*search_cmp.share_of_grid_best.iloc[1]:.1f} %** of the exhaustive optimum (§11).
* The running-best curves (Fig. 12) flatten after a handful of configurations: **most of the benefit of tuning arrives early**, the rest is diminishing returns.

### 14.3 Model recommendation
1. **Primary model: {final_name}.** Rule (one-standard-error): the cheapest single model whose validation PR-AUC lies within one bootstrap standard error ({tol:.4f}) of the best single model ({best_single}, {best_pick.pr_auc:.3f}). It scores {fast_pick.pr_auc:.3f} on validation and **{tf.pr_auc:.3f}** on the untouched test set.
2. **The ranking among the top models is not statistically reliable.** {rank_txt}
3. **Ensemble:** averaging the three best tuned models reached validation PR-AUC {val_tuned.loc[ens_name,'pr_auc']:.3f} — no reliable gain over the best single model, while costing about three times as much to serve.
4. **If the clinical team needs readable coefficients:** logistic regression (PR-AUC {tuned.loc['Logistic Regression','pr_auc']:.3f}) is the interpretable fallback, at the price of {max(0, tuned['pr_auc'].max() - tuned.loc['Logistic Regression','pr_auc']):.3f} PR-AUC.
5. **Threshold:** choose it from the cost of errors, not from 0.5. With a 5:1 cost ratio the cost-optimal threshold on validation is **{thresholds[final_name]['thr_cost']:.3f}** versus **{thresholds[final_name]['thr_f1']:.3f}** for best F1.
6. {default_txt}
7. {rs_txt}

### 14.4 Limitations and threats to validity
* Data are from 1999–2008, 130 US hospitals; practice patterns and coding have changed — external validity is unknown.
* Only the first admission features are used; no temporal model of a patient's history (patients with several encounters were kept apart by the grouped split, which is the conservative choice).
* {lim_tune}
* The 5:1 cost ratio is an assumption, not a measured clinical cost.
* Race, gender and age are sensitive attributes. The subgroup table (§13) should be read as a check for large gaps, not as a fairness certification.
* Bootstrap intervals quantify test-set sampling noise only, not the variance due to the random split.

### 14.5 Future work
Target/ordinal encodings and diagnosis-code embeddings; calibration (isotonic/Platt) before deployment; nested CV for a fully unbiased estimate; SHAP explanations for clinicians; temporal validation (train on early years, test on later years).
"""
display(Markdown(md))
(OUT / "analysis_summary.md").write_text(md, encoding="utf-8")

# %% [markdown]
# ## 15. Reproducibility log and red-flag audit
# Instead of hoping nothing went wrong, we test for the typical failure modes of this kind of project and print every finding.

# %% code
flags = []
def flag(name, ok, detail, severity="RED"):
    flags.append(dict(check=name, result="OK" if ok else severity, detail=detail))

flag("Patients disjoint across train/val/test", set(g_train).isdisjoint(g_val) and set(g_train).isdisjoint(g_test) and set(g_val).isdisjoint(g_test), "grouped split")
flag("Positive rate similar across splits (±1.5 pts)", max(abs(y_train.mean() - y_val.mean()), abs(y_train.mean() - y_test.mean())) < 0.015, f"{y_train.mean():.3f}/{y_val.mean():.3f}/{y_test.mean():.3f}")
flag("No NaN left after preprocessing", not np.isnan(Z_train).any() and not np.isnan(Z_val).any() and not np.isnan(Z_test).any(), "encoded matrices")
flag("Max ROC-AUC is plausible for this task (< 0.85)", test_tab["roc_auc"].max() < 0.85, f"max test ROC-AUC {test_tab['roc_auc'].max():.3f} (values ≫ 0.8 would suggest leakage)")
gap_cv = (tuned["cv_pr_auc"] - tuned["pr_auc"]).abs().max()
flag("CV score ≈ validation score (|Δ| < 0.05)", gap_cv < 0.05, f"largest gap {gap_cv:.3f} (CV folds each hold out part of the training data, so small differences are expected)", "YELLOW")
gap_vt = abs(val_tuned.loc[final_name, "pr_auc"] - test_tab.loc[f"{final_name} [tuned]", "pr_auc"])
flag("Validation ≈ test for the chosen model (|Δ PR-AUC| < 0.03)", gap_vt < 0.03, f"|Δ| = {gap_vt:.3f}", "YELLOW")
worse = cmp[cmp["Δ PR-AUC"] < -0.002].index.tolist()
flag("No model got worse after tuning", not worse, f"worse: {worse}" if worse else "all tuned ≥ baseline − 0.002", "YELLOW")
flag("Tuning gain for chosen model is statistically real", (lo > 0), f"95% CI of ΔPR-AUC [{lo:+.4f}, {hi:+.4f}]", "YELLOW")
NATURAL_BOUNDS = {("Decision Tree", "ccp_alpha", 0.0), ("XGBoost", "scale_pos_weight", 1.0)}   # 0 = no pruning, 1 = no re-weighting: the range cannot be extended beyond them
def edge_params():
    hits = []
    for mname, (kind_, sp_, _it) in tuning_spaces().items():
        if uses_default[mname]: continue
        bp_ = searches[mname].best_params_
        for k_, v_ in sp_.items():
            b_ = bp_[k_]
            if (mname, k_.replace('clf__', ''), float(b_) if isinstance(b_, (int, float, np.integer, np.floating)) else b_) in NATURAL_BOUNDS: continue   # a natural bound (no pruning / no re-weighting), not a truncated range
            if hasattr(v_, "dist"):
                try:
                    c_ = float(v_.cdf(b_))
                    if c_ < 0.05 or c_ > 0.95: hits.append(f"{mname}: {k_.replace('clf__', '')} = {round(float(b_), 4)}")
                except Exception: pass
            elif isinstance(v_, (list, tuple)) and len(v_) >= 3 and all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v_):
                if b_ in (min(v_), max(v_)): hits.append(f"{mname}: {k_.replace('clf__', '')} = {b_}")
    return hits
edges = edge_params()
flag("Best-in-search config is not at an edge of the search range", not edges,
     ("at an edge of its range: " + "; ".join(edges) + " (a wider range might help slightly; ccp_alpha = 0 simply means 'no pruning')") if edges else "no best value sits at the edge of its range", "YELLOW")
_med_fit = float(tuned["fit_seconds"].median()); slow_fit = tuned.index[tuned["fit_seconds"] > 20 * max(_med_fit, 1.0)].tolist()
flag("Timing numbers are consistent (no 20x outlier refit time)", not slow_fit,
     (f"suspiciously slow refits: {slow_fit} - wall-clock timers also count time when a laptop sleeps, so re-check the cost figures") if slow_fit else "tuned refit times are in a plausible range", "YELLOW")
_bd = baseline["pr_auc"].idxmax(); _gap_def = float(baseline.loc[_bd, "pr_auc"] - val_tuned.loc[final_name, "pr_auc"])
flag("Chosen tuned model beats every untuned model on validation", _gap_def <= 0,
     f"best default: {_bd} {baseline.loc[_bd, 'pr_auc']:.4f} vs chosen {final_name} {val_tuned.loc[final_name, 'pr_auc']:.4f} (gap {_gap_def:+.4f}; one standard error = {tol:.4f})", "YELLOW")
ndist = {k: len(np.unique(np.round(p, 6))) for k, p in test_probs.items()}
trivial_tuned = [k for k, v in ndist.items() if v <= 10 and k.endswith("[tuned]")]
coarse_base = [f"{k} ({v} distinct values)" for k, v in ndist.items() if v <= 10 and k.endswith("[baseline]")]
flag("Tuned models give graded probabilities (> 10 distinct values)", not trivial_tuned, f"degenerate: {trivial_tuned}" if trivial_tuned else "all tuned models rank patients finely")
flag("Baselines give graded probabilities", not coarse_base, ("; ".join(coarse_base) + " -> fully grown tree outputs only 0/1; its ROC/PR/best-F1 are degenerate (expected, see §10)") if coarse_base else "ok", "YELLOW")
flag("Test labels used only for the final evaluation", True, "not computed here: verified by the static-analysis white-box test (tests/test_whitebox.py)")
flag_tab = pd.DataFrame(flags); flag_tab

# %% code
edge_notes = []
for n, s in searches.items():
    if uses_default[n]: continue
    for k, v in s.best_params_.items():
        d = spaces[n][1].get(k)
        if isinstance(d, list) and all(isinstance(x, (int, float)) and x is not None for x in d) and len(d) > 2 and v in (min(d), max(d)) and (n, k.replace('clf__', ''), float(v)) not in NATURAL_BOUNDS:
            edge_notes.append(f"{n}: {k.replace('clf__','')} = {v} sits at the edge of its range {d} -> a wider range may help")
print("\n".join(edge_notes) if edge_notes else "No numeric grid parameter hit the boundary of its list.")
print("\nTOTAL runtime of this notebook session:", f"{(time.time()-NB_START)/60:.1f} min")
pd.Series({"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__, "seed": SEED, "FAST": FAST,
           "rows_train/val/test": f"{len(tr_idx)}/{len(va_idx)}/{len(te_idx)}", "tuning_rows": len(tune_idx)}, name="environment").to_frame()

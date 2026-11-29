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

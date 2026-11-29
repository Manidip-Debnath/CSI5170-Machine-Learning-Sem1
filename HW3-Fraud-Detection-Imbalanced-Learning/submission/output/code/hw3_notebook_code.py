# ====================================================================================================
# Notebook cell 3  |  section: 0 · Setup & Configuration
# ====================================================================================================
import os, time, zipfile, warnings
from pathlib import Path

# --- Windows fix --------------------------------------------------------------------------------
# Recent Windows builds no longer ship `wmic`, so joblib/loky prints a long (harmless) traceback saying it
# 'could not find the number of physical cores'. Setting LOKY_MAX_CPU_COUNT alone does NOT silence it
# (verified), so we short-circuit the probe and simply report the logical core count instead.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
try:
    from joblib.externals.loky.backend import context as _loky_ctx
    _loky_ctx._count_physical_cores = lambda: (os.cpu_count() or 1, None)
except Exception:            # unusual joblib layout: ignore - the warning is purely cosmetic
    pass
warnings.filterwarnings("ignore", message=".*physical cores.*")
# ------------------------------------------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

import sklearn, imblearn
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             precision_recall_curve, roc_curve)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, ClusterCentroids
from imblearn.ensemble import BalancedRandomForestClassifier

warnings.filterwarnings("ignore")

# ------------------------------ CONFIG ------------------------------
AUTHOR        = "Manidip Debnath"
AUTHOR_EMAIL  = "manidipdeb@oakland.edu"
AUTHOR_LINE   = f"{AUTHOR} · {AUTHOR_EMAIL} · CSI 5170/4170 · HW3"
SEED          = 42
FAST_MODE     = os.environ.get("HW3_FAST") == "1"   # True -> 3-fold CV (quicker)
CV_FOLDS      = 3 if FAST_MODE else 5
N_TREES       = 100
TEST_SIZE     = 0.25
INCLUDE_SLOW  = False        # True -> also run TomekLinks & ClusterCentroids (can take many minutes)
DROP_DUPLICATES = False      # True -> drop the 1,081 exact duplicate rows before splitting
REVIEW_COST   = 5.0          # ASSUMPTION: $ cost of manually reviewing one false alert (Bonus C)
N_BOOT        = 1000         # bootstrap resamples (Part 5)

# Where is the data? The first existing path wins (a .zip containing creditcard.csv works directly).
DATA_CANDIDATES = [
    os.environ.get("HW3_DATA", ""),
    r"C:\Users\manid\Downloads\Credit_ card_Data.zip",
    r"C:\Users\manid\Downloads\creditcard.csv",
    str(Path.home() / "Downloads" / "Credit_ card_Data.zip"),
    str(Path.home() / "Downloads" / "creditcard.csv"),
    "Credit_ card_Data.zip", "creditcard.csv",
]
DATA_PATH = next((Path(p) for p in DATA_CANDIDATES if p and Path(p).exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError("Data not found. Put creditcard.csv (or the zip) next to this notebook, "
                            "or edit DATA_CANDIDATES above.")

FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
np.random.seed(SEED)

# Consistent look & colours for the three required models
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "axes.titleweight": "bold", "font.size": 10})
C_LEGIT, C_FRAUD = "#4C72B0", "#C44E52"
M_ORIG, M_SMOTE, M_RF = "Original (LogReg)", "SMOTE + LogReg", "Random Forest"
REQ = [M_ORIG, M_SMOTE, M_RF]
MODEL_COLORS = {M_ORIG: "#8C8C8C", M_SMOTE: "#DD8452", M_RF: "#55A868"}

def savefig(name):
    """Save the current figure to ./figures with a small author stamp (handy for the PDF report)."""
    plt.gcf().text(0.995, -0.012, AUTHOR_LINE, ha="right", va="top", fontsize=6.5, color="#888888")
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")

print("Author    :", AUTHOR_LINE)
print(f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | imbalanced-learn {imblearn.__version__}")
print("Data file :", DATA_PATH)
print("FAST_MODE :", FAST_MODE, "| CV folds:", CV_FOLDS)

# ====================================================================================================
# Notebook cell 4  |  section: 0 · Setup & Configuration
# ====================================================================================================
# ----------------------------- SHARED HELPERS -----------------------------
results, conf_mats, proba_store, pred_store, fit_times = {}, {}, {}, {}, {}

def get_score(model, X):
    """Probability of the positive (fraud) class."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)

def compute_metrics(y_true, y_pred, y_score):
    return {"Accuracy":      accuracy_score(y_true, y_pred),
            "Precision":     precision_score(y_true, y_pred, zero_division=0),
            "Recall":        recall_score(y_true, y_pred),
            "F1":            f1_score(y_true, y_pred),
            "Balanced Acc":  balanced_accuracy_score(y_true, y_pred),
            "MCC":           matthews_corrcoef(y_true, y_pred),
            "ROC-AUC":       roc_auc_score(y_true, y_score),
            "AUPRC":         average_precision_score(y_true, y_score)}

def evaluate(name, model, X, y, threshold=None, show=True, store=True):
    """Score a *fitted* model on held-out data; print metrics + confusion matrix."""
    score = get_score(model, X)
    pred = model.predict(X) if threshold is None else (score >= threshold).astype(int)
    m = compute_metrics(y, pred, score)
    cm = confusion_matrix(y, pred)
    if store:
        results[name], conf_mats[name], proba_store[name], pred_store[name] = m, cm, score, pred
    if show:
        tn, fp, fn, tp = cm.ravel()
        print(f"=== {name}" + (f"  (threshold = {threshold:.3f})" if threshold is not None else "") + " ===")
        display(pd.DataFrame(m, index=["score"]).round(4))
        print(f"TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}   "
              f"→ caught {tp}/{tp+fn} frauds, raised {fp:,} false alarms")
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"]).plot(ax=ax, colorbar=False, values_format="d", cmap="Blues")
        ax.grid(False); ax.set_title(name); plt.tight_layout(); plt.show()
    return m

def timed_fit(name, model, X, y):
    t = time.perf_counter(); model.fit(X, y); fit_times[name] = time.perf_counter() - t
    print(f"[{name}] fitted in {fit_times[name]:.1f}s"); return model

# ====================================================================================================
# Notebook cell 8  |  section: ⭐ Part 1 · Introduction to Imbalanced Data  (10 %)
# ====================================================================================================
def load_raw(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(member) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)

df = load_raw(DATA_PATH)
print("Shape:", df.shape)
display(df.head())
display(df.describe().T.round(3).head(8))

# ====================================================================================================
# Notebook cell 10  |  section: ⭐ Part 1 · Introduction to Imbalanced Data  (10 %)
# ====================================================================================================
n_samples, n_cols = df.shape
n_features = n_cols - 1                              # everything except the label
counts = df["Class"].value_counts().sort_index()
pct = df["Class"].value_counts(normalize=True).sort_index() * 100

summary = pd.DataFrame({
    "Item": ["Number of samples", "Number of features (excluding label)", "Missing values",
             "Majority class 0 (legit) – count", "Majority class 0 (legit) – %",
             "Minority class 1 (fraud) – count", "Minority class 1 (fraud) – %",
             "Imbalance ratio (legit : fraud)", "Exact duplicate rows"],
    "Value": [f"{n_samples:,}", n_features, int(df.isna().sum().sum()),
              f"{counts[0]:,}", f"{pct[0]:.3f} %", f"{counts[1]:,}", f"{pct[1]:.3f} %",
              f"{counts[0]/counts[1]:,.0f} : 1", f"{int(df.duplicated().sum()):,}  "
              f"(of which {int(df[df.Class==1].duplicated().sum())} are frauds)"]})
display(summary.set_index("Item"))

# ====================================================================================================
# Notebook cell 12  |  section: ⭐ Part 1 · Introduction to Imbalanced Data  (10 %)
# ====================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bars = axes[0].bar(["Legit (0)", "Fraud (1)"], pct.values, color=[C_LEGIT, C_FRAUD])
axes[0].set_ylabel("Share of transactions (%)"); axes[0].set_title("Class distribution (%)"); axes[0].set_ylim(0, 105)
for b, p in zip(bars, pct.values):
    axes[0].text(b.get_x() + b.get_width()/2, p + 1.5, f"{p:.3f} %", ha="center", fontweight="bold")
axes[1].bar(["Legit (0)", "Fraud (1)"], counts.values, color=[C_LEGIT, C_FRAUD]); axes[1].set_yscale("log")
axes[1].set_ylabel("Transactions (log scale)"); axes[1].set_title("Class counts (log scale)")
for i, c in enumerate(counts.values):
    axes[1].text(i, c * 1.15, f"{c:,}", ha="center", fontweight="bold")
plt.tight_layout(); savefig("01_class_distribution"); plt.show()

# ====================================================================================================
# Notebook cell 14  |  section: ⭐ Part 1 · Introduction to Imbalanced Data  (10 %)
# ====================================================================================================
feat_cols = [c for c in df.columns if c != "Class"]
fraud, legit = df[df.Class == 1], df[df.Class == 0]
ks = pd.Series({c: stats.ks_2samp(fraud[c], legit[c]).statistic for c in feat_cols}).sort_values(ascending=False)
corr = df[feat_cols].corrwith(df["Class"]).sort_values(key=np.abs, ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

# (a) KS ranking
ks.head(12).iloc[::-1].plot.barh(ax=axes[0, 0], color="#8172B3"); axes[0, 0].set_title("Top-12 separating features (KS statistic)")
axes[0, 0].set_xlabel("KS distance, fraud vs legit")

# (b) Amount distribution on log scale
bins = np.logspace(-2, np.log10(df.Amount.max() + 1), 45)
axes[0, 1].hist(legit.Amount.clip(lower=.01), bins=bins, alpha=.6, density=True, color=C_LEGIT, label="Legit")
axes[0, 1].hist(fraud.Amount.clip(lower=.01), bins=bins, alpha=.6, density=True, color=C_FRAUD, label="Fraud")
axes[0, 1].set_xscale("log"); axes[0, 1].set_title("Transaction amount (log-x, normalised)"); axes[0, 1].set_xlabel("Amount ($)"); axes[0, 1].legend()

# (c) fraud rate by (approximate) hour-of-day
hour = ((df.Time // 3600) % 24).astype(int)
rate = df.groupby(hour)["Class"].mean() * 100
axes[1, 0].bar(rate.index, rate.values, color=C_FRAUD); axes[1, 0].set_title("Fraud rate by hour of day (approx.)")
axes[1, 0].set_xlabel("Hour (Time // 3600 mod 24)"); axes[1, 0].set_ylabel("Fraud rate (%)")

# (d) best 2-D view of the two most separating features
a, b = ks.index[0], ks.index[1]
samp = legit.sample(4000, random_state=SEED)
axes[1, 1].scatter(samp[a], samp[b], s=6, alpha=.35, c=C_LEGIT, label="Legit (4k sample)")
axes[1, 1].scatter(fraud[a], fraud[b], s=14, alpha=.8, c=C_FRAUD, label="Fraud (all 492)")
axes[1, 1].set_xlabel(a); axes[1, 1].set_ylabel(b); axes[1, 1].set_title(f"{a} vs {b}"); axes[1, 1].legend()
plt.tight_layout(); savefig("02_eda_overview"); plt.show()

print("Amount statistics by class:")
display(df.groupby("Class")["Amount"].describe().round(2))

# ====================================================================================================
# Notebook cell 17  |  section: 🔧 Preprocessing & Splitting (shared by Parts 2–4)
# ====================================================================================================
data = df.drop_duplicates() if DROP_DUPLICATES else df
data = data.assign(LogAmount=np.log1p(data["Amount"]), Hour=((data["Time"] // 3600) % 24).astype(float))

X = data.drop(columns="Class")
y = data["Class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

SCALE_COLS = ["Time", "Amount", "LogAmount", "Hour"]
def make_prep():
    ct = ColumnTransformer([("scale", RobustScaler(), SCALE_COLS)], remainder="passthrough", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct

print(f"Model inputs: {X.shape[1]} features (30 original + 2 engineered)")
print(f"Train: {X_train.shape[0]:>7,} rows | frauds {int(y_train.sum()):>3} ({y_train.mean()*100:.3f} %)")
print(f"Test : {X_test.shape[0]:>7,} rows | frauds {int(y_test.sum()):>3} ({y_test.mean()*100:.3f} %)")

# ====================================================================================================
# Notebook cell 21  |  section: ⭐ Part 2 · Baseline Classifier on the Original Data  (10 %)
# ====================================================================================================
dummy = ImbPipeline([("prep", make_prep()), ("clf", DummyClassifier(strategy="most_frequent"))]).fit(X_train, y_train)
m = evaluate("Dummy (always legit)", dummy, X_test, y_test, show=False)
print(f"Always-legit classifier → Accuracy {m['Accuracy']:.4%}, Recall {m['Recall']:.0%}, F1 {m['F1']:.0%}.")
print("It 'looks' excellent on accuracy while catching ZERO frauds.")

# ====================================================================================================
# Notebook cell 23  |  section: ⭐ Part 2 · Baseline Classifier on the Original Data  (10 %)
# ====================================================================================================
baseline = ImbPipeline([("prep", make_prep()),
                        ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
timed_fit(M_ORIG, baseline, X_train, y_train)
evaluate(M_ORIG, baseline, X_test, y_test);

# ====================================================================================================
# Notebook cell 24  |  section: ⭐ Part 2 · Baseline Classifier on the Original Data  (10 %)
# ====================================================================================================
print(classification_report(y_test, pred_store[M_ORIG], target_names=["Legit", "Fraud"], digits=4))

# ====================================================================================================
# Notebook cell 29  |  section: ⭐ Part 3 · Resampling with SMOTE  (30 %)
# ====================================================================================================
# --- Inspect what SMOTE does (on a manually-transformed copy, for display only) ---
prep_demo = make_prep().fit(X_train)
Xp = prep_demo.transform(X_train)
X_res, y_res = SMOTE(random_state=SEED).fit_resample(Xp, y_train)

before, after = y_train.value_counts().sort_index(), pd.Series(y_res).value_counts().sort_index()
display(pd.DataFrame({"Before SMOTE": before.values, "After SMOTE": after.values, "Synthetic added": after.values - before.values},
                     index=["Legit (0)", "Fraud (1)"]))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (title, vals) in zip(axes[:2], [("Training set – before", before), ("Training set – after SMOTE", after)]):
    ax.bar(["Legit", "Fraud"], vals.values, color=[C_LEGIT, C_FRAUD]); ax.set_title(title)
    for i, v in enumerate(vals.values): ax.text(i, v, f"{v:,}", ha="center", va="bottom")
a, b = ks.index[0], ks.index[1]                       # two most separating features
n_orig = len(Xp)
rng = np.random.default_rng(SEED)
leg_idx = rng.choice(np.where(y_train.values == 0)[0], 3000, replace=False)
real_f = np.where(y_train.values == 1)[0]
synth = np.arange(n_orig, len(X_res)); synth = rng.choice(synth, min(1500, len(synth)), replace=False)
axes[2].scatter(X_res.iloc[leg_idx][a], X_res.iloc[leg_idx][b], s=5, alpha=.3, c=C_LEGIT, label="Legit (sample)")
axes[2].scatter(X_res.iloc[synth][a], X_res.iloc[synth][b], s=9, alpha=.45, c="#DD8452", label="Synthetic fraud")
axes[2].scatter(X_res.iloc[real_f][a], X_res.iloc[real_f][b], s=18, c=C_FRAUD, edgecolor="k", linewidth=.3, label="Real fraud")
axes[2].set_xlabel(a); axes[2].set_ylabel(b); axes[2].set_title("SMOTE fills the space between real frauds"); axes[2].legend(fontsize=8)
plt.tight_layout(); savefig("03_smote_effect"); plt.show()

# ====================================================================================================
# Notebook cell 31  |  section: ⭐ Part 3 · Resampling with SMOTE  (30 %)
# ====================================================================================================
smote_lr = ImbPipeline([("prep", make_prep()),
                        ("smote", SMOTE(random_state=SEED)),
                        ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
timed_fit(M_SMOTE, smote_lr, X_train, y_train)             # SMOTE runs on training data only
evaluate(M_SMOTE, smote_lr, X_test, y_test);                # ...test set is untouched

# ====================================================================================================
# Notebook cell 32  |  section: ⭐ Part 3 · Resampling with SMOTE  (30 %)
# ====================================================================================================
print(classification_report(y_test, pred_store[M_SMOTE], target_names=["Legit", "Fraud"], digits=4))
d = pd.DataFrame({"Baseline": results[M_ORIG], "SMOTE": results[M_SMOTE]}).T[["Accuracy", "Precision", "Recall", "F1"]]
d.loc["Δ (SMOTE − baseline)"] = d.loc["SMOTE"] - d.loc["Baseline"]
display(d.round(4))

# ====================================================================================================
# Notebook cell 34  |  section: ⭐ Part 3 · Resampling with SMOTE  (30 %)
# ====================================================================================================
samplers = {
    "Random Oversampling": RandomOverSampler(random_state=SEED),
    "SMOTE (k=5)":         SMOTE(random_state=SEED),
    "Borderline-SMOTE":    BorderlineSMOTE(random_state=SEED),
    "ADASYN":              ADASYN(random_state=SEED),
    "Random Undersampling": RandomUnderSampler(random_state=SEED),
}
if INCLUDE_SLOW:
    samplers["Tomek Links (clean only)"] = TomekLinks(n_jobs=-1)
    samplers["Cluster Centroids"] = ClusterCentroids(random_state=SEED)

rows = []
for nm, smp in samplers.items():
    pipe = ImbPipeline([("prep", make_prep()), ("smp", smp), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    key = f"Resample: {nm}"
    timed_fit(key, pipe, X_train, y_train)
    m = evaluate(key, pipe, X_test, y_test, show=False)
    tn, fp, fn, tp = conf_mats[key].ravel()
    rows.append({"Resampler": nm, **{k: m[k] for k in ["Precision", "Recall", "F1", "AUPRC", "MCC"]},
                 "FP": fp, "FN": fn, "fit s": fit_times[key]})
shoot = pd.DataFrame(rows).set_index("Resampler").sort_values("AUPRC", ascending=False)
display(shoot.round(4))

fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(shoot)); w = .27
for i, (c, col) in enumerate([("Precision", "#4C72B0"), ("Recall", "#DD8452"), ("F1", "#55A868")]):
    ax.bar(x + (i - 1) * w, shoot[c], w, label=c, color=col)
ax.set_xticks(x); ax.set_xticklabels(shoot.index, rotation=20, ha="right"); ax.set_ylim(0, 1.05)
ax.set_title("Resamplers with Logistic Regression – note the Precision ↔ Recall trade-off"); ax.legend()
plt.tight_layout(); savefig("04_resampler_shootout"); plt.show()

# ====================================================================================================
# Notebook cell 37  |  section: ⭐ Part 4 · Ensemble Method on the Original Data  (30 %)
# ====================================================================================================
rf = ImbPipeline([("prep", make_prep()),
                  ("clf", RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=SEED))])
timed_fit(M_RF, rf, X_train, y_train)                       # original, NON-resampled data
evaluate(M_RF, rf, X_test, y_test);

# ====================================================================================================
# Notebook cell 38  |  section: ⭐ Part 4 · Ensemble Method on the Original Data  (30 %)
# ====================================================================================================
print(classification_report(y_test, pred_store[M_RF], target_names=["Legit", "Fraud"], digits=4))

# ====================================================================================================
# Notebook cell 40  |  section: ⭐ Part 4 · Ensemble Method on the Original Data  (30 %)
# ====================================================================================================
variants = {
    "Weighted RF":       RandomForestClassifier(n_estimators=N_TREES, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
    "Balanced RF (BRF)": BalancedRandomForestClassifier(n_estimators=N_TREES, sampling_strategy="all", replacement=True,
                                                         bootstrap=False, n_jobs=-1, random_state=SEED),
    "HistGradBoost":     HistGradientBoostingClassifier(random_state=SEED),
    "HistGradBoost (balanced)": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
}
rows = []
for nm, clf in variants.items():
    pipe = ImbPipeline([("prep", make_prep()), ("clf", clf)])
    key = f"Ensemble: {nm}"
    timed_fit(key, pipe, X_train, y_train)
    m = evaluate(key, pipe, X_test, y_test, show=False)
    tn, fp, fn, tp = conf_mats[key].ravel()
    rows.append({"Model": nm, **{k: m[k] for k in ["Precision", "Recall", "F1", "AUPRC", "MCC"]}, "FP": fp, "FN": fn, "fit s": fit_times[key]})
# add plain RF for reference
tn, fp, fn, tp = conf_mats[M_RF].ravel()
rows.append({"Model": "Random Forest (Part 4 main)", **{k: results[M_RF][k] for k in ["Precision", "Recall", "F1", "AUPRC", "MCC"]},
             "FP": fp, "FN": fn, "fit s": fit_times[M_RF]})
ens = pd.DataFrame(rows).set_index("Model").sort_values("AUPRC", ascending=False)
display(ens.round(4))

# ====================================================================================================
# Notebook cell 44  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
cols_req = ["Accuracy", "Precision", "Recall", "F1"]
cols_ext = ["Balanced Acc", "MCC", "ROC-AUC", "AUPRC"]
comp = pd.DataFrame({k: results[k] for k in REQ}).T
cm_tab = pd.DataFrame({k: dict(zip(["TN", "FP", "FN", "TP"], conf_mats[k].ravel())) for k in REQ}).T
display(Markdown("**Required metrics**")); display(comp[cols_req].round(4))
display(Markdown("**Extended metrics (better suited to imbalance)**")); display(comp[cols_ext].round(4))
display(Markdown("**Confusion-matrix counts (test set)**")); display(cm_tab)
comp.round(4).to_csv("results_table.csv"); cm_tab.to_csv("confusion_counts.csv")

# ====================================================================================================
# Notebook cell 46  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
for k in REQ:
    tn, fp, fn, tp = conf_mats[k].ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    N = tn + fp + fn + tp
    acc, prec, rec = (tp + tn) / N, tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    # the hand calculation must agree with scikit-learn
    assert abs(acc - results[k]["Accuracy"]) < 1e-9 and abs(prec - results[k]["Precision"]) < 1e-9
    assert abs(rec - results[k]["Recall"]) < 1e-9 and abs(f1 - results[k]["F1"]) < 1e-9
    print(f"{k}   (TP={tp:,}, FP={fp:,}, FN={fn:,}, TN={tn:,}, N={N:,})")
    print(f"  Accuracy  = (TP+TN)/N            = ({tp:,}+{tn:,})/{N:,}     = {acc:.4f}")
    print(f"  Precision = TP/(TP+FP)           = {tp}/({tp}+{fp})           = {prec:.4f}")
    print(f"  Recall    = TP/(TP+FN)           = {tp}/({tp}+{fn})           = {rec:.4f}")
    print(f"  F1        = 2PR/(P+R)            = 2·{prec:.4f}·{rec:.4f}/({prec:.4f}+{rec:.4f}) = {f1:.4f}")
    print(f"  -> {tp} of {tp+fn} frauds caught; {fp:,} of {tp+fp:,} alerts were false alarms\n")
print("All hand calculations match scikit-learn ✔")

# ====================================================================================================
# Notebook cell 48  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, cols, title in [(axes[0], cols_req, "Required metrics"), (axes[1], cols_ext, "Imbalance-aware metrics")]:
    x = np.arange(len(cols)); w = .26
    for i, k in enumerate(REQ):
        bars = ax.bar(x + (i - 1) * w, comp.loc[k, cols], w, label=k, color=MODEL_COLORS[k])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x); ax.set_xticklabels(cols); ax.set_ylim(0, 1.12); ax.set_title(title); ax.legend(loc="lower left", fontsize=8)
plt.suptitle("Original vs SMOTE vs Random Forest – test-set performance", fontweight="bold", y=1.02)
plt.tight_layout(); savefig("05_metric_comparison"); plt.show()

# ====================================================================================================
# Notebook cell 50  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
for ax, k in zip(axes, REQ):
    ConfusionMatrixDisplay(conf_mats[k], display_labels=["Legit", "Fraud"]).plot(ax=ax, colorbar=False, values_format="d", cmap="Blues")
    ax.grid(False); ax.set_title(k)
plt.tight_layout(); savefig("06_confusion_matrices"); plt.show()

# ====================================================================================================
# Notebook cell 52  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
base_rate = y_test.mean()
for k in REQ:
    p, r, _ = precision_recall_curve(y_test, proba_store[k])
    axes[0].plot(r, p, color=MODEL_COLORS[k], lw=2, label=f"{k}  (AUPRC = {results[k]['AUPRC']:.3f})")
    fpr, tpr, _ = roc_curve(y_test, proba_store[k])
    axes[1].plot(fpr, tpr, color=MODEL_COLORS[k], lw=2, label=f"{k}  (AUC = {results[k]['ROC-AUC']:.3f})")
axes[0].axhline(base_rate, ls="--", c="grey", lw=1, label=f"No-skill = {base_rate:.4f}")
for k in REQ:                                        # mark each model's default (0.5) operating point
    tn, fp, fn, tp = conf_mats[k].ravel()
    axes[0].scatter(tp / (tp + fn), tp / (tp + fp) if tp + fp else 0, s=90, color=MODEL_COLORS[k], edgecolor="k", zorder=5)
    axes[1].scatter(fp / (fp + tn), tp / (tp + fn), s=90, color=MODEL_COLORS[k], edgecolor="k", zorder=5)
axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall (dots = default 0.5 threshold)", ylim=(0, 1.02))
axes[1].plot([0, 1], [0, 1], ls="--", c="grey", lw=1); axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
axes[0].legend(loc="lower left", fontsize=8); axes[1].legend(loc="lower right", fontsize=8)
plt.tight_layout(); savefig("07_pr_roc_curves"); plt.show()

# ====================================================================================================
# Notebook cell 54  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
def boot_prf(y, preds, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); N = len(y)
    out = {k: np.zeros((n, 3)) for k in preds}
    for i in range(n):
        idx = rng.integers(0, N, N); yb = y[idx]
        for k, p in preds.items():
            pb = p[idx]
            tp = np.sum((yb == 1) & (pb == 1)); fp = np.sum((yb == 0) & (pb == 1)); fn = np.sum((yb == 1) & (pb == 0))
            pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
            out[k][i] = (pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out

boot = boot_prf(y_test, {k: pred_store[k] for k in REQ})
rows = []
for k in REQ:
    for j, mname in enumerate(["Precision", "Recall", "F1"]):
        lo, hi = np.percentile(boot[k][:, j], [2.5, 97.5])
        rows.append({"Model": k, "Metric": mname, "Point est.": results[k][mname], "95% CI low": lo, "95% CI high": hi})
ci = pd.DataFrame(rows)
display(ci.pivot(index="Model", columns="Metric", values=["Point est.", "95% CI low", "95% CI high"]).round(3).loc[REQ])

# error-bar plot for F1 / Recall / Precision
fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(3); w = .26
for i, k in enumerate(REQ):
    sub = ci[ci.Model == k].set_index("Metric").loc[["Precision", "Recall", "F1"]]
    err = np.vstack([sub["Point est."] - sub["95% CI low"], sub["95% CI high"] - sub["Point est."]])
    ax.bar(x + (i - 1) * w, sub["Point est."], w, yerr=err, capsize=3, color=MODEL_COLORS[k], label=k)
ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1"]); ax.set_ylim(0, 1.1); ax.legend(fontsize=8)
ax.set_title("Fraud-class metrics with 95 % bootstrap CIs"); plt.tight_layout(); savefig("08_bootstrap_ci"); plt.show()

pairs = [(M_RF, M_SMOTE), (M_RF, M_ORIG), (M_SMOTE, M_ORIG)]
rows = []
for a_, b_ in pairs:
    for j, mname in enumerate(["Precision", "Recall", "F1"]):
        diff = boot[a_][:, j] - boot[b_][:, j]
        rows.append({"Comparison": f"{a_}  −  {b_}", "Metric": mname, "Mean diff": diff.mean(),
                     "95% CI": f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]",
                     "P(diff > 0)": (diff > 0).mean()})
display(pd.DataFrame(rows).round(3))
print("Read: if the 95 % CI excludes 0 (or P is ≈0 / ≈1) the difference is unlikely to be sampling noise.")

# ====================================================================================================
# Notebook cell 56  |  section: ⭐ Part 5 · Analysis and Reflection  (10 %)
# ====================================================================================================
r = results; cm = conf_mats
def fp_fn(k): tn, fp, fn, tp = cm[k].ravel(); return fp, fn, tp
best_rec = max(REQ, key=lambda k: r[k]["Recall"]);   best_pre = max(REQ, key=lambda k: r[k]["Precision"])
best_f1 = max(REQ, key=lambda k: r[k]["F1"]);        best_pr = max(REQ, key=lambda k: r[k]["AUPRC"])
nF = int(y_test.sum())
lines = [
 f"**Best Recall:** {best_rec} ({r[best_rec]['Recall']:.3f}) · **Best Precision:** {best_pre} ({r[best_pre]['Precision']:.3f}) · "
 f"**Best F1:** {best_f1} ({r[best_f1]['F1']:.3f}) · **Best AUPRC:** {best_pr} ({r[best_pr]['AUPRC']:.3f}).",
 f"**Accuracy is nearly useless here:** it ranges only from {min(r[k]['Accuracy'] for k in REQ):.4f} to {max(r[k]['Accuracy'] for k in REQ):.4f} "
 f"across the three models, while F1 ranges from {min(r[k]['F1'] for k in REQ):.3f} to {max(r[k]['F1'] for k in REQ):.3f}.",
]
for k in REQ:
    fp, fn, tp = fp_fn(k)
    lines.append(f"- **{k}:** caught {tp}/{nF} frauds ({tp/nF:.1%}), missed {fn}, raised {fp:,} false alarms → "
                 f"{tp/(tp+fp) if tp+fp else 0:.1%} of its alerts were real fraud.")
fp_s, fn_s, tp_s = fp_fn(M_SMOTE); fp_o, fn_o, tp_o = fp_fn(M_ORIG)
lines.append(f"**SMOTE trade-off:** vs. the baseline it caught {tp_s - tp_o:+d} more frauds but added {fp_s - fp_o:+,d} false alarms "
             f"(≈ {(fp_s - fp_o)/max(tp_s - tp_o, 1):,.0f} extra false alarms per extra fraud caught).")
display(Markdown("\n\n".join(lines)))

# ====================================================================================================
# Notebook cell 60  |  section: 🚀 Bonus A · Leak-free Stratified Cross-Validation
# ====================================================================================================
def cv_oof(model, X, y, folds=CV_FOLDS, label=""):
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    oof, rows = np.zeros(len(y)), []
    for k, (tr, va) in enumerate(skf.split(X, y), 1):
        t = time.perf_counter()
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        s = get_score(m, X.iloc[va]); oof[va] = s
        yv, pv = y.iloc[va], (s >= .5).astype(int)
        rows.append({"fold": k, "Precision": precision_score(yv, pv, zero_division=0), "Recall": recall_score(yv, pv),
                     "F1": f1_score(yv, pv), "ROC-AUC": roc_auc_score(yv, s), "AUPRC": average_precision_score(yv, s)})
        print(f"  {label} fold {k}/{folds} done ({time.perf_counter() - t:.0f}s)")
    return oof, pd.DataFrame(rows).set_index("fold")

cv_models = {M_ORIG: baseline, M_SMOTE: smote_lr, M_RF: rf}     # unfitted clones are made inside cv_oof
oof_scores, cv_tables = {}, {}
for nm, mdl in cv_models.items():
    print(f"Cross-validating: {nm}")
    oof_scores[nm], cv_tables[nm] = cv_oof(mdl, X_train, y_train, label=nm)

summ = pd.concat({nm: t.agg(["mean", "std"]).T for nm, t in cv_tables.items()}, axis=1)
disp = pd.DataFrame({nm: [f"{summ[(nm, 'mean')][m]:.3f} ± {summ[(nm, 'std')][m]:.3f}" for m in summ.index] for nm in cv_models}, index=summ.index)
display(Markdown(f"**{CV_FOLDS}-fold stratified CV on the training set (mean ± std across folds)**")); display(disp)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, metric in zip(axes, ["Recall", "F1", "AUPRC"]):
    data_ = [cv_tables[nm][metric].values for nm in cv_models]
    bp = ax.boxplot(data_, patch_artist=True, widths=.5)
    ax.set_xticklabels([n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in cv_models])
    for patch, nm in zip(bp["boxes"], cv_models): patch.set_facecolor(MODEL_COLORS[nm])
    for i, d_ in enumerate(data_, 1): ax.scatter(np.full(len(d_), i), d_, color="k", s=14, zorder=3)
    ax.set_title(f"{metric} across folds")
plt.tight_layout(); savefig("09_cv_boxplots"); plt.show()

# ====================================================================================================
# Notebook cell 63  |  section: 🚀 Bonus B · Decision-Threshold Tuning
# ====================================================================================================
def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / (p + r + 1e-12)
    i = int(np.nanargmax(f[:-1]))
    return float(t[i]), float(f[i])

tuned_thr, tuned_res = {}, {}
rows = []
for nm in REQ:
    thr, f_oof = best_f1_threshold(y_train.values, oof_scores[nm]); tuned_thr[nm] = thr
    m_def = results[nm]
    m_tun = evaluate(f"{nm} @tuned", {M_ORIG: baseline, M_SMOTE: smote_lr, M_RF: rf}[nm], X_test, y_test, threshold=thr, show=False)
    tuned_res[nm] = m_tun
    rows.append({"Model": nm, "Tuned thr.": thr, "F1 @0.5": m_def["F1"], "F1 @tuned": m_tun["F1"],
                 "Prec @0.5": m_def["Precision"], "Prec @tuned": m_tun["Precision"],
                 "Rec @0.5": m_def["Recall"], "Rec @tuned": m_tun["Recall"]})
display(pd.DataFrame(rows).set_index("Model").round(4))

# Precision / Recall / F1 vs threshold (OOF) for each model
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, nm in zip(axes, REQ):
    p, r, t = precision_recall_curve(y_train.values, oof_scores[nm]); f = 2 * p * r / (p + r + 1e-12)
    ax.plot(t, p[:-1], label="Precision", c="#4C72B0"); ax.plot(t, r[:-1], label="Recall", c="#DD8452"); ax.plot(t, f[:-1], label="F1", c="#55A868", lw=2.5)
    ax.axvline(.5, ls=":", c="grey", label="default 0.5"); ax.axvline(tuned_thr[nm], ls="--", c="k", label=f"tuned {tuned_thr[nm]:.2f}")
    ax.set_title(nm); ax.set_xlabel("threshold"); ax.set_xlim(0, 1)
axes[0].legend(fontsize=8); axes[0].set_ylabel("score (out-of-fold, train)")
plt.tight_layout(); savefig("10_threshold_tuning"); plt.show()

# ====================================================================================================
# Notebook cell 65  |  section: 🚀 Bonus B · Decision-Threshold Tuning
# ====================================================================================================
cmp_thr = pd.DataFrame({
    **{f"{nm} @0.5": {k: results[nm][k] for k in ["Precision", "Recall", "F1", "MCC"]} for nm in REQ},
    **{f"{nm} @tuned": {k: tuned_res[nm][k] for k in ["Precision", "Recall", "F1", "MCC"]} for nm in REQ}}).T
display(cmp_thr.round(3))
fig, ax = plt.subplots(figsize=(10, 4)); x = np.arange(len(REQ)); w = .35
b1 = ax.bar(x - w/2, [results[n]["F1"] for n in REQ], w, label="default 0.5", color="#BBBBBB")
b2 = ax.bar(x + w/2, [tuned_res[n]["F1"] for n in REQ], w, label="tuned threshold", color="#55A868")
ax.bar_label(b1, fmt="%.2f"); ax.bar_label(b2, fmt="%.2f"); ax.set_xticks(x); ax.set_xticklabels(REQ); ax.set_ylim(0, 1.05)
ax.set_title("F1 on the test set: default vs. validation-tuned threshold"); ax.legend(); plt.tight_layout(); savefig("11_threshold_f1"); plt.show()

# ====================================================================================================
# Notebook cell 67  |  section: 🚀 Bonus C · Cost-Sensitive Evaluation (dollars, not percentages)
# ====================================================================================================
amt_train, amt_test = X_train["Amount"].values, X_test["Amount"].values
ytr, yte = y_train.values, y_test.values

def total_cost(y, pred, amt, review=REVIEW_COST):
    missed = ((y == 1) & (pred == 0)); false_alarm = ((y == 0) & (pred == 1))
    return amt[missed].sum() + review * false_alarm.sum(), amt[missed].sum(), review * false_alarm.sum()

grid = np.linspace(0.005, 0.995, 199)
def cost_curve(y, s, amt):
    return np.array([total_cost(y, (s >= t).astype(int), amt)[0] for t in grid])

cost_thr = {nm: float(grid[np.argmin(cost_curve(ytr, oof_scores[nm], amt_train))]) for nm in REQ}
mdls = {M_ORIG: baseline, M_SMOTE: smote_lr, M_RF: rf}
rows = [{"Strategy": "Flag nothing (no model)", "Total cost $": total_cost(yte, np.zeros_like(yte), amt_test)[0],
         "Missed-fraud $": total_cost(yte, np.zeros_like(yte), amt_test)[1], "Review $": 0.0, "Threshold": np.nan},
        {"Strategy": "Flag everything", "Total cost $": total_cost(yte, np.ones_like(yte), amt_test)[0],
         "Missed-fraud $": 0.0, "Review $": total_cost(yte, np.ones_like(yte), amt_test)[2], "Threshold": 0.0}]
for nm in REQ:
    s = proba_store[nm]
    for label, thr in [("@0.5", .5), ("@F1-tuned", tuned_thr[nm]), ("@cost-tuned", cost_thr[nm])]:
        c, mf, rv = total_cost(yte, (s >= thr).astype(int), amt_test)
        rows.append({"Strategy": f"{nm} {label}", "Total cost $": c, "Missed-fraud $": mf, "Review $": rv, "Threshold": thr})
cost_tab = pd.DataFrame(rows).set_index("Strategy")
show = cost_tab.copy()
for col in ["Total cost $", "Missed-fraud $", "Review $"]:
    show[col] = show[col].map("{:,.0f}".format)
show["Threshold"] = show["Threshold"].map(lambda v: "–" if pd.isna(v) else f"{v:.4f}")
display(show)

fig, ax = plt.subplots(figsize=(11, 4.2))
for nm in REQ:
    ax.plot(grid, cost_curve(ytr, oof_scores[nm], amt_train), color=MODEL_COLORS[nm], lw=2, label=nm)
    ax.scatter(cost_thr[nm], cost_curve(ytr, oof_scores[nm], amt_train).min(), color=MODEL_COLORS[nm], edgecolor="k", s=70, zorder=5)
ax.set_xlabel("decision threshold"); ax.set_ylabel("total cost on training OOF ($)"); ax.set_title(f"Cost vs threshold (review cost = ${REVIEW_COST:.0f}/alert; dots = minima)")
ax.legend(); plt.tight_layout(); savefig("12_cost_curves"); plt.show()

# ====================================================================================================
# Notebook cell 71  |  section: 🚀 Bonus D · Probability Calibration
# ====================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
rows = []
for nm in REQ:
    s = proba_store[nm]
    frac, mean_pred = calibration_curve(y_test, s, n_bins=10, strategy="uniform")
    axes[0].plot(mean_pred, frac, "o-", color=MODEL_COLORS[nm], label=nm)
    axes[1].hist(s, bins=40, alpha=.55, color=MODEL_COLORS[nm], label=nm)
    rows.append({"Model": nm, "Brier score": brier_score_loss(y_test, s), "Mean predicted P(fraud)": s.mean(), "True fraud rate": y_test.mean()})
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect"); axes[0].set(xlabel="mean predicted probability", ylabel="observed fraud fraction", title="Reliability diagram")
axes[0].legend(fontsize=8)
axes[1].set_yscale("log"); axes[1].set(xlabel="predicted P(fraud)", ylabel="count (log)", title="Distribution of predicted probabilities"); axes[1].legend(fontsize=8)
plt.tight_layout(); savefig("13_calibration"); plt.show()
display(pd.DataFrame(rows).set_index("Model").round(5))

# ====================================================================================================
# Notebook cell 73  |  section: 🚀 Bonus E · What is the Random Forest actually using?
# ====================================================================================================
rf_clf, rf_prep = rf.named_steps["clf"], rf.named_steps["prep"]
imp = pd.Series(rf_clf.feature_importances_, index=rf_prep.get_feature_names_out()).sort_values(ascending=False)

# stratified evaluation subsample: ALL test frauds + 15k legit rows (keeps permutation tests fast)
rng = np.random.default_rng(SEED)
idx_f = np.where(y_test.values == 1)[0]; idx_l = rng.choice(np.where(y_test.values == 0)[0], 15000, replace=False)
sub = np.concatenate([idx_f, idx_l])
pi = permutation_importance(rf, X_test.iloc[sub], y_test.iloc[sub], scoring="average_precision", n_repeats=3, random_state=SEED, n_jobs=1)
pimp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)
pstd = pd.Series(pi.importances_std, index=X_test.columns)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp.head(12).iloc[::-1].plot.barh(ax=axes[0], color="#55A868"); axes[0].set_title("Impurity importance (top 12)")
top = pimp.head(12).iloc[::-1]
axes[1].barh(top.index, top.values, xerr=pstd[top.index].values, color="#8172B3"); axes[1].set_title("Permutation importance – ΔAUPRC when shuffled")
plt.tight_layout(); savefig("14_feature_importance"); plt.show()
display(pd.DataFrame({"impurity rank": imp.rank(ascending=False).reindex(pimp.index).astype(int), "perm. ΔAUPRC": pimp}).head(10).round(4))

# ====================================================================================================
# Notebook cell 75  |  section: 🚀 Bonus F · Error Analysis – which frauds slip through?
# ====================================================================================================
te = X_test.copy(); te["y"] = y_test.values; te["p_RF"] = proba_store[M_RF]; te["pred"] = pred_store[M_RF]
fraud_te = te[te.y == 1]
missed, caught = fraud_te[fraud_te.pred == 0], fraud_te[fraud_te.pred == 1]

print(f"Frauds in test: {len(fraud_te)} | caught: {len(caught)} | missed: {len(missed)}")
print(f"Fraud $ in test: {fraud_te.Amount.sum():,.0f} | missed $: {missed.Amount.sum():,.0f} ({missed.Amount.sum()/fraud_te.Amount.sum():.1%}) | "
      f"median amount caught ${caught.Amount.median():.2f} vs missed ${missed.Amount.median():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
axes[0].hist(fraud_te.p_RF, bins=20, color=C_FRAUD); axes[0].axvline(.5, ls="--", c="k"); axes[0].set_title("RF fraud-probability for TRUE frauds")
axes[0].set_xlabel("P(fraud)"); axes[0].set_ylabel("# frauds")
axes[1].scatter(caught.Amount, caught.p_RF, c="#55A868", label="caught", s=30); axes[1].scatter(missed.Amount, missed.p_RF, c=C_FRAUD, label="missed", s=40, marker="X")
axes[1].set_xscale("symlog"); axes[1].axhline(.5, ls="--", c="k"); axes[1].set_xlabel("Amount ($, symlog)"); axes[1].set_ylabel("RF P(fraud)")
axes[1].set_title("Caught vs missed frauds"); axes[1].legend()
plt.tight_layout(); savefig("15_error_analysis"); plt.show()
display(missed[["Amount", "Hour", "p_RF"] + list(ks.index[:4])].sort_values("p_RF", ascending=False).round(3).head(10))

# ====================================================================================================
# Notebook cell 78  |  section: 🚀 Bonus G · Optional: light hyper-parameter tuning of the Random Forest
# ====================================================================================================

from sklearn.model_selection import RandomizedSearchCV

TUNE_ITER = 4 if FAST_MODE else 8
param_dist = {
    "clf__n_estimators":     [100],
    "clf__max_depth":        [None, 20, 30],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_features":     ["sqrt", 0.3],
    "clf__class_weight":     [None, "balanced_subsample"],
    "clf__max_samples":      [0.3, 0.5],
}
search = RandomizedSearchCV(
    ImbPipeline([("prep", make_prep()), ("clf", RandomForestClassifier(n_jobs=-1, random_state=SEED))]),
    param_distributions=param_dist, n_iter=TUNE_ITER, scoring="average_precision",
    cv=StratifiedKFold(3, shuffle=True, random_state=SEED), refit=True, random_state=SEED, n_jobs=1, verbose=1)

t0 = time.perf_counter()
search.fit(X_train, y_train)                      # training data only
print(f"Search finished in {(time.perf_counter() - t0) / 60:.1f} min")
print("Best settings :", {k.replace("clf__", ""): v for k, v in search.best_params_.items()})
print(f"Best CV AUPRC : {search.best_score_:.4f}")

cvr = (pd.DataFrame(search.cv_results_)
         .sort_values("rank_test_score")
         [["mean_test_score", "std_test_score", "param_clf__max_depth", "param_clf__min_samples_leaf",
           "param_clf__max_features", "param_clf__class_weight", "param_clf__max_samples"]]
         .rename(columns=lambda c: c.replace("param_clf__", "")))
display(cvr.round(4).reset_index(drop=True))

# ====================================================================================================
# Notebook cell 79  |  section: 🚀 Bonus G · Optional: light hyper-parameter tuning of the Random Forest
# ====================================================================================================

M_RF_T = "Random Forest (tuned)"
evaluate(M_RF_T, search.best_estimator_, X_test, y_test)          # the test set is used once, for the winner only

cmp_tune = pd.DataFrame({M_RF: results[M_RF], M_RF_T: results[M_RF_T]}).T[["Accuracy", "Precision", "Recall", "F1", "AUPRC"]]
cmp_tune["FP"] = [conf_mats[k].ravel()[1] for k in cmp_tune.index]
cmp_tune["FN"] = [conf_mats[k].ravel()[2] for k in cmp_tune.index]
display(cmp_tune.round(4))

# Is any difference larger than test-set noise?  Paired bootstrap on the same resampled rows.
bt = boot_prf(y_test, {"default": pred_store[M_RF], "tuned": pred_store[M_RF_T]})
for j, mname in enumerate(["Precision", "Recall", "F1"]):
    d = bt["tuned"][:, j] - bt["default"][:, j]
    print(f"{mname:9s}: tuned − default = {d.mean():+.3f}   95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

# ====================================================================================================
# Notebook cell 80  |  section: 🚀 Bonus G · Optional: light hyper-parameter tuning of the Random Forest
# ====================================================================================================

# My Bonus G commentary is generated from this run's own numbers, so the text can never disagree with the tables above.
best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
best["class_weight"] = best["class_weight"] or "none"
d = bt["tuned"][:, 2] - bt["default"][:, 2]                       # paired bootstrap difference in F1 (tuned - default)
lo, hi, mean_d = np.percentile(d, 2.5), np.percentile(d, 97.5), d.mean()
if lo <= 0 <= hi:
    verdict = "which includes zero, so I see **no evidence that tuning changed the F1**; the default forest was already about as good as this small search could make it."
elif mean_d > 0:
    verdict = "which excludes zero, so tuning gave a **small but real F1 gain** on this test set (still based on only 123 frauds)."
else:
    verdict = "which excludes zero, so the tuned forest was actually **worse** than the default one on this test set."
r0, r1 = results[M_RF], results[M_RF_T]
fp0, fn0 = conf_mats[M_RF].ravel()[[1, 2]]; fp1, fn1 = conf_mats[M_RF_T].ravel()[[1, 2]]
display(Markdown(f"""
**What I found in Bonus G.** The search picked a forest with `min_samples_leaf = {best['min_samples_leaf']}`, `max_features = {best['max_features']}`, each tree trained on {best['max_samples']:.0%} of the rows, `max_depth = {best['max_depth']}` and class weighting: **{best['class_weight']}**. Its cross-validated AUPRC was {search.best_score_:.3f} ± {cvr['std_test_score'].iloc[0]:.3f}.

On the test set the tuned forest scored Precision {r1['Precision']:.3f}, Recall {r1['Recall']:.3f}, F1 {r1['F1']:.3f} and AUPRC {r1['AUPRC']:.3f}, against {r0['Precision']:.3f}, {r0['Recall']:.3f}, {r0['F1']:.3f} and {r0['AUPRC']:.3f} for the default forest from Part 4 ({fp1} vs {fp0} false alarms, {fn1} vs {fn0} missed frauds). The paired bootstrap gives an F1 difference of {mean_d:+.3f} with a 95 % interval of {lo:+.3f} to {hi:+.3f}, {verdict}

For the required Part 4 and the comparison in Part 5 I keep the plain Random Forest, because the assignment asks for one ensemble trained on the original data; Bonus G is only an extra check. I searched just {TUNE_ITER} candidates, so I cannot rule out that a larger search would behave differently, and with only about 370 training frauds any gain would be hard to separate from noise.
"""))

# ====================================================================================================
# Notebook cell 82  |  section: 🏁 Final Leaderboard & Conclusions
# ====================================================================================================
lb = pd.DataFrame(results).T[["Accuracy", "Precision", "Recall", "F1", "MCC", "ROC-AUC", "AUPRC"]]
lb["FP"] = [conf_mats[k].ravel()[1] for k in lb.index]; lb["FN"] = [conf_mats[k].ravel()[2] for k in lb.index]
lb = lb.sort_values("AUPRC", ascending=False)
lb.round(4).to_csv("leaderboard_all_models.csv")
display(Markdown("**Every model evaluated in this notebook, ranked by AUPRC (test set)**"))
display(lb.round(4))

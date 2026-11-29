"""Build the brief PDF report (HW4) from the notebook's real outputs.  usage: python make_report.py <outputs_dir> <executed.ipynb> <out.pdf>"""
import sys, re, json
from pathlib import Path
import pandas as pd, nbformat
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

OUT, NB, PDF = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib, os
_fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(_fd, "DejaVuSans.ttf"))); pdfmetrics.registerFont(TTFont("DV-B", os.path.join(_fd, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", os.path.join(_fd, "DejaVuSans-Oblique.ttf"))); pdfmetrics.registerFont(TTFont("DV-BI", os.path.join(_fd, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="DV-B", fontSize=15, spaceAfter=4, textColor=colors.HexColor("#1f3a4d"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], keepWithNext=1, fontName="DV-B", fontSize=11.5, spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#1f3a4d"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontName="DV", fontSize=8.0, leading=10.6)
BK = ParagraphStyle("BK", parent=B, keepWithNext=1)
SM = ParagraphStyle("SM", parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor("#444444"))
MONO = ParagraphStyle("M", parent=B, fontName="Courier", fontSize=8, leading=10)
def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [P("&bull; " + t) for t in items]

def table(df, col_w=None, font=7.6, hl_row=None):
    data = [list(df.columns)] + df.values.tolist()
    t = Table(data, colWidths=col_w, repeatRows=1)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "DV"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a4d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f6")]), ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#b8c4cc")),
          ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if hl_row is not None: st += [("BACKGROUND", (0, hl_row + 1), (-1, hl_row + 1), colors.HexColor("#fff2c7"))]
    t.setStyle(TableStyle(st)); return t

def fig(name, width=7.0):
    p = OUT / "figures" / name
    if not p.exists(): return P(f"[figure {name} missing]", SM)
    from PIL import Image as PI
    w, h = PI.open(p).size
    return Image(str(p), width=width * inch, height=width * inch * h / w)

# ---------------- data ----------------
base = pd.read_csv(OUT / "baseline_validation.csv", index_col=0)
cmp_ = pd.read_csv(OUT / "baseline_vs_tuned_validation.csv", index_col=0)
tv = pd.read_csv(OUT / "tuned_validation_at_best_f1.csv", index_col=0)
test = pd.read_csv(OUT / "test_results.csv", index_col=0)
imb = pd.read_csv(OUT / "imbalance_study.csv")
rs = pd.read_csv(OUT / "resampling_on_tuned.csv")
bp = pd.read_csv(OUT / "best_hyperparameters.csv", index_col=0)
summ = (OUT / "analysis_summary.md").read_text(encoding="utf-8")
split = json.loads((OUT / "split_encounter_ids.json").read_text())
n_split = {k: len(v) for k, v in split.items()}
final = re.search(r"\*\*Primary model: ([^*]+)\.\*\*", summ).group(1).strip()
tp = re.search(r"\*\*([0-9.]+)\*\* on the untouched test set", summ)
nb = nbformat.read(NB, as_version=4)
worked = ""
for c in nb.cells:
    if c.cell_type == "code":
        for o in c.get("outputs", []):
            txt = o.get("text", "") if o.get("output_type") == "stream" else ""
            if "Confusion matrix:" in txt: worked = txt
fr = test.loc[f"{final} [tuned]"]; fb = test.loc[f"{final} [baseline]"]

story = []
story += [P("Homework 4 &mdash; Model Selection and Hyperparameter Tuning", H1),
          P("<b>Manidip Debnath</b> &middot; Oakland University, School of Engineering and Computer Science &middot; CSI 5170/4170 Machine Learning, Fall 2026"),
          P("Dataset: <i>Diabetes 130-US Hospitals for Years 1999&ndash;2008</i> (UCI ML Repository, ID 296). Task: predict readmission within 30 days. Code: <font face='Courier'>HW4_Manidip_Debnath_executed.ipynb</font> (all numbers below are copied from its outputs).", SM), Spacer(1, 6)]

story += [P("Summary", H2)] + bullets([
    f"Eight models were compared (logistic regression, decision tree, random forest, extra trees, HistGradientBoosting, XGBoost, LightGBM, MLP) plus a soft-vote ensemble. Each was trained with default hyperparameters, then tuned with GridSearchCV or RandomizedSearchCV using 3-fold patient-grouped, stratified cross-validation.",
    f"Selected model: <b>{final}</b>. Test set (evaluated once): PR-AUC <b>{fr.pr_auc:.3f}</b> (untuned: {fb.pr_auc:.3f}), ROC-AUC {fr.roc_auc:.3f}, recall {fr.recall:.2f}, precision {fr.precision:.2f}, F1 {fr.f1:.3f}, accuracy {fr.accuracy:.3f}.",
    "Readmission within 30 days is hard to predict from these fields: all models reach ROC-AUC about 0.65&ndash;0.68 and best F1 about 0.28. Tuning helped high-variance models (tree, bagging, MLP) clearly and boosting/logistic regression hardly at all.",
    "Accuracy is misleading here: 88.6 % of patients are not readmitted within 30 days, so a model that always predicts &ldquo;no&rdquo; has 88.6 % accuracy and recall 0. Models are therefore ranked by PR-AUC and compared on F1 / recall."])

story += [P("1. Data and preprocessing (Part 1)", H2),
          P(f"<b>Dataset choice.</b> 101,766 hospital encounters, 50 raw columns, a clinically meaningful binary target (11.2 % positives; 11.4 % after cleaning), a mix of numeric and categorical features, real missing data and a realistic cost trade-off (a missed high-risk patient is worse than an unnecessary follow-up call). "
            f"<b>Cleaning:</b> '?' parsed as missing; <i>weight</i> (97 % missing) dropped; <i>payer_code</i> and <i>medical_specialty</i> kept with an explicit &ldquo;Missing&rdquo; category; patients who died or went to hospice (cannot be readmitted) removed; invalid gender and duplicate encounters removed; near-constant medication columns dropped. "
            f"<b>Features:</b> ICD-9 diagnosis groups, age midpoint, prior visits, number of active / changed medications, lab and medication intensity per day. "
            f"<b>Pipeline (fitted on training data only):</b> winsorising at the 0.1 / 99.9 % training quantiles, median imputation with missing-indicators, Yeo&ndash;Johnson transform + standardisation for numbers, one-hot encoding with rare-category grouping. "
            f"<b>Split:</b> 60 / 20 / 20 train / validation / test, stratified and <b>grouped by patient</b> (the same patient appears in up to 40 encounters; a random row split would leak). Sizes: {n_split.get('train','?'):,} / {n_split.get('validation', n_split.get('val','?')):,} / {n_split.get('test','?'):,} encounters." if all(isinstance(v, int) for v in n_split.values()) else
            "<b>Split:</b> 60 / 20 / 20 train / validation / test, stratified and <b>grouped by patient</b>.")]
story += [P("<b>Class imbalance.</b> Resampling was studied twice: on default learners (notebook &sect;8) and on the three best <b>tuned</b> models (&sect;11b). Under-sampling and SMOTE (both to a 1:2 minority:majority ratio, applied to the training data only, inside an imblearn pipeline) were compared with class weights plus a validation-tuned threshold. "
            "The best attainable F1 differs by at most a few hundredths between strategies, so the main pipeline keeps class weights as a tunable hyperparameter; resampling results are reported as evidence.")]
rt = rs.pivot(index="model", columns="strategy", values="best_f1").round(3)
rt = rt[["class weights / threshold (as tuned)", "+ under-sampling 1:2", "+ SMOTE 1:2"]].reset_index()
rt.columns = ["model (best F1, validation)", "class weights + threshold", "+ under-sampling 1:2", "+ SMOTE 1:2"]
story += [table(rt, [2.2 * inch, 1.5 * inch, 1.4 * inch, 1.2 * inch], font=7.4), P("Class counts before/after resampling are in the notebook (&sect;11b); PR-AUC and fit times are in outputs/resampling_on_tuned.csv.", SM)]

bt = base[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "best_f1"]].round(3).reset_index()
bt.columns = ["model", "accuracy", "precision", "recall", "F1", "ROC-AUC", "PR-AUC", "best F1*"]
story += [P("2. Baseline models (Part 2A/2B)", H2), P("Default hyperparameters, trained on the training split, scored on the validation split at the default 0.5 threshold. Strengths / weaknesses are listed in notebook &sect;10.", BK)]
story += [KeepTogether([table(bt, [1.7 * inch] + [.72 * inch] * 7), P("*best F1 over all thresholds on validation. At 0.5 almost every model predicts &ldquo;not readmitted&rdquo; (high accuracy, near-zero recall), so the reference point for tuning is PR-AUC and best F1.", SM)])]
story += [P("<b>Strengths / weaknesses.</b> Logistic regression: fast, interpretable, well calibrated, but linear. Decision tree: interpretable but memorises the training data (worst baseline). Random forest / extra trees: robust to scale and noise, but large and over-fit with defaults. HistGradientBoosting / XGBoost / LightGBM: strongest on tabular data at low cost, many hyperparameters. MLP: flexible but slowest, sensitive to scaling, not better on tabular data.")]

story += [P("3. Hyperparameter tuning (Part 2C)", H2),
          P("<b>Search.</b> GridSearchCV for the two small spaces (logistic regression, decision tree), RandomizedSearchCV (Bergstra &amp; Bengio, 2012) for the six large ones. <b>Cross-validation:</b> 3-fold StratifiedGroupKFold grouped by patient on the whole training set; each best configuration is then refitted on the whole training set. <b>Selection metric:</b> PR-AUC (average precision); ROC-AUC and F1 are recorded. "
            "Full ranges are in notebook &sect;11 (table) and <font face='Courier'>outputs/search_spaces.csv</font>; examples: logistic regression C &isin; {0.001,&hellip;,10}, penalty &isin; {l1,l2}; random forest n_estimators 100&ndash;260, max_depth {6,&hellip;,30}, min_samples_leaf 1&ndash;40; XGBoost learning_rate log-uniform(0.02, 0.3), max_depth 3&ndash;8, subsample 0.6&ndash;1.0.")]
bpt = bp.copy(); bpt = bpt.apply(lambda c: c.dropna().astype(str).str.replace(r"\.0$", "", regex=True)).T
bpt["best hyperparameters"] = [", ".join(f"{k}={v}" for k, v in r.dropna().items()) for _, r in bpt.iterrows()]
bpt = bpt[["best hyperparameters"]].reset_index(); bpt.columns = ["model", "optimal hyperparameters found"]
bpt["optimal hyperparameters found"] = [P(x, SM) for x in bpt["optimal hyperparameters found"]]
t = table(bpt, [1.5 * inch, 5.6 * inch]); t.setStyle(TableStyle([("ALIGN", (1, 0), (-1, -1), "LEFT")])); story += [t, Spacer(1, 6)]
ct = cmp_[["baseline PR-AUC", "tuned PR-AUC", "Δ PR-AUC", "baseline best-F1", "tuned best-F1", "Δ best-F1", "search s"]].copy()
ct["search s"] = ct["search s"].round(0).astype(int); ct = ct.round(3).reset_index()
ct.columns = ["model", "base PR-AUC", "tuned PR-AUC", "&Delta; PR-AUC".replace("&Delta;", "Δ"), "base F1", "tuned F1", "Δ F1", "search s"]
story += [P("<b>Improvement from tuning (validation set).</b>", BK), table(ct, [1.6 * inch] + [.78 * inch] * 7)]
story += [Spacer(1, 4), fig("12b_top_configurations.png", 5.4), P("Figure A. CV PR-AUC of the eight best configurations per model (bars: mean &plusmn; std over folds): many configurations are statistically tied, so extra search brings little.", SM)]

story += [P("4. Metrics and calculations (Part 3)", H2),
          P("For a decision threshold t, predictions are positive when P(readmit) &ge; t. With the confusion matrix (TP, FP, FN, TN): "
            "<b>accuracy</b> = (TP+TN)/(TP+TN+FP+FN); <b>precision</b> = TP/(TP+FP); <b>recall</b> = TP/(TP+FN); <b>F1</b> = 2&middot;precision&middot;recall/(precision+recall). "
            "PR-AUC is the area under the precision-recall curve (random classifier = base rate &asymp; 0.114), ROC-AUC the area under the ROC curve (random = 0.5). The threshold for every model was chosen on <b>validation</b> data (maximum F1) and then frozen for the test set.")]
if worked: story += [P("<b>Worked example</b> (best tuned model, validation data; computed by hand in the notebook and checked against scikit-learn):"), Paragraph(worked.strip().replace("\n", "<br/>").replace(" ", "&nbsp;"), MONO)]
tt = test[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].round(3).reset_index()
tt.columns = ["model (TEST set, evaluated once)", "thr.", "accuracy", "precision", "recall", "F1", "ROC-AUC", "PR-AUC"]
story += [Spacer(1, 4), KeepTogether([table(tt, [2.1 * inch, .5 * inch] + [.74 * inch] * 6, font=7.2, hl_row=list(test.index).index(f"{final} [tuned]")), P("Highlighted row: the selected model. The decision-tree baseline has threshold 0 (it outputs only 0/1 probabilities), hence recall 1.0 and precision equal to the base rate.", SM)])]
story += [Spacer(1, 4),
          fig("13_baseline_vs_tuned_bars.png", 4.6), P("Figure B. Accuracy, precision, recall and F1: default vs tuned hyperparameters for every model (validation set, each model at its own best-F1 threshold).", SM)]

story += [fig("17_accuracy_vs_cost.png", 3.4),
          P("Figure C. Accuracy-versus-computational-cost trade-off (fit and search seconds on 2 CPU cores).", SM)]

story += [P("5. Analysis and model selection (Part 4)", H2)]
def sect(key, n):
    m = re.search(rf"### {key}.*?(?=\n### |\Z)", summ, re.S)
    if not m: return []
    ls = [l[2:].strip() for l in m.group(0).splitlines() if re.match(r"^(\* |\d\. )", l)][:n]
    return [P("&bull; " + re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"^\d\. ", "", l))).replace("Δ", "&Delta;").replace("≈", "&asymp;").replace("≥", "&ge;").replace("×", "&times;")) for l in ls]
def cv_line():
    cv = pd.read_csv(OUT / "cv_default_vs_tuned.csv", index_col=0)
    n = int(cv["searched beats default"].sum()); lg = cv.loc["LightGBM"]
    return [P(f"&bull; <b>CV evidence (notebook &sect;11a):</b> on the search criterion (3-fold patient-grouped CV, whole training set) the best searched configuration beat the library defaults for <b>{n} of {len(cv)}</b> models (mean gain {cv['gain'].mean():+.4f} PR-AUC; chosen LightGBM {lg['gain']:+.4f}, {lg['gain (%)']:+.1f} %). Best-of-N CV scores are optimistic, so the held-out validation/test comparison above is the unbiased one.")]
story += [P("<b>Impact of tuning.</b>", BK)] + sect(r"14\.1", 4) + cv_line() + [Spacer(1, 3), P("<b>Accuracy versus computational cost.</b>", BK)] + sect(r"14\.2", 3) + [Spacer(1, 3), P("<b>Model recommendation &mdash; quantitative and qualitative justification.</b>", BK)] + sect(r"14\.3", 6)
story += [Spacer(1, 3), P("<b>Limitations.</b> 1999&ndash;2008 data from 130 US hospitals (external validity unknown); the 5:1 false-negative cost is an assumption; each large search space was sampled with only 20&ndash;80 random draws; race / gender / age subgroup results (notebook &sect;13) are a check for large gaps, not a fairness certification; bootstrap intervals cover test-set sampling noise only.")]
story += [Spacer(1, 4), P("<b>Integrity checks.</b> Patient-grouped split with leakage proofs, all preprocessing inside pipelines fitted on training data, test set touched once (verified by a static-analysis test), 99 automated tests including 100,000 random corrupted records.", SM)]

def foot(c, d):
    c.saveState(); c.setFont("DV", 7); c.setFillColor(colors.grey)
    c.drawString(.6 * inch, .4 * inch, "HW4 - Manidip Debnath - CSI 5170/4170 - Oakland University"); c.drawRightString(letter[0] - .6 * inch, .4 * inch, f"page {d.page}"); c.restoreState()
SimpleDocTemplate(PDF, pagesize=letter, leftMargin=.6 * inch, rightMargin=.6 * inch, topMargin=.55 * inch, bottomMargin=.65 * inch,
                  title="HW4 report - Manidip Debnath", author="Manidip Debnath").build(story, onFirstPage=foot, onLaterPages=foot)
print("wrote", PDF)

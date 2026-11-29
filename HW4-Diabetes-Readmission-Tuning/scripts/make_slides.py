"""Build the slide deck (16:9) from the executed run's outputs. Usage: python scripts/make_slides.py [out.pptx]"""
import sys, pathlib
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; FIG = OUT / "figures"; AST = ROOT / "assets"
dest = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "slides" / "HW4_Readmission_Tuning_Oakland.pptx"

BLACK, GOLD, CREAM, INK, GREY = RGBColor(0, 0, 0), RGBColor(0xC4, 0xA3, 0x5A), RGBColor(0xFB, 0xF6, 0xEA), RGBColor(0x22, 0x22, 0x22), RGBColor(0x6B, 0x6B, 0x6B)
WHITE = RGBColor(255, 255, 255)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
state = {"n": 0}

def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = fill
    if line is None: r.line.fill.background()
    else: r.line.color.rgb = line; r.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: r.adjustments[0] = min(0.5, 0.12 / min(w, h))
    r.shadow.inherit = False
    return r

def text(s, x, y, w, h, t, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font="Georgia"):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor; tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = t if isinstance(t, list) else [t]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font
    return tb

def bullets(s, x, y, w, h, items, size=17, color=INK, gap=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        head, _, rest = it.partition("||")
        r0 = p.add_run(); r0.text = "▪ "; r0.font.size = Pt(size); r0.font.color.rgb = GOLD; r0.font.name = "Georgia"
        if rest:
            r1 = p.add_run(); r1.text = head; r1.font.bold = True; r1.font.size = Pt(size); r1.font.color.rgb = color; r1.font.name = "Georgia"
            r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(size); r2.font.color.rgb = color; r2.font.name = "Georgia"
        else:
            r1 = p.add_run(); r1.text = head; r1.font.size = Pt(size); r1.font.color.rgb = color; r1.font.name = "Georgia"
    return tb

def image(s, path, x, y, w, h):
    iw, ih = Image.open(path).size; r = min(w / iw, h / ih); pw, ph = iw * r, ih * r
    return s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))

def slide(title, notes=""):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    rect(s, 0, 0, W, 1.0, BLACK); rect(s, 0, 1.0, W, 0.06, GOLD)
    text(s, 0.55, 0.17, 10.8, 0.7, title, 28, True, WHITE, anchor=MSO_ANCHOR.MIDDLE)
    s.shapes.add_picture(str(AST / "ou_monogram_gold.png"), Inches(12.15), Inches(0.14), height=Inches(0.72))
    rect(s, 0, 7.18, W, 0.32, CREAM)
    text(s, 0.55, 7.18, 9, 0.32, "Oakland University · CSI 5170/4170 Machine Learning · Fall 2026 · later extension of HW4, not the graded submission · not an official OU publication", 10, False, GREY, anchor=MSO_ANCHOR.MIDDLE, font="Calibri")
    text(s, 12.0, 7.18, 0.8, 0.32, str(state["n"]), 11, True, GREY, PP_ALIGN.RIGHT, MSO_ANCHOR.MIDDLE, "Calibri")
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

def stat(s, x, y, w, big, small):
    rect(s, x, y, w, 1.45, CREAM, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, y + 0.12, w, 0.7, big, 30, True, BLACK, PP_ALIGN.CENTER)
    text(s, x + 0.1, y + 0.82, w - 0.2, 0.6, small, 12.5, False, GREY, PP_ALIGN.CENTER, font="Calibri")

# data pulled from the run so slides never drift from the outputs
v = pd.read_csv(OUT / "baseline_vs_tuned_validation.csv").set_index("model")
t = pd.read_csv(OUT / "test_results.csv").set_index("model")
n = pd.read_csv(OUT / "nested_cv_tuning_gain.csv")
nest_gain = n.gain.mean(); nest_sd = n.gain.std(ddof=1)

# 1 ── title
s = prs.slides.add_slide(BLANK); state["n"] += 1
rect(s, 0, 0, W, H, BLACK)
s.shapes.add_picture(str(AST / "ou_wordmark_gold_on_black.png"), Inches(0.6), Inches(0.4), height=Inches(2.3))
text(s, 0.7, 2.9, 12, 0.5, "AN OAKLAND UNIVERSITY PROJECT", 16, True, GOLD, font="Calibri")
text(s, 0.7, 3.4, 12.2, 1.6, ["Predicting 30-Day Hospital Readmission:", "Model Selection & Hyperparameter Tuning"], 32, True, WHITE)
rect(s, 0.75, 5.2, 1.6, 0.06, GOLD)
rect(s, 7.3, 0.7, 5.4, 1.2, GOLD, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.35, 0.7, 5.3, 1.2, ["LATER EXTENSION", "Not the submitted Homework 4"], 20, True, BLACK, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, "Calibri")
text(s, 0.7, 5.45, 12, 0.5, "Does tuning really help — and for whom?", 22, False, WHITE)
text(s, 0.7, 6.3, 12, 0.8, ["Manidip Debnath · CSI 5170/4170 Machine Learning · Fall 2026 · Homework 4", "School of Engineering and Computer Science, Oakland University"], 14, False, GOLD, font="Calibri")
s.notes_slide.notes_text_frame.text = "Course project for CSI 5170/4170. Not an official OU publication. Models are for education, not clinical use."

# submitted vs extension
s = slide("Submitted version and this extension differ", "The graded files are in submission/. Everything in this deck is the later extension.")
tbl = s.shapes.add_table(4, 3, Inches(0.7), Inches(1.5), Inches(11.9), Inches(2.4)).table
for i, row in enumerate([["", "Submitted", "This extension"],
                         ["Selected model", "HistGradientBoosting", "XGBoost"],
                         ["Test PR-AUC (95% CI)", "0.228 (0.209 to 0.250)", "0.231 (0.214 to 0.253)"],
                         ["Gain from tuning the selected model", "+0.002 (-0.003 to +0.007)", "+0.026 (+0.018 to +0.036)"]]):
    for j, value in enumerate(row):
        c = tbl.cell(i, j); c.text = value; c.fill.solid(); c.fill.fore_color.rgb = BLACK if i == 0 else CREAM
        f = c.text_frame.paragraphs[0].font; f.size = Pt(18); f.bold = i == 0; f.color.rgb = GOLD if i == 0 else INK
bullets(s, 0.7, 4.4, 12, 2.6, ["Not like-for-like||  the two select different models, so the two tuning gains measure different things",
                               "Same test set||  both use the same split and seed; the submission had already scored these 19,867 encounters",
                               "So||  the extension's test results are a second look, not an untouched evaluation"], 18)

# 2 ── question
s = slide("The question", "Readmission within 30 days is a standard quality indicator. Published models reach AUC 0.6-0.7, so the signal is weak and tuning claims need careful evaluation.")
text(s, 0.7, 1.4, 12, 1.1, "When the signal is weak and the classes are imbalanced, how much of a model's improvement comes from hyperparameter tuning — and how much from the evaluation protocol around it?", 22, False, INK)
stat(s, 0.7, 3.0, 2.9, "99,340", "usable hospital encounters (UCI #296)")
stat(s, 3.85, 3.0, 2.9, "11.4 %", "positive class: readmitted < 30 days")
stat(s, 7.0, 3.0, 2.9, "8 + 1", "models + a soft-vote ensemble")
stat(s, 10.15, 3.0, 2.5, "1×", "test scoring in this extension (second look, see slide 2)")
bullets(s, 0.7, 4.8, 12, 2.2, ["Why it matters||  accuracy is 88.6 % for \"always negative\", so PR-AUC is the metric", "Approach||  patient-grouped splits, leak-free pipelines, thresholds frozen on validation, nested CV", "Honest reporting||  gains, near-ties and limits are all stated"], 17)

# 3 ── data
s = slide("Data problems found — and what was done", "46 percent of encounters belong to repeat patients; a random row split would put the same patient in train and test.")
rows = [("Missingness", "weight 96.9 % missing → dropped; specialty 49 %, payer 40 %, race 2 % → explicit “Missing” level"),
        ("Impossible positives", "2,426 encounters ended in death / hospice → removed (cannot be readmitted)"),
        ("Near-constant columns", "15 medication columns > 99 % identical → 2 count features"),
        ("High cardinality", "~700 ICD-9 codes per diagnosis → 8 clinical groups"),
        ("Skew & outliers", "winsorise (0.1 / 99.9 pct) + Yeo–Johnson, fitted on training folds only"),
        ("Repeat patients", "46 % of encounters → split grouped by patient: no patient in two parts")]
for i, (a, b) in enumerate(rows):
    y = 1.4 + i * 0.93
    rect(s, 0.6, y, 3.0, 0.8, BLACK, shape=MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 0.65, y, 2.9, 0.8, a, 16, True, GOLD, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    rect(s, 3.75, y, 8.95, 0.8, CREAM, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 3.9, y, 8.7, 0.8, b, 15.5, False, INK, anchor=MSO_ANCHOR.MIDDLE, font="Calibri")

# 4 ── pipeline (native shapes)
s = slide("Pipeline", "Three stages: data, models and tuning, selection and evaluation. Within this extension the test set is scored once, at the end, with thresholds frozen on validation.")
cols = [("1  DATA", ["Raw data · UCI #296\n101,766 × 50", "Audit & clean\n→ 99,340 rows", "Patient-grouped split\n60 / 20 / 20", "Leak-free preprocessing\n159 features, fit on train folds"]),
        ("2  MODELS & TUNING", ["Imbalance study\nweights · under · SMOTE", "8 baselines (defaults)\nLR DT RF ET HistGB XGB LGBM MLP", "Tuning: grid / random\n3-fold grouped CV · PR-AUC\ndefaults = a candidate", "Resampling on tuned top-3"]),
        ("3  SELECTION & EVALUATION", ["Validation: thresholds\none-SE rule + ensemble", "Nested CV\n(chosen model)", "TEST — final step\nCI · importance · subgroups", "Deliverables\nnotebook · paper · slides"])]
for ci, (head, items) in enumerate(cols):
    x = 0.55 + ci * 4.2
    rect(s, x, 1.35, 3.9, 5.65, CREAM, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, 1.42, 3.9, 0.5, head, 16, True, BLACK, PP_ALIGN.CENTER)
    for j, it in enumerate(items):
        y = 2.0 + j * 1.25; dark = (ci == 2 and j == 2)
        b = rect(s, x + 0.2, y, 3.5, 1.0, BLACK if dark else WHITE, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, x + 0.2, y, 3.5, 1.0, it.split("\n"), 12.5, dark, WHITE if dark else INK, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, "Calibri")
        if j < 3: text(s, x + 1.75, y + 0.95, 0.4, 0.3, "▼", 11, False, GOLD, PP_ALIGN.CENTER, font="Calibri")
for ci in range(2): text(s, 0.55 + ci * 4.2 + 3.88, 3.9, 0.35, 0.5, "►", 18, True, GOLD, PP_ALIGN.CENTER, font="Calibri")

# 5 ── protocol
s = slide("Models and tuning protocol", "Defaults are scored as an extra candidate in every search so tuned never beats defaults just because defaults were not tried.")
mdl = [("Linear", "Logistic regression"), ("Tree", "Decision tree"), ("Bagging", "Random forest · Extra trees"), ("Boosting", "HistGB · XGBoost · LightGBM"), ("Neural", "MLP")]
for i, (a, b) in enumerate(mdl):
    x = 0.6 + i * 2.5; rect(s, x, 1.4, 2.3, 1.2, BLACK, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, 1.45, 2.3, 0.45, a, 16, True, GOLD, PP_ALIGN.CENTER); text(s, x + 0.05, 1.9, 2.2, 0.7, b, 13, False, WHITE, PP_ALIGN.CENTER, font="Calibri")
bullets(s, 0.7, 3.0, 12, 4.0, ["Search||  grid for LR (28) and DT (300); random for the rest: RF / ET 28, MLP 20, boosters 80 draws",
                                "Validation||  3-fold patient-grouped CV on the whole training set, refit on PR-AUC",
                                "Defaults||  scored as an extra candidate → “tuned” can never look better by omission",
                                "Thresholds||  chosen on the validation set (max-F1, or cost 5 : 1), then frozen",
                                "Selection||  one-standard-error rule: cheapest model within 1 SE (0.0093) of the best",
                                "Honesty checks||  patient-cluster bootstrap CIs · paired bootstrap for the tuning gain · nested CV"], 17)

# 6 ── defaults vs tuned
s = slide("Where tuning pays off (validation)", "High-variance learners gain most. LightGBM and HistGradientBoosting defaults are already near the ceiling.")
image(s, FIG / "slides" / "tuning_gain.png", 0.4, 1.2, 12.5, 4.05)
g = v["Δ PR-AUC"]
bullets(s, 0.7, 5.45, 6.0, 1.7, [f"Decision tree {g['Decision Tree']:+.3f}, MLP {g['MLP (neural net)']:+.3f}||  — largest gains", f"Extra trees {g['Extra Trees']:+.3f}, XGBoost {g['XGBoost']:+.3f}, random forest {g['Random Forest']:+.3f}"], 16)
bullets(s, 6.9, 5.45, 6.0, 1.7, ["7 of 8 models improved||  on validation", f"LightGBM {g['LightGBM']:+.4f}, HistGB {g['HistGradientBoosting']:+.4f}, LR {g['Logistic Regression']:+.4f}||  — defaults already near the ceiling"], 16)

# 7 ── search
s = slide("Search behaviour", "A random quarter of the decision-tree grid reached 99.1 percent of the exhaustive optimum at a quarter of the time.")
image(s, FIG / "slides" / "search_spread.png", 0.4, 1.15, 12.5, 4.2)
bullets(s, 0.7, 5.5, 6.0, 1.6, ["Most of the benefit arrives within ~12 configurations", "Total search time 79 min (2 CPU cores)"], 16)
bullets(s, 6.9, 5.5, 6.0, 1.6, ["Random 25 % of the DT grid: 75 configs, 290 s → 99.1 % of the grid optimum (1109 s)", "Only one optimum on a range edge (LR, C = 100) — no effect on PR-AUC"], 16)

# 8 ── imbalance
s = slide("Imbalance: weights, thresholds or resampling?", "Resampling lowered PR-AUC in all six cases on the tuned top three.")
image(s, FIG / "slides" / "resampling.png", 0.4, 1.2, 12.5, 4.1)
bullets(s, 0.7, 5.5, 6.0, 1.6, ["Default LR / HistGB: PR-AUC moves ≤ 0.01 with any strategy", "Tuned ET, XGB, LightGBM: resampling lowered PR-AUC in 6 of 6 cases"], 16)
bullets(s, 6.9, 5.5, 6.0, 1.6, ["Best-F1 differences ≤ 0.005; SMOTE makes fractional one-hot values", "→ class weights + a validation-chosen threshold"], 16)

# 9 ── selection
s = slide("Model selection: accuracy vs cost", "XGBoost and LightGBM are practically tied; the tie is broken by measured run time.")
image(s, FIG / "slides" / "accuracy_cost.png", 0.3, 1.3, 8.6, 5.6)
bullets(s, 9.1, 1.5, 3.9, 5.4, ["Best on validation||  soft-vote ensemble 0.2365 (3× the serving cost)", "Best single||  Extra Trees 0.2326", "One-SE band (0.0093)||  ET, XGBoost, LightGBM, HistGB", "Selected||  XGBoost — cheapest in the band (564 s search + fit)", "Honest note||  LightGBM (590 s) is a near-tie; either is sound", "Fallback||  logistic regression, 0.030 lower PR-AUC, interpretable"], 14.5)

# 10 ── test
s = slide("Test set results", "Validation and test PR-AUC differ by 0.001, so the selection did not overfit validation.")
image(s, FIG / "slides" / "test_pr_auc.png", 0.35, 1.15, 7.2, 3.75)
image(s, FIG / "slides" / "test_confusion.png", 7.7, 1.15, 5.3, 3.75)
cm = t.loc["XGBoost [tuned]"]
stat(s, 0.7, 5.0, 2.9, f"{cm.pr_auc:.3f}", "PR-AUC  (95 % CI 0.214–0.253; base 0.114)")
stat(s, 3.85, 5.0, 2.9, f"{cm.roc_auc:.3f}", "ROC-AUC")
stat(s, 7.0, 5.0, 2.9, f"{cm.precision:.2f} / {cm.recall:.2f}", f"precision / recall @ thr {cm.threshold:.3f}")
stat(s, 10.15, 5.0, 2.5, f"{cm.f1:.3f}", "F1")

# 11 ── did tuning help
s = slide("Did tuning help the chosen model?", "Test-set paired bootstrap and nested CV agree: the gain for XGBoost is real, about +0.026 to +0.027.")
stat(s, 0.7, 1.45, 3.7, "0.205 → 0.231", "XGBoost test PR-AUC, default → tuned")
stat(s, 4.65, 1.45, 3.7, "+0.026", "paired bootstrap, 95 % CI +0.018 … +0.036")
stat(s, 8.6, 1.45, 4.1, f"{nest_gain:+.3f}", f"nested CV (3 outer folds, SD {nest_sd:.3f}), positive in 3/3")
bullets(s, 0.7, 3.3, 12, 3.7, ["It is a poor default, not a higher ceiling||  tuned XGBoost (0.231) is only 0.005 above the best untuned model (HistGB 0.226)",
                                "Ensemble||  +0.004 over the chosen model (CI +0.001 … +0.007) — detectable but small for 3× the cost",
                                "Search score is optimistic||  best-of-N CV is biased; validation, test and nested CV are the unbiased view",
                                "Takeaway||  tuning lifts weak learners to a common ceiling; it does not raise the ceiling"], 17)

# 12 ── interpretation
s = slide("What drives predictions — and for whom", "A coarse screen for large gaps, not a fairness certification.")
image(s, FIG / "20_permutation_importance.png", 0.2, 1.3, 5.6, 5.6)
image(s, FIG / "slides" / "subgroups.png", 5.9, 1.15, 7.2, 4.1)
bullets(s, 6.1, 5.35, 6.9, 1.8, ["Top drivers||  discharge disposition (0.061), prior inpatient stays (0.038), payer code (0.010)", "Similar recall by gender and by Caucasian / African American", "ROC-AUC lower for age 80+ (0.62) than < 40 (0.74)", "“Race missing”: recall 0.11 (n = 463)"], 13.5, gap=2)

# 13 ── scope & limits
s = slide("Scope and limitations", "Everything out of scope is listed explicitly in docs/SCOPE.md.")
rect(s, 0.6, 1.4, 6.0, 5.5, CREAM, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 0.8, 1.5, 5.6, 0.5, "In scope", 20, True, BLACK)
bullets(s, 0.8, 2.1, 5.6, 4.7, ["One dataset, 1999–2008", "8 models, defaults and tuned", "Grouped CV, nested CV, one test run here", "Class-imbalance study", "Notebook, IEEE paper, slides"], 18)
rect(s, 6.9, 1.4, 5.85, 5.5, BLACK, GOLD, MSO_SHAPE.ROUNDED_RECTANGLE); text(s, 7.1, 1.5, 5.4, 0.5, "Limits", 20, True, GOLD)
bullets(s, 7.1, 2.1, 5.45, 4.7, ["Modest absolute performance (ROC-AUC 0.67)", "Old data, 130 US hospitals; no external or temporal validation", "5 : 1 cost ratio is an assumption", "One seed; XGBoost vs LightGBM is a near-tie", "Nested CV only for the chosen model", "Education only — not for clinical use"], 18, WHITE)

# 14 ── conclusion
s = slide("Conclusion and repository", "All numbers come from one executed run; the repository contains the notebook, outputs, paper, slides, tests and docs.")
bullets(s, 0.7, 1.4, 6.6, 5.6, ["Tuned models reach test PR-AUC ≈ 0.23 vs a 0.114 base rate", "Tuning clearly helps trees, bagging, MLP and XGBoost; barely LightGBM / HistGB", "For the chosen XGBoost the gain is solid: +0.026 test, +0.027 nested", "The best default is within 0.005 of the best tuned model", "Resampling adds nothing beyond class weights + threshold", "Next: calibration, SHAP, temporal validation, nested search for all models"], 18)
rect(s, 7.6, 1.4, 5.15, 5.5, BLACK, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.8, 1.5, 4.8, 0.5, "diabetes-readmission-hyperparameter-tuning", 18, True, GOLD, font="Consolas")
text(s, 7.8, 2.1, 4.8, 4.7, ["notebooks/  source + executed", "outputs/    tables, figures", "paper/      IEEE report", "slides/     this deck", "src/ scripts/ tests/", "docs/       map, scope, results", "assets/     banner, pipeline, logos"], 14, False, WHITE, font="Consolas")
dest.parent.mkdir(parents=True, exist_ok=True); prs.save(dest); print("saved", dest, state["n"], "slides")

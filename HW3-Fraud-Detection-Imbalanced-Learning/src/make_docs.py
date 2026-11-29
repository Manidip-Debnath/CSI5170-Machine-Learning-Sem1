"""Report, slides and README, with numbers read from results/."""
import pandas as pd
from style import ROOT, Deck, md_table, report

runs = pd.read_csv(ROOT / "results/all_runs.csv")
bud = pd.read_csv(ROOT / "results/alert_budgets.csv")
M = ["LogReg", "SMOTE + LogReg", "Random Forest"]
rnd = runs[runs.split == "random"]
tim = runs[runs.split == "time"].set_index("model")
mean, std = rnd.groupby("model").mean(numeric_only=True), rnd.groupby("model").std(numeric_only=True)

T_rep = [["Model", "Precision", "Recall", "F1", "AUPRC"]] + [
    [m] + [f"{mean.loc[m, k]:.3f} ± {std.loc[m, k]:.3f}" for k in ["precision", "recall", "f1", "auprc"]] for m in M]
T_time = [["Model", "Precision", "Recall", "F1", "AUPRC"]] + [
    [m] + [f"{tim.loc[m, k]:.3f}" for k in ["precision", "recall", "f1", "auprc"]] for m in M]
b100 = bud[bud.budget == 100].groupby(["model", "split"])[["recall", "precision"]].mean()
T_bud = [["Model", "Random: recall", "Random: precision", "Time: recall", "Time: precision"]] + [
    [m] + [f"{b100.loc[(m, s), k]:.3f}" for s in ["random", "time"] for k in ["recall", "precision"]] for m in M]
p = rnd.pivot(index="seed", columns="model", values="auprc")
rf_best = int((p.idxmax(axis=1) == "Random Forest").sum())
smote_up = int((p["SMOTE + LogReg"] > p["LogReg"]).sum())

m_t = tim
ap = mean["auprc"]
assert rf_best == len(p), "slide titles assume Random Forest wins every split"
method = ["Same features, scaler and model settings as the HW3 submission.",
          "Ten stratified 75/25 splits (seeds 42 and 0-8) and one time-ordered split with the latest 25% as test.",
          "SMOTE and scaling are fitted on training data only.",
          "The seed-42 run reproduces the submitted precision, recall, F1 and AUPRC for all three models."]
rep_b = [f"Random Forest had the highest AUPRC in {rf_best} of {len(p)} splits.",
         f"SMOTE raised Logistic Regression's AUPRC in only {smote_up} of {len(p)}."]
time_b = [f"{int(m_t.test_frauds.iloc[0])} frauds in the test period. This is a single split.",
          "Random Forest and Logistic Regression lose recall and F1 compared with the seed-42 split.",
          "SMOTE + Logistic Regression has a higher AUPRC than plain Logistic Regression here, unlike most random splits."]
budget_b = ["Only the highest-scored transactions are reviewed. Random-split values are means over ten splits."]
limits = ["The data covers about two days, so this is not a test of long-term drift.",
          "One time split, with no significance test.",
          "Random splits overlap, so their standard deviation is not a confidence interval.",
          "No retuning. Exact duplicate rows are kept, as in the submission."]
concl = ["Random Forest remains the strongest model across random splits.",
         "Its AUPRC margin over SMOTE + Logistic Regression is much smaller on the time split.",
         "SMOTE's value depends on the split and on whether alerts are ranked or thresholded at 0.5."]
r100 = b100.loc[("Random Forest", "random"), "recall"]
t_rf, t_sm = m_t.loc["Random Forest", "auprc"], m_t.loc["SMOTE + LogReg", "auprc"]

d = Deck()
d.title_slide("Extension of CSI 5170/4170 Homework 3  |  Manidip Debnath")
d.bullets("Do the fraud results hold up?",
          ["On later transactions?", "When the random split changes?", "When only a few alerts can be reviewed?"],
          [("284,807", "transactions"), ("492", "frauds"), ("0.173%", "fraud share")])
d.image("One pipeline, two kinds of split", ROOT / "assets/pipeline.png")
d.bullets("The submitted results reproduce", method)
d.chart("Random Forest: best AUPRC in all 10 splits", "repeated_splits.png", "Dots: 10 splits. Lines and labels: means")
d.table("SMOTE rarely improves ranking quality", T_rep, rep_b[1])
d.chart("Over time, the lead over SMOTE nearly vanishes", "time_vs_random.png", "One time-ordered split, no significance test")
d.table("Time-ordered split results", T_time, time_b[0])
d.chart("At 100 alerts, Random Forest catches most", "alert_100.png")
d.chart("From 200 alerts on, the models look alike", "alert_budget.png")
d.table("Top 100 alerts: recall and precision", T_bud, budget_b[0])
d.bullets("What these tests cannot show", limits)
d.bullets("Random Forest stays ahead, by less over time", concl,
          [(f"{r100:.0%}", "of frauds in the top 100 alerts, random splits"),
           (f"{t_rf:.3f} vs {t_sm:.3f}", "time-split AUPRC: Random Forest vs SMOTE + LR")])
d.save(ROOT / "docs/HW3_Extension_Slides.pptx")

SECTIONS = [
    ("Question", ["Do the HW3 conclusions hold when the test data comes later in time, when the split changes, and when only a few alerts can be reviewed?"], None, []),
    ("Method", method, None, []),
    ("Repeated splits (mean ± standard deviation)", rep_b, T_rep, ["repeated_splits.png"]),
    ("Time-ordered split", time_b, T_time, ["time_vs_random.png"]),
    ("Alert budget: top 100 transactions", budget_b, T_bud, ["alert_100.png", "alert_budget.png"]),
    ("Limitations", limits, None, []),
    ("Conclusion", concl, None, []),
]
report(ROOT / "docs/HW3_Extension_Report.pdf", "Stress-testing a credit-card fraud comparison",
       "Manidip Debnath, Oakland University, manidipdeb@oakland.edu<br/>CSI 5170/4170 HW3 extension (student coursework)", SECTIONS)

parts = []
for title, items, rows, figs in SECTIONS[2:]:
    part = f"## {title}\n" + "\n".join(f"- {i}" for i in items)
    if rows:
        part += "\n\n" + md_table(rows)
    part += "".join(f"\n\n![{title}](figures/{n})" for n in figs)
    parts.append(part)
old = (ROOT / "README.md").read_text()
start = old.index("## Results of the extension") if "## Results of the extension" in old else old.index("## Repeated splits")
tail = old[old.index("## Repository"):].split("## Limitations")[0].rstrip()
note = "AI assistance (Claude) was used to build the extension."
if note not in tail:
    tail += "\n\n" + note
(ROOT / "README.md").write_text(old[:start] + "\n\n".join(parts) + "\n\n" + tail + "\n")

"""Report, slides and README, with numbers read from results/."""
import json
import pandas as pd
from style import ROOT, Deck, md_table, report

res = ROOT / "results"
info = json.loads((res / "summary.json").read_text())
W = pd.read_csv(res / "word_removal.csv")
C = pd.read_csv(res / "calibration.csv")
N = pd.read_csv(res / "near_duplicate_splits.csv")
g = N.groupby("split")[["f1", "errors", "test_with_twin_in_train"]].mean()
f = lambda v: f"{v:.4f}"
w, c, base, cm, nd = W.set_index("removed"), C.set_index("method"), info["baseline"], info["confusion"], info["near_duplicates"]
T_w = [["Words removed", "Count", "F1", "Recall", "Errors"]] + [[r.removed, f"{r.n_words:,}", f(r.f1), f(r.recall), str(r.errors)] for r in W.itertuples()]
T_c = [["Method", "F1", "Brier", "Log loss", "ECE", "Errors"]] + [[r.method, f(r.f1), f(r.brier), f(r.log_loss), f(r.ece), str(r.errors)] for r in C.itertuples()]
T_n = [["Split (mean of 5 seeds)", "Test emails with a twin in train", "F1", "Errors"]] + [
    [k, f"{g.loc[k, 'test_with_twin_in_train']:.1%}", f(g.loc[k, "f1"]), f"{g.loc[k, 'errors']:.1f}"] for k in ["random", "grouped"]]

method = [f"Same cleaning and settings as the HW2 submission: 1-2 grams, 50,000 terms, alpha 0.01, {info['n']:,} emails, 80/20 split.",
          f"This run: {cm['fp']} false positives and {cm['fn']} false negatives. Submission: 30 and 43.",
          "The split is the same; many terms tie at the vocabulary cut-off, and the kept terms can differ between computers."]
words_b = ["Words were ranked on training data only.",
           f"Removing the top 500 raises errors from {base['errors']} to {w.loc['top 500 ham words', 'errors']}.",
           f"Removing 1,000 raises them to {w.loc['top 1000 ham words', 'errors']}."]
cal_b = ["Platt (sigmoid) and isotonic calibration, 5-fold on training data.",
         "Each calibrated model averages five fold models, so F1 and error changes are not due to calibration alone."]
dup_b = [f"MinHash plus an exact check (Jaccard 0.8 or higher) found {nd['groups_with_2plus']} groups covering {nd['emails_in_them']:,} emails.",
         "Keeping each group on one side of the split changed mean F1 very little."]
limits = ["All tests use Enron mail, so performance on other mailboxes is unknown.",
          "Word removal cannot remove every company-specific cue.",
          "MinHash is approximate; looser rewrites are missed.",
          "Settings were not retuned. Calibration and word removal use one split."]
concl = ["The score does not rest on a small set of company words.",
         "Near-duplicates did not materially inflate it.",
         "Isotonic calibration gave much better probabilities on this split.",
         "None of this establishes performance outside Enron."]

d = Deck()
d.title_slide("Extension of CSI 5170/4170 Homework 2  |  Manidip Debnath")
d.bullets("Does the spam filter's score hold up?",
          ["How much depends on company vocabulary?", "Can over-confident probabilities be repaired?", "Do near-duplicate emails inflate the score?"],
          [(f"{base['accuracy']:.1%}", "baseline accuracy"), (f"{info['n']:,}", "emails after cleaning"), (str(base["errors"]), "baseline test errors")])
d.image("One pipeline, three stress tests", ROOT / "assets/pipeline.png")
d.bullets("The baseline is reproduced closely", method)
d.chart(f"Baseline: {cm['fp']} ham flagged, {cm['fn']} spam missed", "confusion.png")
d.chart("What the filter relies on", "top_terms.png", "Terms with the largest class log-probability ratio in the baseline model")
d.chart("Removing 500 ham words barely matters", "word_removal.png")
d.table("Errors jump only at 1,000 removed words", T_w, "Words were ranked on training data only.")
d.chart("Isotonic calibration cuts probability error", "calibration_bars.png", "Calibrated models also average five fold models")
d.chart("Few emails sit in the noisy middle", "calibration.png")
d.table("Calibration results", T_c, cal_b[1])
d.chart("Near-duplicates barely change the score", "near_duplicates.png", "Grey lines: individual seeds")
d.table(f"{g.loc['random', 'test_with_twin_in_train']:.0%} of test emails had a near-copy", T_n, dup_b[0])
d.bullets("What these tests cannot show", limits)
d.bullets("The headline result holds within Enron", concl,
          [(f"{c.loc['uncalibrated', 'ece']:.4f} → {c.loc['isotonic', 'ece']:.4f}", "calibration error"),
           (f"{g.loc['random', 'f1']:.4f} → {g.loc['grouped', 'f1']:.4f}", "mean F1, random vs grouped")])
d.save(ROOT / "docs/HW2_Extension_Slides.pptx")

SECTIONS = [
    ("Question", ["How much does the Enron-Spam result depend on company vocabulary, can over-confident probabilities be repaired, and do near-duplicates inflate the score?"], None, []),
    ("Method and reproduction", method, None, ["confusion.png"]),
    ("What the filter relies on", ["Terms with the largest class log-probability ratio in the baseline model."], None, ["top_terms.png"]),
    ("Removing ham-indicative words", words_b, T_w, ["word_removal.png"]),
    ("Probability calibration", cal_b, T_c, ["calibration_bars.png", "calibration.png"]),
    ("Near-duplicate-aware split", dup_b, T_n, ["near_duplicates.png"]),
    ("Limitations", limits, None, []),
    ("Conclusion", concl, None, []),
]
report(ROOT / "docs/HW2_Extension_Report.pdf", "Stress-testing a Naive Bayes spam filter",
       "Manidip Debnath, Oakland University, manidipdeb@oakland.edu<br/>CSI 5170/4170 HW2 extension (student coursework)", SECTIONS)

parts = []
for title, items, rows, figs in SECTIONS[1:]:
    part = f"## {title}\n" + "\n".join(f"- {i}" for i in items)
    if rows:
        part += "\n\n" + md_table(rows)
    part += "".join(f"\n\n![{title}](figures/{p})" for p in figs)
    parts.append(part)
old = (ROOT / "README.md").read_text()
head, tail = old[:old.index("## Method and reproduction")], old[old.index("## Repository"):]
(ROOT / "README.md").write_text(head + "\n\n".join(parts) + "\n\n" + tail)

"""Slide-sized charts, redrawn from the saved run. Usage: python scripts/make_slide_figures.py"""
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT, DEST = ROOT / "outputs", ROOT / "outputs" / "figures" / "slides"
DEST.mkdir(parents=True, exist_ok=True)
BLACK, GOLD, GREY = "#111111", "#a8873a", "#b5b5b5"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 16, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(DEST / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def short(name):
    return name.replace("HistGradientBoosting", "HistGB").replace(" (neural net)", "").replace(" (avg of top 3)", " (top 3)")


def tuning_gain():
    d = pd.read_csv(OUT / "baseline_vs_tuned_validation.csv").sort_values("Δ PR-AUC")
    y = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    ax[0].barh(y + .2, d["baseline PR-AUC"], .4, color=GREY, label="default")
    ax[0].barh(y - .2, d["tuned PR-AUC"], .4, color=BLACK, label="tuned")
    ax[0].set(xlim=(.1, .25), title="Validation PR-AUC (axis starts at 0.10)", yticks=y, yticklabels=[short(m) for m in d.model])
    ax[0].legend(loc="lower center", bbox_to_anchor=(.5, -.3), ncol=2)
    bars = ax[1].barh(y, d["Δ PR-AUC"], color=GOLD)
    ax[1].bar_label(bars, fmt="%+.3f", padding=3, fontsize=14)
    ax[1].set(title="Gain from tuning", xlim=(-.002, .095))
    save(fig, "tuning_gain.png")


def resampling():
    d = pd.read_csv(OUT / "resampling_on_tuned.csv")
    models = list(d.model.unique())
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
    for a, col, title, lim in [(ax[0], "pr_auc", "PR-AUC", (.18, .245)), (ax[1], "best_f1", "Best F1", (.25, .30))]:
        for k, (strategy, color, label) in enumerate(zip(d.strategy.unique(), [BLACK, GOLD, GREY], ["class weights", "under-sampling", "SMOTE"])):
            v = [d[(d.model == m) & (d.strategy == strategy)][col].iloc[0] for m in models]
            a.bar(np.arange(len(models)) + (k - 1) * .27, v, .27, color=color, label=label)
        a.set(title=f"{title} (axis starts at {lim[0]:.2f})", ylim=lim, xticks=range(len(models)), xticklabels=models)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08))
    save(fig, "resampling.png")


def accuracy_cost():
    d = pd.read_csv(OUT / "tuned_validation.csv")
    d["seconds"] = d.fit_seconds.fillna(0) + d.search_seconds.fillna(0)
    d = d[d.model.str.contains("Ensemble|SMOTE|under") == False]
    # numbered points with a key beside the chart, so close points never share a label
    d = d.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    key = []
    for i, r in d.iterrows():
        color = GOLD if r.model == "XGBoost" else BLACK
        ax.scatter(r.seconds, r.pr_auc, s=420, color=color, alpha=.9, zorder=3)
        ax.text(r.seconds, r.pr_auc, str(i + 1), color="white", ha="center", va="center", fontsize=11, zorder=4, weight="bold")
        key.append(f"{i + 1}  {short(r.model)}  {r.pr_auc:.3f}, {r.seconds:.0f} s")
    ax.set(xscale="log", xlabel="Search + final fit time (seconds, log)", ylabel="Validation PR-AUC", xlim=(200, 1600), ylim=(.192, .238))
    ax.set_xticks([250, 500, 1000], ["250", "500", "1000"])
    ax.minorticks_off()
    ax.text(1.02, .5, "\n".join(key), transform=ax.transAxes, va="center", fontsize=14, linespacing=1.8)
    save(fig, "accuracy_cost.png")


def crop(source, name, left):
    im = Image.open(OUT / "figures" / source)
    im.crop((int(im.width * left), 0, im.width, im.height)).save(DEST / name)


def test_results():
    d = pd.read_csv(OUT / "test_results.csv")
    d = d[d.model.str.endswith("[tuned]")].sort_values("pr_auc")
    names = [short(m.replace(" [tuned]", "")) for m in d.model]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    bars = ax.barh(names, d.pr_auc, color=[GOLD if n == "XGBoost" else BLACK for n in names])
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=14)
    ax.set(title="Test PR-AUC, tuned models (axis starts at 0.15)", xlim=(.15, .25))
    save(fig, "test_pr_auc.png")


def subgroup_table():
    """The subgroup table exactly as printed by the executed notebook."""
    nb = json.loads((ROOT / "notebooks" / "HW4_Manidip_Debnath_executed.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if "21_subgroup_check" in "".join(cell["source"]):
            text = "".join("".join(o.get("data", {}).get("text/plain", "")) for o in cell["outputs"])
            rows = re.findall(r"^((?:race|gender|age)=\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text, re.M)
            return pd.DataFrame(rows, columns="group n base_rate recall flagged pr_auc roc_auc".split()).set_index("group").astype(float)
    raise SystemExit("subgroup table not found")


def subgroups():
    d = subgroup_table().iloc[::-1]
    labels = [g.split("=")[1].replace("AfricanAmerican", "African Am.") if not g.startswith("age") else "age " + g.split("=")[1] for g in d.index]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 5.2), sharey=True)
    for a, col, color, title, lim in [(ax[0], "recall", BLACK, "Recall", (0, .62)), (ax[1], "roc_auc", GOLD, "ROC-AUC (from 0.5)", (.5, .86))]:
        bars = a.barh(labels, d[col], color=color)
        a.bar_label(bars, fmt="%.2f", padding=2, fontsize=12)
        a.set(title=title, xlim=lim)
    save(fig, "subgroups.png")


if __name__ == "__main__":
    tuning_gain()
    resampling()
    accuracy_cost()
    subgroups()
    test_results()
    crop("12_search_diagnostics.png", "search_spread.png", 0.47)
    crop("19_test_curves_and_confusion.png", "test_confusion.png", 0.66)
    print("saved", len(list(DEST.glob("*.png"))), "slide figures")

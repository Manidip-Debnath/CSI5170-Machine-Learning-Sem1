"""Slide-sized charts redrawn from the data and saved results. Run: python slide_figures.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DARK, GOLD, GREY = "#222222", "#b59a5a", "#b8b8b8"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
R, A = json.load(open("results/results.json")), json.load(open("results/advanced.json"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/slides/{name}.png", dpi=250)
    plt.close(fig)


def data_overview():
    df = pd.read_csv("data/insurance.csv").drop_duplicates()
    fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.7))
    ax[0].hist(df.charges / 1000, bins=30, color=DARK)
    ax[0].axvline(R["cost_threshold"] / 1000, color=GOLD, lw=2)
    ax[0].set(title="Charges are skewed", xlabel="$ thousands (gold: top quartile)")
    ax[1].hist(np.log(df.charges), bins=30, color=GOLD)
    ax[1].set(title="log(charges): the target", xlabel="log dollars")
    ax[2].boxplot([df[df.smoker == s].charges / 1000 for s in ("no", "yes")])
    ax[2].set_xticks([1, 2], ["non-smoker", "smoker"])
    ax[2].set(title="Smoking dominates", ylabel="$ thousands")
    save(fig, "data_overview")


def cv_curves():
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 3.9))
    for ax, name, title in zip(axes.flat, ["linear_base", "linear_poly2", "logistic_base", "logistic_poly2"],
                               ["Ridge, base", "Ridge, poly2", "Logistic, base", "Logistic, poly2"]):
        d = pd.read_csv(f"results/cv_{name}.csv")
        metric = "mse" if name.startswith("linear") else next(c[4:] for c in d.columns if c.startswith("lib_") and "loss" in c)
        ax.semilogx(d["lambda"], d[f"lib_{metric}"], color=DARK, lw=3, label="library")
        ax.semilogx(d["lambda"], d[f"scratch_{metric}"], "--", color=GOLD, lw=1.8, label="scratch")
        ax.set_title(f"{title}: CV {'MSE' if metric == 'mse' else 'log-loss'}", fontsize=11)
        ax.tick_params(labelsize=9)
    axes[0, 0].legend(fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("lambda", fontsize=10)
    save(fig, "cv_curves")


def holdout():
    """The two logistic panels the slide's numbers refer to, cut from the full study figure."""
    im = Image.open("figures/11_holdout_study.png")
    im.crop((int(im.width * 0.405), int(im.height * 0.1), int(im.width * 0.8), im.height)).save("figures/slides/holdout.png")


def conformal():
    c = A["conformal"]
    levels = list(c)
    x = np.arange(len(levels))
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
    for a, keys, title in [(ax[0], ("smoker_cov", "nonsmoker_cov"), "One interval width for all"),
                           (ax[1], ("mondrian_smoker_cov", "mondrian_nonsmoker_cov"), "Separate width per group")]:
        for k, (key, color, label) in enumerate(zip(keys, [DARK, GOLD], ["smokers", "non-smokers"])):
            bars = a.bar(x - .2 + .4 * k, [100 * c[l][key] for l in levels], .4, color=color, label=label)
            a.bar_label(bars, fmt="%.0f", fontsize=10)
        a.set(title=title, ylim=(0, 125), xticks=x, xticklabels=[f"target {float(l):.0%}" for l in levels])
    ax[0].set_ylabel("Coverage achieved (%)")
    ax[0].legend(ncol=2, loc="upper left", fontsize=10)
    save(fig, "conformal")


def stability():
    s = A["selection_freq"]
    names = list(s["lasso"])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.barh(y - .2, [100 * s["lasso"][n] for n in names], .4, color=DARK, label="lasso")
    ax.barh(y + .2, [100 * s["elastic net"][n] for n in names], .4, color=GOLD, label="elastic net")
    ax.set(yticks=y, yticklabels=names, xlabel="Selected in % of 200 bootstraps", xlim=(0, 105))
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.4, 1.0), fontsize=10)
    save(fig, "stability")


if __name__ == "__main__":
    for make in (data_overview, cv_curves, holdout, conformal, stability):
        make()
    print("slide figures written")

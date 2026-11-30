"""Animated GIFs for the course README pages, drawn from each homework's saved results."""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GOLD, BLACK, GREY, CREAM = "#887149", "#111111", "#9a9a9a", "#f4efe2"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white"})


def folder(prefix):
    return next(ROOT.glob(prefix + "-*"))


def ease(t):
    return t * t * (3 - 2 * t)


def save(path, draw, frames=36, ms=90, hold=2200, size=(8, 4.2)):
    shots = []
    for i in range(frames):
        fig = plt.figure(figsize=size, dpi=100, layout="constrained")
        draw(fig, i / (frames - 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        shots.append(Image.open(buf).convert("RGB"))
    pal = shots[-1].quantize(colors=128)
    shots = [s.quantize(palette=pal, dither=Image.Dither.NONE) for s in shots]
    path.parent.mkdir(exist_ok=True)
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=[ms] * (frames - 1) + [hold], loop=0)
    print(path.relative_to(ROOT), path.stat().st_size // 1024, "KB")


# HW1: slide the decision threshold over the held-out test scores
d = pd.read_csv(folder("HW1") / "results/test_scores.csv")
y, p = d["label"].to_numpy(), d["Logistic Regression"].to_numpy()
jitter = np.random.default_rng(0).uniform(-.28, .28, len(y))


def hw1(fig, t):
    thr = 0.9 - 0.85 * ease(t)
    ax = fig.subplots()
    flag = p >= thr
    ax.axvspan(thr, 1.02, color=CREAM)
    for cls, row, color in [(0, 0, GREY), (1, 1, GOLD)]:
        m = y == cls
        wrong = m & (flag != bool(cls))
        ax.scatter(p[m], row + jitter[m], s=26, color=color)
        ax.scatter(p[wrong], row + jitter[wrong], s=90, facecolors="none", edgecolors="#c0392b", linewidths=1.8)
    ax.axvline(thr, color=BLACK, lw=2)
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set_xlim(-.02, 1.02)
    ax.set_ylim(-.5, 1.5)
    ax.set_xlabel("Logistic Regression probability (held-out test set)")
    ax.set_title(f"Threshold {thr:.2f}    missed cancers: {int(((y == 1) & ~flag).sum())}    "
                 f"false alarms: {int(((y == 0) & flag).sum())}", fontweight="bold")


# HW2: the words that push hardest towards spam or ham
terms = pd.read_csv(folder("HW2") / "results/top_terms.csv")


def hw2(fig, t):
    axes = fig.subplots(1, 2)
    for ax, cls, color in zip(axes, ["spam", "ham"], [GOLD, BLACK]):
        s = terms[terms["class"] == cls].head(8).iloc[::-1]
        v = s["log_ratio"].abs().to_numpy()
        grow = np.clip(t * 1.6 - np.linspace(.6, 0, len(v)), 0, 1)
        ax.barh(s["term"], v * ease(grow), color=color)
        ax.set_xlim(0, terms["log_ratio"].abs().max() * 1.08)
        ax.set_title(f"words that point to {cls}", fontweight="bold")
        ax.set_xlabel("strength (log ratio)")


# HW3: what SMOTE changes for logistic regression
rs = pd.read_csv(folder("HW3") / "results/repeated_splits_summary.csv").set_index("model")
METRICS = [("precision_mean", "precision"), ("recall_mean", "recall"), ("auprc_mean", "AUPRC (ranking)")]


def hw3(fig, t):
    k = ease(float(np.clip((t - .2) / .6, 0, 1)))
    ax = fig.subplots()
    a = np.array([rs.loc["LogReg", m] for m, _ in METRICS])
    b = np.array([rs.loc["SMOTE + LogReg", m] for m, _ in METRICS])
    v = a + (b - a) * k
    ax.bar([n for _, n in METRICS], a, color="none", edgecolor=GREY, linestyle="--", linewidth=1.4)
    ax.bar([n for _, n in METRICS], v, color=[GOLD, GOLD, BLACK])
    if k in (0, 1):  # numbers only for the two real results, not the frames in between
        for i, x in enumerate(v):
            ax.text(i, x + .02, f"{x:.2f}", ha="center", fontweight="bold")
    ax.set_ylim(0, 1.08)
    state = "Logistic Regression" if k == 0 else "with SMOTE" if k == 1 else "adding SMOTE..."
    ax.set_title(f"{state}   (mean over repeated random splits; dashed = without SMOTE)", fontweight="bold", fontsize=11)


# HW4: default settings to tuned settings
cv = pd.read_csv(folder("HW4") / "outputs/cv_default_vs_tuned.csv")


def hw4(fig, t):
    k = ease(float(np.clip((t - .15) / .7, 0, 1)))
    ax = fig.subplots()
    a, b = cv["default CV PR-AUC"].to_numpy(), cv["best searched CV PR-AUC"].to_numpy()
    pos = np.arange(len(cv))[::-1]
    ax.barh(pos, a + (b - a) * k, color=GOLD)
    ax.scatter(a, pos, marker="|", s=400, color=BLACK, zorder=3)
    ax.set_yticks(pos, cv["model"])
    ax.set_xlim(0.10, 0.245)
    for i, v in zip(pos, a + (b - a) * k if k in (0, 1) else []):
        ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=10)
    ax.set_title("Tuning: default (black mark) to best found", fontweight="bold")
    ax.set_xlabel("cross-validation PR-AUC (axis starts at 0.10)")


# HW5: cross-validation error as lambda grows
c = pd.read_csv(folder("HW5") / "results/cv_linear_poly2.csv")


def hw5(fig, t):
    ax = fig.subplots()
    n = 2 + int(round(t * (len(c) - 2)))
    for col, label, color in [("lib_mse", "validation error", GOLD), ("lib_train_mse", "training error", BLACK)]:
        ax.plot(c["lambda"][:n], c[col][:n], color=color, lw=2.4, label=label)
        ax.scatter(c["lambda"].iloc[n - 1], c[col].iloc[n - 1], color=color, s=50)
    ax.set_xscale("log")
    ax.set_xlim(c["lambda"].min(), c["lambda"].max() * 1.3)
    ax.set_ylim(0, max(c["lib_mse"].max(), c["lib_train_mse"].max()) * 1.08)
    best = c["lib_mse"].idxmin()
    if n - 1 >= best:
        ax.axvline(c["lambda"][best], color=GREY, ls=":")
        ax.text(c["lambda"][best] * 1.15, .03, f"lowest at lambda = {c['lambda'][best]:.2f}", fontsize=11)
    ax.set_xlabel("lambda (regularization strength)")
    ax.set_ylabel("mean squared error")
    ax.set_title("Too much regularization underfits", fontweight="bold")
    ax.legend(loc="upper left", frameon=False)


# Course header: five projects light up in turn
CARDS = [("HW1", "Breast cancer\nLR vs tree"), ("HW2", "Spam filter\nNaive Bayes"), ("HW3", "Fraud\nimbalance"),
         ("HW4", "Readmission\ntuning"), ("HW5", "Regularized\nregression")]


def course(fig, t):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 10, 2.4, color="#0b0b0b"))
    active = min(int(t * 6), 5)
    ax.text(5, 2.0, "CSI 5170/4170 Machine Learning", ha="center", color="white", fontsize=19, fontweight="bold")
    for i, (tag, text) in enumerate(CARDS):
        on = active == i or active == 5
        x = .2 + i * 1.96
        lift = .1 if active == i else 0
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x + .05, .3 + lift), 1.66, 1.2, boxstyle="round,pad=0.04",
                                                       color=GOLD if on else "#2a2a2a"))
        ax.text(x + .88, 1.22 + lift, tag, ha="center", color="white", fontsize=16, fontweight="bold")
        ax.text(x + .88, .68 + lift, text, ha="center", va="center", color="white" if on else "#aaaaaa", fontsize=10)


save(ROOT / "assets/animation.gif", course, frames=24, ms=260, size=(10, 2.4))
save(folder("HW1") / "assets/animation.gif", hw1)
save(folder("HW2") / "assets/animation.gif", hw2, frames=30, size=(9, 4.2))
save(folder("HW3") / "assets/animation.gif", hw3, frames=30)
save(folder("HW4") / "assets/animation.gif", hw4, frames=30, size=(9, 4.2))
save(folder("HW5") / "assets/animation.gif", hw5, frames=41)

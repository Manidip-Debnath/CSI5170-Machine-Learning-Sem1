"""Figures from results/."""
import json
import numpy as np
import pandas as pd
from style import BLACK, GOLD, GREY, LIGHT, ROOT, both_sizes
from matplotlib.colors import LinearSegmentedColormap

R = ROOT / "results"
W = pd.read_csv(R / "word_removal.csv")
C = pd.read_csv(R / "calibration.csv").set_index("method")
S = pd.read_csv(R / "calibration_scores.csv")
N = pd.read_csv(R / "near_duplicate_splits.csv")
T = pd.read_csv(R / "top_terms.csv")
cm = json.loads((R / "summary.json").read_text())["confusion"]
METHODS = ["uncalibrated", "sigmoid", "isotonic"]


def words(ax, base):
    g = W[W.removed != "hand-picked company words"]
    x = range(len(g))
    ax.plot(x, g.errors, "o-", color=BLACK, lw=2.5)
    for i, v in zip(x, g.errors):
        ax.annotate(str(v), (i, v), textcoords="offset points", xytext=(0, -base * 1.5), ha="center")
    hand = W[W.removed == "hand-picked company words"].iloc[0]
    ax.axhline(hand.errors, color=GOLD, ls="--", label=f"18 hand-picked company words: {hand.errors} errors")
    ax.set_xticks(list(x), [f"{n:,}" for n in g.n_words])
    ax.set(xlabel="Ham-indicative words removed", ylabel="Test errors", ylim=(0, W.errors.max() * 1.18))
    ax.legend(loc="lower right")


def reliability(ax, base):
    for name, color in zip(METHODS, [BLACK, GOLD, GREY]):
        g = S.groupby(np.minimum((S[name] * 10).astype(int), 9))
        x, y, n = g[name].mean(), g.label.mean(), g.size()
        ax[0].plot(x, y, color=color, lw=1, label=name)
        ax[0].scatter(x, y, s=np.sqrt(n) * base / 3, color=color, alpha=.75)
        ax[1].plot(n.index / 10 + .05, n.values, "o-", color=color, label=name)
    ax[0].plot([0, 1], [0, 1], "--", color=GREY, lw=.8)
    ax[0].set(xlabel="Predicted P(spam)", ylabel="Observed spam share", title="Larger point = more emails")
    ax[1].set(yscale="log", xlabel="Predicted P(spam), bin centre", title="Emails per bin")
    ax[0].legend()


def calibration_bars(ax, base):
    for a, (col, title) in zip(ax, [("ece", "Calibration error (ECE)"), ("log_loss", "Log loss")]):
        v = C.loc[METHODS, col]
        a.bar(METHODS, v, color=[GREY, GOLD, BLACK])
        a.bar_label(a.containers[0], fmt="%.4f", padding=3)
        a.set(title=title + ", lower is better", ylim=(0, v.max() * 1.2))


def paired(ax, base):
    p = N.pivot(index="seed", columns="split", values="f1").loc[[42, 0, 1, 2, 3]]
    for seed, r in p.iterrows():
        ax.plot([0, 1], [r["random"], r["grouped"]], "o-", color=GREY, lw=1.2)
    ax.plot([0, 1], [p["random"].mean(), p["grouped"].mean()], "o-", color=BLACK, lw=3, label="mean of 5 seeds")
    for x, k in [(0, "random"), (1, "grouped")]:
        ax.annotate(f"{p[k].mean():.4f}", (x, p[k].mean()), textcoords="offset points",
                    xytext=(-12 if x == 0 else 12, -4), ha="right" if x == 0 else "left")
    ax.set_xticks([0, 1], ["Random split", "Near-duplicates kept together"])
    ax.set(xlim=(-.5, 1.5), ylim=(.975, 1.0), ylabel="Test F1 (axis starts at 0.975)")
    ax.legend()


def confusion(ax, base):
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("g", [LIGHT, GOLD]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=base * 1.6, fontweight="bold")
    ax.set_xticks([0, 1], ["Predicted ham", "Predicted spam"])
    ax.set_yticks([0, 1], ["Ham", "Spam"])


def terms(ax, base):
    for a, (cls, color) in zip(ax, [("spam", BLACK), ("ham", GOLD)]):
        g = T[T["class"] == cls]
        a.barh(g.term, g.log_ratio, color=color)
        a.invert_yaxis()
        a.set(title=f"Strongest {cls} terms", xlabel="Absolute log-probability ratio")


both_sizes("word_removal.png", words)
both_sizes("calibration.png", reliability, 1, 2)
both_sizes("calibration_bars.png", calibration_bars, 1, 2)
both_sizes("near_duplicates.png", paired)
both_sizes("confusion.png", confusion)
both_sizes("top_terms.png", terms, 1, 2)

"""Figures from results/*.csv."""
import pandas as pd
from style import BLACK, GOLD, GREY, ROOT, both_sizes

runs = pd.read_csv(ROOT / "results/all_runs.csv")
budgets = pd.read_csv(ROOT / "results/alert_budgets.csv")
MODELS = ["LogReg", "SMOTE + LogReg", "Random Forest"]
SHORT = ["Logistic Reg.", "SMOTE + LR", "Random Forest"]
COLORS = [GREY, GOLD, BLACK]


def time_vs_random(axes, base):
    for ax, (m, title) in zip(axes, [("f1", "F1 at threshold 0.5"), ("auprc", "AUPRC")]):
        for name, c in zip(MODELS, COLORS):
            r = runs[runs.model == name]
            y = [r[(r.split == "random") & (r.seed == 42)][m].iloc[0], r[r.split == "time"][m].iloc[0]]
            ax.plot([0, 1], y, "o-", color=c, lw=2.5, label=name)
            ax.annotate(f"{y[1]:.3f}", (1, y[1]), textcoords="offset points", xytext=(8, {"Random Forest": 3, "SMOTE + LogReg": -11}.get(name, -4)))
        ax.set_xticks([0, 1], ["Random split", "Time split"])
        ax.set(title=title, xlim=(-.2, 1.45), ylim=(0, 1))
    axes[0].legend(loc="center left")


def repeated(axes, base):
    for ax, (m, title) in zip(axes, [("recall", "Recall"), ("f1", "F1"), ("auprc", "AUPRC")]):
        for i, (name, c) in enumerate(zip(MODELS, COLORS)):
            v = runs[(runs.split == "random") & (runs.model == name)][m]
            ax.scatter([i + (k - 4.5) * .03 for k in range(len(v))], v, color=c, s=base * 2.5, alpha=.7)
            ax.hlines(v.mean(), i - .3, i + .3, color=c, lw=3)
            ax.annotate(f"{v.mean():.2f}", (i, v.max()), textcoords="offset points", xytext=(0, 7), ha="center")
        ax.set_xticks(range(3), ["LR", "SMOTE\n+LR", "RF"])
        ax.set(title=title, ylim=(0, 1.08))


def alert(axes, base):
    for ax, split, title in zip(axes, ["random", "time"], ["Random splits (mean of 10)", "Time-ordered split"]):
        for name, c, marker in zip(MODELS, COLORS, ["s", "^", "o"]):
            g = budgets[(budgets.split == split) & (budgets.model == name)].groupby("budget").recall.mean()
            ax.plot(range(len(g)), g.values, marker=marker, color=c, lw=2.5, label=name)
        ax.set_xticks(range(len(g)), list(g.index))
        ax.set(title=title, xlabel="Alerts reviewed", ylim=(0, 1))
    axes[0].set_ylabel("Share of frauds caught")
    axes[0].legend(loc="lower right")


def at_100(ax, base):
    g = budgets[budgets.budget == 100].groupby(["model", "split"]).recall.mean()
    for k, (split, color, label) in enumerate([("random", GOLD, "Random splits (mean)"), ("time", BLACK, "Time split")]):
        bars = ax.bar([i - .2 + .4 * k for i in range(3)], [g.loc[(m, split)] for m in MODELS], .4, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(range(3), SHORT)
    ax.set(ylabel="Share of frauds caught in top 100", ylim=(0, 1.1))
    ax.legend(loc="upper left", ncol=2)


both_sizes("time_vs_random.png", time_vs_random, 1, 2)
both_sizes("repeated_splits.png", repeated, 1, 3)
both_sizes("alert_budget.png", alert, 1, 2, sharey=True)
both_sizes("alert_100.png", at_100)

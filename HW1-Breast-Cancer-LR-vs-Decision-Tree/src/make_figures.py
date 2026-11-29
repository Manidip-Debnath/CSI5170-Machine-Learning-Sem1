"""Figures from results/."""
import numpy as np
import pandas as pd
from style import BLACK, GOLD, GREY, ROOT, both_sizes

R = lambda n: pd.read_csv(ROOT / "results" / f"{n}.csv")
M = ["Logistic Regression", "Decision Tree"]
C = {M[0]: BLACK, M[1]: GOLD}


def nested(ax, base):
    d = R("01_nested_cv").groupby("model").auc.agg(["mean", "std"]).sort_values("mean")
    ax.barh(d.index, d["mean"] - .9, left=.9, xerr=d["std"], color=[C.get(i, GREY) for i in d.index])
    for i, (m, s) in enumerate(d.values):
        ax.text(m + s + .002, i, f"{m:.3f}", va="center")
    ax.set(xlim=(.9, 1.012), xlabel="Nested CV ROC-AUC, mean ± SD (axis starts at 0.90)")


def lottery(axes, base):
    d = R("06_split_lottery")
    for ax, m in zip(axes, ["accuracy", "recall"]):
        bins = np.linspace(d[m].min(), 1, 24)
        for name in M:
            ax.hist(d[d.model == name][m], bins=bins, alpha=.65, color=C[name], label=name)
        ax.set(title=f"Test {m} over 200 splits", xlabel=m.title())
    axes[0].legend(loc="upper left")


def curve(file, x, xlabel, metrics=("accuracy", "recall"), scale=1, log=False):
    def draw(axes, base):
        d = R(file).groupby([x, "model"])[list(metrics)].mean().reset_index()
        for ax, m in zip(axes, metrics):
            for name in M:
                g = d[d.model == name]
                ax.plot(g[x] * scale, g[m], "o-", color=C[name], lw=2.5, label=name)
            ax.set(title=m.title(), xlabel=xlabel, ylim=(0, 1.05))
            if log:
                ax.set_xscale("log")
                ax.set_xticks(g[x], [str(v) for v in g[x]])
                ax.minorticks_off()
        axes[0].legend(loc="lower left")
    return draw


def stability(ax, base):
    t = R("10_tree_stability")
    s = t.root.value_counts(normalize=True)
    ax.barh(s.index[::-1], s.values[::-1], color=GOLD)
    ax.bar_label(ax.containers[0], labels=[f"{v:.0%}" for v in s.values[::-1]], padding=3)
    ax.set(xlim=(0, s.max() * 1.18), xlabel="Share of 500 bootstrap trees using this feature at the first split")


def explanations(axes, base):
    d = R("11_explanations")
    for ax, (case, g) in zip(axes, d.groupby("case", sort=False)):
        ax.barh(g.feature, g.contribution, color=[BLACK if v > 0 else GOLD for v in g.contribution])
        ax.invert_yaxis()
        ax.axvline(0, color=GREY, lw=.8)
        ax.set(title=f"{case}\nP = {g.probability.iloc[0]:.2f}")
        ax.tick_params(axis="y", labelsize=base * .75)
    axes[1].set_xlabel("Push on the log-odds (black: towards malignant, gold: towards benign)")


def counterfactuals(ax, base):
    d = R("13_counterfactuals")
    v = d.change_sd.abs().dropna()
    ax.hist(v, bins=np.arange(0, v.max() + 1, 1), color=GOLD, edgecolor="white")
    ax.set(xlabel="Smallest single-feature change that flips the prediction (standard deviations)", ylabel="Test cases")


def threshold(ax, base):
    d = R("02_recall_threshold")
    g = d[(d.model == M[0])].drop_duplicates("false_neg")
    x = range(len(g))
    for k, (col, color, label) in enumerate([("false_neg", BLACK, "Missed cancers"), ("false_pos", GOLD, "False alarms")]):
        b = ax.bar([i - .2 + .4 * k for i in x], g[col], .4, color=color, label=label)
        ax.bar_label(b, padding=2)
    ax.set_xticks(list(x), [f"threshold {t:.2f}" for t in g.threshold])
    ax.set(ylabel="Test cases (of 114)", ylim=(0, g.false_pos.max() * 1.15))
    ax.legend()


def few(ax, base):
    d = R("03_few_features")
    x = range(len(d))
    ax.plot(x, d.cv_auc, "o-", color=BLACK, lw=2.5, label="Training cross-validation")
    ax.plot(x, d.test_auc, "s--", color=GOLD, label="Test set")
    ax.set_xticks(list(x), d.k)
    ax.set(xlabel="Number of features kept", ylabel="ROC-AUC", ylim=(.95, 1.002))
    ax.legend(loc="lower right")


def calibration(axes, base):
    d = R("04_calibration").groupby(["model", "method"])[["brier", "log_loss"]].mean()
    order = ["none", "sigmoid", "isotonic"]
    for ax, (col, title) in zip(axes, [("brier", "Brier score"), ("log_loss", "Log loss")]):
        for k, name in enumerate(M):
            ax.bar([i - .2 + .4 * k for i in range(3)], [d.loc[(name, o), col] for o in order], .4, color=C[name], label=name)
        ax.set_xticks(range(3), order)
        ax.set(title=f"{title}, lower is better", ylim=(0, d[col].max() * 1.35))
    axes[0].legend()


def not_sure(axes, base):
    d = R("14_not_sure")
    for ax, (name, g) in zip(axes, d.groupby("data", sort=False)):
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.plot(1 - g.coverage, g.errors, "o-", color=BLACK, lw=2.5)
        ax.set(title=name, xlabel="Share of cases sent to a doctor", ylabel="Errors among decided cases", ylim=(0, None))


def conformal(axes, base):
    d = R("15_conformal").groupby("alpha")[["coverage_malignant", "coverage_benign", "single", "both", "empty"]].mean()
    d = d.iloc[::-1]
    labels = [f"{1 - a:.0%}" for a in d.index]
    x = np.arange(len(d))
    axes[0].bar(x - .2, d.coverage_malignant, .4, color=BLACK, label="Malignant")
    axes[0].bar(x + .2, d.coverage_benign, .4, color=GOLD, label="Benign")
    axes[0].set(title="Coverage achieved", ylim=(0, 1.25))
    axes[0].legend(ncol=2, loc="upper left")
    bottom = np.zeros(len(d))
    for col, color, label in [("single", BLACK, "one diagnosis"), ("both", GOLD, "both"), ("empty", GREY, "neither")]:
        axes[1].bar(x, d[col], color=color, label=label, bottom=bottom)
        bottom += d[col].to_numpy()
    axes[1].set(title="What the prediction set contains", ylim=(0, 1.25))
    axes[1].legend(ncol=3, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Target coverage")


def decision(ax, base):
    d = R("16_decision_curve")
    for name, color, ls in [(M[0], BLACK, "-"), (M[1], GOLD, "-"), ("treat all", GREY, "--"), ("treat none", GREY, ":")]:
        ax.plot(d.threshold, d[name], ls, color=color, lw=2.5, label=name)
    ax.set(xlabel="Risk threshold for acting", ylabel="Net benefit", ylim=(-.1, .4))
    ax.legend(loc="lower left")


def nested_threshold(axes, base):
    t = R("18_nested_threshold").groupby("target", sort=False)[["false_neg", "false_pos"]].mean()
    labels = ["0.5" if i.startswith("default") else f"{float(i):.2f}" for i in t.index]
    for ax, col, color, title in [(axes[0], "false_neg", BLACK, "Missed cancers (of 212)"), (axes[1], "false_pos", GOLD, "False alarms (of 357)")]:
        b = ax.bar(labels, t[col], color=color)
        ax.bar_label(b, fmt="%.1f", padding=2)
        ax.set(title=title, ylim=(0, t[col].max() * 1.15))
    axes[0].set_xlabel("0.5 = default; others are recall targets")
    axes[1].set_xlabel("0.5 = default; others are recall targets")


def explanation_stability(axes, base):
    d = R("20_explanation_stability")
    for ax, (case, g) in zip(axes, d.groupby("case", sort=False)):
        ax.barh(g.feature, g.still_top6, color=GOLD)
        ax.invert_yaxis()
        ax.set(title=case, xlim=(0, 1.05))
        ax.tick_params(axis="y", labelsize=base * .75)
    axes[1].set_xlabel("Share of 500 refits where the feature stays among the case's six largest")


def learning_rates(axes, base):
    d = R("22_curves")
    for ax, scaling, rates in [(axes[0], "standardized", [0.01, 0.1, 1.0, 4.0]), (axes[1], "raw", [1e-6, 1e-5, 0.01, 1.0])]:
        for rate, color, ls in zip(rates, [GREY, GOLD, BLACK, BLACK], ["-", "-", "-", ":"]):
            g = d[(d.scaling == scaling) & (d.learning_rate == rate)]
            ax.loglog(g.iteration, g.gap.clip(lower=1e-10), ls, color=color, lw=2.2, label=f"rate {rate:g}")
        ax.set(title=f"{scaling.title()} features", xlabel="Iteration", ylim=(1e-10, 1e11 if scaling == "raw" else 1e7))
        ax.legend(loc="upper right" if scaling == "raw" else "lower left", ncol=2 if scaling == "raw" else 1)
    axes[0].set_ylabel("Loss above the optimum")


both_sizes("18_nested_threshold.png", nested_threshold, 1, 2)
both_sizes("20_explanation_stability.png", explanation_stability, 1, 3)
both_sizes("22_learning_rates.png", learning_rates, 1, 2)
both_sizes("01_nested_cv.png", nested)
both_sizes("02_recall_threshold.png", threshold)
both_sizes("03_few_features.png", few)
both_sizes("04_calibration.png", calibration, 1, 2)
both_sizes("06_split_lottery.png", lottery, 1, 2)
both_sizes("07_training_size.png", curve("07_training_size", "size", "Training samples", log=True), 1, 2)
both_sizes("08_label_noise.png", curve("08_label_noise", "noise", "Training labels flipped (%)", scale=100), 1, 2)
both_sizes("09_measurement_noise.png", curve("09_measurement_noise", "level", "Test noise (SD of each feature)"), 1, 2)
both_sizes("10_tree_stability.png", stability)
both_sizes("11_explanations.png", explanations, 1, 3)
both_sizes("13_counterfactuals.png", counterfactuals)
both_sizes("14_not_sure.png", not_sure, 1, 2)
both_sizes("15_conformal.png", conformal, 1, 2)
both_sizes("16_decision_curve.png", decision)

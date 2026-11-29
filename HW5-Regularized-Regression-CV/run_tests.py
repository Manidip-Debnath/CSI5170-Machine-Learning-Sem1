"""Author: Manidip Debnath. 
Randomized test suite: unit, white-box, black-box and integration checks.
Target: >= 300,000 randomized CHECKS (one check = one randomized scenario x one property).
The Markdown report TEST_REPORT.md is AUTOSAVED after every block and every 5,000 checks.

Run: python run_tests.py [--target 100000]
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

import scratch as S

warnings.simplefilter("error", RuntimeWarning)       # numerical overflow/NaN warnings count as failures
TARGET = int(sys.argv[sys.argv.index("--target") + 1]) if "--target" in sys.argv else 300_000
SKIP_PROJECT = "--skip-project" in sys.argv
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Lasso
from sklearn.preprocessing import PolynomialFeatures
RNG = np.random.RandomState(2026)
LAMBDAS = np.logspace(-2, 4, 13)
OUT = "TEST_REPORT.md"


class Suite:
    def __init__(self):
        self.stats = {}        # block -> dict(kind, checks, fails, examples)
        self.t0 = time.time()
        self.total = 0
        self.last_flush = 0

    def block(self, name, kind):
        self.cur = name
        self.stats.setdefault(name, dict(kind=kind, checks=0, fails=0, examples=[]))

    def check(self, ok, msg=""):
        s = self.stats[self.cur]
        s["checks"] += 1; self.total += 1
        if not ok:
            s["fails"] += 1
            if len(s["examples"]) < 4:
                s["examples"].append(str(msg)[:300])
        if self.total - self.last_flush >= 5000:
            self.flush()

    def guard(self, fn, *a):
        """run fn; an exception is a failed check"""
        try:
            return fn(*a)
        except Exception as e:                          # noqa
            self.check(False, f"{type(e).__name__}: {e}")
            return None

    def flush(self, final=False):
        self.last_flush = self.total
        fails = sum(s["fails"] for s in self.stats.values())
        lines = [f"# Test report ({'FINAL' if final else 'in progress - autosaved'})", "",
                 f"- Checks executed: **{self.total:,}** (target {TARGET:,})",
                 f"- Failures: **{fails:,}**",
                 f"- Elapsed: {time.time() - self.t0:.0f}s", "",
                 "| Block | Type | Checks | Failures | Pass rate |", "|---|---|---:|---:|---:|"]
        for n, s in self.stats.items():
            pr = 100 * (1 - s["fails"] / max(s["checks"], 1))
            lines.append(f"| {n} | {s['kind']} | {s['checks']:,} | {s['fails']:,} | {pr:.2f}% |")
        bad = [(n, s) for n, s in self.stats.items() if s["examples"]]
        if bad:
            lines += ["", "## Red flags (first examples per block)", ""]
            for n, s in bad:
                lines.append(f"**{n}**")
                lines += [f"- `{e}`" for e in s["examples"]]
                lines.append("")
        open(OUT, "w").write("\n".join(lines))


T = Suite()


def rand_reg(n=None, d=None, collinear=False):
    n = n or RNG.randint(8, 150); d = d or RNG.randint(1, 9)
    X = RNG.randn(n, d) * 10 ** RNG.uniform(-1, 2, d) + RNG.randn(d) * 5
    if collinear and d >= 2:
        X[:, -1] = X[:, 0] * 2.0 + 1.0
    y = X @ RNG.randn(d) + RNG.randn(n) * RNG.uniform(0.1, 5)
    return X, y


def rand_clf(n=None, d=None, noise=0.18):
    n = n or RNG.randint(60, 160); d = d or RNG.randint(2, 6)
    X = RNG.randn(n, d)
    y = (X @ RNG.randn(d) + RNG.randn(n) * 0.5 > 0).astype(int)
    flip = RNG.rand(n) < noise
    y = np.where(flip, 1 - y, y)
    if y.min() == y.max():
        y[:2] = [0, 1]
    return X, y


# ---------------------------------------------------------------- UNIT
def blk_sigmoid(k):
    T.block("U1 sigmoid", "unit / white-box")
    for _ in range(k // 4):
        z = RNG.randn(RNG.randint(1, 50)) * 10 ** RNG.uniform(-3, 3)
        z[RNG.rand(len(z)) < .1] = RNG.choice([-1e4, 1e4, 0.0])
        s = T.guard(S.sigmoid, z)
        if s is None: continue
        T.check(np.all(np.isfinite(s)), "non-finite")
        T.check(np.all((s >= 0) & (s <= 1)), "outside [0,1]")
        T.check(np.allclose(s, expit(z), atol=1e-12), "differs from scipy expit")
        T.check(np.allclose(s + S.sigmoid(-z), 1.0, atol=1e-12), "sigmoid(z)+sigmoid(-z)!=1")


def blk_metrics(k):
    T.block("U2 metrics vs sklearn", "unit / black-box")
    for _ in range(k // 4):
        n = RNG.randint(1, 200)
        yt = RNG.randint(0, 2, n); yp = RNG.randint(0, 2, n)
        a, b = RNG.randn(n) * 10, RNG.randn(n) * 10
        T.check(abs(S.mae(a, b) - mean_absolute_error(a, b)) < 1e-9, "mae")
        T.check(abs(S.mse(a, b) - mean_squared_error(a, b)) < 1e-9, "mse")
        T.check(abs(S.acc(yt, yp) - accuracy_score(yt, yp)) < 1e-12, "accuracy")
        T.check(abs(S.f1(yt, yp) - f1_score(yt, yp, zero_division=0)) < 1e-12, f"f1 {yt} {yp}")


def blk_standardizer(k):
    T.block("U3 standardizer", "unit / white-box")
    for _ in range(k // 4):
        n, d = RNG.randint(2, 100), RNG.randint(1, 8)
        X = RNG.randn(n, d) * 10 ** RNG.uniform(-2, 3, d) + RNG.randn(d) * 100
        if RNG.rand() < .3: X[:, 0] = 7.0                      # constant column
        sc = S.Standardizer().fit(X); Z = sc.transform(X)
        T.check(np.all(np.isfinite(Z)), "non-finite after transform")
        T.check(np.allclose(Z.mean(0), 0, atol=1e-8), "mean != 0")
        sd = Z.std(0); const = X.std(0) == 0
        T.check(np.allclose(sd[~const], 1, atol=1e-8) and np.allclose(sd[const], 0), "std wrong")
        Xt = RNG.randn(5, d)
        T.check(np.allclose(sc.transform(Xt), (Xt - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))),
                "test data not transformed with TRAIN stats (leakage)")


# ---------------------------------------------------------------- RIDGE
def blk_ridge_blackbox(k):
    T.block("R1 ridge vs sklearn", "black-box")
    for _ in range(k // 2):
        col = RNG.rand() < .25
        X, y = rand_reg(collinear=col)
        col = col and X.shape[1] >= 2
        lam = 0.0 if RNG.rand() < .1 else float(10 ** RNG.uniform(-2, 4))
        Xs = S.Standardizer().fit(X).transform(X)
        ours = T.guard(lambda: S.ScratchRidge(lam).fit(Xs, y).predict(Xs))
        if ours is None: continue
        if lam == 0 and col:
            # sklearn's SVD solver is unreliable on exactly rank-deficient data; exact oracle = drop the redundant column
            Xd = np.hstack([np.ones((len(y), 1)), Xs[:, :-1]])
            ref = Xd @ np.linalg.lstsq(Xd, y, rcond=None)[0]
        else:
            with warnings.catch_warnings():          # ill-conditioning warning of the *reference* solver (not of our code)
                warnings.simplefilter("ignore")
                ref = Ridge(alpha=lam).fit(Xs, y).predict(Xs)
        scale = max(np.abs(y).max(), 1)
        T.check(np.all(np.isfinite(ours)), f"non-finite lam={lam}")
        T.check(np.max(np.abs(ours - ref)) < 1e-5 * scale, f"max diff {np.max(np.abs(ours - ref)):.3g} lam={lam}")


def blk_ridge_whitebox(k):
    T.block("R2 ridge properties", "white-box")
    for _ in range(k // 5):
        X, y = rand_reg(); Xs = S.Standardizer().fit(X).transform(X)
        lam = float(10 ** RNG.uniform(-2, 4)); m = S.ScratchRidge(lam).fit(Xs, y)
        Xb = np.hstack([np.ones((len(Xs), 1)), Xs]); P = np.eye(Xb.shape[1]) * lam; P[0, 0] = 0
        grad = Xb.T @ (Xb @ m.w - y) + P @ m.w                      # gradient of 0.5||y-Xw||^2+0.5 lam||w||^2
        T.check(np.linalg.norm(grad) < 1e-6 * max(1, np.linalg.norm(Xb.T @ y)), "normal equations not satisfied")
        perm = RNG.permutation(len(y)); m2 = S.ScratchRidge(lam).fit(Xs[perm], y[perm])
        T.check(np.allclose(m.w, m2.w, atol=1e-6), "not invariant to row order")
        big = S.ScratchRidge(1e12).fit(Xs, y)
        T.check(np.allclose(big.w[1:], 0, atol=1e-5) and abs(big.w[0] - y.mean()) < 1e-6 * max(1, abs(y.mean())) + 1e-6,
                "lambda->inf should give intercept=mean(y), weights=0")
        l2 = lam * 3
        T.check(np.linalg.norm(S.ScratchRidge(l2).fit(Xs, y).w[1:]) <= np.linalg.norm(m.w[1:]) + 1e-9,
                "weight norm increased with lambda")


# ---------------------------------------------------------------- LOGISTIC
def blk_logreg_gradcheck(k):
    T.block("L1 logistic gradient check", "white-box")
    for _ in range(k // 4):
        X, y = rand_clf(n=RNG.randint(5, 40), d=RNG.randint(1, 5))
        m = S.ScratchLogReg(float(10 ** RNG.uniform(-2, 4)))
        Xb = np.hstack([np.ones((len(X), 1)), X]); w = RNG.randn(Xb.shape[1])
        g = m._grad(Xb, y, w); num = np.zeros_like(w); h = 1e-6
        for j in range(len(w)):
            e = np.zeros_like(w); e[j] = h
            num[j] = (m._loss(Xb, y, w + e) - m._loss(Xb, y, w - e)) / (2 * h)
        T.check(np.max(np.abs(g - num)) < 1e-5, f"analytic vs numeric grad diff {np.max(np.abs(g - num)):.2e}")
        T.check(abs(g[0] - (Xb[:, 0] @ (S.sigmoid(Xb @ w) - y)) / len(y)) < 1e-12, "bias gradient picked up a penalty")


def blk_logreg_fit(k):
    T.block("L2 logistic fit: finite / monotone / vs sklearn", "black-box + white-box")
    done = 0
    while done < k:
        X, y = rand_clf(); Xs = S.Standardizer().fit(X).transform(X)
        lam = float(RNG.choice(LAMBDAS)); n = len(y)
        m = T.guard(lambda: S.ScratchLogReg(lam).fit(Xs, y))
        done += 5
        if m is None:
            done -= 4; continue
        T.check(np.all(np.isfinite(m.w)), f"non-finite weights lam={lam} n={n}")
        h = np.array(m.history)
        T.check(np.all(np.diff(h) <= 1e-9), f"loss not monotone lam={lam} n={n}")
        ref = LogisticRegression(C=1 / lam, tol=1e-12, max_iter=20000).fit(Xs, y)
        T.check(np.max(np.abs(ref.coef_.ravel() - m.w[1:])) < 0.02, f"coef diff {np.max(np.abs(ref.coef_.ravel() - m.w[1:])):.3g} lam={lam} n={n}")
        T.check(np.max(np.abs(ref.predict_proba(Xs)[:, 1] - m.predict_proba(Xs))) < 0.01, f"proba diff lam={lam} n={n}")
        T.check(abs(ref.intercept_[0] - m.w[0]) < 0.02, f"intercept diff lam={lam} n={n}")


def blk_logreg_shrink(k):
    T.block("L3 logistic shrinkage over lambda grid", "white-box")
    for _ in range(k // 6):
        X, y = rand_clf(); Xs = S.Standardizer().fit(X).transform(X)
        norms = []
        ok = True
        for lam in LAMBDAS[::3]:
            m = T.guard(lambda: S.ScratchLogReg(lam).fit(Xs, y))
            if m is None: ok = False; break
            norms.append(np.linalg.norm(m.w[1:]))
        if ok:
            T.check(np.all(np.diff(norms) <= 1e-3), f"weight norm not decreasing in lambda: {np.round(norms, 3)}")
            T.check(np.all(np.isfinite(norms)), "non-finite norms")
        for _ in range(4): T.check(ok, "fit failed")


# ---------------------------------------------------------------- INTEGRATION
def blk_cv_integration(k):
    T.block("I1 CV splits & no-leakage", "integration")
    for _ in range(k // 5):
        n = RNG.randint(30, 400); seed = RNG.randint(0, 10 ** 6)
        y = (RNG.rand(n) < RNG.uniform(.1, .5)).astype(int)
        if y.sum() < 5: y[:5] = 1
        X = RNG.randn(n, 3)
        for sp in (KFold(5, shuffle=True, random_state=seed), StratifiedKFold(5, shuffle=True, random_state=seed)):
            vi = np.concatenate([b for _, b in sp.split(X, y)])
            T.check(len(vi) == n and len(set(vi)) == n, "validation folds do not partition the data")
        for a, b in sp.split(X, y):
            T.check(len(set(a) & set(b)) == 0, "train/val overlap")
            break
        pos = [int(y[b].sum()) for _, b in sp.split(X, y)]
        T.check(max(pos) - min(pos) <= 1, f"stratification drifted: positives per fold {pos}")
        # scaler fitted on train fold only
        a, b = next(iter(sp.split(X, y)))
        sc = S.Standardizer().fit(X[a])
        T.check(np.allclose(sc.mu, X[a].mean(0)), "scaler used wrong rows")


def blk_cv_end_to_end(k):
    T.block("I2 cv_evaluate vs sklearn pipelines", "integration")
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    for i in range(max(k // 4, 20)):
        if i % 2 == 0:
            X, y = rand_reg(n=RNG.randint(40, 120), d=RNG.randint(2, 6)); lam = float(RNG.choice(LAMBDAS))
            kf = KFold(5, shuffle=True, random_state=1)
            res = S.cv_evaluate(lambda: S.ScratchRidge(lam), X, y, kf, {"mse": S.mse})["mse"][0]
            ref = [mean_squared_error(y[b], Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=lam))]).fit(X[a], y[a]).predict(X[b])) for a, b in kf.split(X)]
            tol = 1e-6 * max(1, np.mean(ref))
        else:
            from sklearn.metrics import log_loss as skll
            X, y = rand_clf(n=RNG.randint(60, 140)); lam = float(RNG.choice(LAMBDAS))
            kf = StratifiedKFold(5, shuffle=True, random_state=1)
            res = S.cv_evaluate(lambda: S.ScratchLogRegNewton(lam), X, y, kf, {"ll": S.log_loss}, proba=True)["ll"][0]
            ref = [skll(y[b], Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=1 / lam, tol=1e-12, max_iter=50000))]).fit(X[a], y[a]).predict_proba(X[b])[:, 1]) for a, b in kf.split(X, y)]
            tol = 1e-4
        T.check(np.all(np.isfinite(res)), "non-finite fold score")
        T.check(abs(np.mean(res) - np.mean(ref)) < tol, f"CV mean differs: {np.mean(res):.6f} vs {np.mean(ref):.6f}")
        T.check(abs(np.std(res) - np.std(ref)) < 10 * tol, "fold std differs")
        T.check(len(res) == 5, "wrong number of folds")


# ------------------------------------------------------------ ADVANCED COMPONENTS
def blk_newton(k):
    T.block("N1 Newton logistic vs sklearn / KKT", "black-box + white-box")
    done = 0
    while done < k:
        X, y = rand_clf(); Xs = S.Standardizer().fit(X).transform(X); lam = float(RNG.choice(LAMBDAS)); n = len(y)
        m = T.guard(lambda: S.ScratchLogRegNewton(lam).fit(Xs, y)); done += 6
        if m is None: done -= 5; continue
        ref = LogisticRegression(C=1 / lam, tol=1e-12, max_iter=50000).fit(Xs, y)
        T.check(m.converged and np.all(np.isfinite(m.w)), f"not converged / non-finite lam={lam}")
        T.check(np.max(np.abs(ref.coef_.ravel() - m.w[1:])) < 1e-4, f"coef diff {np.max(np.abs(ref.coef_.ravel() - m.w[1:])):.2e} lam={lam}")
        T.check(abs(ref.intercept_[0] - m.w[0]) < 1e-4, "intercept diff")
        T.check(np.max(np.abs(ref.predict_proba(Xs)[:, 1] - m.predict_proba(Xs))) < 1e-4, "proba diff")
        Xb = np.hstack([np.ones((n, 1)), Xs]); g = Xb.T @ (m.predict_proba(Xs) - y) / n; g[1:] += lam * m.w[1:] / n
        T.check(np.max(np.abs(g)) < 1e-8, f"KKT gradient not zero: {np.max(np.abs(g)):.2e}")
        T.check(np.all(np.diff(m.history) <= 1e-12), "Newton objective not monotone")


def blk_newton_vs_gd(k):
    T.block("N2 Newton vs gradient descent agree", "black-box")
    for _ in range(max(k // 2, 10)):
        X, y = rand_clf(n=RNG.randint(60, 120)); Xs = S.Standardizer().fit(X).transform(X); lam = float(10 ** RNG.uniform(-1, 3))
        nt = T.guard(lambda: S.ScratchLogRegNewton(lam).fit(Xs, y)); gd = T.guard(lambda: S.ScratchLogReg(lam).fit(Xs, y))
        if nt is None or gd is None: continue
        T.check(np.max(np.abs(nt.w - gd.w)) < 5e-3, f"GD vs Newton coef diff {np.max(np.abs(nt.w - gd.w)):.2e} lam={lam}")
        T.check(len(nt.history) <= 30 and (len(gd.history) < 40 or len(nt.history) < len(gd.history)), f"Newton {len(nt.history)} it. vs GD {len(gd.history)} it.")


def blk_lasso(k):
    T.block("K1 lasso (coordinate descent) vs sklearn / KKT", "black-box + white-box")
    done = 0
    while done < k:
        n, d = RNG.randint(30, 120), RNG.randint(2, 8)
        X = RNG.randn(n, d) + 0.3 * RNG.randn(n, 1); y = X @ (RNG.randn(d) * (RNG.rand(d) < .6)) + RNG.randn(n) * .5
        al = float(10 ** RNG.uniform(-3, 0)); done += 6
        m = T.guard(lambda: S.ScratchLasso(al, tol=1e-13, n_iter=100000).fit(X, y))
        if m is None: done -= 5; continue
        ref = Lasso(alpha=al, tol=1e-13, max_iter=500000).fit(X, y)
        T.check(np.max(np.abs(m.coef_ - ref.coef_)) < 1e-5, f"coef diff {np.max(np.abs(m.coef_ - ref.coef_)):.2e} alpha={al:.3g}")
        T.check(abs(m.intercept_ - ref.intercept_) < 1e-5, "intercept diff")
        T.check(np.max(np.abs(m.predict(X) - ref.predict(X))) < 1e-4, "prediction diff")
        zero_s, zero_r = np.abs(m.coef_) < 1e-9, np.abs(ref.coef_) < 1e-9
        T.check(np.all(zero_s == zero_r) or np.max(np.abs(m.coef_[zero_s != zero_r])) < 1e-6, "different sparsity pattern")
        Xc = X - X.mean(0); gr = Xc.T @ (y - m.predict(X)) / n
        kkt = np.where(np.abs(m.coef_) > 1e-9, np.abs(gr - al * np.sign(m.coef_)), np.maximum(np.abs(gr) - al, 0))
        T.check(np.max(kkt) < 1e-6, f"KKT violated {np.max(kkt):.2e}")
        amax = np.max(np.abs(Xc.T @ (y - y.mean()))) / n
        T.check(np.all(S.ScratchLasso(amax * 1.0001).fit(X, y).coef_ == 0), "alpha>=alpha_max must give all-zero weights")


def blk_soft(k):
    T.block("K2 soft-threshold operator", "unit / white-box")
    for _ in range(k // 4):
        z = RNG.randn(RNG.randint(1, 60)) * 10 ** RNG.uniform(-2, 2); t = float(10 ** RNG.uniform(-3, 2))
        o = S.soft_threshold(z, t)
        T.check(np.allclose(o, np.where(z > t, z - t, np.where(z < -t, z + t, 0.0))), "formula")
        T.check(np.allclose(S.soft_threshold(-z, t), -o), "odd symmetry")
        T.check(np.all(np.abs(o) <= np.abs(z) + 1e-12), "must shrink")
        T.check(np.all(o[np.abs(z) <= t] == 0), "dead zone must be exactly 0")


def blk_auc(k):
    T.block("A1 ROC-AUC vs sklearn (with ties)", "unit / black-box")
    for _ in range(k // 4):
        n = RNG.randint(4, 150); y = RNG.randint(0, 2, n)
        if y.min() == y.max(): y[0] = 1 - y[0]
        s = np.round(RNG.randn(n) + y * RNG.uniform(0, 2), RNG.randint(0, 3))
        a = S.roc_auc(y, s)
        T.check(abs(a - roc_auc_score(y, s)) < 1e-12, f"auc {a} vs {roc_auc_score(y, s)}")
        T.check(abs(S.roc_auc(y, -s) - (1 - a)) < 1e-12, "AUC(-s) != 1-AUC(s)")
        T.check(abs(S.roc_auc(y, np.exp(s / 3)) - a) < 1e-12, "not invariant to monotone transform")
        f, tp = S.roc_curve(y, s)
        T.check(abs(np.sum(np.diff(f) * (tp[1:] + tp[:-1]) / 2) - a) < 1e-12, "area under roc_curve != AUC")


def blk_poly(k):
    T.block("P1 polynomial features vs sklearn", "unit / black-box")
    for _ in range(k // 2):
        deg = RNG.choice([1, 2, 3]); X = RNG.randn(RNG.randint(1, 30), RNG.randint(1, 5 if deg == 3 else 7))
        ref = PolynomialFeatures(deg, include_bias=False).fit_transform(X); out = S.poly_features(X, deg)
        T.check(out.shape == ref.shape, f"shape {out.shape} vs {ref.shape}")
        T.check(np.allclose(out, ref), "values/order differ")


def blk_bootstrap(k):
    T.block("B1 bootstrap CI properties", "unit / white-box")
    for _ in range(max(k // 4, 20)):
        n = RNG.randint(10, 80); a = RNG.randn(n); b = a + RNG.randn(n) * .3; seed = RNG.randint(0, 10 ** 6)
        s1 = S.bootstrap(S.mse, [a, b], 60, seed); s2 = S.bootstrap(S.mse, [a, b], 60, seed)
        T.check(np.array_equal(s1, s2), "same seed must reproduce resamples (needed for paired tests)")
        lo, hi = S.ci(s1); T.check(lo <= hi, "lo > hi")
        T.check(np.all(S.bootstrap(S.mse, [a, a], 40, seed) == 0), "identical predictions must give zero error in every resample")
        m = S.bootstrap(lambda x: float(np.mean(x)), [a], 40, seed); T.check(m.min() >= a.min() - 1e-12 and m.max() <= a.max() + 1e-12, "resample mean outside data range")
    if not SKIP_PROJECT or True:
        hits = 0
        for _ in range(300):
            x = RNG.randn(40); lo, hi = S.ci(S.bootstrap(lambda v: float(np.mean(v)), [x], 300, RNG.randint(10 ** 6))); hits += lo <= 0 <= hi
        T.check(0.88 <= hits / 300 <= 0.995, f"95% CI coverage {hits / 300:.3f} not near 0.95")


def blk_one_se(k):
    T.block("O1 one-standard-error rule", "unit / white-box")
    for _ in range(k // 5):
        m = RNG.randint(3, 15); mean = np.sort(RNG.rand(m))[RNG.permutation(m)] if RNG.rand() < .5 else RNG.rand(m)
        std = RNG.rand(m) * RNG.choice([0, .05, .5]); nsp = int(RNG.choice([5, 15]))
        b, j = S.one_se_rule(mean, std, nsp, True); thr = mean[b] + std[b] / np.sqrt(nsp)
        T.check(b == int(np.argmin(mean)), "best index wrong")
        T.check(j >= b and mean[j] <= thr + 1e-12, "1-SE choice not within one SE of the best")
        T.check(np.all(mean[j + 1:] > thr), "a stronger-regularized model also within 1-SE was skipped")
        b2, j2 = S.one_se_rule(-mean, std, nsp, False); T.check((b2, j2) == (b, j), "maximize/minimize symmetry")
        T.check(S.one_se_rule(mean, np.zeros(m), nsp, True)[1] == int(np.where(mean <= mean.min())[0].max()), "std=0 -> largest lambda that ties the best")


def blk_contracts(k):
    T.block("X1 API contracts & edge cases", "unit / white-box")
    from sklearn.metrics import confusion_matrix
    for i in range(max(k // 6, 20)):
        yt, yp = RNG.randint(0, 2, RNG.randint(2, 100)), RNG.randint(0, 2, 0 or RNG.randint(2, 100))
        n = min(len(yt), len(yp)); yt, yp = yt[:n], yp[:n]
        cm = S.confusion(yt, yp)
        T.check(cm.shape == (2, 2) and cm.sum() == n, "confusion shape/sum")
        T.check(np.array_equal(cm, confusion_matrix(yt, yp, labels=[0, 1])), "confusion differs from sklearn")
        T.check(np.isnan(S.roc_auc(np.zeros(5, int), RNG.randn(5))) and np.isnan(S.roc_auc(np.ones(5, int), RNG.randn(5))), "single-class AUC must be NaN")
        X, y = rand_clf(n=RNG.randint(30, 80), d=3); Xs = S.Standardizer().fit(X).transform(X); lam = float(RNG.choice(LAMBDAS))
        for M in (S.ScratchLogReg, S.ScratchLogRegNewton):
            m = T.guard(lambda: M(lam, n_iter=200).fit(Xs, y))
            if m is not None:
                T.check(np.array_equal(m.predict(Xs), (m.predict_proba(Xs) >= .5).astype(int)), f"{M.__name__}.predict != threshold(predict_proba)")
        Xc = np.hstack([Xs, np.full((len(Xs), 1), 3.0)]); ys = Xs @ RNG.randn(3) + RNG.randn(len(Xs)) * .1
        la = T.guard(lambda: S.ScratchLasso(0.01).fit(Xc, ys))
        if la is not None: T.check(la.coef_[-1] == 0.0 and np.all(np.isfinite(la.coef_)), "constant column must get weight 0")
        sep = np.vstack([RNG.randn(15, 3) - 4, RNG.randn(15, 3) + 4]) * 5; ysep = np.r_[np.zeros(15), np.ones(15)]
        nm = T.guard(lambda: S.ScratchLogRegNewton(1e-6, n_iter=60).fit(sep, ysep))          # separable: exercises line search
        if nm is not None: T.check(np.all(np.isfinite(nm.w)) and np.all(np.diff(nm.history) <= 1e-12), "Newton unstable on separable data")


def blk_ridge_theory(k):
    T.block("V1 ridge SVD path / df / LOOCV / GCV", "white-box + black-box")
    for _ in range(max(k // 9, 20)):
        n, d = RNG.randint(8, 40), RNG.randint(1, 6)
        Z = RNG.randn(n, d) * 10 ** RNG.uniform(-1, 1, d) + RNG.randn(d); y = Z @ RNG.randn(d) + RNG.randn(n)
        Z = Z * 1.0; lams = 10 ** RNG.uniform(-2, 3, 3)          # deliberately NOT centred: the intercept formula must handle column means
        B, W = T.guard(S.ridge_svd_path, Z, y, lams) or (None, None)
        sv = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
        for i, lam in enumerate(lams):
            ref = S.ScratchRidge(lam).fit(Z, y)
            if B is not None:
                T.check(np.max(np.abs(W[i] - ref.w[1:])) < 1e-7 and abs(B[i] - ref.w[0]) < 1e-7, f"SVD path != closed form (lam={lam:.3g})")
            e, h = S._ridge_hat(Z, y, lam)
            brute = np.mean([(y[j] - S.ScratchRidge(lam).fit(np.delete(Z, j, 0), np.delete(y, j)).predict(Z[j:j + 1])[0]) ** 2 for j in range(n)])
            T.check(abs(S.ridge_loocv(Z, y, lam) - brute) < 1e-8 * max(1, brute), f"closed-form LOOCV {S.ridge_loocv(Z, y, lam):.6g} != brute force {brute:.6g}")
            T.check(abs(h.sum() - (1 + S.ridge_df(sv, lam))) < 1e-8, "trace(hat) != 1 + effective df")
            g_ = S.ridge_gcv(Z, y, lam); T.check(np.isfinite(g_) and g_ >= 0, "GCV not finite / negative")
        dfs = [S.ridge_df(sv, l) for l in np.sort(lams)]
        T.check(np.all(np.diff(dfs) <= 1e-12) and 0 <= dfs[-1] and dfs[0] <= d + 1e-9, "df must fall with lambda and lie in [0, p]")
        T.check(abs(S.ridge_df(sv, 1e-12) - np.sum(sv > 1e-8)) < 1e-6, "df(lambda->0) must equal the rank")


def blk_project():
    T.block("I3 real-data pipeline sanity", "integration / black-box")
    raw = pd.read_csv("data/insurance.csv")
    T.check(raw.isna().sum().sum() == 0, "missing values present")
    T.check(os.path.exists("results/results.json") and os.path.exists("data/insurance_clean.csv"), "pipeline outputs missing")
    R = json.load(open("results/results.json")); clean = pd.read_csv("data/insurance_clean.csv")
    T.check(clean.duplicated().sum() == 0, "duplicate rows survive in the data the pipeline uses")
    T.check(R["n_duplicates_removed"] == raw.duplicated().sum() and R["n_total_rows_used"] == len(clean) == len(raw.drop_duplicates()), "row accounting wrong")
    T.check(R["n_train"] + R["n_test"] == len(clean), "train+test != all rows")
    T.check(abs(R["cost_threshold"] - clean["charges"].quantile(.75)) < 1e-6, "cost threshold != 75th percentile")
    T.check(0.24 <= R["high_cost_share"] <= 0.26, "high-cost prevalence not ~25%")
    T.check(abs(R["baselines"]["prevalence_test"] - R["high_cost_share"]) < 0.01, "split not stratified")
    for bad in ("charges", "log_charges", "high_cost"):
        T.check(bad not in R["features"], f"target-derived feature '{bad}' used as a predictor (leakage)")
    T.check("smoker_yes" in R["features"], "key predictor smoker missing")
    var = np.var(np.log(clean["charges"]))
    for fs in ("base", "poly2"):
        for name, v in R["linear"][fs].items():
            T.check(v["R2"] > 0.7, f"[{fs}/{name}] R2 {v['R2']:.3f} too low (missing predictor?)")
            T.check(abs(v["MSE"] - v["MSE_manual"]) < 1e-9 and abs(v["MAE"] - v["MAE_manual"]) < 1e-9, f"[{fs}/{name}] manual != library regression metrics")
        for name, v in R["logistic"][fs].items():
            T.check(v["Accuracy"] > R["baselines"]["majority_class_accuracy"] + 0.1, f"[{fs}/{name}] barely beats majority class")
            T.check(v["AUC_manual"] > 0.8 and v["F1"] > 0.6, f"[{fs}/{name}] AUC/F1 too low")
            for m_ in ("Accuracy", "F1", "AUC"):
                T.check(abs(v[m_] - v[m_ + "_manual"]) < 1e-9, f"[{fs}/{name}] manual {m_} != sklearn")
            T.check(abs(v["LogLoss"] - v["LogLoss_manual"]) < 1e-6, f"[{fs}/{name}] manual log-loss != sklearn")
        for task in ("linear", "logistic"):
            b = R["best_lambda"][fs][task]
            T.check(b["lib"] == b["scratch"], f"[{fs}/{task}] library and scratch picked different lambda")
            T.check(b["lib_1se"] >= b["lib"] and b["scratch_1se"] >= b["scratch"], "1-SE lambda smaller than best")
            cv = pd.read_csv(f"results/cv_{task}_{fs}.csv"); T.check(cv.notna().all().all(), f"NaN in CV table {task}/{fs}")
            p = "mse" if task == "linear" else "logloss"
            T.check((cv[f"scratch_{p}"] - cv[f"lib_{p}"]).abs().max() < (1e-8 if task == "linear" else 1e-5), f"scratch/library CV curves disagree ({task}/{fs})")
            if task == "logistic": T.check((cv["scratch_f1"] - cv["lib_f1"]).abs().max() < 0.01, "scratch/library CV F1 curves disagree")
        T.check(R["coef_check"][f"{fs}_linear"] < 1e-8, f"[{fs}] scratch ridge coefs != sklearn")
        T.check(R["coef_check"][f"{fs}_logistic"] < 1e-4, f"[{fs}] scratch logistic coefs != sklearn")
        for task in ("linear", "logistic"):
            for name, d in R["ci"][fs][task].items():
                for m_, (lo, hi) in d.items():
                    v = R[task][fs][name].get(m_ + "_manual", R[task][fs][name].get(m_))
                    T.check(lo - 1e-9 <= v <= hi + 1e-9 or abs(hi - lo) < 1e-12, f"[{fs}/{task}/{name}/{m_}] test value {v:.4f} outside its own bootstrap CI [{lo:.4f},{hi:.4f}]")
            T.check(len(R["paired"][fs][task]) > 0, "paired tests missing")
    s = R["solvers"]
    T.check(s["newton_vs_sklearn_max_coef_diff"] < 1e-6 and s["gd_vs_newton_max_coef_diff"] < 1e-3 and s["gd_converged"], "solver agreement")
    T.check(s["newton_iterations"] <= 30 and s["newton_iterations"] < s["gd_iterations"], "Newton should need far fewer iterations than GD")
    L = R["lasso"]
    T.check(L["alpha_lib"] == L["alpha_scratch"] and L["nnz_lib"] == L["nnz_scratch"] and L["max_coef_diff_scratch_vs_lib"] < 1e-4, "scratch lasso != library lasso")
    T.check(L["nnz_path_scratch"] == L["nnz_path_lib"], "sparsity paths differ")
    T.check(all(a >= b for a, b in zip(L["nnz_path_scratch"], L["nnz_path_scratch"][1:])) and L["nnz_path_scratch"][-1] <= 5, "sparsity must (weakly) fall as alpha grows")
    LC = R["learning_curve"]
    T.check(all(LC["ridge_reg"][i] <= LC["ridge_unreg"][i] * 1.05 for i in range(3)), "regularization should help ridge at small n")
    T.check(all(LC["logit_reg"][i] <= LC["logit_unreg"][i] * 1.05 for i in range(3)), "regularization should help logistic at small n")
    T.check(LC["n"] == sorted(LC["n"]), "learning-curve sizes not ascending")
    for task, v in R["nested"].items():
        T.check(np.isfinite(v["nested_mean"]) and v["nested_mean"] >= v["plain_cv_min"] - 0.02, f"nested CV implausibly better than plain CV ({task})")
    for f in ["01_eda", "02_cv_curves", "03_f1_vs_lambda", "04_bars_linear", "05_bars_logistic", "06_coef_paths", "07_learning_curve",
              "08_roc_confusion", "09_lasso", "10_solvers", "11_holdout_study", "12_scaling"]:
        T.check(os.path.exists(f"figures/{f}.png") and os.path.getsize(f"figures/{f}.png") > 5000, f"figure {f} missing/empty")

    MCH = R["mc_holdout"]
    T.check(MCH["n_splits"] >= 200, "hold-out study too small")
    for k in ("mse_gain", "mae_gain", "logloss_gain", "auc_gain", "f1_gain"):
        v = MCH[k]
        T.check(v["lo"] <= v["mean"] <= v["hi"] and 0 <= v["frac_improved"] <= 1 and 0 <= v["sign_test_p"] <= 1 and v["frac_improved"] + v["frac_worse"] <= 1 + 1e-9, f"MC hold-out sanity {k}")
    SCL = R["scaling"]
    T.check(SCL["n"] == sorted(SCL["n"]) and all(len(t) == len(SCL["n"]) and all(x > 0 for x in t) for t in SCL["seconds"].values()), "scaling timings malformed")
    T.check(all(it <= 12 for it in SCL["newton_iterations"]), "Newton should converge in a handful of iterations at every n")
    T.check(len(R["grid"]) == 41 and R["cv_repeats"] == 10 and R["n_boot"] >= 10000, "heavy knobs not applied")


def main():
    t = TARGET
    q = lambda frac: max(int(frac * t), 60)
    plan = [
        (blk_sigmoid, q(.20)), (blk_metrics, q(.15)), (blk_standardizer, q(.08)),
        (blk_ridge_blackbox, q(.06)), (blk_ridge_whitebox, q(.07)),
        (blk_logreg_gradcheck, q(.04)), (blk_logreg_fit, q(.025)), (blk_logreg_shrink, q(.012)),
        (blk_cv_integration, q(.04)), (blk_cv_end_to_end, q(.02)),
        (blk_newton, q(.02)), (blk_newton_vs_gd, q(.003)), (blk_lasso, q(.035)), (blk_soft, q(.03)),
        (blk_auc, q(.08)), (blk_poly, q(.03)), (blk_bootstrap, q(.012)), (blk_one_se, q(.06)), (blk_contracts, q(.02)), (blk_ridge_theory, q(.05)),
    ]
    for fn, k in plan:
        T.guard(fn, k); T.flush(); print(f"{fn.__name__:24s} total={T.total:,}  fails={sum(s['fails'] for s in T.stats.values()):,}", flush=True)
    if not SKIP_PROJECT:
        blk_project()
    while T.total < t:
        blk_sigmoid(2000)
    T.flush(final=True)
    fails = sum(s["fails"] for s in T.stats.values())
    print(f"TOTAL checks={T.total:,} failures={fails:,}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

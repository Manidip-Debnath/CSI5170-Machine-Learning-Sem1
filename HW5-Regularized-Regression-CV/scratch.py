"""From-scratch building blocks (NumPy only): standardizer, ridge, logistic regression, metrics.
Author: Manidip Debnath - CSI 5170/4170 Homework 5."""
import numpy as np


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd = np.where(self.sd == 0, 1.0, self.sd)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


class ScratchRidge:
    """Closed form: w = (X^T X + lam*I')^-1 X^T y ; I' leaves the bias unpenalized."""
    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, y):
        Xb = np.hstack([np.ones((len(X), 1)), X])
        if self.lam == 0:
            # unregularised: X^T X may be singular (collinear columns) -> minimum-norm least squares
            self.w = np.linalg.lstsq(Xb, y, rcond=None)[0]
            return self
        P = np.eye(Xb.shape[1]) * self.lam
        P[0, 0] = 0.0
        self.w = np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)
        return self

    def predict(self, X):
        return np.hstack([np.ones((len(X), 1)), X]) @ self.w


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class ScratchLogReg:
    """
    Minimises  (1/n) * sum log-loss  +  (lam / (2n)) * ||w||^2   (bias unpenalized)
    by batch gradient descent. Same objective sklearn optimises with C = 1/lam.
    """
    def __init__(self, lam, lr=None, n_iter=100000, tol=1e-13):
        # lr=None -> safe step 1/L, L = 0.25*sigma_max(X)^2/n + lam/n  (Lipschitz const. of the gradient)
        self.lam, self.lr, self.n_iter, self.tol = lam, lr, n_iter, tol

    def _loss(self, Xb, y, w):
        p = np.clip(sigmoid(Xb @ w), 1e-12, 1 - 1e-12)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return ll + self.lam / (2 * len(y)) * np.sum(w[1:] ** 2)

    def _grad(self, Xb, y, w):
        n = len(y)
        g = Xb.T @ (sigmoid(Xb @ w) - y) / n
        reg = self.lam * w / n
        reg[0] = 0.0
        return g + reg

    def fit(self, X, y):
        n = len(X)
        Xb = np.hstack([np.ones((n, 1)), X])
        self.w = np.zeros(Xb.shape[1])
        self.history = []
        prev = np.inf
        L = 0.25 * np.linalg.norm(Xb, 2) ** 2 / n + self.lam / n
        lr = self.lr if self.lr is not None else 1.0 / L
        self.converged = False
        for _ in range(self.n_iter):
            self.w = self.w - lr * self._grad(Xb, y, self.w)
            loss = self._loss(Xb, y, self.w)
            self.history.append(loss)
            if abs(prev - loss) < self.tol:
                self.converged = True
                break
            prev = loss
        return self

    def predict_proba(self, X):
        return sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ self.w)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def mse(y, p): return float(np.mean((y - p) ** 2))
def mae(y, p): return float(np.mean(np.abs(y - p)))
def acc(y, p): return float(np.mean(y == p))


def f1(y, p):
    tp = np.sum((y == 1) & (p == 1)); fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


# =====================================================================
# Advanced additions
# =====================================================================
from itertools import combinations_with_replacement


def log_loss(y, p, eps=1e-15):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return np.array([[np.sum((y == 0) & (p == 0)), np.sum((y == 0) & (p == 1))],
                     [np.sum((y == 1) & (p == 0)), np.sum((y == 1) & (p == 1))]])


def poly_features(X, degree=2):
    """All monomials of total degree 1..degree (same column order as sklearn PolynomialFeatures, no bias)."""
    d = X.shape[1]
    cols = [np.prod(X[:, list(c)], axis=1)
            for deg in range(1, degree + 1) for c in combinations_with_replacement(range(d), deg)]
    return np.column_stack(cols)


def roc_auc(y, s):
    """Rank-based (Mann-Whitney) AUC with average ranks for ties."""
    y = np.asarray(y); s = np.asarray(s, float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0
    ranks = avg_rank[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]; fps = 1 + distinct - tps
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


class ScratchLogRegNewton:
    """
    Same objective as ScratchLogReg, solved by Newton-Raphson (IRLS) with Armijo backtracking.
    H = X^T W X / n + P/n  (P = lam*I with bias unpenalized), converges in ~5-15 iterations.
    """
    def __init__(self, lam, n_iter=100, tol=1e-10, jitter=1e-9):
        self.lam, self.n_iter, self.tol, self.jitter = lam, n_iter, tol, jitter

    def _obj(self, Xb, y, w):
        p = np.clip(sigmoid(Xb @ w), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.lam / (2 * len(y)) * np.sum(w[1:] ** 2)

    def fit(self, X, y):
        n = len(X)
        Xb = np.hstack([np.ones((n, 1)), X]); d = Xb.shape[1]
        P = np.eye(d) * self.lam; P[0, 0] = 0.0
        w = np.zeros(d); self.history = [self._obj(Xb, y, w)]; self.converged = False
        for _ in range(self.n_iter):
            p = sigmoid(Xb @ w)
            g = Xb.T @ (p - y) / n + P @ w / n
            if np.max(np.abs(g)) < self.tol:
                self.converged = True
                break
            H = (Xb.T * (p * (1 - p))) @ Xb / n + P / n + self.jitter * np.eye(d)
            step = np.linalg.solve(H, g)
            dec = float(g @ step)                      # Newton decrement: ~2 x (objective - optimum)
            if dec < 1e-18:                            # below floating-point resolution of the objective
                self.converged = True
                break
            f0, t = self.history[-1], 1.0
            # Armijo backtracking; the 1e-15 slack stops rounding noise from rejecting good steps near the optimum
            while self._obj(Xb, y, w - t * step) > f0 - 1e-4 * t * dec + 1e-15 and t > 1e-12:
                t /= 2
            w = w - t * step
            self.history.append(self._obj(Xb, y, w))
        self.w = w
        return self

    def predict_proba(self, X):
        return sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ self.w)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


class ScratchLasso:
    """L1 regression by cyclic coordinate descent. Minimises (1/2n)||y - b - Xw||^2 + alpha*||w||_1 (b unpenalized)."""
    def __init__(self, alpha, n_iter=3000, tol=1e-10):
        self.alpha, self.n_iter, self.tol = alpha, n_iter, tol

    def fit(self, X, y):
        n, d = X.shape
        xm, ym = X.mean(0), y.mean()
        Xc, r = X - xm, y - ym
        col = (Xc ** 2).sum(0) / n
        w = np.zeros(d)
        self.n_cycles = 0
        for _ in range(self.n_iter):
            self.n_cycles += 1
            maxchg = 0.0
            for j in range(d):
                if col[j] == 0:
                    continue
                rho = Xc[:, j] @ r / n + col[j] * w[j]
                wj = soft_threshold(rho, self.alpha) / col[j]
                if wj != w[j]:
                    r += Xc[:, j] * (w[j] - wj)
                    maxchg = max(maxchg, abs(wj - w[j]) * np.sqrt(col[j]))
                    w[j] = wj
            if maxchg < self.tol:
                break
        self.coef_, self.intercept_ = w, ym - xm @ w
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def bootstrap(fn, arrays, n_boot=1000, seed=0):
    """Percentile bootstrap. Same seed -> same resamples, so results are paired across models."""
    n = len(arrays[0])
    idx = np.random.RandomState(seed).randint(0, n, (n_boot, n))
    return np.array([fn(*[a[i] for a in arrays]) for i in idx])


def ci(samples, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))


def one_se_rule(mean, std, n_splits, minimize=True):
    """Index of the best score and of the most regularized model within one standard error of it."""
    mean, std = np.asarray(mean), np.asarray(std)
    b = int(np.argmin(mean) if minimize else np.argmax(mean))
    se = std[b] / np.sqrt(n_splits)
    ok = np.where(mean <= mean[b] + se)[0] if minimize else np.where(mean >= mean[b] - se)[0]
    return b, int(ok.max())          # grid is ascending in lambda -> largest index = strongest regularization


def cv_evaluate(make_model, X, y, splitter, metrics, proba=False):
    """
    Own CV loop (sklearn only supplies fold indices). The scaler is fitted on each training fold only.
    metrics: {name: fn(y_true, model_output)}; model_output is predict() or predict_proba() if proba=True.
    Returns {name: (per_fold_validation_scores, per_fold_train_scores)}.
    """
    out = {k: ([], []) for k in metrics}
    for a, b in splitter.split(X, y):
        sc = Standardizer().fit(X[a])
        m = make_model().fit(sc.transform(X[a]), y[a])
        f = m.predict_proba if proba else m.predict
        pv, pt = f(sc.transform(X[b])), f(sc.transform(X[a]))
        for k, fn in metrics.items():
            out[k][0].append(fn(y[b], pv)); out[k][1].append(fn(y[a], pt))
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in out.items()}


# =====================================================================
# Ridge theory helpers: SVD path, effective degrees of freedom, closed-form LOOCV and GCV
# =====================================================================
def ridge_svd_path(Z, y, lambdas):
    """
    Whole ridge path from ONE SVD of the centred design:  w(lam) = V diag(s/(s^2+lam)) U^T y_c.
    Returns (intercepts, weights) with shapes (len(lambdas),), (len(lambdas), p). Intercept is unpenalized.
    """
    zm, ym = Z.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    uty = U.T @ (y - ym)
    W = np.array([Vt.T @ (s / (s ** 2 + lam) * uty) for lam in lambdas])
    B = np.array([ym - zm @ w for w in W])
    return B, W


def ridge_df(sv, lam):
    """Effective degrees of freedom of the weights: sum_i s_i^2 / (s_i^2 + lam)  (sv = singular values of centred Z)."""
    sv = np.asarray(sv, float)
    return float(np.sum(sv ** 2 / (sv ** 2 + lam)))


def _ridge_hat(Z, y, lam):
    Xb = np.hstack([np.ones((len(Z), 1)), Z])
    P = np.eye(Xb.shape[1]) * lam; P[0, 0] = 0.0
    M = np.linalg.solve(Xb.T @ Xb + P, Xb.T)            # (d x n)
    h = np.einsum("ij,ji->i", Xb, M)                    # diagonal of the hat matrix
    return y - Xb @ (M @ y), h


def ridge_loocv(Z, y, lam):
    """Exact leave-one-out CV MSE from a single fit (PRESS statistic): mean((e_i / (1 - h_ii))^2). Requires lam > 0."""
    e, h = _ridge_hat(Z, y, lam)
    return float(np.mean((e / (1 - h)) ** 2))


def ridge_gcv(Z, y, lam):
    """Generalized cross-validation: n * RSS / (n - tr(H))^2. Requires lam > 0."""
    e, h = _ridge_hat(Z, y, lam)
    n = len(y)
    return float(n * np.sum(e ** 2) / (n - h.sum()) ** 2)

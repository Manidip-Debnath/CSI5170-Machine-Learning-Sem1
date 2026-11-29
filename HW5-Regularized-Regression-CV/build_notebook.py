"""Author: Manidip Debnath. Builds HW5.ipynb (master notebook) from hw5.py + scratch.py + advanced-analysis cells. Self-contained."""
import re
import nbformat as nbf

src = open("hw5.py").read().split("\n")
scratch = open("scratch.py").read()

sections, i, cur = [], 0, {"title": "Setup", "lines": []}
while i < len(src):
    if src[i].startswith("# =====") and i + 2 < len(src) and src[i + 2].startswith("# ====="):
        sections.append(cur); cur = {"title": src[i + 1].lstrip("# ").strip(), "lines": []}; i += 3; continue
    cur["lines"].append(src[i]); i += 1
sections.append(cur)
doc_end = sections[0]["lines"].index('"""', 1) + 1
prelude = "\n".join(sections[0]["lines"][doc_end:]).strip()


def fix(code):
    code = code.replace('matplotlib.use("Agg")\n', "").replace("plt.close()", "plt.show()")
    code = code.replace('subprocess.run([sys.executable, "make_report.py"], check=False)           # autosave: regenerate REPORT.md / REPORT.pdf', "")
    return code.strip()


TITLE = {
    "Setup": ("setup", "0. Setup, constants, λ grid"),
    "PART 1 - Data, preprocessing, exploration": ("part1", "1. Data, preprocessing, exploration (Part 1)"),
    "PART 2 (library) and PART 3 (scratch): grid search with repeated 5-fold CV": ("part23", "2. Grid search with repeated 5-fold CV - library and scratch (Parts 2-3)"),
    "Final fits on the training split, evaluation on the held-out test split": ("part4a", "3. Final fits, test-set evaluation, bootstrap CIs, solver comparison (Part 4)"),
    "Figures: CV curves, F1 vs lambda, bars, ROC": ("part4b", "4. Visualizations: CV curves, bar charts, ROC (Part 4)"),
    "Coefficient paths (scratch models)": ("part5a", "5. How λ shrinks the weights (Part 5)"),
    "Lasso (L1) from scratch vs library, poly2 features": ("part5b", "6. L1 (lasso) vs L2 (ridge) (Part 5)"),
    "Learning curve: how much does regularization help as the training set grows?": ("part5c", "7. When does regularization matter? Learning curve (Part 5)"),
    "Nested CV: unbiased estimate of the whole \"tune lambda then evaluate\" procedure (scratch, poly2)": ("part5d", "8. Nested cross-validation (Part 5)"),
    "Monte-Carlo hold-out study: 200 random 80/20 splits (removes the dependence on one 268-row test set)": ("part5e", "8b. Monte-Carlo hold-out study: 200 random splits (Part 5)"),
    "Scaling benchmark: runtime of each solver as the number of rows grows (44 features)": ("part5f", "8c. Computational scaling benchmark"),
}
INTRO = {
    "setup": "Imports, constants and the **λ grid** shared by ridge and logistic regression (41 values, `logspace(-2, 4)`). CV = 5 folds x 10 repeats = 50 validation scores per λ.",
    "part1": "**Medical Insurance Costs** (`insurance.csv`, Lantz - *Machine Learning with R*; also on Kaggle as \"Medical Cost Personal Datasets\"; source: https://github.com/stedy/Machine-Learning-with-R-datasets). No missing values; **1 exact duplicate row is removed before splitting** (it could leak between train and test). Regression target `log(charges)` (right-skewed); "
             "classification target *top-quartile cost* (uses only legitimate predictors - no charges-derived feature). Two feature sets: **base** (8 features) and **poly2** (44 degree-<=2 terms; collinear - where ridge matters). "
             "Standardization is fitted on training folds only.",
    "part23": "For every λ the library (`GridSearchCV`) and the from-scratch code (`scratch.cv_evaluate`, own loop) are scored on the **same folds**. Ridge is chosen by CV MSE, logistic regression by CV log-loss. "
              "Two choices are kept: **λ\\*** (lowest error) and the **1-SE rule** (largest λ within one standard error of the best).",
    "part4a": "Four models per task and feature set: unregularized, library λ\\*, scratch λ\\*, scratch 1-SE. Metrics: MAE, MSE, R² / accuracy, F1, ROC-AUC, log-loss - each computed by hand **and** by scikit-learn (they agree). "
              "95% bootstrap CIs and *paired* bootstrap tests (same resamples for every model) say whether regularization helps **significantly**. Finally the two scratch logistic solvers (gradient descent vs Newton) are compared.",
    "part4b": "CV curves, F1/accuracy vs λ, **bar charts** with bootstrap CI whiskers (zero-based axes), ROC curves and the confusion matrix.",
    "part5a": "Coefficient paths from the scratch models: a larger λ pulls every weight toward 0.",
    "part5b": "Scratch coordinate descent with soft-thresholding vs scikit-learn `Lasso`: same sparsity path, similar accuracy, sparse models possible.",
    "part5c": "Re-fit on random subsamples of size n with 44 features. Regularization is a *variance* control: its benefit is huge for small n and vanishes for large n.",
    "part5e": "A single 268-row test set is one random draw, so the *gain from tuned regularization* is re-estimated on **200 random stratified 80/20 splits** (λ re-tuned by inner 5-fold CV every time). Reports mean gain, 95% CI, share of splits improved and an exact sign test.",
    "part5f": "Wall-clock training time of the scratch and scikit-learn solvers as n grows to 100,000 rows (44 features) - confirms the O(n p²) cost of ridge / Newton and the slowness of gradient descent.",
    "part5d": "The outer 5-fold evaluates the whole procedure \"choose λ by inner 5-fold CV, then fit\"; compared with the plain CV minimum it measures the optimism of tuning on the same data.",
}

cells, toc = [], []


def md(s, anchor=None, toc_title=None):
    if anchor:
        s = f'<a id="{anchor}"></a>\n\n' + s
        toc.append((anchor, toc_title))
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s): cells.append(nbf.v4.new_code_cell(s))


# ------------------------------------------------------------------ build
md("## From-scratch building blocks (Part 3)\n\nThe cell below writes `scratch.py` (**NumPy only**): standardizer, ridge (closed form + SVD path + LOOCV/GCV), logistic regression (**gradient descent** and **Newton/IRLS**), "
   "lasso (coordinate descent), polynomial features, ROC-AUC, bootstrap, 1-SE rule and the cross-validation loop. Every function is verified by the randomized test-suite (section 12).",
   "scratch", "From-scratch building blocks")
code("%%writefile scratch.py\n" + scratch.rstrip())

md("## Data download (only if the CSV is missing)")
code('import os, urllib.request\nos.makedirs("data", exist_ok=True)\nif not os.path.exists("data/insurance.csv"):\n'
     '    urllib.request.urlretrieve("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv", "data/insurance.csv")\n'
     'print(open("data/insurance.csv").read()[:120])')

sid, stitle = TITLE["Setup"]
md("## " + stitle + "\n\n" + INTRO[sid], sid, stitle)
code("%matplotlib inline\nimport importlib, time, platform; importlib.invalidate_caches()\nT_START = time.time()\n" + fix(prelude))

for s in sections[1:]:
    sid, stitle = TITLE[s["title"]]
    md("## " + stitle + "\n\n" + INTRO[sid], sid, stitle)
    for p in re.split(r"\n(?=# ---- )", "\n".join(s["lines"])):
        p = p.strip("\n")
        if not p.strip(): continue
        if p.startswith("# ---- "):
            first, rest = p.split("\n", 1)
            md("**" + first[7:].strip()[0].upper() + first[7:].strip()[1:] + "**")
            p = rest
        code(fix(p))

# =================================================================== ADVANCED
md("""## 9. Advanced analyses

Sections 9.1-9.6 go beyond the assignment and explain *why* the results look the way they do. All numerics come from the tested `scratch.py` helpers.""", "advanced", "9. Advanced analyses (theory, LOOCV/GCV, bias-variance, calibration, explorer)")

md(r"""### 9.1 Theory in five lines

* **Ridge** minimizes $\|y-b\mathbf 1-Xw\|_2^2+\lambda\|w\|_2^2$ (bias $b$ unpenalized) $\Rightarrow\; \hat w=(X^\top X+\lambda I)^{-1}X^\top y$.
* **SVD view.** With $X_c=U\,\mathrm{diag}(\sigma)\,V^\top$ the fit is $\hat w=\sum_i \frac{\sigma_i}{\sigma_i^2+\lambda}\,(u_i^\top y_c)\,v_i$: each direction is multiplied by the shrinkage factor $\frac{\sigma_i^2}{\sigma_i^2+\lambda}\in(0,1)$ - directions with small $\sigma_i$ (collinear features) are killed first, which is why ridge stabilizes collinear designs.
* **Effective degrees of freedom** $\mathrm{df}(\lambda)=\sum_i\frac{\sigma_i^2}{\sigma_i^2+\lambda}$ falls from the rank ($\lambda\to0$) to $0$ ($\lambda\to\infty$); $\operatorname{tr}(H)=1+\mathrm{df}$.
* **Bayesian reading.** Ridge is the MAP estimate under $w\sim\mathcal N(0,\tau^2I)$ with noise variance $\sigma^2$: $\lambda=\sigma^2/\tau^2$. L2-logistic regression is the same with a Bernoulli likelihood; lasso corresponds to a Laplace prior.
* **Closed-form LOOCV.** For a linear smoother, leave-one-out residuals are $e_i/(1-h_{ii})$, so exact LOOCV needs **one** fit instead of $n$; GCV replaces $h_{ii}$ by $\operatorname{tr}(H)/n$.
* **Logistic regression** (mean log-loss + $\tfrac{\lambda}{2n}\|w\|^2$): gradient $\tfrac1n X^\top(\sigma(Xw)-y)+\tfrac{\lambda}{n}w$, Hessian $\tfrac1n X^\top WX+\tfrac{\lambda}{n}I$ with $W=\operatorname{diag}(p_i(1-p_i))$ - Newton solves $H\,\Delta=g$ each step.""",
   "adv1", "9.1 Theory")

md("### 9.2 Whole ridge path from one SVD, singular spectrum, effective degrees of freedom", "adv2", "9.2 SVD path and effective degrees of freedom")
code('''Z2 = S.Standardizer().fit(Xp2).transform(Xp2)                    # standardized poly2 training features (n x 44)
lams_d = np.logspace(-2, 4, 121)
b_path, W_path = S.ridge_svd_path(Z2, yr_tr, lams_d)               # 121 ridge fits from ONE SVD
for lam_ in (0.1, 3.16, 100.0):                                    # verify against the closed-form scratch ridge
    k = int(np.argmin(np.abs(np.log10(lams_d) - np.log10(lam_))))
    ref = S.ScratchRidge(lams_d[k]).fit(Z2, yr_tr)
    assert np.allclose(W_path[k], ref.w[1:], atol=1e-7) and abs(b_path[k] - ref.w[0]) < 1e-7
print("SVD path == closed-form ridge at 3 checkpoints  [OK]")
sv = np.linalg.svd(Z2 - Z2.mean(0), compute_uv=False)
rank = int(np.sum(sv > 1e-8 * sv[0]))
print(f"design has {Z2.shape[1]} columns but numerical rank {rank}: squares of 0/1 dummies duplicate the dummies themselves and cross-products of the mutually exclusive region dummies are always 0 - ridge makes this fit well-posed")
dfp = np.array([S.ridge_df(sv, l) for l in lams_d]); lam_star = BEST["poly2"]["linear"]["scratch"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].semilogy(sv[:rank], "o-", ms=3); ax[0].set_title(f"Singular values (rank {rank})"); ax[0].set_xlabel("index"); ax[0].grid(alpha=.3)
for j in [0, 5, 12, 20, 30, rank - 1]:
    ax[1].semilogx(lams_d, sv[j] ** 2 / (sv[j] ** 2 + lams_d), label=f"σ={sv[j]:.2g}")
ax[1].set_title("Shrinkage factor σ²/(σ²+λ) per direction"); ax[1].set_xlabel("λ"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ax[2].semilogx(lams_d, dfp, lw=2); ax[2].axvline(lam_star, color="C1", ls="--", label=f"λ*={lam_star:g}  (df={S.ridge_df(sv, lam_star):.1f})")
ax[2].axhline(rank, color="gray", ls=":"); ax[2].set_title("Effective degrees of freedom"); ax[2].set_xlabel("λ"); ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.show()
print(f"At the CV-chosen lambda the model uses {S.ridge_df(sv, lam_star):.1f} effective parameters out of {rank}.")''')

md("### 9.3 Exact LOOCV and GCV in closed form vs 5x10-fold CV", "adv3", "9.3 Closed-form LOOCV and GCV")
code('''lam_dense = np.logspace(-2, 4, 121)
loo = np.array([S.ridge_loocv(Z2, yr_tr, l) for l in lam_dense]); gcv = np.array([S.ridge_gcv(Z2, yr_tr, l) for l in lam_dense])
# brute-force proof: refit n times at one lambda and compare with the one-fit formula
lam_chk = 1.0; t0 = time.time()
brute = np.mean([(yr_tr[i] - S.ScratchRidge(lam_chk).fit(np.delete(Z2, i, 0), np.delete(yr_tr, i)).predict(Z2[i:i + 1])[0]) ** 2 for i in range(len(yr_tr))])
fast = S.ridge_loocv(Z2, yr_tr, lam_chk)
print(f"LOOCV at lambda={lam_chk}: brute force ({len(yr_tr)} refits) = {brute:.8f}   closed form (1 fit) = {fast:.8f}   [{'OK' if abs(brute - fast) < 1e-8 else 'MISMATCH'}]")
assert abs(brute - fast) < 1e-8
cvm = CV["poly2"]["linear"]["scratch"]["mse"]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.errorbar(LAMBDAS, cvm["mean"], yerr=cvm["std"], fmt="o-", color="C0", capsize=3, label="repeated 5x10-fold CV (±sd)")
ax.plot(lam_dense, loo, "-", color="C1", lw=2, label="exact LOOCV (closed form)"); ax.plot(lam_dense, gcv, "--", color="C2", lw=2, label="GCV")
for nm, c, col in (("LOOCV", loo, "C1"), ("GCV", gcv, "C2")): ax.axvline(lam_dense[np.argmin(c)], color=col, alpha=.4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("λ"); ax.set_ylabel("MSE (log-charges)"); ax.grid(alpha=.3, which="both"); ax.legend()
ax.set_title("Three estimates of generalization error vs λ (poly2 ridge)"); plt.tight_layout(); plt.show()
print(f"argmin lambda  ->  5x10 CV: {LAMBDAS[np.argmin(cvm['mean'])]:.3g}   LOOCV: {lam_dense[np.argmin(loo)]:.3g}   GCV: {lam_dense[np.argmin(gcv)]:.3g}")
print("All three agree that anything in the flat region (lambda <~ 10) is equivalent; LOOCV/GCV needed 1 fit per lambda instead of 50 (5x10 CV) or n (brute-force LOO).")''')

md("### 9.4 Empirical bias-variance decomposition vs λ", "adv4", "9.4 Bias-variance decomposition")
code('''def bias_variance(n_train, B=500, seed=0):
    """Draw B independent training sets of size n_train, fit ridge for every lambda, evaluate on the fixed test set.
    total = mean((pred - y)^2) = [bias^2 + irreducible noise] + variance  (exact identity)."""
    rng = np.random.RandomState(seed); preds = {l: [] for l in LAMBDAS}
    for _ in range(B):
        ii = rng.choice(len(tr), n_train, replace=False)
        sc = S.Standardizer().fit(Xp2[ii]); Z, Zt = sc.transform(Xp2[ii]), sc.transform(Xp2te)
        for l in LAMBDAS: preds[l].append(S.ScratchRidge(l).fit(Z, yr_tr[ii]).predict(Zt))
    out = []
    for l in LAMBDAS:
        A = np.array(preds[l]); out.append((((A.mean(0) - yr_te) ** 2).mean(), A.var(0).mean(), ((A - yr_te) ** 2).mean()))
    return np.array(out)

fig, ax = plt.subplots(1, 3, figsize=(20, 4.6)); BV = {}
for a, n_ in zip(ax, (40, 120, 240)):
    BV[n_] = bias_variance(n_); assert np.allclose(BV[n_][:, 0] + BV[n_][:, 1], BV[n_][:, 2])
    a.plot(LAMBDAS, BV[n_][:, 0], "o-", label="bias² + noise"); a.plot(LAMBDAS, BV[n_][:, 1], "s-", label="variance"); a.plot(LAMBDAS, BV[n_][:, 2], "k--", lw=2, label="total test MSE")
    a.axvline(LAMBDAS[np.argmin(BV[n_][:, 2])], color="gray", alpha=.5); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("λ"); a.grid(alpha=.3, which="both"); a.legend()
    a.set_title(f"Bias-variance trade-off, n = {n_} training rows, 44 features (500 training sets)")
plt.tight_layout(); plt.show()
for n_ in BV:
    j = int(np.argmin(BV[n_][:, 2])); print(f"n={n_:3d} (test-set argmin, descriptive only - not used to pick the final model): best lambda={LAMBDAS[j]:.3g}; variance falls {BV[n_][0, 1]:.3f} -> {BV[n_][j, 1]:.3f}, bias² rises {BV[n_][0, 0]:.3f} -> {BV[n_][j, 0]:.3f}; "
          f"total {BV[n_][0, 2]:.3f} -> {BV[n_][j, 2]:.3f}")''')

md("### 9.5 Calibration, Brier score, and why F1 collapses at large λ (threshold tuning)", "adv5", "9.5 Calibration and threshold tuning")
code('''sc_c = S.Standardizer().fit(Xp2); Ztr_c, Zte_c = sc_c.transform(Xp2), sc_c.transform(Xp2te)
fits = {l: S.ScratchLogRegNewton(l).fit(Ztr_c, yc_tr) for l in LAMBDAS}
thr_grid = np.linspace(0.02, 0.9, 89); rows = []
for l, m in fits.items():
    ptr, pte = m.predict_proba(Ztr_c), m.predict_proba(Zte_c)
    thr = thr_grid[np.argmax([S.f1(yc_tr, (ptr >= t).astype(int)) for t in thr_grid])]      # threshold chosen on TRAIN only
    rows.append(dict(lam=l, AUC=S.roc_auc(yc_te, pte), F1_at_0_5=S.f1(yc_te, (pte >= .5).astype(int)), thr=thr,
                     F1_tuned=S.f1(yc_te, (pte >= thr).astype(int)), Brier=np.mean((pte - yc_te) ** 2), mean_p=pte.mean()))
TH = pd.DataFrame(rows).set_index("lam")
lam_c = BEST["poly2"]["logistic"]["scratch"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); edges = np.linspace(0, 1, 9)
for l, c in ((1e-4, "gray"), (lam_c, "C1"), (1e3, "C3")):
    p = S.ScratchLogRegNewton(l).fit(Ztr_c, yc_tr).predict_proba(Zte_c); xs, ys = [], []
    order = np.argsort(p)
    for grp in np.array_split(order, 5):                       # 5 equal-count bins (~54 test rows each) -> less noisy than equal-width bins
        xs.append(p[grp].mean()); ys.append(yc_te[grp].mean())
    ax[0].plot(xs, ys, "o-", color=c, label=f"λ={l:g}  Brier={np.mean((p - yc_te) ** 2):.3f}")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("mean predicted probability"); ax[0].set_ylabel("observed frequency"); ax[0].set_title("Reliability diagram (test set, 5 equal-count bins)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].semilogx(TH.index, TH["F1_at_0_5"], "o-", label="F1 @ threshold 0.5"); ax[1].semilogx(TH.index, TH["F1_tuned"], "s-", label="F1 @ train-tuned threshold")
ax[1].semilogx(TH.index, TH["AUC"], "^--", color="gray", label="AUC (threshold-free)")
ax[1].set_xlabel("λ"); ax[1].set_title("Large λ shrinks probabilities, not the ranking"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
display(TH.loc[sorted({LAMBDAS[0], lam_c, *[LAMBDAS[int(np.argmin(np.abs(np.log10(LAMBDAS) - e)))] for e in (0, 2, 3, 4)]})].round(3))
print("Reading: at large lambda every probability collapses toward the prevalence (~0.25) so F1@0.5 = 0, but AUC stays high - the ranking is intact and a lower threshold recovers F1. Caveats: a train-tuned threshold does not always help (it lowers F1 at small lambda, where it overfits the training set), and test AUC keeps rising to lambda~10^2-10^3 although CV log-loss (the selection criterion) prefers lambda~0.6 - the selection metric matters.")''')

md("### 9.6 Interactive λ explorer (run in Jupyter / VS Code)", "adv6", "9.6 Interactive λ explorer")
code('''try:
    import ipywidgets as widgets
    top = np.argsort(-np.abs(W_path[0]))[:10]; Zte2 = S.Standardizer().fit(Xp2).transform(Xp2te)
    def explore(log10_lam=0.0):
        lam = 10 ** log10_lam; b, W = S.ridge_svd_path(Z2, yr_tr, [lam]); pred = Zte2 @ W[0] + b[0]
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
        ax[0].barh([POLY_NAMES[k][:34] for k in top][::-1], W[0][top][::-1], color="C0"); ax[0].set_xlim(-0.4, 0.8); ax[0].set_title("Top-10 ridge weights (standardized)")
        ax[1].semilogx(lams_d, dfp, color="gray"); ax[1].axvline(lam, color="C3"); ax[1].set_title("effective df"); ax[1].set_xlabel("λ")
        plt.suptitle(f"λ = {lam:.3g}   test MSE = {S.mse(yr_te, pred):.4f}   test R² = {1 - np.sum((yr_te - pred) ** 2) / np.sum((yr_te - yr_te.mean()) ** 2):.3f}   df = {S.ridge_df(sv, lam):.1f}")
        plt.tight_layout(); plt.show()
    widgets.interact(explore, log10_lam=widgets.FloatSlider(min=-2, max=4, step=0.25, value=0.0, description="log10 λ", continuous_update=False))
except Exception as e:                                           # widgets are optional
    print("ipywidgets not available:", e)''')

# ---------------------------------------------------------------- verification dashboard
md("""## 10. Self-verification dashboard

A fast randomized spot-check of every from-scratch component against scikit-learn / brute force / optimality conditions (~10,000 runs). The **full** suite (`run_tests.py`, 300,000+ checks incl. black-box/white-box/integration) and **mutation testing** (`mutation_test.py`: injected bugs must be caught) are summarized below.""",
   "verify", "10. Self-verification dashboard")
code('''from sklearn.linear_model import LogisticRegression, Lasso, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import KFold
rg = np.random.RandomState(123); rows = []
def run(kind, name, n, fn):
    ok = 0
    for _ in range(n):
        try: ok += bool(fn())
        except Exception: pass
    rows.append((kind, name, n, ok, "PASS" if ok == n else "FAIL"))
def reg(n=None, d=None):
    n, d = n or rg.randint(10, 60), d or rg.randint(1, 6); X = S.Standardizer().fit(rg.randn(n, d)).transform(rg.randn(n, d)); return X, X @ rg.randn(d) + rg.randn(n)
def clf():
    n, d = rg.randint(60, 120), rg.randint(2, 5); X = rg.randn(n, d); y = (X @ rg.randn(d) + rg.randn(n) * .5 > 0).astype(int); f = rg.rand(n) < .15; return X, np.where(f, 1 - y, y)

def c_ridge():  X, y = reg(); l = 10 ** rg.uniform(-2, 3); return np.allclose(S.ScratchRidge(l).fit(X, y).predict(X), Ridge(alpha=l).fit(X, y).predict(X), atol=1e-6)
def c_svd():    X, y = reg(); l = 10 ** rg.uniform(-2, 3); b, W = S.ridge_svd_path(X, y, [l]); r = S.ScratchRidge(l).fit(X, y); return np.allclose(W[0], r.w[1:], atol=1e-7) and abs(b[0] - r.w[0]) < 1e-7
def c_loo():
    X, y = reg(n=rg.randint(10, 25)); l = 10 ** rg.uniform(-2, 2)
    bf = np.mean([(y[i] - S.ScratchRidge(l).fit(np.delete(X, i, 0), np.delete(y, i)).predict(X[i:i + 1])[0]) ** 2 for i in range(len(y))]); return abs(bf - S.ridge_loocv(X, y, l)) < 1e-8 * max(1, bf)
def c_newton(): X, y = clf(); l = 10 ** rg.uniform(-1, 3); m = S.ScratchLogRegNewton(l).fit(X, y); r = LogisticRegression(C=1 / l, tol=1e-12, max_iter=50000).fit(X, y); return np.max(np.abs(m.w[1:] - r.coef_.ravel())) < 1e-4
def c_gd():     X, y = clf(); l = 10 ** rg.uniform(-1, 3); return np.max(np.abs(S.ScratchLogReg(l).fit(X, y).w - S.ScratchLogRegNewton(l).fit(X, y).w)) < 5e-3
def c_grad():
    X, y = clf(); m = S.ScratchLogReg(10 ** rg.uniform(-2, 3)); Xb = np.hstack([np.ones((len(X), 1)), X]); w = rg.randn(Xb.shape[1]); h = 1e-6
    num = np.array([(m._loss(Xb, y, w + h * e) - m._loss(Xb, y, w - h * e)) / (2 * h) for e in np.eye(len(w))]); return np.max(np.abs(m._grad(Xb, y, w) - num)) < 1e-5
def c_lasso():  X, y = reg(n=rg.randint(30, 80)); a = 10 ** rg.uniform(-3, -.5); return np.max(np.abs(S.ScratchLasso(a, tol=1e-13, n_iter=50000).fit(X, y).coef_ - Lasso(alpha=a, tol=1e-13, max_iter=300000).fit(X, y).coef_)) < 1e-5
def c_auc():    n = rg.randint(6, 100); y = rg.randint(0, 2, n); y[:2] = [0, 1]; s = np.round(rg.randn(n) + y, 1); return abs(S.roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12
def c_poly():   X = rg.randn(rg.randint(2, 20), rg.randint(1, 5)); return np.allclose(S.poly_features(X, 2), PolynomialFeatures(2, include_bias=False).fit_transform(X))
def c_boot():   a = rg.randn(30); s = rg.randint(10 ** 6); return np.array_equal(S.bootstrap(S.mse, [a, a + 1], 30, s), S.bootstrap(S.mse, [a, a + 1], 30, s))
def c_1se():    m = rg.rand(9); sd = rg.rand(9) * .3; b, j = S.one_se_rule(m, sd, 15); return b == np.argmin(m) and j >= b and m[j] <= m[b] + sd[b] / np.sqrt(15) + 1e-12 and np.all(m[j + 1:] > m[b] + sd[b] / np.sqrt(15))
def c_leak():
    X, y = reg(n=60, d=3); kf = KFold(5, shuffle=True, random_state=0); l = 3.0
    a = S.cv_evaluate(lambda: S.ScratchRidge(l), X, y, kf, {"mse": S.mse})["mse"][0]
    ref = [S.mse(y[b_], S.ScratchRidge(l).fit(S.Standardizer().fit(X[a_]).transform(X[a_]), y[a_]).predict(S.Standardizer().fit(X[a_]).transform(X[b_]))) for a_, b_ in kf.split(X)]
    return np.allclose(a, ref)
for kind, name, n, fn in [("ridge", "closed form == sklearn Ridge", 1000, c_ridge), ("ridge", "SVD path == closed form", 1000, c_svd), ("ridge", "closed-form LOOCV == brute-force LOO", 300, c_loo),
                          ("logistic", "Newton == sklearn (coef 1e-4)", 500, c_newton), ("logistic", "gradient descent == Newton", 150, c_gd), ("logistic", "analytic gradient == finite differences", 1000, c_grad),
                          ("lasso", "coordinate descent == sklearn Lasso", 400, c_lasso), ("metrics", "ROC-AUC == sklearn (with ties)", 1500, c_auc), ("features", "polynomial features == sklearn", 1000, c_poly),
                          ("inference", "bootstrap reproducible (paired)", 500, c_boot), ("inference", "1-SE rule within one SE", 1500, c_1se), ("cv", "scaler fitted on train fold only (no leakage)", 300, c_leak)]:
    run(kind, name, n, fn)
VER = pd.DataFrame(rows, columns=["component", "property checked", "runs", "passed", "status"]); display(VER)
assert (VER["status"] == "PASS").all(); print(f"{VER['runs'].sum():,} randomized spot-checks, all passed.")
# library vs scratch agreement on the real results
for fs in FS:
    for task in ("linear", "logistic"):
        assert BEST[fs][task]["lib"] == BEST[fs][task]["scratch"], (fs, task)
assert max(R["coef_check"].values()) < 1e-4
print("library and scratch select identical lambda in all 4 settings; max coefficient gap vs scikit-learn =", f"{max(R['coef_check'].values()):.1e}")''')
code('from IPython.display import Markdown\n# Summaries of the full test suite and mutation run (generated by run_tests.py / mutation_test.py). If the files are next to the\n# notebook the live versions are shown; otherwise the embedded copies below are used, so this section never depends on extra files.\nEMBEDDED = {"TEST_REPORT.md": \'# Test report (FINAL)\\n\\n- Checks executed: **310,406** (target 300,000)\\n- Failures: **0**\\n- Elapsed: 240s\\n\\n| Block | Type | Checks | Failures | Pass rate |\\n|---|---|---:|---:|---:|\\n| U1 sigmoid | unit / white-box | 60,000 | 0 | 100.00% |\\n| U2 metrics vs sklearn | unit / black-box | 45,000 | 0 | 100.00% |\\n| U3 standardizer | unit / white-box | 24,000 | 0 | 100.00% |\\n| R1 ridge vs sklearn | black-box | 18,000 | 0 | 100.00% |\\n| R2 ridge properties | white-box | 16,800 | 0 | 100.00% |\\n| L1 logistic gradient check | white-box | 6,000 | 0 | 100.00% |\\n| L2 logistic fit: finite / monotone / vs sklearn | black-box + white-box | 7,500 | 0 | 100.00% |\\n| L3 logistic shrinkage over lambda grid | white-box | 3,600 | 0 | 100.00% |\\n| I1 CV splits & no-leakage | integration | 12,000 | 0 | 100.00% |\\n| I2 cv_evaluate vs sklearn pipelines | integration | 6,000 | 0 | 100.00% |\\n| N1 Newton logistic vs sklearn / KKT | black-box + white-box | 6,000 | 0 | 100.00% |\\n| N2 Newton vs gradient descent agree | black-box | 900 | 0 | 100.00% |\\n| K1 lasso (coordinate descent) vs sklearn / KKT | black-box + white-box | 10,500 | 0 | 100.00% |\\n| K2 soft-threshold operator | unit / white-box | 9,000 | 0 | 100.00% |\\n| A1 ROC-AUC vs sklearn (with ties) | unit / black-box | 24,000 | 0 | 100.00% |\\n| P1 polynomial features vs sklearn | unit / black-box | 9,000 | 0 | 100.00% |\\n| B1 bootstrap CI properties | unit / white-box | 3,601 | 0 | 100.00% |\\n| O1 one-standard-error rule | unit / white-box | 18,000 | 0 | 100.00% |\\n| X1 API contracts & edge cases | unit / white-box | 7,000 | 0 | 100.00% |\\n| V1 ridge SVD path / df / LOOCV / GCV | white-box + black-box | 23,324 | 0 | 100.00% |\\n| I3 real-data pipeline sanity | integration / black-box | 181 | 0 | 100.00% |\',\n            "MUTATION_REPORT.md": \'# Mutation testing report\\n\\nMutants killed so far: **23 / 23** of 23\\n\\n| # | Injected bug | Result | Caught by | Time |\\n|---:|---|---|---|---:|\\n| 1 | ridge penalizes the bias term | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |\\n| 2 | ridge: lambda divided by n | KILLED | R1 ridge vs sklearn, R2 ridge properties, I2 cv_evaluate vs sklearn pipelines | 6s |\\n| 3 | logistic GD: bias gets penalized | KILLED | L1 logistic gradient check, L2 logistic fit: finite / monotone / vs sklearn, N2 Newton vs gradient descent agree | 4s |\\n| 4 | logistic GD: fixed step size 0.5 (the original divergence bug) | KILLED | L2 logistic fit: finite / monotone / vs sklearn, L3 logistic shrinkage over lambda grid, N2 Newton vs gradient descent agree | 9s |\\n| 5 | sigmoid without overflow protection | KILLED | U1 sigmoid | 5s |\\n| 6 | standardizer uses ddof=1 | KILLED | U3 standardizer, I2 cv_evaluate vs sklearn pipelines | 6s |\\n| 7 | F1 formula missing factor 2 | KILLED | U2 metrics vs sklearn | 7s |\\n| 8 | MSE computed as MAE | KILLED | U2 metrics vs sklearn, I2 cv_evaluate vs sklearn pipelines | 6s |\\n| 9 | accuracy off by one sample | KILLED | U2 metrics vs sklearn | 7s |\\n| 10 | lasso threshold doubled | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT | 6s |\\n| 11 | soft-threshold without dead zone | KILLED | K1 lasso (coordinate descent) vs sklearn / KKT, K2 soft-threshold operator | 10s |\\n| 12 | AUC ignores ties (max rank) | KILLED | A1 ROC-AUC vs sklearn (with ties) | 7s |\\n| 13 | AUC reversed | KILLED | A1 ROC-AUC vs sklearn (with ties) | 6s |\\n| 14 | CV leakage: scaler fitted on ALL rows | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |\\n| 15 | Newton gradient missing 1/n on penalty | KILLED | I2 cv_evaluate vs sklearn pipelines, N1 Newton logistic vs sklearn / KKT, N2 Newton vs gradient descent agree | 22s |\\n| 16 | one-SE rule picks smallest instead of largest lambda | KILLED | O1 one-standard-error rule | 6s |\\n| 17 | polynomial features drop the top degree | KILLED | P1 polynomial features vs sklearn | 6s |\\n| 18 | bootstrap not reproducible (breaks pairing) | KILLED | B1 bootstrap CI properties | 6s |\\n| 19 | ridge: lambda=0 fallback removed | KILLED | R1 ridge vs sklearn | 6s |\\n| 20 | effective df uses s instead of s^2 | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |\\n| 21 | LOOCV without leverage correction | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |\\n| 22 | SVD path loses intercept recentering | KILLED | V1 ridge SVD path / df / LOOCV / GCV | 6s |\\n| 23 | log-loss sign error | KILLED | I2 cv_evaluate vs sklearn pipelines | 6s |\'}\nfor f in ["TEST_REPORT.md", "MUTATION_REPORT.md"]:\n    txt = open(f).read() if os.path.exists(f) else EMBEDDED[f] + "\\n\\n*(embedded copy - run `python run_tests.py` / `python mutation_test.py` to regenerate)*"\n    display(Markdown(txt))\n')

# ---------------------------------------------------------------- executive dashboard
md("## 11. Results dashboard", "dash", "11. Results dashboard")
code('''rl = [dict(features=fs, model=m, MAE=v["MAE_manual"], MSE=v["MSE_manual"], R2=v["R2"], **{"MAE_$": v["MAE_dollars"]}) for fs in FS for m, v in R["linear"][fs].items()]
rc = [dict(features=fs, model=m, Accuracy=v["Accuracy_manual"], F1=v["F1_manual"], AUC=v["AUC_manual"], LogLoss=v["LogLoss_manual"]) for fs in FS for m, v in R["logistic"][fs].items()]
DL, DC = pd.DataFrame(rl).set_index(["features", "model"]), pd.DataFrame(rc).set_index(["features", "model"])
try:
    display(DL.style.format("{:.4f}").format({"MAE_$": "{:,.0f}"}).background_gradient(cmap="Greens_r", subset=["MSE", "MAE"]).set_caption("Ridge regression - held-out test set"))
    display(DC.style.format("{:.4f}").background_gradient(cmap="Greens", subset=["F1", "AUC", "Accuracy"]).set_caption("Logistic regression (top-quartile cost) - held-out test set"))
except Exception: display(DL.round(4)); display(DC.round(4))
sig = [(fs, k, v["mean_gain"], v["lo"], v["hi"]) for fs in FS for t in ("linear", "logistic") for k, v in R["paired"][fs][t].items() if k.endswith("Library (λ*)") and (k.startswith("MSE") or k.startswith("LogLoss"))]
display(pd.DataFrame(sig, columns=["features", "paired test (unreg - library λ*, >0 means regularization helps)", "mean gain", "95% CI low", "95% CI high"]).round(4))
LCt = R["learning_curve"]; NE_ = R["nested"]
display(Markdown(f"""**Key findings (numbers computed in this run)**

1. Library and scratch agree: same λ in every setting, identical test metrics, coefficients within {max(R['coef_check'].values()):.0e} of scikit-learn.
2. Feature engineering helped most: ridge R² {R['linear']['base']['Scratch (λ*)']['R2']:.3f} -> {R['linear']['poly2']['Scratch (λ*)']['R2']:.3f} (test MAE ${R['linear']['base']['Scratch (λ*)']['MAE_dollars']:,.0f} -> ${R['linear']['poly2']['Scratch (λ*)']['MAE_dollars']:,.0f}).
3. At n = {R['n_train']} the gain from regularization is **not significant** on the test set (paired bootstrap CIs include 0); at n = {LCt['n'][0]} it is decisive: ridge MSE {LCt['ridge_unreg'][0]:.2f} -> {LCt['ridge_reg'][0]:.2f}, logistic log-loss {LCt['logit_unreg'][0]:.2f} -> {LCt['logit_reg'][0]:.2f}.
4. Too large a λ underfits; logistic F1@0.5 collapses to 0 although AUC stays high (section 9.5) - tune the threshold, not just λ.
5. Newton needs {R['solvers']['newton_iterations']} iterations vs {R['solvers']['gd_iterations']} for gradient descent; lasso keeps {R['lasso']['nnz_scratch']}/{R['lasso']['n_features']} features at similar accuracy.
6. Tuning is not over-optimistic: nested-CV MSE {NE_['linear']['nested_mean']:.4f} vs plain CV {NE_['linear']['plain_cv_min']:.4f}.
7. Closed-form LOOCV/GCV agree with 5x10 CV on the flat optimum region and cost one fit per λ."""))''')

md("""## 12. Model card, assumptions, limitations

* **Intended use:** teaching - comparing regularization strength, solvers and validation schemes. **Not** for pricing real insurance: `sex`/`region` are protected or proxy attributes and the data is a small public sample.
* **Assumptions:** i.i.d. rows; linear-Gaussian model for `log(charges)` (after the log, residuals are still heavy-tailed for non-smokers); top-quartile cut-off defined on the whole data (a fixed business definition).
* **Limitations:** the headline test metrics use one 80/20 split (268 test rows resolve differences of roughly 0.01 AUC at best) - section 8b repeats the comparison on 200 random splits to compensate; λ grid has 7 values per decade (41 in total); L1 only for regression; 10,000 bootstrap draws per CI; bias-variance study uses ridge only; the scaling benchmark uses synthetic Gaussian data.
* **Reproducibility:** global seed 42, deterministic folds shared by library and scratch; the environment is printed below; everything regenerates with *Run All* (~15 min).""", "card", "12. Model card and limitations")
code('''import sklearn, scipy, sys
print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__} | scipy {scipy.__version__} | seed {SEED}")
print(f"total notebook run time: {time.time() - T_START:.0f}s")''')

md("""## 13. Conclusions

1. From-scratch ridge (closed form / SVD) and logistic regression (gradient descent and Newton) reproduce scikit-learn exactly and pick the same regularization coefficient.
2. λ is a bias-variance dial: small λ -> overfit (high variance, large effective df), large λ -> underfit (high bias, F1 collapse). The optimum is wide and flat when n >> p, narrow and valuable when p ~ n or n is small.
3. Statistical care matters: repeated CV, the 1-SE rule, nested CV, paired bootstrap tests and closed-form LOOCV/GCV agree on where the optimum lies and prevent over-reading small differences. The 200-split study (8b) shows the gain from tuned λ is small at n = 1069: a significant but modest improvement in logistic log-loss/AUC, negligible for ridge MSE, and a slight F1 loss at the fixed 0.5 threshold.
4. Verification (300,000+ randomized checks, mutation testing, coverage) makes the numbers trustworthy.""", "concl", "13. Conclusions")

# ---------------------------------------------------------------- front matter (inserted at top)
toc_md = "\n".join(f"{n}. [{t}](#{a})" if False else f"- [{t}](#{a})" for a, t in toc)
front = nbf.v4.new_markdown_cell(
    "# Homework 5 - Regularized Linear and Logistic Regression with Cross-Validation  \n"
    "### **Master notebook** - CSI 5170/4170 Machine Learning, Fall 2026, Oakland University\n\n**Author: Manidip Debnath**\n\n"
    "**Dataset:** Medical Insurance Costs. **Tasks:** ridge regression on `log(charges)`; logistic regression for *top-quartile cost*. Each is implemented **with scikit-learn (Part 2)** and **from scratch in NumPy (Part 3)**, "
    "tuned by grid search over λ with repeated 5-fold CV, evaluated (Part 4) and analysed (Part 5).\n\n"
    "**Beyond the assignment:** Newton/IRLS vs gradient descent - scratch lasso - 1-SE rule - nested CV - bootstrap CIs and paired tests - learning curves - SVD ridge path and effective df - closed-form LOOCV/GCV - "
    "bias-variance decomposition - calibration and threshold tuning - interactive λ explorer - in-notebook verification dashboard (+ 300,000-check test-suite and mutation testing).\n\n"
    "**How to run:** put `data/insurance.csv` next to this notebook (downloaded automatically if missing) and *Run All* (about 10 minutes on 2 CPU cores; the heavy parts are the repeated CV, the 200-split study and the scaling benchmark).\n\n"
    "**Contents**\n\n" + toc_md)
cells.insert(0, front)

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, "HW5.ipynb")
print("cells:", len(cells), "| sections:", len(toc))

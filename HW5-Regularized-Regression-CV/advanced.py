"""Advanced extensions (v2): elastic net, conformal prediction intervals, selection stability, subgroup audit.
Everything is NumPy-from-scratch and cross-checked against scikit-learn / empirical coverage.
Run:  python advanced.py   ->  results/advanced.json + figures/17..20_*.png
Author: Manidip Debnath - CSI 5170/4170 (Oakland University)."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import ElasticNet
import scratch as S

warnings.filterwarnings("ignore")
SEED = 42
RES = {}


class ScratchElasticNet:
    """Minimises (1/2n)||y-b-Xw||^2 + alpha*(rho*||w||_1 + (1-rho)/2*||w||_2^2) by cyclic coordinate descent
    (same objective as sklearn.linear_model.ElasticNet). rho=1 is the lasso, rho=0 is ridge."""
    def __init__(self, alpha, l1_ratio=0.5, n_iter=5000, tol=1e-11):
        self.alpha, self.rho, self.n_iter, self.tol = alpha, l1_ratio, n_iter, tol

    def fit(self, X, y):
        n, d = X.shape
        xm, ym = X.mean(0), y.mean()
        Xc, r = X - xm, y - ym
        col = (Xc ** 2).sum(0) / n
        l1, l2 = self.alpha * self.rho, self.alpha * (1 - self.rho)
        w = np.zeros(d)
        for _ in range(self.n_iter):
            mx = 0.0
            for j in range(d):
                rho_j = Xc[:, j] @ r / n + col[j] * w[j]
                wj = S.soft_threshold(rho_j, l1) / (col[j] + l2)
                if wj != w[j]:
                    r += Xc[:, j] * (w[j] - wj)
                    mx = max(mx, abs(wj - w[j]) * np.sqrt(col[j]))
                    w[j] = wj
            if mx < self.tol:
                break
        self.coef_, self.intercept_ = w, ym - xm @ w
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


# ---------------- data (identical preprocessing and split as hw5.py) ----------------
df = pd.read_csv("data/insurance_clean.csv")
df["log_charges"] = np.log(df["charges"])
df["high_cost"] = (df["charges"] >= df["charges"].quantile(0.75)).astype(int)
feat = pd.get_dummies(df[["age", "sex", "bmi", "children", "region"]], drop_first=True).astype(float)
feat["smoker_yes"] = (df["smoker"] == "yes").astype(float)
NAMES, X, y = list(feat.columns), feat.values, df["log_charges"].values
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=df["high_cost"])
sc = S.Standardizer().fit(X[tr]); Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])

# ---------------- A. elastic net: scratch == sklearn, and a (alpha, l1_ratio) CV surface ----------------
gaps = []
for a in (0.001, 0.01, 0.05):
    for rho in (0.2, 0.5, 0.9, 1.0):
        m1 = ScratchElasticNet(a, rho).fit(Ztr, y[tr])
        m2 = ElasticNet(alpha=a, l1_ratio=rho, tol=1e-12, max_iter=200000).fit(Ztr, y[tr])
        gaps.append(float(np.max(np.abs(m1.coef_ - m2.coef_))))
RES["enet_max_coef_gap_vs_sklearn"] = max(gaps)
alphas, rhos = np.logspace(-4, -0.5, 14), [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
cv = np.zeros((len(rhos), len(alphas)))
kf = KFold(5, shuffle=True, random_state=SEED)
for i, rho in enumerate(rhos):
    for j, a in enumerate(alphas):
        e = []
        for a_idx, b_idx in kf.split(Ztr):
            s2 = S.Standardizer().fit(Ztr[a_idx])
            m = ScratchElasticNet(a, rho, n_iter=800, tol=1e-8).fit(s2.transform(Ztr[a_idx]), y[tr][a_idx])
            e.append(S.mse(y[tr][b_idx], m.predict(s2.transform(Ztr[b_idx]))))
        cv[i, j] = np.mean(e)
bi, bj = np.unravel_index(cv.argmin(), cv.shape)
best = ScratchElasticNet(alphas[bj], rhos[bi]).fit(Ztr, y[tr])
rid = S.ScratchRidge(3.55).fit(Ztr, y[tr])
las = ScratchElasticNet(alphas[np.argmin(cv[-1])], 1.0).fit(Ztr, y[tr])
RES["enet_best"] = dict(alpha=float(alphas[bj]), l1_ratio=rhos[bi], cv_mse=float(cv[bi, bj]),
                        test_mse=S.mse(y[te], best.predict(Zte)), nonzero=int((best.coef_ != 0).sum()))
RES["ridge_test_mse"] = S.mse(y[te], rid.predict(Zte))
RES["lasso_test_mse"] = S.mse(y[te], las.predict(Zte))
RES["lasso_nonzero"] = int((las.coef_ != 0).sum())
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
im = ax[0].imshow(cv, aspect="auto", cmap="viridis_r", origin="lower")
ax[0].set_xticks(range(0, len(alphas), 2)); ax[0].set_xticklabels([f"{a:.4f}" for a in alphas[::2]], rotation=45)
ax[0].set_yticks(range(len(rhos))); ax[0].set_yticklabels(rhos); ax[0].plot(bj, bi, "r*", ms=16)
ax[0].set_xlabel("alpha"); ax[0].set_ylabel("l1_ratio"); ax[0].set_title("Elastic-net 5-fold CV MSE (red star = best)")
plt.colorbar(im, ax=ax[0])
for nm, m, c in (("ridge", rid, "#4C72B0"), ("elastic net", best, "#B59A5A"), ("lasso", las, "#C44E52")):
    ax[1].plot(range(len(NAMES)), m.coef_ if nm != "ridge" else m.w[1:], "o-", label=nm, color=c)
ax[1].set_xticks(range(len(NAMES))); ax[1].set_xticklabels(NAMES, rotation=60, ha="right"); ax[1].axhline(0, color="k", lw=.5)
ax[1].set_title("Standardised coefficients"); ax[1].legend()
plt.tight_layout(); plt.savefig("figures/17_elastic_net.png", dpi=130); plt.close()

# ---------------- B. split-conformal prediction intervals (ridge, base features) ----------------
def conformal(alpha_miscov, seeds=200):
    cov, wid, cov_s, cov_n, cov_m, cov_mn = [], [], [], [], [], []
    smk = X[:, NAMES.index("smoker_yes")] == 1
    for s in range(seeds):
        rng = np.random.RandomState(s)
        p = rng.permutation(len(df)); a, b, c = p[:800], p[800:1070], p[1070:]
        st = S.Standardizer().fit(X[a]); m = S.ScratchRidge(3.55).fit(st.transform(X[a]), y[a])
        score = np.abs(y[b] - m.predict(st.transform(X[b])))
        k = int(np.ceil((len(b) + 1) * (1 - alpha_miscov)))
        q = np.sort(score)[min(k, len(b)) - 1]
        err = np.abs(y[c] - m.predict(st.transform(X[c])))
        hit = err <= q
        cov.append(hit.mean()); wid.append(2 * q); cov_s.append(hit[smk[c]].mean()); cov_n.append(hit[~smk[c]].mean())
        # Mondrian (group-conditional by smoker) conformal
        hm = np.zeros(len(c), bool)
        for g in (True, False):
            sb, sc_ = smk[b] == g, smk[c] == g
            kg = int(np.ceil((sb.sum() + 1) * (1 - alpha_miscov)))
            qg = np.sort(score[sb])[min(kg, sb.sum()) - 1]
            hm[sc_] = err[sc_] <= qg
        cov_m.append(hm[smk[c]].mean()); cov_mn.append(hm[~smk[c]].mean())
    return dict(coverage=float(np.mean(cov)), width_log=float(np.mean(wid)), smoker_cov=float(np.mean(cov_s)),
                nonsmoker_cov=float(np.mean(cov_n)), mondrian_smoker_cov=float(np.mean(cov_m)),
                mondrian_nonsmoker_cov=float(np.mean(cov_mn)), cov_sd=float(np.std(cov)))
RES["conformal"] = {str(t): conformal(1 - t) for t in (0.8, 0.9, 0.95)}
fig, ax = plt.subplots(figsize=(7.5, 4.6))
tg = [0.8, 0.9, 0.95]
ax.plot([0.75, 1], [0.75, 1], "k--", lw=1, label="ideal")
ax.plot(tg, [RES["conformal"][str(t)]["coverage"] for t in tg], "o-", color="#B59A5A", label="overall")
ax.plot(tg, [RES["conformal"][str(t)]["smoker_cov"] for t in tg], "s-", color="#C44E52", label="smokers (marginal)")
ax.plot(tg, [RES["conformal"][str(t)]["mondrian_smoker_cov"] for t in tg], "^-", color="#2E7D32", label="smokers (Mondrian)")
ax.set_xlabel("target coverage"); ax.set_ylabel("empirical coverage (200 random splits)"); ax.legend()
ax.set_title("Conformal intervals: valid overall, repaired per group")
plt.tight_layout(); plt.savefig("figures/18_conformal.png", dpi=130); plt.close()

# ---------------- C. selection stability (200 bootstrap fits) ----------------
B, sel = 200, {"lasso": np.zeros(len(NAMES)), "elastic net": np.zeros(len(NAMES))}
a_l, a_e = 0.02, 0.02
rng = np.random.RandomState(SEED)
for _ in range(B):
    ix = rng.choice(len(tr), len(tr))
    st = S.Standardizer().fit(X[tr][ix]); Zb = st.transform(X[tr][ix])
    sel["lasso"] += ScratchElasticNet(a_l, 1.0, n_iter=800, tol=1e-8).fit(Zb, y[tr][ix]).coef_ != 0
    sel["elastic net"] += ScratchElasticNet(a_e, 0.5, n_iter=800, tol=1e-8).fit(Zb, y[tr][ix]).coef_ != 0
RES["selection_freq"] = {k: dict(zip(NAMES, (v / B).round(3).tolist())) for k, v in sel.items()}
fig, ax = plt.subplots(figsize=(8.5, 4.6)); w = 0.38
ax.bar(np.arange(len(NAMES)) - w / 2, sel["lasso"] / B, w, label="lasso", color="#C44E52")
ax.bar(np.arange(len(NAMES)) + w / 2, sel["elastic net"] / B, w, label="elastic net", color="#B59A5A")
ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES, rotation=60, ha="right"); ax.set_ylabel("selection frequency")
ax.axhline(0.8, ls="--", color="k", lw=.8); ax.set_title("Which features survive resampling? (200 bootstraps)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/19_stability.png", dpi=130); plt.close()

# ---------------- D. subgroup audit in dollars (ridge, held-out test set) ----------------
mr = S.ScratchRidge(3.55).fit(Ztr, y[tr]); pred = np.exp(mr.predict(Zte)); true = df["charges"].values[te]
t = df.iloc[te].copy(); t["abs_err"] = np.abs(pred - true); t["bias"] = pred - true
t["age_band"] = pd.cut(t["age"], [17, 29, 39, 49, 64], labels=["18-29", "30-39", "40-49", "50-64"])
aud = {}
for g in ("sex", "smoker", "region", "age_band"):
    gg = t.groupby(g, observed=True).agg(n=("abs_err", "size"), mae=("abs_err", "mean"), bias=("bias", "mean"))
    aud[g] = gg.round(1).to_dict("index")
RES["subgroup_audit"] = {g: {str(k): v for k, v in d.items()} for g, d in aud.items()}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
lab = [f"{g}:{k}" for g in aud for k in aud[g]]; mae = [aud[g][k]["mae"] for g in aud for k in aud[g]]
bias = [aud[g][k]["bias"] for g in aud for k in aud[g]]
ax[0].barh(lab, mae, color="#B59A5A"); ax[0].set_title("MAE by subgroup ($)"); ax[0].invert_yaxis()
ax[1].barh(lab, bias, color=["#C44E52" if b < 0 else "#4C72B0" for b in bias]); ax[1].axvline(0, color="k", lw=.6)
ax[1].set_title("Mean signed error ($): red = under-predicts"); ax[1].invert_yaxis()
plt.tight_layout(); plt.savefig("figures/20_subgroup_audit.png", dpi=130); plt.close()

json.dump(RES, open("results/advanced.json", "w"), indent=1, default=float)
print(json.dumps({k: RES[k] for k in ("enet_max_coef_gap_vs_sklearn", "enet_best", "ridge_test_mse", "lasso_test_mse", "lasso_nonzero")}, indent=1))
print(json.dumps(RES["conformal"], indent=1))

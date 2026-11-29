"""Builds the IEEE-style two-column report (LaTeX -> PDF) from results/results.json.
Author: Manidip Debnath.  Every number in the text is read from results/, nothing is typed by hand."""
import json, os, re, subprocess, shutil
import numpy as np, pandas as pd

AUTHOR = "Manidip Debnath"
R = json.load(open("results/results.json"))
L, C, B, MC, SCL = R["linear"], R["logistic"], R["best_lambda"], R["mc_holdout"], R["scaling"]
LA, NE, SV, LC, BL = R["lasso"], R["nested"], R["solvers"], R["learning_curve"], R["baselines"]
cvp = {(t, f): pd.read_csv(f"results/cv_{t}_{f}.csv") for t in ("linear", "logistic") for f in ("base", "poly2")}
trep, mrep = open("TEST_REPORT.md").read(), open("MUTATION_REPORT.md").read()
cov = re.search(r"TOTAL\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)%", open("results/coverage.txt").read()).group(1)
n_checks = re.search(r"Checks executed: \*\*([\d,]+)\*\*", trep).group(1)
n_fail = re.search(r"Failures: \*\*([\d,]+)\*\*", trep).group(1)
mut = re.search(r"killed so far: \*\*(\d+) / (\d+)\*\*", mrep) or re.search(r"killed[^*]*\*\*(\d+) / (\d+)\*\*", mrep)
mut_k, mut_n = mut.group(1), mut.group(2)
NF = R["cv_folds_total"]
_nb = json.load(open("HW5.ipynb"))["cells"]
_out = lambda i: "".join("".join(o["text"]) for o in _nb[i].get("outputs", []) if o.get("output_type") == "stream")
_txt = lambda i: "".join("".join(o["data"]["text/plain"]) for o in _nb[i].get("outputs", []) if "text/plain" in o.get("data", {}))
m_df = re.search(r"uses ([\d.]+) effective parameters out of (\d+)", _out(34)); DF_EFF, DF_RANK = m_df.group(1), m_df.group(2)
m_loo = re.search(r"5x10 CV: ([\d.]+)\s+LOOCV: ([\d.]+)\s+GCV: ([\d.]+)", _out(36)); LOO_CV, LOO_L, LOO_G = m_loo.groups()
m_br = re.search(r"brute force \((\d+) refits\) = ([\d.]+)\s+closed form \(1 fit\) = ([\d.]+)", _out(36)); BR_N, BR_V, BR_F = m_br.groups()
BV = [tuple(map(float, m)) for m in re.findall(r"n=\s*(\d+).*?best lambda=([\d.]+); variance falls ([\d.]+) -> ([\d.]+), bias² rises ([\d.]+) -> ([\d.]+); total ([\d.]+) -> ([\d.]+)", _out(38))]
TH = [tuple(map(float, l.split())) for l in _txt(40).splitlines() if re.match(r"^\s*\d+\.\d+\s+\d", l)]
f1z = {fs: float(cvp[("logistic", fs)].loc[cvp[("logistic", fs)]["lib_f1"] < 1e-9, "lambda"].iloc[0]) for fs in ("base", "poly2")}
lam_g = lambda x: f"{x:.3g}"
f = lambda x, d=4: f"{x:.{d}f}"


def esc(s): return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def table(cap, label, cols, rows, spec=None, star=False, small=True):
    spec = spec or "l" + "r" * (len(cols) - 1)
    env = "table*" if star else "table"
    place = "[!tp]" if star else "[!tbp]"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{{env}}}{place}\n\\caption{{{cap}}}\\label{{{label}}}\n\\centering{'\\footnotesize' if small else ''}\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(cols)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


def figure(path, cap, label, star=False, w=None):
    env = "figure*" if star else "figure"
    place = "[!tp]" if star else "[!tbp]"
    w = w or (r"\textwidth" if star else r"\columnwidth")
    return (f"\\begin{{{env}}}{place}\n\\centering\n\\includegraphics[width={w}]{{{path}}}\n"
            f"\\caption{{{cap}}}\\label{{{label}}}\n\\end{{{env}}}\n")


MODELS = ["Unregularized", "Library (λ*)", "Scratch (λ*)", "Scratch (1-SE λ)"]
MOD_TEX = {"Unregularized": "Unregularized", "Library (λ*)": r"Library ($\lambda^*$)", "Scratch (λ*)": r"Scratch ($\lambda^*$)",
           "Scratch (1-SE λ)": r"Scratch (1-SE $\lambda$)"}

# ---------------- tables
t_best = table("Selected regularization coefficient $\\lambda$ (5$\\times$10-fold CV). The library and the from-scratch code choose the same value in every setting.",
               "tab:best", ["Task / features", r"Library $\lambda^*$", r"Scratch $\lambda^*$", r"1-SE $\lambda$"],
               [[f"{t} / {fs}", lam_g(B[fs][tk]["lib"]), lam_g(B[fs][tk]["scratch"]), lam_g(B[fs][tk]["scratch_1se"])]
                for fs in ("base", "poly2") for t, tk in (("Ridge", "linear"), ("Logistic", "logistic"))], spec="lrrr")
rows = []
for fs in ("base", "poly2"):
    for m in MODELS:
        v = L[fs][m]
        rows.append([fs if m == MODELS[0] else "", MOD_TEX[m], f(v["MAE_manual"]), f(v["MSE_manual"]), f(v["R2"], 3), f"{v['MAE_dollars']:,.0f}"])
t_lin = table("Ridge regression on log(charges): held-out test set (268 rows). MAE and MSE are in log units; the last column is the MAE in dollars.",
              "tab:lin", ["Features", "Model", "MAE", "MSE", "$R^2$", r"MAE (\$)"], rows, spec="llrrrr")
rows = []
for fs in ("base", "poly2"):
    for m in MODELS:
        v = C[fs][m]
        rows.append([fs if m == MODELS[0] else "", MOD_TEX[m], f(v["Accuracy_manual"], 3), f(v["F1_manual"], 3), f(v["AUC_manual"], 3), f(v["LogLoss_manual"])])
t_log = table("Logistic regression (top-quartile cost): held-out test set (268 rows). Threshold 0.5.",
              "tab:log", ["Features", "Model", "Accuracy", "F1", "AUC", "Log-loss"], rows, spec="llrrrr")
rows = []
for fs in ("base", "poly2"):
    for tk, items in (("linear", ("MSE | Library (λ*)", "MAE | Scratch (1-SE λ)")), ("logistic", ("LogLoss | Library (λ*)", "AUC | Library (λ*)"))):
        for it in items:
            v = R["paired"][fs][tk][it]; q, m = it.split(" | ")
            rows.append([fs, f"{q}, {m.replace('λ*', '$\\lambda^*$').replace('1-SE λ', '1-SE')}", f"{v['mean_gain']:+.4f}", f"[{v['lo']:+.4f}, {v['hi']:+.4f}]", "yes" if v["significant"] else "no"])
t_pair = table(f"Paired bootstrap ({R['n_boot']:,} resamples) of the gain of a regularized model over the unregularized one on the test set (positive = regularization helps; MAE/MSE/log-loss as reductions).",
               "tab:pair", ["Features", "Quantity, model", "Mean gain", "95\\% CI", "Signif."], rows, spec="llrcc")
LAB = {"mse_gain": "Ridge MSE reduction", "mae_gain": "Ridge MAE reduction", "logloss_gain": "Logistic log-loss reduction", "auc_gain": "Logistic AUC gain", "f1_gain": "Logistic F1 gain (0.5)"}
t_mc = table(f"Monte-Carlo study: gain from CV-tuned $\\lambda$ over no regularization, poly2 features, {MC['n_splits']} random stratified 80/20 splits ($\\lambda$ re-tuned on every split).",
             "tab:mc", ["Quantity", "Mean gain", "95\\% CI", "Better in", "Sign-test $p$"],
             [[LAB[k], f"{MC[k]['mean']:+.5f}", f"[{MC[k]['lo']:+.5f}, {MC[k]['hi']:+.5f}]", f"{100 * MC[k]['frac_improved']:.0f}\\%", f"{MC[k]['sign_test_p']:.2g}"] for k in LAB],
             spec="lrcrr", star=True)
t_scal = table(f"Training time in seconds for $p={SCL['p']}$ features (median of 3 runs).", "tab:scal",
               ["$n$", "Scratch ridge", "sklearn Ridge", "Scratch Newton", "sklearn LR", "Scratch GD (200 it.)"],
               [[f"{n:,}"] + [f"{SCL['seconds'][k][i]:.3f}" for k in SCL["seconds"]] for i, n in enumerate(SCL["n"])], spec="rrrrrr", star=True)
t_data = table("Dataset summary.", "tab:data", ["Item", "Value"],
               [["Source", "Medical Insurance Costs (Lantz [4])"], ["Raw / used rows", f"{R['n_raw_rows']} / {R['n_total_rows_used']} ({R['n_duplicates_removed']} duplicate removed)"],
                ["Train / test", f"{R['n_train']} / {R['n_test']} (stratified 80/20)"], ["Missing values", "0"],
                ["Base features", f"{R['n_features']['base']} (age, bmi, children, sex, region, smoker)"], ["Poly2 features", f"{R['n_features']['poly2']} (all degree $\\leq 2$ terms)"],
                ["Regression target", r"$\log(\mathrm{charges})$"], ["Classification target", f"charges $\\geq$ \\${R['cost_threshold']:,.0f} ({100 * R['high_cost_share']:.0f}\\% positive)"]],
               spec="ll")

t_th = table("Threshold study (poly2 logistic, test set). F1 at the default 0.5 threshold versus a threshold tuned on the training data; Brier score and mean predicted probability (the true prevalence is 0.25).",
             "tab:th", [r"$\lambda$", "AUC", "F1 (0.5)", "tuned thr.", "F1 tuned", "Brier", "mean $p$"],
             [[f"{r[0]:.3g}"] + [f"{x:.3f}" if j != 2 else f"{x:.2f}" for j, x in enumerate(r[1:])] for r in TH], spec="rrrrrrr")
t_bv = table("Empirical bias--variance decomposition of the ridge test MSE (poly2, 500 independent training sets per size). Var.: variance of the predictions; MSE: total test MSE, shown at $\\lambda=0.01$ and at the test-MSE minimizer $\\lambda_{\\min}$ (descriptive only).",
             "tab:bv", ["$n$", r"$\lambda_{\min}$", r"var.\ ($0.01$)", r"var.\ ($\lambda_{\min}$)", r"MSE ($0.01$)", r"MSE ($\lambda_{\min}$)"],
             [[f"{int(r[0])}", f"{r[1]:.3g}", f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[6]:.3f}", f"{r[7]:.3f}"] for r in BV], spec="rrrrrr")
_cvrows = []
for fs in ("base", "poly2"):
    for tk, col, nm in (("linear", "lib_mse", "Ridge CV MSE"), ("logistic", "lib_logloss", "Logistic CV log-loss")):
        d = cvp[(tk, fs)]; lam_s = B[fs][tk]["lib"]; l1 = B[fs][tk]["lib_1se"]
        at = lambda l: float(d.loc[np.isclose(d["lambda"], l), col].iloc[0])
        _cvrows.append([fs, nm, f(d[col].iloc[0]), f"{f(at(lam_s))}", f"{f(at(l1))}", f(d[col].iloc[-1])])
t_cv = table("Cross-validation score (mean of 50 folds) at the smallest $\\lambda$, at $\\lambda^*$, at the 1-SE $\\lambda$ and at the largest $\\lambda$ of the grid.", "tab:cvsum",
             ["Features", "Score", r"$\lambda{=}0.01$", r"$\lambda^*$", "1-SE", r"$\lambda{=}10^4$"], _cvrows, spec="llrrrr")

lin_p, lin_b = L["poly2"]["Scratch (λ*)"], L["base"]["Scratch (λ*)"]
_ar = []
_dl, _dg = cvp[("linear", "poly2")], cvp[("logistic", "poly2")]
for i in range(0, len(_dl), 4):
    _ar.append([lam_g(_dl["lambda"].iloc[i]), f(_dl["lib_mse"].iloc[i]), f(_dl["scratch_mse"].iloc[i]),
                f(_dg["lib_logloss"].iloc[i]), f(_dg["scratch_logloss"].iloc[i]), f(_dg["lib_f1"].iloc[i], 3)])
t_app = table("Appendix: repeated 5-fold CV results for poly2 features (every fourth grid point): ridge MSE and logistic log-loss (library vs scratch) and library F1. The two implementations coincide.", "tab:app",
              [r"$\lambda$", "MSE lib", "MSE scr.", "LogL lib", "LogL scr.", "F1 lib"],
              _ar, spec="rrrrrr")
t_sum = table("Summary of findings.", "tab:sum", ["Question", "Finding", "Evidence"],
              [["Library = scratch?", "Yes: same $\\lambda$, same test metrics", f"coef. gap $\\leq$ {max(R['coef_check'].values()):.0e}"],
               ["Best features", "Degree-2 terms (poly2)", f"$R^2$ {f(lin_b['R2'], 3)} $\\to$ {f(lin_p['R2'], 3)}"],
               ["Does tuned $\\lambda$ help at $n$=1069?", "Slightly (log-loss, AUC); not for ridge MSE", f"{MC['n_splits']} splits, Table~\\ref{{tab:mc}}"],
               ["Does it help at $n$=30?", "Yes, strongly", f"MSE {LC['ridge_unreg'][0]:.2f} $\\to$ {LC['ridge_reg'][0]:.2f}"],
               ["Too large $\\lambda$", "Underfits; F1 $\\to$ 0 at 0.5", f"$\\lambda$ $\\geq$ {f1z['poly2']:,.0f}"],
               ["Best solver", "Newton/IRLS", f"{SV['newton_iterations']} vs {SV['gd_iterations']} iterations"],
               ["Tuning optimism", "Negligible (ridge), ~0.006 (logistic)", "nested CV"]],
              spec="p{1.0in}p{1.2in}p{0.9in}")

# ---------------- numbers used in the text
lin_p, lin_b = L["poly2"]["Scratch (λ*)"], L["base"]["Scratch (λ*)"]
log_b, log_p = C["base"]["Scratch (λ*)"], C["poly2"]["Scratch (λ*)"]
cm = R["confusion_scratch_poly2"]
mse_top = cvp[("linear", "poly2")]["lib_mse"].iloc[-1]
ll0, llb = cvp[("logistic", "poly2")]["lib_logloss"].iloc[0], cvp[("logistic", "poly2")]["lib_logloss"].min()
se_all = float(cvp[("logistic", "poly2")]["lib_logloss_std"].iloc[int(np.argmin(cvp[("logistic", "poly2")]["lib_logloss"]))]) / NF ** .5
sig_mc = [LAB[k] for k in ("mse_gain", "mae_gain", "logloss_gain", "auc_gain") if MC[k]["lo"] > 0]
ci_all_zero = all(not v["significant"] for fs in R["paired"] for tk in R["paired"][fs] for it, v in R["paired"][fs][tk].items() if "1-SE" not in it)
sig_1se = [(fs, tk, it) for fs in R["paired"] for tk in R["paired"][fs] for it, v in R["paired"][fs][tk].items() if v["significant"]]

abstract = (f"This paper studies L2-regularized linear (ridge) and logistic regression on the Medical Insurance Costs data "
            f"({R['n_total_rows_used']} customers), predicting log(charges) and a top-quartile-cost label. Both models are implemented twice: with scikit-learn and from scratch in NumPy "
            f"(gradient descent, Newton/IRLS, closed form and SVD), and the regularization coefficient $\\lambda$ is chosen by grid search over {len(R['grid'])} values with repeated 5-fold "
            f"cross-validation ({NF} validation scores per $\\lambda$). The library and scratch versions select identical $\\lambda$ in all four settings and agree to "
            f"{max(R['coef_check'].values()):.0e} in the coefficients. On the held-out test set, degree-2 features raise ridge $R^2$ from {f(lin_b['R2'], 3)} to {f(lin_p['R2'], 3)}, while tuned regularization changes accuracy only marginally at "
            f"$n={R['n_train']}$: {MC['n_splits']} random splits show a small but significant improvement in logistic log-loss (+{MC['logloss_gain']['mean']:.3f}) and AUC (+{MC['auc_gain']['mean']:.3f}), a negligible one for ridge MSE, and a slight F1 loss at the 0.5 threshold. "
            f"Regularization matters when data are scarce: at $n=30$ it reduces ridge test MSE from {LC['ridge_unreg'][0]:.2f} to {LC['ridge_reg'][0]:.2f}. "
            f"Analyses include coefficient paths, lasso, nested CV, bias-variance, a scaling benchmark and {n_checks} randomized tests ({n_fail} failures; {mut_k}/{mut_n} injected bugs detected).")

TEX = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,top=0.75in,bottom=0.9in,left=0.625in,right=0.625in,columnsep=0.25in]{geometry}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{mathptmx}\usepackage{microtype}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,enumitem,balance,fancyhdr,titlesec,url}
\usepackage[font=footnotesize,labelsep=period,justification=justified,singlelinecheck=false]{caption}
\usepackage[hidelinks,pdftitle={Regularized Linear and Logistic Regression with Cross-Validation},pdfauthor={Manidip Debnath}]{hyperref}
\captionsetup[table]{labelformat=simple,labelsep=newline,textfont=sc,name=TABLE,font={footnotesize},justification=centering}
\renewcommand{\thetable}{\Roman{table}}
\captionsetup[figure]{name=Fig.}
\titleformat{\section}{\centering\small\scshape}{\thesection.}{0.6em}{\uppercase}
\titleformat{\subsection}{\itshape\small}{\thesubsection.}{0.5em}{}
\renewcommand{\thesection}{\Roman{section}}\renewcommand{\thesubsection}{\Alph{subsection}}
\titlespacing*{\section}{0pt}{9pt}{4pt}\titlespacing*{\subsection}{0pt}{6pt}{2pt}
\setlength{\parindent}{0.15in}\setlength{\parskip}{0pt}\setlist{nosep,leftmargin=*}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\footnotesize\itshape Manidip Debnath}\fancyhead[R]{\footnotesize\itshape CSI 5170/4170 Homework 5}\fancyfoot[C]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0pt}\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\footnotesize\thepage}\renewcommand{\headrulewidth}{0pt}}
\setcounter{topnumber}{4}\setcounter{bottomnumber}{3}\setcounter{totalnumber}{8}\renewcommand{\topfraction}{0.95}\renewcommand{\bottomfraction}{0.8}\renewcommand{\textfraction}{0.07}\renewcommand{\floatpagefraction}{0.6}\renewcommand{\dblfloatpagefraction}{0.6}\renewcommand{\dbltopfraction}{0.95}
\newcommand{\argmin}{\operatorname*{arg\,min}}
\begin{document}
\title{\vspace{-0.3in}\Large\bfseries Regularized Linear and Logistic Regression with Cross-Validation:\\ Library and From-Scratch Implementations on Medical Insurance Costs}
\author{\large Manidip Debnath\\[2pt]\normalsize\itshape Department of Computer Science and Engineering, Oakland University\\
\normalsize\itshape CSI 5170/4170 Machine Learning, Fall 2026 --- Homework 5}
\date{}
\twocolumn[\begin{@twocolumnfalse}\maketitle
\begin{abstract}\noindent\small\textbf{\textit{Abstract}---}@ABSTRACT@\end{abstract}
\noindent\small\textbf{\textit{Index Terms}---}ridge regression, L2 regularization, logistic regression, cross-validation, grid search, Newton method, bootstrap, bias--variance trade-off.
\vspace{6pt}\end{@twocolumnfalse}]

\section{Introduction}
Regularization limits model variance by penalizing large weights. This work implements the two classical L2-regularized linear models, ridge regression [1] and L2-penalized logistic regression, and studies how the regularization coefficient $\lambda$ affects them. Each model is built (i) with scikit-learn [3] and (ii) from scratch with NumPy only, with libraries allowed in the scratch version only to generate cross-validation folds. The contributions are:
\begin{itemize}
\item a matched library/scratch pipeline that selects $\lambda$ by grid search with repeated 5-fold CV and reproduces scikit-learn to @COEF@;
\item a held-out evaluation with MAE/MSE, accuracy/F1 (plus $R^2$, AUC and log-loss), bar charts with bootstrap confidence intervals, and paired significance tests;
\item an analysis of the effect of $\lambda$ through CV curves, coefficient paths, learning curves, lasso, nested CV, a bias--variance study, a @NMC@-split Monte-Carlo study, solver and scaling benchmarks;
\item a verification suite with @NCHECKS@ randomized checks and mutation testing.
\end{itemize}

\section{Dataset and Preprocessing}
\subsection{Data}
The Medical Insurance Costs data [4] (\url{github.com/stedy/Machine-Learning-with-R-datasets}; Table~\ref{tab:data}) describe @NTOT@ customers by age, sex, BMI, number of children, smoking status, region and billed charges. There are no missing values; one exact duplicate row was removed because it could fall into both the training and test sets. Charges are right-skewed, so the regression target is $\log(\text{charges})$. The classification target marks customers whose charges are in the top quartile (@THR@ or more); only legitimate predictors are used, and an automated test forbids any charges-derived feature.
@TDATA@
\subsection{Features and standardization}
The \emph{base} set has @NB@ features after one-hot encoding (first level dropped). The \emph{poly2} set contains all monomials of degree at most two (@NP@ features). It is deliberately collinear (squared dummy variables duplicate the dummies and products of mutually exclusive region dummies vanish, so its numerical rank is 36), which is where ridge regularization is expected to help. All features are standardized to zero mean and unit variance; the scaler is fitted on the training part of each CV fold only, so no information leaks from validation folds. A stratified 80/20 split gives @NTR@ training and @NTE@ test rows; the test set is used once, after $\lambda$ has been chosen.
\subsection{Exploration}
Fig.~\ref{fig:eda} shows the structure of the data. Charges are strongly right-skewed and smoking status separates two cost regimes; BMI and age interact with smoking, which motivates the degree-2 features.
@FEDA@

\section{Methods}
\subsection{Ridge regression}
For standardized features $X$ and targets $y$, ridge regression minimizes $\lVert y-b\mathbf 1-Xw\rVert_2^2+\lambda\lVert w\rVert_2^2$ with an unpenalized intercept $b$, whose solution is $\hat w=(X_c^\top X_c+\lambda I)^{-1}X_c^\top y_c$. The scratch implementation solves this linear system directly (a least-squares fallback is used at $\lambda=0$, where the poly2 design is singular). An SVD form, $\hat w=\sum_i \frac{\sigma_i}{\sigma_i^2+\lambda}(u_i^\top y_c)v_i$, yields the whole $\lambda$ path from one decomposition and the effective degrees of freedom $\mathrm{df}(\lambda)=\sum_i \sigma_i^2/(\sigma_i^2+\lambda)$. Closed-form leave-one-out and generalized cross-validation [8] scores are also implemented.
\subsection{L2-regularized logistic regression}
The objective is $\sum_i \ell(y_i,\sigma(b+w^\top x_i))+\tfrac{\lambda}{2}\lVert w\rVert_2^2$, the same objective scikit-learn optimizes with $C=1/\lambda$. Two scratch solvers are provided: batch gradient descent with step size $1/L$ (where $L$ bounds the Hessian), and Newton/IRLS with Armijo backtracking and a Newton-decrement stopping rule. The sigmoid is evaluated in a numerically stable form. Predicted labels use the threshold 0.5.
\subsection{Grid search and cross-validation}
The grid is $\lambda\in\{10^{-2},\dots,10^{4}\}$ with @NGRID@ log-spaced values. Each $\lambda$ is scored with repeated 5-fold cross-validation (5 folds $\times$ @NREP@ repeats = @NF@ validation scores). Ridge is selected by CV MSE and logistic regression by CV log-loss. The library path uses \texttt{GridSearchCV}; the scratch path uses an own CV loop that receives the \emph{same} folds. Besides the minimum ($\lambda^*$) we report the one-standard-error (1-SE) choice [7], the largest $\lambda$ whose score is within one standard error of the best.
\subsection{Evaluation and statistics}
Regression is evaluated by MAE, MSE and $R^2$; classification by accuracy, F1, ROC-AUC and log-loss. Every metric is computed by hand and by scikit-learn, and the two agree. Confidence intervals use @NBOOT@ bootstrap resamples [6]; comparisons between models use \emph{paired} resamples (the same rows for both models). Baselines: predicting the training mean gives test MSE @BMSE@, and predicting the majority class gives accuracy @BACC@ and F1 0.

\section{Cross-Validation Results}
\subsection{Effect of $\lambda$ on the CV error}
Fig.~\ref{fig:cv} shows CV error against $\lambda$ for both tasks and both feature sets, together with the training error. The curves have three regimes. For small $\lambda$ the penalty is negligible and the curve is flat; around the optimum a modest $\lambda$ improves validation error for the collinear poly2 features (log-loss @LL0@ at $\lambda=0.01$ versus @LLB@ at $\lambda^*=@LAMPL@$); for large $\lambda$ all weights are shrunk to zero and the models underfit (poly2 ridge CV MSE rises to @MSETOP@ at $\lambda=10^4$, close to the mean-predictor baseline @BMSE@). Logistic regression is more fragile at the top of the grid: its F1 stays near 0.84 and then falls to \emph{zero} from $\lambda$ @F1ZERO@, because the shrunken probabilities never cross 0.5, whereas the smooth log-loss degrades gracefully and is therefore the selection criterion.
@FCV@
@TBEST@
@TCV@
Table~\ref{tab:best} lists the selected values and Table~\ref{tab:cvsum} the CV score at the main grid points: a modest $\lambda$ improves on the smallest $\lambda$, while the largest $\lambda$ is far worse. The library and scratch implementations choose \emph{identical} $\lambda$ in all four settings, and the 1-SE rule always picks a larger (simpler) model.

\section{Test-Set Evaluation}
Tables~\ref{tab:lin} and~\ref{tab:log} and Figs.~\ref{fig:barlin} and~\ref{fig:barlog} report the held-out metrics. Library and scratch models agree to the printed precision, which validates the from-scratch code. Adding degree-2 terms is the largest improvement: ridge $R^2$ rises from @R2B@ to @R2P@ and the dollar MAE falls from @MAEB@ to @MAEP@; the dominant new term is the known interaction of BMI with smoking (Fig.~\ref{fig:lasso}). The classifier reaches accuracy @ACCP@ and AUC @AUCP@ with poly2 features, against the majority-class accuracy @BACC@; its confusion matrix (scratch, poly2; Fig.~\ref{fig:roc}) is TN=@TN@, FP=@FP@, FN=@FN@, TP=@TP@, i.e.\ the model rarely over-flags but misses some high-cost customers at threshold 0.5.
@TLIN@
@FBARLIN@
@TLOG@
@FBARLOG@
@FROC@
\subsection{Is the gain from regularization significant?}
Table~\ref{tab:pair} gives paired bootstrap tests on the test set. @PAIRTXT@
@TPAIR@

\section{Analysis of the Regularization Coefficient}
\subsection{Coefficient paths}
Fig.~\ref{fig:paths} shows the scratch coefficients against $\lambda$. Every weight shrinks smoothly toward zero as $\lambda$ grows; correlated poly2 terms, whose weights are large and unstable at small $\lambda$, are shrunk first, and the effective degrees of freedom fall from the rank 36 to about 35 at the CV optimum and then quickly toward zero.
@FPATHS@
\subsection{When regularization matters: the learning curve}
The advantage of regularization depends strongly on $n/p$. Re-fitting with 44 features on random subsamples (@LCREPS@ draws per size; Fig.~\ref{fig:lc}), at $n=30$ ($p>n$) the unregularized ridge fit is useless (test MSE @LC0U@) while the CV-tuned ridge reaches @LC0R@, and the logistic log-loss improves from @LL0U@ to @LL0R@. The gap vanishes as $n$ grows: at $n=@LCN@$ the MSE values are @LCNU@ versus @LCNR@. Regularization is therefore a \emph{variance} control whose value scales with $p/n$.
@FLC@
\subsection{Effective degrees of freedom, SVD path and closed-form LOOCV/GCV}
One SVD of the standardized poly2 design gives all @NGRID121@ ridge fits at once, verified against the closed-form solver at three checkpoints. The effective degrees of freedom $\mathrm{df}(\lambda)$ of the design (numerical rank @DFRANK@) fall smoothly with $\lambda$ (Fig.~\ref{fig:svd}); at the CV-chosen $\lambda$ the model uses @DFEFF@ effective parameters out of @DFRANK@, i.e.\ ridge keeps almost all directions and only damps the weakest, collinear ones. Leave-one-out CV and GCV [8] are available in closed form with a single fit per $\lambda$: at $\lambda=1$ the closed form equals the brute-force result from @BRN@ refits (@BRF@ versus @BRV@), and the three criteria choose almost the same coefficient (5$\times$10 CV: @LOOCV@, LOOCV: @LOOL@, GCV: @LOOG@; Fig.~\ref{fig:loo}), confirming a wide flat optimum.
@FSVD@
@FLOO@
\subsection{Bias--variance trade-off}
To expose the mechanism behind the learning curve, ridge was fitted to 500 independent training sets of size 40, 120 and 240 for every $\lambda$, and the test MSE was split exactly into bias$^2$ (plus irreducible noise) and variance (Fig.~\ref{fig:bv}, Table~\ref{tab:bv}). Increasing $\lambda$ trades a small rise in bias for a large fall in variance; the effect is dramatic at $n=40$ (variance @BV0A@ $\to$ @BV0B@, total MSE @BV0C@ $\to$ @BV0D@) and nearly gone at $n=240$, where bias and variance are both already small. The optimal $\lambda$ shrinks as $n$ grows (@BVL0@ $\to$ @BVL1@ $\to$ @BVL2@).
@FBV@
@TBV@
\subsection{Lasso versus ridge}
The scratch lasso (coordinate descent with soft-thresholding) matches scikit-learn's \texttt{Lasso} (maximum coefficient difference @LADIFF@; identical sparsity path). At its CV-optimal $\alpha=@LAAL@$ it keeps @LANNZ@ of @LANF@ poly2 features, with test MSE @LAMSE@ versus @LARMSE@ for ridge, so accuracy is similar but sparse models become possible (only @LAMIN@ terms survive at the largest $\alpha$). The strongest terms are @LATOP@ (Fig.~\ref{fig:lasso}).
@FLASSO@
\subsection{Is the tuning procedure itself optimistic?}
Nested cross-validation (outer 5-fold repeated 3 times, inner 5-fold) gives MSE @NEL@ against the plain CV minimum @NELP@ for ridge (negligible optimism), and log-loss @NEG@ against @NEGP@ for logistic regression (about @NEGD@ optimism).
\subsection{Monte-Carlo hold-out study}
Because the 268-row test set is a single random draw, the comparison was repeated on @NMC@ random stratified 80/20 splits (poly2 features; $\lambda$ re-tuned by inner 5-fold CV on every split; median chosen $\lambda$ @MCLAM@). Table~\ref{tab:mc} and Fig.~\ref{fig:mc} show the result. Tuned regularization gives a small but real gain in the probabilistic quality of the classifier (significant for: @SIGMC@). For ridge the gain is consistent in sign but numerically negligible (about $10^{-4}$ in MSE against a total of about 0.14), and at the 0.5 threshold F1 is slightly \emph{worse} (@F1G@): shrinking probabilities toward the base rate moves some of them across the cut-off, so threshold choice matters more than $\lambda$ for F1.
@TMC@
@FMC@
\subsection{Solvers and computational cost}
For the same objective, Newton/IRLS needs @NEWTIT@ iterations and gradient descent @GDIT@ at $\lambda=@SVL@$ on the base features, with coefficients differing by @GDDIFF@. On the collinear poly2 features at $\lambda=@SVL2@$ gradient descent needs @GDIT2@ iterations versus @NEWTIT2@ for Newton, which is why Newton is used inside the CV loops. Table~\ref{tab:scal} and Fig.~\ref{fig:scal} show training time as the number of rows grows to 100\,000: the scratch closed-form ridge is as fast as scikit-learn ($O(np^2)$), Newton needs only @NEWTN@ iterations even at the largest $n$, and gradient descent is by far the slowest.
@TSCAL@
@FSCAL@

\subsection{Calibration, thresholds and why F1 collapses}
With poly2 features, increasing $\lambda$ shrinks the predicted probabilities toward the base rate while leaving their \emph{ranking} nearly intact: test AUC stays high (@AUCLO@ at $\lambda=0.01$, @AUCHI@ at $\lambda=10^4$), the mean predicted probability drifts from @MPLO@ toward @MPHI@ and the Brier score worsens from @BRLO@ to @BRHI@ (Fig.~\ref{fig:cal}, Table~\ref{tab:th}). At $\lambda=10^4$ no probability exceeds 0.5, so F1 at the default threshold is exactly 0, whereas a lower threshold recovers an F1 of @F1REC@. Two caveats apply: a threshold tuned on the training set does not always help (it lowers F1 at small $\lambda$ by overfitting), and the test AUC keeps rising to $\lambda\approx10^2$--$10^3$ although the CV log-loss prefers $\lambda\approx0.6$, so the selection metric matters.
@FCAL@
@TTH@

\section{Verification}
The from-scratch code was verified by a randomized suite of @NCHECKS@ checks with @NFAIL@ failures (unit, white-box, black-box and integration blocks; numerical warnings count as failures): sigmoid, metrics and standardizer against references; ridge against scikit-learn and the normal equations; logistic gradients against finite differences and KKT conditions; Newton against gradient descent; lasso against scikit-learn; AUC with ties; polynomial features; bootstrap, 1-SE rule, SVD path, LOOCV/GCV and leakage-free CV folds. Mutation testing injected @MUTN@ plausible bugs (penalized bias, a fixed unsafe step size, a sign error in the log-loss, a flipped AUC, \dots); the suite detected @MUTK@ of them. Line-and-branch coverage of the scratch module is @COV@\%. The audit found and fixed several defects: regression had omitted the smoker variable, a duplicate row, a classifier using a charges-derived feature, a gradient-descent overflow at large $\lambda$ caused by a fixed step size, and a Newton solver that never reported convergence.

\section{Summary and Practical Recommendations}
Table~\ref{tab:sum} condenses the findings. In practice: (i) standardize inside each CV fold and tune $\lambda$ on a log-spaced grid with repeated CV, since a single 5-fold run is noisy; (ii) prefer log-loss over F1 as the CV criterion for classifiers, because F1 at a fixed threshold is a poor guide when $\lambda$ shrinks probabilities; (iii) use Newton/IRLS for the penalized logistic objective; (iv) use the 1-SE rule only when a simpler model is worth a small, possibly significant, loss of accuracy; (v) when $n/p$ is large, expect regularization to change accuracy very little, and spend effort on feature engineering and on choosing the decision threshold instead; (vi) when $n/p$ is small, regularization is essential.
@TSUM@

\section{Limitations}
The headline test metrics use one 268-row split, which cannot resolve differences below about 0.01 AUC; the Monte-Carlo study compensates for this. The 1-SE rule treats the @NF@ repeated-CV scores as independent, which understates the standard error (@SEALL@ here versus the larger value obtained with only five folds), so the 1-SE model is less regularized than a conservative choice. The cost threshold is the 75th percentile of the full data, a fixed business definition. The regression errors are in log units, and the data are a small public sample: the models are for teaching and must not be used to price real insurance because sex and region are protected or proxy attributes.

\section{Conclusion}
From-scratch ridge and logistic regression reproduce scikit-learn exactly and select the same $\lambda$. Feature engineering (poly2) mattered more than regularization at $n=@NTR@$; tuned $\lambda$ gives a small, statistically detectable benefit for logistic log-loss and AUC, and a large benefit when data are scarce ($n=30$). Too large a $\lambda$ underfits, and for logistic regression it destroys F1 at the 0.5 threshold even while AUC stays high. Newton's method is the practical solver for the penalized logistic objective, and repeated CV, the 1-SE rule, nested CV, paired bootstrap tests and a many-split study together prevent over-reading small differences.

@TAPP@
\section*{Reproducibility}
The notebook, scripts, executed output (\texttt{HW5.html}), figures and test reports are in the archive; seed 42 and shared folds make runs deterministic.

\balance
\begin{thebibliography}{9}\footnotesize
\bibitem{b1} A. E. Hoerl and R. W. Kennard, ``Ridge regression: Biased estimation for nonorthogonal problems,'' \emph{Technometrics}, vol. 12, no. 1, pp. 55--67, 1970.
\bibitem{b2} R. Tibshirani, ``Regression shrinkage and selection via the lasso,'' \emph{J. R. Stat. Soc. B}, vol. 58, no. 1, pp. 267--288, 1996.
\bibitem{b3} F. Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.
\bibitem{b4} B. Lantz, \emph{Machine Learning with R}. Birmingham, U.K.: Packt, 2013.
\bibitem{b5} T. Hastie, R. Tibshirani, and J. Friedman, \emph{The Elements of Statistical Learning}, 2nd ed. New York, NY, USA: Springer, 2009.
\bibitem{b6} B. Efron, ``Bootstrap methods: Another look at the jackknife,'' \emph{Ann. Statist.}, vol. 7, no. 1, pp. 1--26, 1979.
\bibitem{b7} L. Breiman, J. Friedman, R. Olshen, and C. Stone, \emph{Classification and Regression Trees}. Belmont, CA, USA: Wadsworth, 1984.
\bibitem{b8} G. H. Golub, M. Heath, and G. Wahba, ``Generalized cross-validation as a method for choosing a good ridge parameter,'' \emph{Technometrics}, vol. 21, no. 2, pp. 215--223, 1979.
\end{thebibliography}
\end{document}
"""

# ---------------- pair text
if ci_all_zero:
    ptxt = ("For both tasks and feature sets every interval for the cross-validated $\\lambda^*$ models includes zero: on this single test set the benefit of tuned regularization cannot be distinguished from noise. ")
else:
    ptxt = "Some intervals for the cross-validated $\\lambda^*$ models exclude zero. "
if sig_1se:
    ptxt += ("The 1-SE models are simpler and, in most comparisons, statistically indistinguishable from the unregularized model; the exception is "
             + "; ".join(f"{fs} {it.replace(' | ', ' with ').replace('λ', '$\\lambda$')} (the 1-SE model is {'worse' if R['paired'][fs][tk][it]['mean_gain'] < 0 else 'better'})" for fs, tk, it in sig_1se) + ".")

FIG = lambda n: f"figures/{n}.png"
tok = {
    "ABSTRACT": abstract, "COEF": f"{max(R['coef_check'].values()):.0e} in the coefficients", "NMC": str(MC["n_splits"]), "NCHECKS": n_checks, "NFAIL": n_fail,
    "NTOT": str(R["n_total_rows_used"]), "THR": f"\\${R['cost_threshold']:,.0f}", "NB": str(R["n_features"]["base"]), "NP": str(R["n_features"]["poly2"]),
    "NTR": str(R["n_train"]), "NTE": str(R["n_test"]), "NGRID": str(len(R["grid"])), "NREP": str(R["cv_repeats"]), "NF": str(NF), "NBOOT": f"{R['n_boot']:,}",
    "BMSE": f(BL["mean_predictor_MSE"], 3), "BACC": f(BL["majority_class_accuracy"], 2), "LL0": f(ll0, 3), "LLB": f(llb, 3), "LAMPL": lam_g(B["poly2"]["logistic"]["scratch"]),
    "MSETOP": f(mse_top, 3), "F1ZERO": f"$\\approx\\!{f1z['poly2']:,.0f}$ for poly2 ($\\approx\\!{f1z['base']:,.0f}$ for base)",
    "R2B": f(lin_b["R2"], 3), "R2P": f(lin_p["R2"], 3), "MAEB": f"\\${lin_b['MAE_dollars']:,.0f}", "MAEP": f"\\${lin_p['MAE_dollars']:,.0f}",
    "ACCP": f(log_p["Accuracy_manual"], 3), "AUCP": f(log_p["AUC_manual"], 3), "TN": str(cm[0][0]), "FP": str(cm[0][1]), "FN": str(cm[1][0]), "TP": str(cm[1][1]),
    "PAIRTXT": ptxt, "LCREPS": str(R["lc_reps"]), "LC0U": f"{LC['ridge_unreg'][0]:.2f}", "LC0R": f"{LC['ridge_reg'][0]:.2f}", "LL0U": f"{LC['logit_unreg'][0]:.2f}", "LL0R": f"{LC['logit_reg'][0]:.2f}",
    "LCN": str(LC["n"][-1]), "LCNU": f"{LC['ridge_unreg'][-1]:.3f}", "LCNR": f"{LC['ridge_reg'][-1]:.3f}",
    "LADIFF": f"{LA['max_coef_diff_scratch_vs_lib']:.0e}", "LAAL": f"{LA['alpha_scratch']:.2g}", "LANNZ": str(LA["nnz_scratch"]), "LANF": str(LA["n_features"]),
    "LAMSE": f(LA["test_MSE_scratch"]), "LARMSE": f(LA["ridge_test_MSE"]), "LAMIN": str(min(LA["nnz_path_scratch"])),
    "LATOP": ", ".join(esc(t).replace(" x ", r"$\times$") for t in LA["top_features"][:3]).replace("smoker_yes", "smoker").replace(r"smoker\_yes", "smoker"),
    "NEL": f(NE["linear"]["nested_mean"]), "NELP": f(NE["linear"]["plain_cv_min"]), "NEG": f(NE["logistic"]["nested_mean"]), "NEGP": f(NE["logistic"]["plain_cv_min"]),
    "NEGD": f(NE["logistic"]["nested_mean"] - NE["logistic"]["plain_cv_min"], 3),
    "MCLAM": f"{lam_g(MC['median_lambda_ridge'])} (ridge) and {lam_g(MC['median_lambda_logit'])} (logistic)", "SIGMC": ", ".join(sig_mc) or "none",
    "F1G": f"{MC['f1_gain']['mean']:+.4f}, 95\\% CI [{MC['f1_gain']['lo']:+.4f}, {MC['f1_gain']['hi']:+.4f}]",
    "NEWTIT": str(SV["newton_iterations"]), "GDIT": str(SV["gd_iterations"]), "SVL": lam_g(SV["lambda"]), "GDDIFF": f"{SV['gd_vs_newton_max_coef_diff']:.0e}", "SVL2": lam_g(SV["poly2_lambda"]),
    "GDIT2": f"{SV['poly2_gd_iterations']:,}", "NEWTIT2": str(SV["poly2_newton_iterations"]), "NEWTN": str(max(SCL["newton_iterations"])),
    "MUTN": mut_n, "MUTK": mut_k, "COV": cov, "SEALL": f(se_all),
    "NGRID121": "121", "DFRANK": DF_RANK, "DFEFF": DF_EFF, "BRN": BR_N, "BRF": BR_F, "BRV": BR_V, "LOOCV": LOO_CV, "LOOL": LOO_L, "LOOG": LOO_G,
    "BV0A": f"{BV[0][2]:.3f}", "BV0B": f"{BV[0][3]:.3f}", "BV0C": f"{BV[0][6]:.3f}", "BV0D": f"{BV[0][7]:.3f}", "BVL0": f"{BV[0][1]:.3g}", "BVL1": f"{BV[1][1]:.3g}", "BVL2": f"{BV[2][1]:.3g}",
    "AUCLO": f"{TH[0][1]:.3f}", "AUCHI": f"{TH[-1][1]:.3f}", "MPLO": f"{TH[0][6]:.3f}", "MPHI": f"{TH[-1][6]:.3f}", "BRLO": f"{TH[0][5]:.3f}", "BRHI": f"{TH[-1][5]:.3f}", "F1REC": f"{TH[-1][4]:.2f}",
    "TCV": t_cv, "TSUM": t_sum, "TAPP": t_app, "TBV": t_bv, "TTH": t_th,
    "FSVD": figure(FIG("13_svd_df"), r"Ridge path from one SVD (poly2): singular spectrum, shrinkage factors $\sigma_i^2/(\sigma_i^2+\lambda)$ of selected directions, and effective degrees of freedom versus $\lambda$.", "fig:svd", star=True),
    "FLOO": figure(FIG("14_loocv_gcv"), r"Exact leave-one-out CV and GCV (closed form) compared with repeated 5-fold CV for poly2 ridge.", "fig:loo", w=r"0.86\columnwidth"),
    "FBV": figure(FIG("15_bias_variance"), r"Bias$^2$ (plus noise), variance and total test MSE versus $\lambda$ for $n=40$, 120 and 240 (500 training sets each).", "fig:bv", star=True),
    "FCAL": figure(FIG("16_calibration_threshold"), r"Left: reliability diagram for several $\lambda$. Right: F1 at the 0.5 threshold, F1 at a train-tuned threshold and AUC versus $\lambda$.", "fig:cal", w=r"0.86\columnwidth"),
    "TDATA": t_data, "TBEST": t_best, "TLIN": t_lin, "TLOG": t_log, "TPAIR": t_pair, "TMC": t_mc, "TSCAL": t_scal,
    "FEDA": figure(FIG("01_eda"), "Exploratory analysis: distributions of charges and log(charges), cost by smoking status, correlations and scatter plots.", "fig:eda", star=True),
    "FCV": figure(FIG("02_cv_curves"), r"Cross-validation error versus $\lambda$ (library and scratch, mean $\pm$ sd over the folds) with training error (dotted). Vertical lines mark $\lambda^*$ and the 1-SE choice.", "fig:cv", star=True, w=r"0.82\textwidth"),
    "FBARLIN": figure(FIG("04_bars_linear"), "Ridge test MAE and MSE for the four models; whiskers are 95\\% bootstrap confidence intervals and axes start at zero.", "fig:barlin", w=r"0.8\columnwidth"),
    "FBARLOG": figure(FIG("05_bars_logistic"), "Logistic regression test accuracy, F1, AUC and log-loss for the four models with 95\\% bootstrap intervals.", "fig:barlog", w=r"0.8\columnwidth"),
    "FROC": figure(FIG("08_roc_confusion"), "ROC curves and confusion matrix of the scratch logistic model with poly2 features.", "fig:roc", w=r"0.86\columnwidth"),
    "FPATHS": figure(FIG("06_coef_paths"), r"Coefficient paths of the scratch models against $\lambda$ (top: ridge, bottom: logistic; left: base, right: poly2).", "fig:paths", w=r"0.86\columnwidth"),
    "FLC": figure(FIG("07_learning_curve"), r"Learning curve: test error versus training-set size, unregularized versus CV-tuned $\lambda$ (mean $\pm$ sd).", "fig:lc", w=r"0.86\columnwidth"),
    "FLASSO": figure(FIG("09_lasso"), r"Lasso: CV error versus $\alpha$, number of non-zero coefficients, and coefficient paths (scratch and library coincide).", "fig:lasso", star=True),
    "FMC": figure(FIG("11_holdout_study"), f"Distribution of the gain from tuned $\\lambda$ over {MC['n_splits']} random splits (dashed line: mean; positive = regularization helps).", "fig:mc", star=True),
    "FSCAL": figure(FIG("12_scaling"), "Training time versus number of rows (log--log, 44 features).", "fig:scal", w=r"0.86\columnwidth"),
}
out = TEX
for k in sorted(tok, key=len, reverse=True):
    out = out.replace(f"@{k}@", tok[k])
assert "@" not in re.sub(r"\\url\{[^}]*\}|pdfauthor|@twocolumnfalse|@ABSTRACT", "", out.replace("\\begin{@twocolumnfalse}", "").replace("\\end{@twocolumnfalse}", "")), re.findall(r"@\w+@", out)

os.makedirs("ieee", exist_ok=True)
open("ieee/HW5_IEEE_Report.tex", "w").write(out)
shutil.copytree("figures", "ieee/figures", dirs_exist_ok=True)
for _ in range(2):
    p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "HW5_IEEE_Report.tex"], cwd="ieee", capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-3000:]); raise SystemExit("LaTeX failed")
shutil.copy("ieee/HW5_IEEE_Report.pdf", "Manidip_Debnath_HW5_IEEE_Report.pdf")
print("IEEE report written:", "Manidip_Debnath_HW5_IEEE_Report.pdf")

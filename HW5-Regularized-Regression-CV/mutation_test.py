"""Author: Manidip Debnath. 
Mutation testing: inject one deliberate bug at a time into scratch.py and check that the randomized test suite FAILS.
A mutant that the suite does not catch ("survivor") would reveal a gap in the tests.
Writes MUTATION_REPORT.md (autosaved after every mutant).
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

SRC = open("scratch.py").read()
MUTANTS = [
    ("ridge penalizes the bias term", "        P = np.eye(Xb.shape[1]) * self.lam\n        P[0, 0] = 0.0\n        self.w = np.linalg.solve",
     "        P = np.eye(Xb.shape[1]) * self.lam\n        self.w = np.linalg.solve"),
    ("ridge: lambda divided by n", "        P = np.eye(Xb.shape[1]) * self.lam\n", "        P = np.eye(Xb.shape[1]) * self.lam / len(Xb)\n"),
    ("logistic GD: bias gets penalized", "        reg[0] = 0.0\n        return g + reg", "        return g + reg"),
    ("logistic GD: fixed step size 0.5 (the original divergence bug)", "lr = self.lr if self.lr is not None else 1.0 / L", "lr = self.lr if self.lr is not None else 0.5"),
    ("sigmoid without overflow protection", "def sigmoid(z):\n", "def sigmoid(z):\n    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))\n\n\ndef _sigmoid_orig(z):\n"),
    ("standardizer uses ddof=1", "self.mu, self.sd = X.mean(0), X.std(0)", "self.mu, self.sd = X.mean(0), X.std(0, ddof=1)"),
    ("F1 formula missing factor 2", "return float(2 * prec * rec / (prec + rec))", "return float(prec * rec / (prec + rec))"),
    ("MSE computed as MAE", "def mse(y, p): return float(np.mean((y - p) ** 2))", "def mse(y, p): return float(np.mean(np.abs(y - p)))"),
    ("accuracy off by one sample", "def acc(y, p): return float(np.mean(y == p))", "def acc(y, p): return float(np.sum(y == p) / (len(y) + 1))"),
    ("lasso threshold doubled", "wj = soft_threshold(rho, self.alpha) / col[j]", "wj = soft_threshold(rho, 2 * self.alpha) / col[j]"),
    ("soft-threshold without dead zone", "return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)", "return z - np.sign(z) * t"),
    ("AUC ignores ties (max rank)", "avg_rank = np.cumsum(cnt) - (cnt - 1) / 2.0", "avg_rank = np.cumsum(cnt)"),
    ("AUC reversed", "return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))", "return 1 - float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))"),
    ("CV leakage: scaler fitted on ALL rows", "sc = Standardizer().fit(X[a])\n        m = make_model()", "sc = Standardizer().fit(X)\n        m = make_model()"),
    ("Newton gradient missing 1/n on penalty", "g = Xb.T @ (p - y) / n + P @ w / n", "g = Xb.T @ (p - y) / n + P @ w"),
    ("one-SE rule picks smallest instead of largest lambda", "return b, int(ok.max())", "return b, int(ok.min())"),
    ("polynomial features drop the top degree", "for deg in range(1, degree + 1)", "for deg in range(1, degree)"),
    ("bootstrap not reproducible (breaks pairing)", "idx = np.random.RandomState(seed).randint(0, n, (n_boot, n))", "idx = np.random.RandomState().randint(0, n, (n_boot, n))"),
    ("ridge: lambda=0 fallback removed", "        if self.lam == 0:\n", "        if False:\n"),
    ("effective df uses s instead of s^2", "return float(np.sum(sv ** 2 / (sv ** 2 + lam)))", "return float(np.sum(sv / (sv ** 2 + lam)))"),
    ("LOOCV without leverage correction", "return float(np.mean((e / (1 - h)) ** 2))", "return float(np.mean(e ** 2))"),
    ("SVD path loses intercept recentering", "B = np.array([ym - zm @ w for w in W])", "B = np.array([ym for w in W])"),
    ("log-loss sign error", "return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))", "return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))"),
]
rows, killed = [], 0
for i, (name, old, new) in enumerate(MUTANTS, 1):
    assert SRC.count(old) == 1, f"mutant '{name}': pattern found {SRC.count(old)} times"
    d = tempfile.mkdtemp()
    open(f"{d}/scratch.py", "w").write(SRC.replace(old, new))
    shutil.copy("run_tests.py", d)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "run_tests.py", "--target", "5000", "--skip-project"], cwd=d, capture_output=True, text=True, timeout=240)
        ok = r.returncode == 1
        first = ""
        rep = open(f"{d}/TEST_REPORT.md").read() if os.path.exists(f"{d}/TEST_REPORT.md") else ""
        blocks = [l.split("|")[1].strip() for l in rep.splitlines() if l.startswith("| ") and "| 0 |" not in l and "100.00%" not in l and "Block" not in l]
        first = ", ".join(blocks[:3]) if blocks else ("crashed: " + r.stderr.strip().splitlines()[-1][:80] if r.returncode not in (0, 1) else "")
        ok = ok or r.returncode not in (0, 1)
    except subprocess.TimeoutExpired:
        ok, first = True, "timeout (diverged)"
    killed += ok
    rows.append((i, name, "KILLED" if ok else "**SURVIVED**", first, f"{time.time() - t0:.0f}s"))
    shutil.rmtree(d, ignore_errors=True)
    md = ["# Mutation testing report", "", f"Mutants killed so far: **{killed} / {i}** of {len(MUTANTS)}", "",
          "| # | Injected bug | Result | Caught by | Time |", "|---:|---|---|---|---:|"] + [f"| {a} | {b} | {c} | {d_} | {e} |" for a, b, c, d_, e in rows]
    open("MUTATION_REPORT.md", "w").write("\n".join(md))
    print(f"{i:2d}/{len(MUTANTS)} {'KILLED  ' if ok else 'SURVIVED'} {name}  [{first}]", flush=True)
print(f"mutation score: {killed}/{len(MUTANTS)}")

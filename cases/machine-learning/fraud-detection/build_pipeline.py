"""Generate pipeline.ipynb (run: python build_pipeline.py)."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from any directory

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

CASE = "cases/machine-learning/fraud-detection"

# ---------------------------------------------------------------- front matter
md(r"""
# One Application, Eight Layers: Card-Fraud Scoring with a Quantum Kernel, from Data to a Go/No-Go Decision

**Open-source tools to decide which quantum application is worth it, today and in the near future.**

Repository: [quantum-application-lifecycle](https://github.com/MaldoAlberto/quantum-application-lifecycle), case `cases/machine-learning/fraud-detection`.
[Open in Google Colab](https://colab.research.google.com/github/MaldoAlberto/quantum-application-lifecycle/blob/main/cases/machine-learning/fraud-detection/pipeline.ipynb).

Welcome. This is a **tutorial**: every cell runs as written. Each chapter opens with a question to keep in mind, and
[Question this demo](#question-this-demo) helps you bring the decision to your own problem.

This is the second case of the repository. The first case ([asset split](../../optimization/asset-split/))
was an optimization problem. This one is **machine learning**: score each card transaction as fraud
or not fraud on the public ULB credit-card fraud data set (284,807 transactions, 492 frauds), with a
**fidelity quantum kernel** and a support-vector machine (a "QSVM"). The kernel between two
transactions $a$ and $b$ is

$$K(a,b) = \left|\langle \psi(a)\,|\,\psi(b)\rangle\right|^2, \qquad |\psi(x)\rangle = U(x)\,|0\rangle^{\otimes k},$$

where $U(x)$ loads $k$ features into $k$ qubits. On a QPU each entry is one circuit,
$U(b)^\dagger U(a)$, measured many times: the probability of reading all zeros is $K(a,b)$.

**This comparison has been done before; we build on it.** Quantum-kernel SVMs vs classical models on
this exact data set were benchmarked in arXiv:2610.17027 (matched samples and features; no quantum
advantage) and quantum-kernel k-means in arXiv:2608.15718 (no robust advantage). We reproduce the
matched-constraint comparison as a sanity check, then add what those benchmarks do not focus on:
the **cost per transaction** on a device (compilation, noise, mitigation shots, fault-tolerant
time), **how it scales** with features and training data, and a **verdict per hardware horizon**.

By the end of this notebook you should be able to answer five practical questions:

1. **Why must the classical baseline come first, and why does the "matched" baseline matter?**
2. **What is kernel concentration, and why does it cost shots?**
3. **How many circuits does a quantum kernel need to train, and to score one transaction?**
4. **What does noise do to a kernel entry, and how much does mitigation recover?**
5. **Could a fault-tolerant machine score transactions in real time?**

**Scope, stated up front.** Real, public data. Every quantum number is a **simulation** or an
**estimate** on a laptop CPU, except the IBM hardware runs reported in Section 8.3. The noise model uses typical
superconducting-like error rates (the same as case 1), not the calibration of any specific device.

**Who this is for.** Basic Python and the idea that a qubit is measured as 0 or 1 with some
probability. Terms are in the [Glossary](../../../GLOSSARY.md); each chapter opens with a green
**In plain words** box. Read only those boxes and the chapter summaries for a first pass.
""")

md(r"""
## Table of Contents

- [Glossary of terms (separate page)](../../../GLOSSARY.md)
- [Why this tutorial matters](#why-this-tutorial-matters)
- [Installation](#installation)
- [Imports](#imports)
- [Shared setup](#shared-setup)
- [Chapter 1 — Formulation: from transactions to qubits](#chapter-1)
- [Chapter 2 — Classical baseline: first, not last](#chapter-2)
- [Chapter 3 — The algorithm: a fidelity quantum kernel in ideal simulation](#chapter-3)
- [Chapter 4 — Compilation: one circuit per kernel entry](#chapter-4)
- [Chapter 5 — Noise and error mitigation (NISQ today)](#chapter-5)
- [Chapter 6 — Quantum error correction: the logical layer](#chapter-6)
- [Chapter 7 — Fault-tolerant resource estimate: cost per transaction](#chapter-7)
- [Chapter 8 — Evaluation and decision](#chapter-8)
  - [8.1 One table across the layers](#sec-8-1)
  - [8.2 The scale curve](#sec-8-2)
  - [8.3 Verdict per hardware horizon](#sec-8-3)
  - [8.4 The pipeline in one figure, and verdict.json](#sec-8-4)
- [Question this demo](#question-this-demo)
- [Wrap-up](#wrap-up)
- [What to try next](#what-to-try-next)
- [References](#references)
""")

md(r"""
<a id="why-this-tutorial-matters"></a>

## Why this tutorial matters

> **The QPU is not a luxury: it is a tool, and you must understand when to use it.**
> *La QPU no es un lujo: es una herramienta, y hay que entender en qué momento usarla.*

Fraud scoring is a real-time task: a card network scores each transaction in milliseconds, and
gradient-boosted trees do it in microseconds. A quantum kernel can look competitive in an
accuracy table and still be unusable, because every kernel entry is a circuit, every circuit needs
shots, and scoring one transaction needs one entry per support vector. This tutorial follows the
numbers from the data to that latency, one layer and one tool at a time:

| Chapter | Layer | Tool | Cross-check kept |
|---|---|---|---|
| 1 | Formulation | pandas + scikit-learn (time split, PCA) | |
| 2 | Classical baseline | scikit-learn + XGBoost | arXiv:2610.17027 numbers |
| 3 | Algorithm | PennyLane `default.qubit` (statevectors) + scikit-learn `SVC(kernel="precomputed")` | closed-form angle kernel |
| 4 | Compilation | pytket (Quantinuum) | PennyLane exact value of the compiled circuit |
| 5 | Error mitigation | Mitiq (Unitary Fund) ZNE, executor = PennyLane `default.mixed` | |
| 6 | Error correction | Stim + PyMatching surface-code memory | case-1 Λ |
| 7 | FT resource estimate | Microsoft Resource Estimator (`qdk`) | |
| 8 | Decision | one table, four checks per horizon | |
""")

md(r"""
<a id="installation"></a>

## Installation

Everything runs on simulators, locally or in Google Colab. The cell below installs only missing
packages, at the versions this notebook was last tested with. Mitiq and cirq-core are installed with
`--no-deps` so they do not downgrade NumPy. If the helper module `pipeline.py` is missing (for
example in Colab), the cell clones the repository and moves into the case directory.

**Data.** The data set is downloaded with `kagglehub` (dataset `mlg-ulb/creditcardfraud`, about
150 MB). Kaggle may ask you to sign in. License: database under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/), contents under the [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/).
The data is cached outside version control; set the environment variable `KAGGLEHUB_CACHE` to reuse
an existing download. Never commit the CSV.
""")
code(r"""
# Installs only what is missing (Google Colab, a fresh virtualenv); does nothing if everything is present.
import importlib.util, os, subprocess, sys

REPO = "https://github.com/MaldoAlberto/quantum-application-lifecycle"
CASE_DIR = "cases/machine-learning/fraud-detection"
if not os.path.exists("pipeline.py"):
    if not os.path.isdir("quantum-application-lifecycle"):
        subprocess.check_call(["git", "clone", "-q", "--depth", "1", REPO])
    os.chdir(os.path.join("quantum-application-lifecycle", CASE_DIR))
print("working directory:", os.path.basename(os.getcwd()))

packages = {"pennylane": "pennylane==0.45.1", "pytket": "pytket==2.18.6", "stim": "stim==1.16.0",
            "pymatching": "pymatching==2.4.0", "qsharp": "qsharp==1.31.0", "qdk": "qdk==1.35.0",
            "sklearn": "scikit-learn==1.9.1", "xgboost": "xgboost==3.2.0", "kagglehub": "kagglehub",
            "pandas": "pandas", "matplotlib": "matplotlib"}
no_deps = {"mitiq": "mitiq==1.1.0", "cirq": "cirq-core==1.6.1"}
packages.update({"duet": "duet", "sortedcontainers": "sortedcontainers", "tabulate": "tabulate",
                 "sympy": "sympy", "scipy": "scipy", "tqdm": "tqdm"})
missing = [pkg for module, pkg in packages.items() if importlib.util.find_spec(module) is None]
missing_nd = [pkg for module, pkg in no_deps.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
if missing_nd:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", *missing_nd])
print("missing before install:", (missing + missing_nd) or "none")
""")

md(r"""
<a id="imports"></a>

## Imports
""")
code(r"""
import os, shutil, time, warnings
warnings.filterwarnings("ignore")
T_START = time.perf_counter()
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
import pennylane as qml, sklearn, xgboost, pytket, mitiq, cirq, stim, pymatching
from importlib.metadata import version
from pipeline import *

print("pennylane", qml.__version__, "| scikit-learn", sklearn.__version__, "| xgboost", xgboost.__version__,
      "| numpy", np.__version__, "| pandas", pd.__version__)
print("pytket", pytket.__version__, "| mitiq", mitiq.__version__, "| cirq", cirq.__version__,
      "| stim", stim.__version__, "| pymatching", pymatching.__version__, "| qdk", version("qdk"))
print("free disk: %.2f GB" % (shutil.disk_usage("/").free / 1e9))
assert shutil.disk_usage("/").free > 0.5e9, "less than 500 MB free disk: stop"
""")

md(r"""
<a id="shared-setup"></a>

## Shared setup

Figures go to `figures/`. `FIG` collects the one number per layer for the pipeline figure (8.4).
Main configuration: **k = 4 features (= 4 qubits)** and **n_train = 400** training transactions for
the quantum side, close to the matched setting of arXiv:2610.17027 (500 samples, 4 PCA features).
""")
code(r"""
os.makedirs("figures", exist_ok=True)
FIG = {}
K_MAIN, N_MAIN, FRAUD_FRAC = 4, 400, 0.20
K_LIST = [2, 4, 6, 8]            # features = qubits, for the quality curve
K_CONC = [2, 4, 6, 8, 10, 12]    # for the concentration and compilation curves
""")

# ---------------------------------------------------------------- chapter 1
md(r"""
<a id="chapter-1"></a>

# Chapter 1 — Formulation: from transactions to qubits

<div class="alert alert-block alert-success">
<b>In plain words.</b> Fraud is rare (0.17% of transactions), and the future must not leak into the
past. We sort transactions by time, train on the earliest 56%, choose settings on the next 14% and
test on the last 30%, which no model sees until the end. A qubit per feature means few features, so
we compress the 29 inputs to k principal components. The quantum side trains on 400 transactions,
20% of them frauds.
</div>

**Question to keep in mind.** What does a mistake cost in your problem, and who pays for it: a missed case or a false alarm?

**Runs on (hybrid deployment):** CPU

* **Step:** time-ordered split; standardize on train; PCA to $k$ features rescaled to unit variance.
  `Time` is used for the split only; the full classical model also gets it as a feature.
* **Tool:** pandas + scikit-learn (`StandardScaler`, `PCA`); data via `kagglehub`.
* **Measures:** rows and frauds per split; explained variance at $k$.
* **Next layer needs:** one untouched, imbalanced test set that every model is scored on.
""")
code(r"""
t0 = time.perf_counter()
df = load_transactions()
y = df["Class"].to_numpy()
tr, va, te = time_split(len(df))
print(f"rows {len(df):,}, frauds {y.sum()} ({100 * y.mean():.3f}%), load {time.perf_counter() - t0:.1f} s")
for name, idx in [("train", tr), ("validation", va), ("test", te)]:
    print(f"  {name:10s} {len(idx):7,} rows, {int(y[idx].sum()):3d} frauds ({100 * y[idx].mean():.3f}%)")

PCS, EXPL = {}, {}
for k in sorted(set(K_LIST + K_CONC)):
    PCS[k], EXPL[k] = pca_features(df, tr, k)
print("explained variance:", {k: round(v, 3) for k, v in EXPL.items()})

q_idx = quantum_subsample(y, tr, n=N_MAIN, fraud_frac=FRAUD_FRAC)
v_idx = validation_subsample(y, va)
print(f"quantum training subset: {len(q_idx)} rows, {int(y[q_idx].sum())} frauds; "
      f"validation subset: {len(v_idx)} rows, {int(y[v_idx].sum())} frauds")
yq, yv, yt = y[q_idx], y[v_idx], y[te]
FIG[1] = f"time split; k = {K_MAIN} PCA features = {K_MAIN} qubits; n_train = {N_MAIN}"
""")
md(r"""
**Reading the output.** The test set holds the last 30% of transactions (about 85,000, about 100
frauds). Only 28 frauds fall in the validation window, so model selection is noisy; we say so and keep
it identical for every model. Four components keep only a minority of the variance of the 29 inputs:
that is the price of mapping features to qubits one to one.

<details>
<summary><b>Check your understanding.</b> Why not report accuracy?</summary>

A model that always says "not fraud" is 99.8% accurate. PR-AUC (area under precision-recall) only
rewards ranking frauds above legitimate transactions, so it is the main metric here.
</details>

**Chapter 1 summary.** Real data, time-ordered split, one untouched test set; $k$ PCA features become
$k$ qubits; 400 training rows (80 frauds) for the quantum side.
""")

# ---------------------------------------------------------------- chapter 2
md(r"""
<a id="chapter-2"></a>

# Chapter 2 — Classical baseline: first, not last

<div class="alert alert-block alert-success">
<b>In plain words.</b> Before any quantum model, we ask how well ordinary models do, in two settings:
<b>matched</b> (the same 4 features and 400 rows the quantum model gets) and <b>full</b> (all 30
features, all 159,000 training rows). The matched one tells us if the quantum kernel is a good
kernel; the full one tells us if it is a good product.
</div>

**Question to keep in mind.** What is the simplest solution you would accept in your problem? Have you given it a fair chance?

**Runs on (hybrid deployment):** CPU

* **Step:** logistic regression, RBF-SVM and XGBoost; class weights for imbalance; small grids
  chosen on validation PR-AUC.
* **Tool:** scikit-learn + XGBoost.
* **Measures:** test PR-AUC (with 95% bootstrap interval), recall at precision 0.9, best F1, and
  latency per transaction.
* **Next layer needs:** the PR-AUC to beat, and the latency to beat.
""")
code(r"""
t0 = time.perf_counter()
ROWS = []          # (model, setting, metrics)
SCORES = {}        # test scores, for the bootstrap
P = PCS[K_MAIN]
for name in ["logreg", "rbf-svm", "xgboost"]:
    m, f, g = fit_classical(name, P[q_idx], yq, P[v_idx], yv)
    SCORES[(name, "matched")] = s = f(P[te])
    ROWS.append((name, f"matched (k={K_MAIN}, n={N_MAIN})", scores(yt, s), g))

# full: 30 features (V1..V28, log Amount, Time), standardized on train, all training rows
from sklearn.preprocessing import StandardScaler
FULL_COLS = PCA_INPUT + ["Time"]
Xfull = StandardScaler().fit(df[FULL_COLS].to_numpy()[tr]).transform(df[FULL_COLS].to_numpy())
FULL_FN = {}
for name in ["logreg", "xgboost"]:   # RBF-SVM is O(n^2) on 159k rows: not run
    m, f, g = fit_classical(name, Xfull[tr], y[tr], Xfull[v_idx], yv)
    FULL_FN[name] = f
    SCORES[(name, "full")] = s = f(Xfull[te])
    ROWS.append((name, "full (30 features, all train)", scores(yt, s), g))

for (name, setting, sc, g) in ROWS:
    lo, hi = bootstrap_pr_auc(yt, SCORES[(name, setting.split()[0])])
    sc["ci"] = (lo, hi)
    print(f"{name:8s} {setting:30s} PR-AUC {sc['pr_auc']:.3f} [{lo:.3f}, {hi:.3f}]  "
          f"recall@P0.9 {sc['recall_at_p90']:.3f}  F1 {sc['best_f1']:.3f}  {g}")

BEST_MATCHED = max((r for r in ROWS if r[1].startswith("matched")), key=lambda r: r[2]["pr_auc"])
BEST_FULL = max((r for r in ROWS if r[1].startswith("full")), key=lambda r: r[2]["pr_auc"])
LAT = latency_per_transaction(FULL_FN["xgboost"], Xfull[te[:20000]])
T_XGB_TRAIN = time.perf_counter()
fit_classical("xgboost", Xfull[tr], y[tr], Xfull[v_idx], yv)
T_XGB_TRAIN = (time.perf_counter() - T_XGB_TRAIN) / 4      # grid of 4 fits -> one fit
print(f"\nbest matched: {BEST_MATCHED[0]} {BEST_MATCHED[2]['pr_auc']:.3f}; "
      f"best full: {BEST_FULL[0]} {BEST_FULL[2]['pr_auc']:.3f}")
print(f"XGBoost (full) latency: {LAT['batched'] * 1e6:.2f} us per transaction batched, "
      f"{LAT['single'] * 1e3:.2f} ms one at a time; one training fit about {T_XGB_TRAIN:.1f} s")
print(f"chapter time {time.perf_counter() - t0:.0f} s")
FIG[2] = (f"PR-AUC {BEST_MATCHED[2]['pr_auc']:.2f} matched, {BEST_FULL[2]['pr_auc']:.2f} full; "
          f"XGBoost {LAT['batched'] * 1e6:.1f} us/transaction")
""")
md(r"""
**Reading the output.** Two sanity checks against arXiv:2610.17027, as order-of-magnitude
references only (their split, sampling and models differ): they report classical PR-AUC about 0.75
when restricted to 500 samples and 4 PCA features, and about 0.98 on full data with 30 features. Our
matched numbers land near 0.75. Our full-data numbers are lower, because our test set is the
**later** 30% of transactions (a time-ordered split, so the fraud patterns drift) rather than a
random split. The bootstrap intervals are wide (about 100 test frauds), so differences below a few
hundredths are not meaningful.

<details>
<summary><b>Check your understanding.</b> The matched baseline is weaker than the full one. Which one
must a quantum kernel beat?</summary>

Both, for different claims. Beating the matched one would say "this is a good kernel for 4 features".
Only beating the full one (or matching it at lower cost) would make it worth deploying.
</details>

**Chapter 2 summary.** Classical PR-AUC is about 0.63-0.75 with the quantum model's constraints and
about 0.77-0.79 with all the data; XGBoost scores a transaction in well under a microsecond in a
batch.
""")

# ---------------------------------------------------------------- chapter 3
md(r"""
<a id="chapter-3"></a>

# Chapter 3 — The algorithm: a fidelity quantum kernel in ideal simulation

<div class="alert alert-block alert-success">
<b>In plain words.</b> Each transaction becomes a quantum state; the kernel says how much two states
overlap. An SVM then uses those overlaps as its similarity measure. In simulation we compute every
state once and take all overlaps by matrix multiplication. A real QPU cannot do that: it must run one
circuit, many times, for every pair.
</div>

**Question to keep in mind.** What would a quantum model have to see in your data that a classical one does not? Why do you believe it is there?

**Runs on (hybrid deployment):** CPU+QPU loop (kernel entries on the QPU, SVM on the CPU)

* **Step:** two embeddings: **angle** ($R_Y(x_i)$ per qubit, a product state, no entanglement) and a
  **ZZ-type / IQP-style** embedding ($H$, $R_Z(x_i)$, $R_{ZZ}(x_i x_j)$ on all pairs, two repeats,
  `qml.IQPEmbedding`). A bandwidth $c$ scales the inputs, $x \to c\,x$ (Shaydulin and Wild); $c$
  and the SVM $C$ are chosen on validation PR-AUC.
* **Tool:** PennyLane `default.qubit` with parameter broadcasting; scikit-learn
  `SVC(kernel="precomputed")`.
* **Measures:** test PR-AUC vs $k$; kernel concentration (variance of off-diagonal entries) vs $k$.
* **Next layer needs:** the chosen bandwidth and the number of support vectors (= circuits per
  prediction).
""")
code(r"""
t0 = time.perf_counter()
Q = {}            # (kind, k) -> fitted QSVM dict
for k in K_LIST:
    for kind in ["angle", "iqp"]:
        q = fit_qsvm(PCS[k][q_idx], yq, PCS[k][v_idx], yv, kind)
        q["test"] = scores(yt, qsvm_scores(q, PCS[k][te]))
        Q[(kind, k)] = q
        print(f"k={k} {kind:5s}: bandwidth {q['bw']}, C {q['C']}, support vectors {q['n_sv']:3d}, "
              f"val PR-AUC {q['val_pr_auc']:.3f}, test PR-AUC {q['test']['pr_auc']:.3f}")

MATCHED_K = {}
for k in K_LIST:
    MATCHED_K[k] = max(scores(yt, fit_classical(n, PCS[k][q_idx], yq, PCS[k][v_idx], yv)[1](PCS[k][te]))["pr_auc"]
                       for n in ["logreg", "rbf-svm", "xgboost"])
print("best classical matched PR-AUC per k:", {k: round(v, 3) for k, v in MATCHED_K.items()})

QM = Q[("iqp", K_MAIN)]
qs = qsvm_scores(QM, PCS[K_MAIN][te])
QM["ci"] = bootstrap_pr_auc(yt, qs)
print(f"\nmain QSVM (IQP-style, k={K_MAIN}): test PR-AUC {QM['test']['pr_auc']:.3f} "
      f"[{QM['ci'][0]:.3f}, {QM['ci'][1]:.3f}], recall@P0.9 {QM['test']['recall_at_p90']:.3f}, "
      f"support vectors {QM['n_sv']}/{N_MAIN}")
print(f"chapter time {time.perf_counter() - t0:.0f} s")
""")
md(r"""
**A classical surrogate check.** The angle embedding makes a product state, so its kernel has a
closed form, $K(a,b)=\prod_i \cos^2\!\big((a_i-b_i)/2\big)$: no quantum computer is needed to
evaluate it. The cell checks that the simulated kernel equals the formula.
""")
code(r"""
qa = Q[("angle", K_MAIN)]
Xa = qa["bw"] * PCS[K_MAIN][q_idx][:50]
K_sim = fidelity_kernel(*(2 * [embed_states(Xa, "angle")]))
K_formula = np.prod(np.cos((Xa[:, None, :] - Xa[None, :, :]) / 2) ** 2, axis=2)
print(f"angle kernel, simulated vs closed form: max |difference| = {np.abs(K_sim - K_formula).max():.1e}")
""")
md(r"""
**Kernel concentration.** As qubits grow, overlaps between random-looking states shrink toward
$2^{-k}$ and bunch together (Thanasilp et al.). The SVM can only use the **spread** of the entries,
and a QPU estimates each entry from shots. We measure the off-diagonal variance on the 400 training
rows, at bandwidth 1.0 and at the chosen bandwidth, and the shots needed to resolve one entry to 10%
of that spread: $S = \overline{K(1-K)} / (0.1\,\sigma_{\text{off}})^2$.
""")
code(r"""
t0 = time.perf_counter()
CONC = {}
bw_sel = QM["bw"]
for k in K_CONC:
    X = PCS[k][q_idx]
    K1 = fidelity_kernel(*(2 * [embed_states(1.0 * X, "iqp")]))
    Ks = fidelity_kernel(*(2 * [embed_states(bw_sel * X, "iqp")]))
    CONC[k] = dict(bw1=concentration(K1), sel=concentration(Ks),
                   shots_bw1=shots_per_entry(K1), shots_sel=shots_per_entry(Ks))
    print(f"k={k:2d}: bandwidth 1.0 mean {CONC[k]['bw1']['mean']:.3f} var {CONC[k]['bw1']['var']:.2e} "
          f"shots {CONC[k]['shots_bw1']:7.0f} | bandwidth {bw_sel} mean {CONC[k]['sel']['mean']:.3f} "
          f"var {CONC[k]['sel']['var']:.2e} shots {CONC[k]['shots_sel']:5.0f}")
SHOTS_ENTRY = int(np.ceil(shots_per_entry(QM["K_train"])))
print(f"\nshots per kernel entry at the chosen setting (k={K_MAIN}): {SHOTS_ENTRY}")
print(f"chapter time {time.perf_counter() - t0:.0f} s")
FIG[3] = (f"QSVM PR-AUC {QM['test']['pr_auc']:.2f} (ideal, k={K_MAIN}); "
          f"{QM['n_sv']} support vectors")
""")
md(r"""
**Reading the output.** The quantum kernel lands in the same range as the matched classical models,
not above them, and the small-bandwidth setting chosen by validation is the one where the kernel is
close to a classical RBF-like kernel (Shaydulin and Wild; Bowles et al. found that classical
baselines beat prototypical quantum models on small data sets). At bandwidth 1.0 the variance of the
entries drops quickly with $k$ and the shots needed per entry grow: this is concentration.
Choosing a small bandwidth avoids it, at the price of a kernel that is nearly classical.

<details>
<summary><b>Check your understanding.</b> Why does the number of support vectors matter for a QPU?</summary>

Scoring a new transaction needs $K(x, s)$ for every support vector $s$: one circuit each, with
hundreds or thousands of shots each. The support-vector count is the number of circuits per
transaction.
</details>

**Chapter 3 summary.** Ideal quantum-kernel PR-AUC is comparable to the matched classical baseline,
not better, and below the full one. The angle kernel is classically computable in closed form;
the IQP-style kernel concentrates at larger bandwidths, which costs shots.
""")

# ---------------------------------------------------------------- chapter 4
md(r"""
<a id="chapter-4"></a>

# Chapter 4 — Compilation: one circuit per kernel entry

<div class="alert alert-block alert-success">
<b>In plain words.</b> On hardware, a kernel entry is the circuit $U(b)^\dagger U(a)$. The IQP-style
embedding couples every pair of qubits, but real chips only couple neighbours, so the compiler adds
SWAPs. We count two-qubit gates (CZ) on a line and on a sparse "ladder" map.
</div>

**Question to keep in mind.** What did the design assume about the machine? Which of those assumptions would you check first?

**Runs on (hybrid deployment):** CPU

* **Step:** build $U(b)^\dagger U(a)$ in pytket, `FullPeepholeOptimise`, then `DefaultMappingPass`
  (placement + routing), rebase to {CZ, Rz, SX, X}.
* **Tool:** pytket. Cross-check: the compiled circuit, converted to PennyLane, returns the same
  $K(a,b)$ as the statevector kernel.
* **Measures:** CZ count and depth vs $k$ on line, ladder (degree 3) and all-to-all maps.
* **Next layer needs:** the compiled circuit (for noise) and its depth (for time per shot).
""")
code(r"""
t0 = time.perf_counter()
Xs = bw_sel * PCS[K_MAIN][q_idx]
a, b = Xs[0], Xs[1]
CU_MAIN = tk_compile(tk_overlap_circuit(a, b, "iqp"), line_map(K_MAIN))
tape, n = tk_to_tape(CU_MAIN, K_MAIN)
Sa, Sb = embed_states(np.array([a, b]), "iqp")
print(f"cross-check: compiled circuit {exact_expval(tape, n):.10f} vs statevector kernel "
      f"{fidelity_kernel(Sa[None], Sb[None])[0, 0]:.10f}")

COMP = {}
rng = np.random.default_rng(3)
for k in K_CONC:
    c = tk_overlap_circuit(*(bw_sel * PCS[k][q_idx][rng.choice(N_MAIN, 2, replace=False)]), "iqp")
    COMP[k] = {m: tk_stats(tk_compile(c, cm)) for m, cm in
               [("line", line_map(k)), ("ladder", ladder_map(k)), ("all-to-all", None)]}
    print(f"k={k:2d}: CZ line {COMP[k]['line']['2q']:5d} (depth {COMP[k]['line']['depth']:5d}), "
          f"ladder {COMP[k]['ladder']['2q']:5d}, all-to-all {COMP[k]['all-to-all']['2q']:5d}")
ca = tk_stats(tk_compile(tk_overlap_circuit(a, b, "angle"), line_map(K_MAIN)))
print(f"angle embedding, k={K_MAIN}: {ca['2q']} CZ, depth {ca['depth']}")
DEPTH_MAIN = COMP[K_MAIN]["line"]["depth"]
CZ_LIMIT = 1 / (2 * 8e-3)      # the noise model puts p2 = 8e-3 on each of the two qubits
print(f"one expected CZ error at p2 = 8e-3 per qubit after about {CZ_LIMIT:.0f} CZ; "
      f"chapter time {time.perf_counter() - t0:.0f} s")
FIG[4] = (f"{COMP[K_MAIN]['line']['2q']} CZ at k={K_MAIN}, {COMP[8]['line']['2q']} at k=8 (line)")
""")
md(r"""
**Reading the output.** The CZ count grows roughly as $k^2$ (all pairs) times the routing overhead.
With a 0.8% error on each qubit of a CZ (about 1.6% per CZ), one error is expected after about 62 CZ. At $k=4$ the
routed circuit is already past that; at $k=8$ it is several times past it. The angle embedding needs no CZ at all, which is exactly why it
is classically easy.

<details>
<summary><b>Check your understanding.</b> Why does routing not change $K(a,b)$?</summary>

Routing only permutes which physical qubit holds which logical qubit. The kernel is the probability
of all zeros, which does not depend on the order of the qubits.
</details>

**Chapter 4 summary.** One kernel entry is a circuit with about a hundred CZ at $k=4$ and several
hundred at $k=8$ on a line.
""")

# ---------------------------------------------------------------- chapter 5
md(r"""
<a id="chapter-5"></a>

# Chapter 5 — Noise and error mitigation (NISQ today)

<div class="alert alert-block alert-success">
<b>In plain words.</b> We run the compiled kernel circuits on a noisy simulator and compare with the
ideal kernel. Then we apply zero-noise extrapolation (ZNE): run each circuit at 1x, 3x and 5x the
noise and extrapolate back to zero. ZNE costs extra shots.
</div>

**Question to keep in mind.** How would you notice that noise changed your decision, and not only your numbers?

**Runs on (hybrid deployment):** QPU shots + CPU

* **Step:** noise model from case 1 (depolarizing 3e-4 per 1q gate, 8e-3 on each qubit after a CZ, 1.5% readout);
  10 training transactions at $k=4$, all 45 off-diagonal pairs.
* **Tool:** Mitiq `execute_with_zne` (`fold_global`, Richardson), executor = PennyLane
  `default.mixed`. Values are exact expectations (no shot noise).
* **Measures:** mean absolute kernel error, noisy and mitigated; shots per entry with ZNE.
* **Next layer needs:** whether today's device gives a usable kernel at all, and the shot bill.
""")
code(r"""
t0 = time.perf_counter()
NM = superconducting_like_noise()
sub = Xs[:10]
St = embed_states(sub, "iqp")
K_ideal = fidelity_kernel(St, St)
ideal, noisy, zne_v = [], [], []
for i in range(len(sub)):
    for j in range(i + 1, len(sub)):
        cu = tk_compile(tk_overlap_circuit(sub[i], sub[j], "iqp"), line_map(K_MAIN))
        tp, n = tk_to_tape(cu, K_MAIN)
        r, m = mitiq_zne(tp, n, noisy_device(n, NM))
        ideal.append(K_ideal[i, j]); noisy.append(r); zne_v.append(m)
ideal, noisy, zne_v = map(np.asarray, (ideal, noisy, zne_v))
ERR_NOISY = float(np.mean(np.abs(noisy - ideal)))
ERR_ZNE = float(np.mean(np.abs(zne_v - ideal)))
SPREAD = float(ideal.std())
w = np.array([15, -10, 3]) / 8                        # Richardson weights for scales (1, 3, 5)
ZNE_FACTOR = float(3 * np.sum(w ** 2))                # equal shots per scale -> variance factor
SHOTS_TODAY = int(np.ceil(SHOTS_ENTRY * ZNE_FACTOR))
print(f"{len(ideal)} entries: ideal mean {ideal.mean():.3f} (spread {SPREAD:.3f}), "
      f"noisy mean {noisy.mean():.3f}, ZNE mean {zne_v.mean():.3f}")
print(f"mean |error|: noisy {ERR_NOISY:.3f}, ZNE {ERR_ZNE:.3f}  (spread of ideal entries {SPREAD:.3f})")
print(f"correlation with ideal: noisy {np.corrcoef(noisy, ideal)[0, 1]:.3f}, ZNE {np.corrcoef(zne_v, ideal)[0, 1]:.3f}")
print(f"shots per entry: {SHOTS_ENTRY} ideal x {ZNE_FACTOR:.1f} (ZNE variance) = {SHOTS_TODAY}")
print(f"chapter time {time.perf_counter() - t0:.0f} s")

fig, ax = plt.subplots(figsize=(5, 4.2))
ax.plot([0, 1], [0, 1], color="#7F7F7F", lw=1)
ax.scatter(ideal, noisy, s=18, color="#E45756", label=f"noisy (mean |err| {ERR_NOISY:.2f})")
ax.scatter(ideal, zne_v, s=18, color="#4C78A8", label=f"ZNE (mean |err| {ERR_ZNE:.2f})")
ax.set_xlabel("ideal K(a, b)"); ax.set_ylabel("estimated K(a, b)")
ax.set_title(f"Kernel entries under noise (k={K_MAIN}, line)", fontsize=10); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/noise_kernel.png", dpi=120); plt.close(fig)
display(Image("figures/noise_kernel.png", width=420))
FIG[5] = f"kernel |error| {ERR_NOISY:.2f} noisy -> {ERR_ZNE:.2f} ZNE; {SHOTS_TODAY:,} shots/entry"
""")
md(r"""
**Reading the output.** With about a hundred CZ, the noisy kernel entries shrink toward a small
value: noise mixes the state, pulling the all-zeros probability toward that of a fully mixed state,
$2^{-k}$. ZNE moves them back up but does not restore them to within the spread of the ideal
entries, which is what the SVM needs. This cell reports the kernel error only,
on 10 similar transactions, so its entry spread is much smaller than over random pairs. The decision
uses a noisy PR-AUC with shots instead (Section 8.3).

<details>
<summary><b>Check your understanding.</b> The noisy entries are still correlated with the ideal ones.
Is that enough?</summary>

Not by itself, but it matters. In this noise model the noisy entries are almost an affine shrink of
the ideal ones (correlation close to 1, values without shot noise), and an SVM can partly absorb a
uniform shrink. The catch is shots: the spread the SVM needs shrinks with the signal, so resolving
it costs about (1/shrink)^2 more shots, comparable to the ZNE overhead. And a real device is not
uniform: errors that differ from qubit to qubit and drift in time break the affine picture. Section
8.3 therefore decides on the PR-AUC with noise and shots, not on the kernel error.
</details>

**Chapter 5 summary.** Today's noise level shrinks the kernel values strongly at $k=4$, although their order is
largely kept (Section 8.3 measures the effect on PR-AUC); ZNE recovers part of
it and multiplies the shots per entry.
""")

# ---------------------------------------------------------------- chapter 6
md(r"""
<a id="chapter-6"></a>

# Chapter 6 — Quantum error correction: the logical layer

<div class="alert alert-block alert-success">
<b>In plain words.</b> Error correction spreads one logical qubit over many physical qubits. It only
helps if the physical error rate is below a threshold; then each step up in code distance divides the
logical error by a factor Λ. We measure Λ for a surface code at two error rates.
</div>

**Question to keep in mind.** If hardware errors were solved tomorrow, which problem of your application would still be there?

**Runs on (hybrid deployment):** QPU + decoder

* **Step:** rotated surface-code memory, $d$ rounds, uniform circuit-level noise $p$, decoded with
  minimum-weight matching. Same experiment as case 1 (Section 6.3), re-run here because it is cheap.
* **Tool:** Stim + PyMatching.
* **Measures:** logical error per round vs $d$; $\Lambda$ at $p = 10^{-3}$ and $p = 8\times10^{-3}$.
* **Next layer needs:** whether the error rate assumed in Chapter 7 is realistic.
""")
code(r"""
t0 = time.perf_counter()
LAM = {}
for p, shots in [(1e-3, 3_000_000), (8e-3, 20_000)]:
    runs = [stim_memory(d, p, shots) for d in (3, 5, 7)]
    for r in runs:
        print(f"p={p:.0e} d={r['d']}: {r['fails']:6d} failures / {r['shots']:,} shots, per round {r['per_round']:.2e}")
    try:
        LAM[p] = fit_lambda([r["d"] for r in runs], [r["per_round"] for r in runs])[1]
    except Exception:
        LAM[p] = float("nan")
    print(f"  Lambda = {LAM[p]:.2f}")
print(f"chapter time {time.perf_counter() - t0:.1f} s")
FIG[6] = f"Λ = {LAM[1e-3]:.1f} at p = 1e-3; Λ = {LAM[8e-3]:.2f} at p = 8e-3"
""")
md(r"""
**Reading the output.** At $p=10^{-3}$ the code suppresses errors strongly ($\Lambda \gg 1$); at the
$8\times10^{-3}$ it barely does ($\Lambda$ close to 1), as in case 1. Chapter 5 is harsher still: it puts
$8\times10^{-3}$ on each qubit of a CZ, about 1.6% per gate. Error
correction does not fix the kernel's problems from Chapter 3 (quality, concentration, shots): it only
makes each shot reliable.

<details>
<summary><b>Check your understanding.</b> With perfect logical qubits, does a kernel entry still need
many shots?</summary>

Yes. $K(a,b)$ is a probability; even a perfect circuit gives one bit per shot, so the shot count of
Chapter 3 remains.
</details>

**Chapter 6 summary.** Error correction works at $10^{-3}$, not at $8\times10^{-3}$; it does not
remove the shot cost of a kernel entry.
""")

# ---------------------------------------------------------------- chapter 7
md(r"""
<a id="chapter-7"></a>

# Chapter 7 — Fault-tolerant resource estimate: cost per transaction

<div class="alert alert-block alert-success">
<b>In plain words.</b> We ask the Microsoft Resource Estimator what one kernel circuit costs on a
fault-tolerant machine (qubits and time per shot), then multiply: shots per entry x entries per
transaction (= support vectors). That is the time to score one transaction, compared with XGBoost.
</div>

**Question to keep in mind.** Who set the time limit in your problem, and what happens if it is missed?

**Runs on (hybrid deployment):** CPU

* **Step:** logical counts of $U(b)^\dagger U(a)$ (rotations and rotation depth of the IQP-style
  embedding) given to `qdk.estimator.LogicalCounts`. Two profiles: `qubit_gate_ns_e4` with a 0.1%
  error budget (later) and `qubit_gate_ns_e3` with 10% (early fault tolerance, near future).
* **Tool:** Microsoft Resource Estimator (`qdk`).
* **Measures:** physical qubits, time per shot, time per transaction, time to build the training
  kernel.
* **Next layer needs:** seconds per transaction vs XGBoost and a real-time budget (100 ms, assumed).
""")
code(r"""
t0 = time.perf_counter()
LC = overlap_logical_counts(K_MAIN, "iqp")
FT = ms_estimate(**LC)
EFT = ms_estimate(**LC, qubit="qubit_gate_ns_e3", budget=0.1)
N_SV = QM["n_sv"]
N_TRAIN_ENTRIES = N_MAIN * (N_MAIN - 1) // 2
T_QPU_TX = N_SV * SHOTS_TODAY * shot_time_s(DEPTH_MAIN)
T_FT_TX = N_SV * SHOTS_ENTRY * FT["runtime_s"]
T_EFT_TX = N_SV * SHOTS_ENTRY * EFT["runtime_s"]
print(f"logical counts (k={K_MAIN}): {LC}")
for lab, r in [("e4, 0.1% (later)", FT), ("e3, 10% (near future)", EFT)]:
    print(f"  {lab:22s}: d={r['d']}, {r['phys']:,} physical qubits, {r['factories']} T factories, "
          f"{r['runtime_s'] * 1e3:.2f} ms per shot")
print(f"\nper transaction: {N_SV} entries x shots")
print(f"  QPU today  : {N_SV} x {SHOTS_TODAY:,} shots x {shot_time_s(DEPTH_MAIN) * 1e6:.1f} us = {T_QPU_TX:,.1f} s")
print(f"  near future: {N_SV} x {SHOTS_ENTRY:,} shots x {EFT['runtime_s'] * 1e3:.2f} ms = {T_EFT_TX:,.0f} s")
print(f"  later (FT) : {N_SV} x {SHOTS_ENTRY:,} shots x {FT['runtime_s'] * 1e3:.2f} ms = {T_FT_TX:,.0f} s")
print(f"  XGBoost    : {LAT['batched'] * 1e6:.2f} us batched, {LAT['single'] * 1e3:.2f} ms single")
T_TRAIN_FT = N_TRAIN_ENTRIES * SHOTS_ENTRY * FT["runtime_s"]
T_TRAIN_QPU = N_TRAIN_ENTRIES * SHOTS_TODAY * shot_time_s(DEPTH_MAIN)
print(f"training kernel: {N_TRAIN_ENTRIES:,} entries -> FT {T_TRAIN_FT / 3600:,.2f} hours, "
      f"QPU today {T_TRAIN_QPU / 3600:,.2f} hours (XGBoost, full data: {T_XGB_TRAIN:.1f} s)")
print(f"chapter time {time.perf_counter() - t0:.1f} s")
FIG[7] = f"{FT['phys']:,} qubits; {T_FT_TX:,.0f} s per transaction (FT)"
""")
md(r"""
**Reading the output.** A fault-tolerant shot is about 20 times slower than a physical one (each
rotation is synthesized from T gates and logical cycles take microseconds), and a kernel entry still
needs tens of shots. Scoring one transaction takes a few seconds on every horizon (today's
device, before any queue or job overhead; early and full fault tolerance), against about 0.1 us
per transaction for XGBoost in a batch and about 0.1 ms one at a time: roughly $10^4$ to $10^7$
times slower, and more than an order of magnitude above the assumed 100 ms budget. Today's device
is not slower here only because its physical shots are fast; Chapter 5 showed that noise shrinks its
kernel entries strongly.

<details>
<summary><b>Check your understanding.</b> What would cut the time per transaction most?</summary>

Fewer kernel entries per prediction (fewer support vectors, or a model that is not a kernel sum) and
fewer shots per entry (a less concentrated kernel). Faster logical cycles help linearly, but the
product of entries and shots is the dominant term.
</details>

**Chapter 7 summary.** The cost per transaction is support vectors x shots x time per shot: a few
seconds on every horizon, above the real-time budget and far above XGBoost.
""")

# ---------------------------------------------------------------- chapter 8
md(r"""
<a id="chapter-8"></a>

# Chapter 8 — Evaluation and decision

<div class="alert alert-block alert-success">
<b>In plain words.</b> One table with the number from each layer, a scale curve showing how the costs
grow with qubits and data, and a verdict for today, the near future and later, each with the
condition that would flip it.
</div>

**Question to keep in mind.** What evidence would make you change your mind, in either direction? Write it before you see the verdict.

<a id="sec-8-1"></a>

### 8.1 One table across the layers
""")
code(r"""
tab = [("PR-AUC, best classical, full", f"{BEST_FULL[2]['pr_auc']:.3f} ({BEST_FULL[0]})"),
       (f"PR-AUC, best classical, matched (k={K_MAIN}, n={N_MAIN})", f"{BEST_MATCHED[2]['pr_auc']:.3f} ({BEST_MATCHED[0]})"),
       (f"PR-AUC, QSVM IQP-style ideal (k={K_MAIN})", f"{QM['test']['pr_auc']:.3f}"),
       (f"PR-AUC, QSVM angle ideal (k={K_MAIN})", f"{Q[('angle', K_MAIN)]['test']['pr_auc']:.3f}"),
       ("CZ per entry, line (k=4 / k=8)", f"{COMP[4]['line']['2q']} / {COMP[8]['line']['2q']}"),
       ("kernel |error| noisy -> ZNE", f"{ERR_NOISY:.3f} -> {ERR_ZNE:.3f} (spread {SPREAD:.3f})"),
       ("shots per entry (ideal / with ZNE)", f"{SHOTS_ENTRY:,} / {SHOTS_TODAY:,}"),
       ("Lambda at p=1e-3 / 8e-3", f"{LAM[1e-3]:.1f} / {LAM[8e-3]:.2f}"),
       ("seconds per transaction: QPU today / EFT / FT", f"{T_QPU_TX:.3g} / {T_EFT_TX:.3g} / {T_FT_TX:.3g}"),
       ("seconds per transaction: XGBoost", f"{LAT['batched']:.2g} (batched), {LAT['single']:.2g} (single)")]
for a_, b_ in tab:
    print(f"{a_:52s} {b_}")
""")

md(r"""
<a id="sec-8-2"></a>

### 8.2 The scale curve

How the costs grow with $k$ (qubits) and $n_{\text{train}}$. Measured: PR-AUC for $k \le 8$,
concentration and compilation for $k \le 12$, the support-vector fraction at $n=400$. **Modelled**:
circuits and times for other $n_{\text{train}}$, assuming the support-vector fraction and the shots per
entry stay as measured at $n = 400$, $k = 4$ (stated in `verdict.json` as extrapolated).
""")
code(r"""
NS = [100, 200, 400, 1000, 2000, 5000, 10_000, 100_000]
f_sv = N_SV / N_MAIN
sc = dict(k_main=K_MAIN, n_main=N_MAIN, n_train=NS, f_sv=f_sv,
          k_auc=K_LIST, auc_iqp=[Q[("iqp", k)]["test"]["pr_auc"] for k in K_LIST],
          auc_angle=[Q[("angle", k)]["test"]["pr_auc"] for k in K_LIST],
          auc_matched=[MATCHED_K[k] for k in K_LIST], auc_full=BEST_FULL[2]["pr_auc"],
          k_conc=K_CONC, var_bw1=[CONC[k]["bw1"]["var"] for k in K_CONC],
          var_bwsel=[CONC[k]["sel"]["var"] for k in K_CONC], bw_sel=bw_sel,
          shots_bw1=[CONC[k]["shots_bw1"] for k in K_CONC],
          k_comp=K_CONC, cz_line=[COMP[k]["line"]["2q"] for k in K_CONC],
          cz_ladder=[COMP[k]["ladder"]["2q"] for k in K_CONC],
          cz_full=[COMP[k]["all-to-all"]["2q"] for k in K_CONC], cz_limit=CZ_LIMIT,
          t_qpu=[f_sv * n * SHOTS_TODAY * shot_time_s(DEPTH_MAIN) for n in NS],
          t_ft=[f_sv * n * SHOTS_ENTRY * FT["runtime_s"] for n in NS],
          t_xgb=LAT["batched"],
          train_qpu=[n * (n - 1) / 2 * SHOTS_TODAY * shot_time_s(DEPTH_MAIN) for n in NS],
          train_ft=[n * (n - 1) / 2 * SHOTS_ENTRY * FT["runtime_s"] for n in NS],
          train_xgb=T_XGB_TRAIN)
scaling_figure(sc, "figures/scaling.png")
display(Image("figures/scaling.png", width=900))
""")
md(r"""
**Reading the curve.** (a) Quality does not improve with more qubits, and stays below the full
classical model. (b) At bandwidth 1.0 the kernel concentrates and the shots per entry climb with $k$.
(c) CZ per entry grows about as $k^2$; a sparse map costs more than all-to-all. (d) Training needs
$n(n-1)/2$ circuits, scoring needs about $f_{sv}\,n$ per transaction, so both grow with data.
(e)-(f) Time per transaction and training time are above the XGBoost line and the real-time budget
at every $n_{\text{train}}$.
""")
md(r"""
<a id="sec-8-3"></a>

### 8.3 Variants, use and capacity, and the verdict

One subsample and one design are not enough for a decision. First, the main QSVM on **8 training subsamples**.
""")
code(r"""
t0 = time.perf_counter()
SEED_ROWS = []
for s_ in range(8):
    qi = quantum_subsample(y, tr, n=N_MAIN, fraud_frac=FRAUD_FRAC, seed=s_)
    q = fit_qsvm(P[qi], y[qi], P[v_idx], yv, "iqp")
    lr = fit_classical("logreg", P[qi], y[qi], P[v_idx], yv)[1](P[te])
    SEED_ROWS.append((scores(yt, qsvm_scores(q, P[te]))["pr_auc"], scores(yt, lr)["pr_auc"], q["n_sv"]))
SEED_ROWS = np.array(SEED_ROWS)
SEED_MEAN, SEED_SD = SEED_ROWS.mean(0), SEED_ROWS.std(0, ddof=1)
print(f"QSVM   PR-AUC {SEED_MEAN[0]:.3f} +- {SEED_SD[0]:.3f} (ideal kernel)")
print(f"logreg PR-AUC {SEED_MEAN[1]:.3f} +- {SEED_SD[1]:.3f}, better in {(SEED_ROWS[:, 1] > SEED_ROWS[:, 0]).sum()} of 8")
print(f"support vectors {SEED_ROWS[:, 2].min():.0f} to {SEED_ROWS[:, 2].max():.0f}: the time per transaction moves with them")
print(f"chapter time {time.perf_counter() - t0:.0f} s")
""")
md(r"""
**A hybrid cascade.** XGBoost scores every transaction; a second model re-ranks only the most suspicious 1%.
The quantum part then sees little traffic, but it must add more than a cheap classical second model does.

`variants.py` compares 8 designs, each on 8 subsamples, ideal and with the stated device noise plus 1,000
shots per circuit. A **fidelity** kernel runs one circuit per support vector. A **projected** kernel measures
$\langle X\rangle, \langle Y\rangle, \langle Z\rangle$ of each qubit and gives them to a classical RBF-SVM: 3
circuits per transaction, whatever the training size. The selection and quality rules were fixed before the
run and are in the header of `variants.py`. Its results are read from `variants.json`.
""")
code(r"""
import json
import variants as VR
VAR = json.load(open("variants.json"))
SUM = {v["name"]: v for v in VAR["summary"]}
CAND = SUM[VAR["candidate"]]
print(f"{'variant':17s} {'CZ':>3s} {'s/transaction':>13s} {'val ideal':>9s} {'val noisy':>9s} {'eligible':>8s} "
      f"{'test':>6s}  gain (wins of 8) vs XGBoost, +logreg, +RBF")
for v in VAR["summary"]:
    g = v["device"]["gain_wins"]
    print(f"{v['name']:17s} {v['cz']:3d} {v['t_tx']:13.3g} {v['val_ideal']:9.3f} {v['val_device']:9.3f} {str(v['eligible']):>8s} "
          f"{v['device']['pr_auc']:6.3f}  " + ", ".join(f"{g[b][0]:+.4f} ({g[b][1]})" for b in g))
print("hardware candidate (validation only):", CAND["name"])
""")
md(r"""
**Use and capacity of each component.** Capacity is 1 / time per transaction. Use is the share of its time a
component is busy at the data set's own arrival rate. CPU times are measured; QPU times are estimates without
queue or job overhead.
""")
code(r"""
k_c, reps_c, n_zz = CAND["k"], CAND["reps"], len(VR.pairs_of(CAND["k"], CAND["pairs"]))
# projected circuit: k RZ and n_zz ZZ rotations per repeat; on a line the ZZ take 2 layers
LC_C = dict(n_qubits=k_c, rotations=reps_c * (k_c + n_zz), rot_depth=reps_c * (1 + (2 if CAND["pairs"] == "line" else k_c - 1)), measurements=k_c)
T_C = {"today": CAND["t_tx"],
       "near-future": 3 * CAND["shots"] * ms_estimate(**LC_C, qubit="qubit_gate_ns_e3", budget=0.1)["runtime_s"],
       "later": 3 * CAND["shots"] * ms_estimate(**LC_C)["runtime_s"]}
x1 = 0.1 * PCS[k_c][te[:1]]
reps_t = []
for _ in range(50):
    t1 = time.perf_counter(); VR.bloch(VR.density(x1, k_c, reps_c, CAND["pairs"]), k_c); reps_t.append(time.perf_counter() - t1)
T_SIM = float(np.median(reps_t))
RATE = len(te) / float(df["Time"].iloc[te[-1]] - df["Time"].iloc[te[0]])
SHARE = VAR["runs"][0]["n_band_test"] / len(te)
USE = [("XGBoost, CPU (measured)", 1.0, LAT["single"]), ("candidate features simulated, CPU (measured)", SHARE, T_SIM),
       ("candidate on a QPU today", SHARE, T_C["today"]), ("candidate, early FT", SHARE, T_C["near-future"]),
       ("candidate, full FT", SHARE, T_C["later"]), ("fidelity kernel k=4 on a QPU today", SHARE, SUM["fid-all-r2-k4"]["t_tx"])]
print(f"arrival rate {RATE:.2f} transactions/s; the second stage sees {100 * SHARE:.2f}%")
for n_, sh, t_ in USE:
    print(f"{n_:46s} {t_:9.3g} s  capacity {1 / t_:9.3g}/s  use {100 * RATE * sh * t_:8.3g}%")
""")
md(r"""
**What the quantum part is made of.** Each table splits one total into shares (`resources.py`). The totals are
different, so shares from different tables must not be added. For the error, each source is switched on alone and
compared with the ideal values; together they interact, so the total error is larger than the sum.
""")
code(r"""
import resources as RS
Xr = 0.1 * PCS[k_c][q_idx]
g_logical, g_compiled = RS.gates(CAND, Xr[0])
RES = {"designed circuit, gates": g_logical, "compiled circuit, gates": g_compiled,
       "QPU time per transaction, s (estimated)": RS.qpu_time(CAND),
       "mean squared error of the measured values, by source (simulated)": RS.error(CAND, Xr),
       "compute time per incoming transaction, s": RS.hybrid_time(CAND, LAT["single"], SHARE, Xr, y[q_idx]),
       "physical qubits, early FT (estimated)": RS.physical_qubits(CAND, "qubit_gate_ns_e3", 0.1),
       "physical qubits, full FT (estimated)": RS.physical_qubits(CAND, "qubit_gate_ns_e4", 1e-3)}
for title, d in RES.items():
    print(title)
    for n_, (v_, p_) in sorted(d.items(), key=lambda t: -t[1][1]):
        print(f"    {n_:44s} {v_:10.4g}  {p_:5.1f}%")
""")
md(r"""
**CPU, GPU and QPU: who does what.** XGBoost and the final SVM always run on the CPU. The quantum step, the
$\langle X\rangle, \langle Y\rangle, \langle Z\rangle$ of each qubit, can run in three places: simulated on a CPU,
simulated on a GPU, or executed on a QPU. The CPU and GPU times come from `processors.json`, measured once with
`processors.py` on an Apple M1 (same operations, complex64). The QPU time is an estimate, without queue or job
overhead. The batch is the whole test period.
""")
code(r"""
PROC = json.load(open("processors.json"))
N_BAND = VAR["runs"][0]["n_band_test"]
row = next(r for r in PROC["rows"] if r["k"] == k_c and r["batch"] == N_BAND)
STEP = {"CPU": row["cpu_s"], "GPU": row["gpu_s"], "QPU": N_BAND * CAND["t_tx"]}
T_REST = len(te) * LAT["batched"] + RS.svm_batch_time(CAND, Xr, y[q_idx], N_BAND)
FLOWS = {f"quantum step on {p}": RS.shares({"CPU": T_REST + (STEP[p] if p == "CPU" else 0), "GPU": STEP["GPU"] if p == "GPU" else 0,
                                           "QPU": STEP["QPU"] if p == "QPU" else 0}) for p in STEP}
print(f"batch: {len(te):,} transactions, {N_BAND} reach the second stage; XGBoost + SVM take {T_REST * 1e3:.0f} ms on the CPU")
for n_, d in FLOWS.items():
    print(f"  {n_:21s} total {sum(v for v, _ in d.values()):8.3g} s   " + "  ".join(f"{p} {100 * v / sum(x for x, _ in d.values()):5.1f}%" for p, (v, _) in d.items()))
print("simulation only, CPU vs GPU:")
for r in PROC["rows"]:
    print(f"  k = {r['k']:2d}, batch {r['batch']:6,}: CPU {r['cpu_s'] * 1e3:9.3g} ms, GPU {r['gpu_s'] * 1e3:9.3g} ms, GPU speedup {r['cpu_s'] / r['gpu_s']:.2f}x")
RS.processors_figure(STEP, FLOWS, "figures/processors.png")
display(Image("figures/processors.png", width=860))
""")
md(r"""
**The verdict.** Four checks per horizon: **quality** (rule above; with device noise today, ideal later),
**noise** (validation PR-AUC drops by at most 0.02 today; $\Lambda > 2$ at $10^{-3}$ later), **latency** (under the
assumed 100 ms) and **needs a QPU** (each circuit output depends
on more than 30 qubits, so a CPU cannot compute it by brute force; necessary, not sufficient). All four: GO. All but the last:
PARTIAL-GO, the method helps but runs on a CPU. Anything else: NO-GO.

All QPU times assume **one copy of the circuit at a time**. Copies in parallel divide the time and multiply the
qubits, so a failed latency check depends on that choice. The quality check does not.
""")
code(r"""
CONE = VR.cone_size(CAND["kernel"], k_c, reps_c, CAND["pairs"])   # qubits each circuit output depends on
NEEDS_QPU = CONE > 30       # 30 qubits still fit in tens of GB; passing is necessary, not proof of hardness
print(f"each measured value depends on at most {CONE} of the {k_c} qubits")
CHECKS = {}
for h in ["today", "near-future", "later"]:
    CHECKS[h] = {"quality": CAND["device" if h == "today" else "ideal"]["quality"],
                 "noise": bool(CAND["val_device"] >= CAND["val_ideal"] - 0.02) if h == "today" else bool(LAM[1e-3] > 2),
                 "latency": bool(T_C[h] < LATENCY_BUDGET_S), "needs_qpu": NEEDS_QPU}
def decide(c):
    if all(c.values()):
        return "GO"
    return "PARTIAL-GO" if all(v for n_, v in c.items() if n_ != "needs_qpu") else "NO-GO"
H = {h: decide(c) for h, c in CHECKS.items()}
for h in H:
    print(f"{h:12s}: {H[h]:10s} {CHECKS[h]}  ({T_C[h]:.3g} s per transaction)")
for h, profile in [("near-future", ("qubit_gate_ns_e3", 0.1)), ("later", ("qubit_gate_ns_e4", 1e-3))]:
    copies = int(np.ceil(T_C[h] / LATENCY_BUDGET_S))
    per_copy = sum(v for v, _ in RS.physical_qubits(CAND, *profile).values())
    print(f"{h:12s}: {copies} copies of the circuit in parallel would fit the budget, with {copies * per_copy:,.0f} physical qubits")
print("ideal gain (wins of 8):", {b: (round(g, 4), w) for b, (g, w) in CAND["ideal"]["gain_wins"].items()})
""")
md(r"""
**Reading the output.** Redesigning the kernel removes the latency and noise blockers that the fidelity kernel
had. What remains is quality: the quantum second stage improves XGBoost, but a logistic regression or an RBF-SVM
in the same place does about as well. A hardware run of the candidate tests the noise and time
estimates. It cannot show an advantage, because a laptop simulates the circuit.

<a id="sec-8-3-hw"></a>

**On real hardware** (2026-12-28, `ibm_kingston`, IBM Heron r2, 6 qubits, 1,000 shots, no error mitigation). The rules were
written before each submission: `hardware/PROTOCOL-pilot.md` and `hardware/PROTOCOL-detection.md`.
""")
code(r"""
HARDWARE_JSON = "hardware/results.json"      # optional; use your own file with the same fields to compare another device
HW = json.load(open(HARDWARE_JSON)) if os.path.exists(HARDWARE_JSON) else None
if HW is None:
    print("no hardware results found: this comparison is skipped, and the rest of the notebook does not need it")
else:
    print(f"{HW['device']}, {HW['date']}")
    print(f"pilot: error of the measured values (RMS); noise model {HW['pilot']['model_rms']:.4f}, limit {HW['pilot']['accept_rms']:.4f}")
    for name, r in HW["pilot"]["runs"].items():
        print(f"    {name:12s} {r['rms']:.4f}, {1e3 * r['s_per_transaction']:.0f} ms per transaction ({r['wait_us']} us wait between shots)")
    D = HW["detection"]
    print(f"time per transaction: {1e3 * CAND['t_tx']:.0f} ms estimated here, {1e3 * D['s_per_transaction']:.0f} ms charged on hardware (no queue)")
    print(f"detection, test PR-AUC, mean of {len(D['subsamples'])} subsamples ({D['transactions']:,} transactions measured)")
    for name, v in D["pr_auc"].items():
        g = np.array(D["pr_auc"]["kernel_hardware"]) - np.array(v)
        print(f"    {name:28s} {np.mean(v):.4f}" + ("" if name == "kernel_hardware" else f", hardware minus this {g.mean():+.4f}, wins {(g > 0).sum()} of {len(g)}"))
""")
md(r"""
The hardware agrees with the simulation, and the noise of this device was lower than the one we assumed. The hybrid
improves XGBoost alone, but it does not beat the classical second stages. The verdict stays NO-GO.

Our time estimate was too optimistic: 20 ms per transaction, against about 47 ms charged without the wait between
shots, and 811 ms with the default wait, which is above the 100 ms limit. The checks above keep the estimate that was fixed before the run.

Limits: 4 subsamples instead of 8, one device, one day, and a test set that was already used.

**Would more qubits help?** An exploratory follow-up repeats the same design with 8, 10 and 12 qubits
(`more_qubits.json`; rule in the header of `variants.py`).
""")
code(r"""
MORE = [SUM["proj-line-r2-k4"], SUM["proj-line-r2-k6"]] + json.load(open("more_qubits.json"))["summary"]
for v in MORE:
    print(f"k = {v['k']:2d}: {v['cz']:2d} CZ, {1e3 * v['t_tx']:.0f} ms, each output depends on "
          f"{VR.cone_size(v['kernel'], v['k'], v['reps'], v['pairs'])} qubits")
    for c in ("ideal", "device"):
        g = v[c]["gain_wins"]
        print(f"    {c:6s} PR-AUC {v[c]['pr_auc']:.3f}, vs +logreg {g['+logreg'][0]:+.4f} ({g['+logreg'][1]}/8), "
              f"vs +RBF {g['+rbf-svm'][0]:+.4f} ({g['+rbf-svm'][1]}/8), quality check {'pass' if v[c]['quality'] else 'fail'}")
""")
md(r"""
No size passes the quality check. More qubits do not make this circuit hard either: with two repeats on a line,
each measured value depends on at most 5 qubits, so a CPU can compute it for any $k$. A harder circuit needs more
depth or connections as well, which adds noise.

**Where, and from what point, would a QPU make sense?**

*Where in the workflow:* in the second stage, on the few doubtful cases and in batches.

*From what point:* when all four conditions hold at once: (1) the circuit cannot be simulated at a reasonable cost,
(2) the result beats the best classical option, (3) noise does not erase the gain, (4) the total time, queue
included, fits the problem.

The next cell looks at (1) and (3) with a **dense** circuit (all pairs), where every output depends on all qubits.
The simulation times are measured up to 20 qubits (`crossover.json`).
""")
code(r"""
CX, CROSS = RS.crossover(json.load(open("crossover.json"))["rows"])
print("dense circuit (all pairs, 2 repeats), per transaction")
for r in CX:
    print(f"  k = {r['k']:2d}: CPU {r['cpu_s'] * 1e3:8.3g} ms, GPU {r['gpu_s'] * 1e3:8.3g} ms, QPU {r['qpu_all_s'] * 1e3:4.0f} ms, "
          f"{r['cz_all']:5,} CZ, runs with no CZ error {100 * r['clean_all']:.2g}%")
print(f"the QPU would become faster at about {CROSS['CPU']} qubits (CPU) and {CROSS['GPU']} qubits (GPU): extrapolated, noise ignored")
P_CZ = 1 - VR.clean_run(1)
CZ_HALF = int(np.log(0.5) / np.log(1 - P_CZ))
CZ_50 = 2 * 2 * (50 * 49 // 2)          # 50 qubits, all pairs, 2 repeats, 2 CZ per ZZ, no routing
print(f"CZ gates for 50% of runs with no error: today {CZ_HALF}; a dense 50-qubit circuit needs at least {CZ_50:,}, "
      f"so an error per CZ near {np.log(2) / CZ_50:.1e} (now {P_CZ:.4f}, {P_CZ * CZ_50 / np.log(2):.0f} times higher)")
print(f"QPU time if it scored everything: {len(te) * CAND['t_tx'] / 60:.0f} min; only the {N_BAND} doubtful cases: {STEP['QPU']:.0f} s")
RS.crossover_figure(CX, "figures/crossover.png")
display(Image("figures/crossover.png", width=860))
""")
md(r"""
Two limits pull in opposite directions. A circuit that is hard to simulate needs many qubits **and** many gates,
and with today's assumed error rate those gates leave almost no clean run. The line circuit survives the noise, but
it is easy to simulate. A QPU makes sense when hardware can run the first kind, and only if the result also improves.

A run with an error is not always useless, and mitigation helps at the price of more shots, so read the right panel
as a warning, not a hard limit. The crossing point depends on the machine: a larger GPU moves it up. As a general
reference, not a result of this case, exact simulation needs about 9 GB at 30 qubits and 9 PB at 50 (complex64).

<a id="sec-8-4"></a>

### 8.4 The pipeline in one figure, and verdict.json
""")
code(r"""
FIG[8] = "NO-GO on all horizons" if set(H.values()) == {"NO-GO"} else "see verdict"
TOOLS = {"en": ["pandas + scikit-learn PCA", "scikit-learn + XGBoost", "PennyLane fidelity kernel + SVC",
                "pytket", "Mitiq ZNE", "Stim + PyMatching", "Microsoft Resource Estimator", "four checks per horizon"]}
TOOLS["es"] = TOOLS["en"][:7] + ["cuatro pruebas por horizonte"]
RUNS = {"en": ["CPU", "CPU", "CPU+QPU loop", "CPU", "QPU + CPU", "QPU + decoder", "CPU", "CPU"]}
RUNS["es"] = ["CPU", "CPU", "bucle CPU+QPU", "CPU", "QPU + CPU", "QPU + decodificador", "CPU", "CPU"]
num_es = {k: v for k, v in FIG.items()}
num_es[1] = f"división temporal; k = {K_MAIN} rasgos PCA = {K_MAIN} qubits; n = {N_MAIN}"
num_es[2] = (f"PR-AUC {BEST_MATCHED[2]['pr_auc']:.2f} igualado, {BEST_FULL[2]['pr_auc']:.2f} completo; "
             f"XGBoost {LAT['batched'] * 1e6:.1f} µs/transacción").replace(".", ",")
num_es[3] = f"PR-AUC QSVM {QM['test']['pr_auc']:.2f} (ideal); {QM['n_sv']} vectores soporte".replace(".", ",")
num_es[4] = f"{COMP[K_MAIN]['line']['2q']} CZ con k={K_MAIN}, {COMP[8]['line']['2q']} con k=8 (línea)"
num_es[5] = f"error del kernel {ERR_NOISY:.2f} ruido → {ERR_ZNE:.2f} ZNE".replace(".", ",")
num_es[6] = f"Λ = {LAM[1e-3]:.1f} con p = 1e-3; Λ = {LAM[8e-3]:.2f} con p = 8e-3".replace(".", ",")
num_es[7] = f"{FT['phys']:,} qubits; {T_FT_TX:,.0f} s por transacción (FT)".replace(",", ".")
num_es[8] = "NO-GO en los tres horizontes" if set(H.values()) == {"NO-GO"} else "ver veredicto"
pipeline_figure([(TOOLS["en"][k], FIG[k + 1], RUNS["en"][k]) for k in range(8)], "en", "figures/pipeline.png")
pipeline_figure([(TOOLS["es"][k], num_es[k + 1], RUNS["es"][k]) for k in range(8)], "es", "figures/pipeline_es.png")
display(Image("figures/pipeline.png", width=540))
RUNTIME_S = time.perf_counter() - T_START
print(f"total notebook wall-clock: {RUNTIME_S:.0f} s")
print("free disk: %.2f GB" % (shutil.disk_usage("/").free / 1e9))
""")
md(r"""
**Machine-readable verdict.** The cell below writes `verdict.json` from the executed values and
validates it against `schema/verdict.schema.json`. The cases table in the top-level README is
generated from these files (`python tools/build_cases_table.py`).
""")
code(r"""
import json, datetime
from importlib.metadata import version as _pkg_version
def _v(pkg):
    try:
        return _pkg_version(pkg)
    except Exception:
        return "unknown"
verdict = {
    "case_id": "machine-learning/fraud-detection",
    "domain": "machine-learning",
    "title": "Card-fraud scoring with quantum kernels (fidelity and projected) on the ULB data set",
    "last_tested": datetime.date.today().isoformat(),
    "versions": {k: _v(k) for k in ["numpy", "pandas", "scikit-learn", "xgboost", "kagglehub", "pennylane",
                                     "pytket", "mitiq", "cirq-core", "stim", "pymatching", "qsharp", "qdk"]},
    "instance": {"description": (f"ULB credit-card fraud (284,807 transactions, 492 frauds), time-ordered split; "
                                 f"QSVM on k = {K_MAIN} PCA features, n_train = {N_MAIN} ({int(FRAUD_FRAC * 100)}% frauds), "
                                 f"ZZ-type / IQP-style embedding; the verdict refers to the selected variant {CAND['name']} ({CAND['k']} qubits)"),
                 "size": N_MAIN, "qubits": CAND["k"], "data": "real"},
    "layers": [
        {"id": 1, "name": "Formulation", "phase": "pre-qpu", "tool": "pandas + scikit-learn (time split, PCA)",
         "runs_on": "CPU", "metric": f"explained variance of k = {K_MAIN} PCA features", "value": round(EXPL[K_MAIN], 4), "unit": "fraction"},
        {"id": 2, "name": "Classical baseline", "phase": "pre-qpu", "tool": "scikit-learn + XGBoost",
         "runs_on": "CPU", "metric": f"test PR-AUC, best classical, full data ({BEST_FULL[0]}); matched = {BEST_MATCHED[2]['pr_auc']:.3f}",
         "value": round(BEST_FULL[2]["pr_auc"], 4), "unit": "PR-AUC"},
        {"id": 3, "name": "Algorithm (ideal simulation)", "phase": "pre-qpu",
         "tool": "PennyLane fidelity kernel + scikit-learn SVC", "runs_on": "CPU+QPU loop",
         "metric": f"test PR-AUC, QSVM IQP-style, k = {K_MAIN}", "value": round(QM["test"]["pr_auc"], 4), "unit": "PR-AUC"},
        {"id": 4, "name": "Compilation", "phase": "pre-qpu", "tool": "pytket FullPeepholeOptimise + DefaultMappingPass",
         "runs_on": "CPU", "metric": f"CZ per kernel-entry circuit on a line, k = {K_MAIN}",
         "value": int(COMP[K_MAIN]["line"]["2q"]), "unit": "CZ"},
        {"id": 5, "name": "Execution + error mitigation", "phase": "qpu", "tool": "Mitiq ZNE + PennyLane default.mixed",
         "runs_on": "QPU shots + CPU", "metric": f"mean |kernel error| after ZNE (noisy {ERR_NOISY:.3f}, spread {SPREAD:.3f})",
         "value": round(ERR_ZNE, 4), "unit": "kernel units"},
        {"id": 6, "name": "Error correction + decoding", "phase": "qpu", "tool": "Stim + PyMatching",
         "runs_on": "QPU + decoder", "metric": "surface-code Lambda at p = 1e-3", "value": round(LAM[1e-3], 2), "unit": "Lambda"},
        {"id": 7, "name": "Fault-tolerant resource estimate", "phase": "estimation-decision",
         "tool": "Microsoft Resource Estimator (qubit_gate_ns_e4, 0.1% budget)", "runs_on": "CPU",
         "metric": f"time to score one transaction ({N_SV} entries x {SHOTS_ENTRY} shots)",
         "value": round(T_FT_TX, 2), "unit": "seconds"},
        {"id": 8, "name": "Decision", "phase": "estimation-decision", "tool": "go / no-go rule", "runs_on": "CPU",
         "metric": "all checks pass on any horizon", "value": bool("GO" in H.values()), "unit": "boolean"},
    ],
    "horizons": [
        {"horizon": h, "decides_it": "four checks on the selected variant: quality, noise, latency, needs a QPU",
         "tools": tools, "verdict": H[h], "checks": CHECKS[h],
         "would_flip_if": (f"XGBoost + {CAND['name']} beats XGBoost + logistic regression and XGBoost + RBF-SVM in at least 7 of 8 "
                           f"subsamples (now {CAND[c]['gain_wins']['+logreg'][1]} and {CAND[c]['gain_wins']['+rbf-svm'][1]}); a full GO also "
                           f"needs a circuit that a CPU cannot simulate (now each output depends on {CONE} qubits); time per transaction {T_C[h]:.3g} s, budget 0.1 s")}
        for h, c, tools in [("today", "device", "PennyLane, pytket, variants.py"),
                            ("near-future", "ideal", "Stim + PyMatching, Resource Estimator (e3, 10%)"),
                            ("later", "ideal", "Resource Estimator (e4, 0.1%)")]
    ],
    "variants": [{"name": v["name"], "metric": "test PR-AUC, XGBoost + variant, device noise and shots (mean of 8)",
                  "value": round(v["device"]["pr_auc"], 4), "eligible": v["eligible"]} for v in VAR["summary"]],
    "best_variant": CAND["name"],
    "assumptions": [
        "QPU times assume one copy of the circuit at a time; parallel copies would divide the time and multiply the qubits",
        "Variants: second stage on the top 1% by XGBoost score; combiner fitted on about 24 validation frauds; all subsamples share one test set",
        "Everything simulated on a laptop CPU; 'runs_on' describes a hybrid deployment",
        "Time-ordered split: train first 56%, validation next 14%, test last 30% of transactions",
        f"Quantum side: n_train = {N_MAIN} with {int(FRAUD_FRAC * 100)}% frauds; validation subset = all validation frauds + 5,000 legitimate",
        "Ideal kernel from statevectors (one simulation per sample); on hardware each entry is a separate circuit",
        "Noise model stated, not calibrated: depolarizing 3e-4 (1q), 8e-3 on each qubit after a CZ (about 1.6% per CZ), 1.5% readout; ZNE values exact (no shot noise)",
        "Shots per entry resolve the entry to 10% of the off-diagonal spread; ZNE multiplies shots by 3 x sum(Richardson weights^2)",
        f"Physical shot time = depth x {LAYER_NS:.0f} ns + {READ_RESET_US:.0f} us readout/reset; no queue or job overhead",
        *([] if HW is None else [f"Hardware run on {HW['device']}, {HW['date']}: {1e3 * D['s_per_transaction']:.0f} ms charged per transaction without the wait between shots, so the time estimate above is optimistic; PR-AUC {np.mean(D['pr_auc']['kernel_hardware']):.3f} as a second stage ({len(D['subsamples'])} subsamples)"]),
        "Resource Estimator gets logical counts (rotations, rotation depth), not a compiled program",
        f"Real-time scoring budget {LATENCY_BUDGET_S * 1e3:.0f} ms per transaction (order of magnitude)",
    ],
    "extrapolated": [
        f"Scale curve: support-vector fraction ({f_sv:.2f}) and shots per entry measured at n = {N_MAIN}, k = {K_MAIN}, held fixed for other n",
        "ZNE study on 45 entries (10 training transactions), not the full kernel; noisy PR-AUC comes from variants.py (layer-level noise model with shots)",
    ],
    "references": ["arXiv:2610.17027", "arXiv:2608.15718", "arXiv:2208.01203", "arXiv:2403.07059",
                   "arXiv:2208.11060", "arXiv:2111.05451"],
}
with open("verdict.json", "w") as f:
    json.dump(verdict, f, indent=2)
schema_path = os.path.join("..", "..", "..", "schema", "verdict.schema.json")
try:
    import jsonschema
    jsonschema.validate(verdict, json.load(open(schema_path)))
    how = "jsonschema"
except ImportError:  # stdlib fallback: required keys only
    req = json.load(open(schema_path))["required"]
    assert all(k in verdict for k in req)
    how = "required keys only"
print(f"wrote verdict.json, valid ({how}):", {h["horizon"]: h["verdict"] for h in verdict["horizons"]})
""")

# ---------------------------------------------------------------- wrap-up
md(r"""
<a id="question-this-demo"></a>

## Question this demo

There is no answer key here. The goal is to ask better questions and to reach a decision you can defend.

**You can use an AI assistant.** It is good at the general part: concepts, options, known risks, counterarguments. It
does not know your data, your costs, your limits or who is responsible. **The concrete part is yours.**

### 1. From the general to the concrete

| Open question | An AI can help with (general) | Only you can say (concrete) |
|---|---|---|
| Is this problem worth solving better? | How others measure its value | What changes for your users if it improves, and who confirmed it |
| What counts as a good result? | Usual metrics and their blind spots | Which mistake you cannot accept |
| What must a new method beat? | Common classical methods | What you use today and how well it really works |
| Why quantum here? | Where quantum methods are expected to help | Which feature of *your* problem matches that reason |
| Can the data support the conclusion? | Typical biases and leaks | How your data was collected and what is missing |
| When is the answer too late or too expensive? | Factors that add time and cost | Your real limit and who set it |
| What would make you stop? | Examples of stopping rules | The result that would make *you* say no |

### 2. Is it a good question?

- Could the answer be "no"? If not, it is not a question yet.
- Would the answer change what you do next?
- Does it name a comparison: better than what, for whom, under which conditions?
- Is it about your case, or would it fit any project without changing a word?

### 3. Be critical of the AI, and of us

Ask the assistant, and then judge its reply:

- What are you assuming about my problem that I did not tell you?
- What is the strongest argument against your answer?
- Which part is known, which is an estimate and which is a guess? Where can I check it?
- What information from me would change your recommendation?

Then ask the same about this notebook:

- Was our comparison fair to both sides? What would you have compared?
- Which of our assumptions does not hold in your case?
- What did we not measure that matters to you?
- We say NO-GO. Who could reasonably disagree, and with what evidence?

If a reply would be equally true for any other project, it is still general: add your facts and ask again.

### 4. Your decision, in your words

Complete it without copying a generated text. If a line stays empty, that is your next question.

> **My problem is** ... **and it matters to** ...
> **Today it is solved with** ... **and what fails is** ...
> **I would use a QPU only if** ...
> **I would stop if** ...
> **What I still do not know is** ... **and I will find out by** ...
> **The AI helped me with** ... **and I corrected or rejected** ...

""")
md(r"""
<a id="wrap-up"></a>

## Wrap-up

We took one machine-learning application through the eight layers:

- **Formulated** fraud scoring on real data with a time-ordered split and $k$ PCA features as qubits.
- **Baselined** it first: matched classical models (same features and rows) and full models
  (all features and rows), plus XGBoost latency per transaction.
- **Ran** a fidelity quantum kernel in ideal simulation: comparable to the matched baseline, below the
  full one; the angle kernel has a classical closed form; the IQP-style kernel concentrates.
- **Compiled** each kernel entry: about $k^2$ CZ plus routing.
- **Added noise** and mitigated with ZNE: at $k=4$ the fidelity kernel values shrink strongly and ZNE recovers
  part, but the cascade PR-AUC drops only from 0.800 to 0.795.
- **Checked** error correction (Λ) and **estimated** the fault-tolerant cost per transaction.
- **Compared variants** as a second stage after XGBoost: a projected kernel on a line fits the latency budget
  and tolerates the stated noise.
- **Tried more qubits** (8, 10 and 12) in the same design: no size passes the quality check.
- **Decided**: NO-GO, because simple classical second stages do about as well.

**Two questions, two answers**

| Question | Compared with | Answer today |
|---|---|---|
| **1. Does the quantum component work?** | chance, its own ideal version, the time limit | **Yes, in simulation and on one IBM device.** In simulation, validation PR-AUC is 0.717 (chance: 0.006; ideal: 0.722). On hardware, test PR-AUC as a second stage is 0.802, as the ideal kernel gives (4 subsamples), at about 47 ms per transaction without the queue ([Section 8.3](#sec-8-3-hw)) |
| **2. Is it worth using a QPU?** | the best classical alternative | **No (NO-GO).** As a second stage it lifts XGBoost from 0.787 to 0.803, but logistic regression reaches 0.802, and a CPU can simulate the circuit |

Question 1 was added after seeing the results, so it is a description, not a pre-set test. The verdict in
`verdict.json` answers question 2.

**When would a QPU be useful here?** When it improves the result over the classical alternatives, with a circuit
that a CPU cannot simulate, within the allowed time and noise. Adding qubits alone did not achieve this.

The lesson carries over to other quantum kernel use cases: count circuits per prediction, shots per
circuit and time per shot before comparing accuracy tables.

<a id="what-to-try-next"></a>

## What to try next

1. **More training data** for the quantum side (1,000-2,000 rows) and check if the support-vector
   fraction holds (it sets the time per transaction).
2. **Trainable kernels**, and a classical surrogate (random Fourier features) for the IQP-style kernel.
3. **A hardware pilot** of the selected variant: `python variants.py pilot <directory>` writes 120
   OpenQASM circuits and the expected values. It tests the noise model, not an advantage. We ran it on one IBM device
   (Section 8.3); a run on another device is welcome.
4. **A different task** where latency is not critical (batch, overnight risk) and check if the
   verdict changes for the "later" horizon.

<a id="references"></a>

## References

- Data: Machine Learning Group, ULB, "Credit Card Fraud Detection", Kaggle dataset
  `mlg-ulb/creditcardfraud`. Contains information from [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB), which is made
available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
  Contents under the [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/). Requested citation: Dal Pozzolo, Caelen, Johnson, Bontempi, "Calibrating
  Probability with Undersampling for Unbalanced Classification", IEEE CIDM, 2015 (full list on the dataset page).
- PennyLane: Bergholm et al., [arXiv:1811.04968](https://arxiv.org/abs/1811.04968). pytket: Sivarajah et al., [arXiv:2003.10611](https://arxiv.org/abs/2003.10611).
  Mitiq: LaRose et al., [arXiv:2009.04417](https://arxiv.org/abs/2009.04417). Stim: Gidney, [arXiv:2103.02202](https://arxiv.org/abs/2103.02202).
  PyMatching: Higgott and Gidney, [arXiv:2303.15933](https://arxiv.org/abs/2303.15933). scikit-learn: Pedregosa et al., JMLR 12 (2011).
  XGBoost: Chen and Guestrin, [arXiv:1603.02754](https://arxiv.org/abs/1603.02754).
- Thanasilp, Wang, Cerezo, Holmes, "Exponential concentration in quantum kernel methods", [arXiv:2208.11060](https://arxiv.org/abs/2208.11060).
- Shaydulin and Wild, "Importance of Kernel Bandwidth in Quantum Machine Learning", [arXiv:2111.05451](https://arxiv.org/abs/2111.05451).

<a id="related-work"></a>

### Related work

- **Quantum-kernel SVMs on this data set**: arXiv:2610.17027, "Benchmarking Quantum Kernel SVMs for
  Credit Card Fraud Detection: Performance Realities Under NISQ Constraints" (angle, ZZ-type and
  IQP encodings vs classical with matched samples and features). *This demo:* reproduces the matched
  comparison as a sanity check and adds cost per transaction, scaling and a decision.
- **Quantum-kernel k-means on this data set**: arXiv:2608.15718, controlled benchmark at 2-12 qubits
  with budget-matched baselines; no robust advantage.
- **Unsupervised quantum kernels for fraud**: Kyriienko and Magnusson, arXiv:2208.01203. Simulations up to 20
  qubits report an advantage over equivalent classical kernels that grows with size; not tested here.
- **Classical baselines vs quantum models**: Bowles, Ahmed, Schuld, "Better than classical? The
  subtle art of benchmarking quantum machine learning models", arXiv:2403.07059.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "pipeline.ipynb")
print(f"wrote pipeline.ipynb ({len(C)} cells)")

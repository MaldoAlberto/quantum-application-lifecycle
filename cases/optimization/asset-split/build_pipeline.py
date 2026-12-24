"""Generate pipeline.ipynb (run: python build_pipeline.py)."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from any directory

import re

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

# Colab strips CSS (style attributes, <style>, classes), so a colored box is built from what it
# keeps: a one-cell table with bgcolor for the colored title band, and a blockquote for the body
# (blockquotes wrap long text, render math and can hold a collapsible <details> answer).
GREEN, GREEN_FG, BLUE, BLUE_FG = "#e6f4ea", "#137333", "#e8f0fe", "#1967d2"

def _band(label, bg, fg):
    return (f'<table width="100%"><tr><td bgcolor="{bg}"><font color="{fg}"><b>{label}</b></font>'
            '</td></tr></table>')

def _quote(text):
    return "\n".join("> " + l if l.strip() else ">" for l in text.strip("\n").splitlines())

def boxify(s):
    """In plain words -> green box; Check your understanding -> blue box with a hidden answer;
    <!--key[: label]--> ... <!--/key--> -> green 'Key takeaways' box."""
    s = re.sub(r'<div class="alert alert-block alert-success">\s*<b>In plain words\.</b>\s*(.*?)\s*</div>',
               lambda m: _band("🟢 In plain words", GREEN, GREEN_FG) + "\n\n" + _quote(m.group(1)),
               s, flags=re.S)
    s = re.sub(r'<div class="alert alert-block alert-info">\s*<b>Check your understanding\.</b>\s*(.*?)\s*'
               r'<details><summary>Show the answer</summary>\s*(.*?)\s*</details>\s*</div>',
               lambda m: _band("🔵 Check your understanding", BLUE, BLUE_FG) + "\n\n" + _quote(
                   m.group(1) + "\n\n<details><summary><b>Show the answer</b></summary>\n\n"
                   + m.group(2) + "\n\n</details>"),
               s, flags=re.S)
    s = re.sub(r'<!--key(?::\s*(.*?))?-->\s*(.*?)\s*<!--/key-->',
               lambda m: _band("💡 " + (m.group(1) or "Key takeaways"), GREEN, GREEN_FG) + "\n\n"
               + _quote(m.group(2)),
               s, flags=re.S)
    return s

md = lambda s: C.append(nbf.v4.new_markdown_cell(boxify(s.strip())))

# ---------------------------------------------------------------- front matter
md(r"""
# One Application, Eight Layers: Taking a Portfolio Problem from Formulation to a Go/No-Go Decision

**Open-source tools to decide which quantum application is worth it, today and in the near future.**

Repository: [quantum-application-lifecycle](https://github.com/MaldoAlberto/quantum-application-lifecycle), case `cases/optimization/asset-split`.
[Open in Google Colab](https://colab.research.google.com/github/MaldoAlberto/quantum-application-lifecycle/blob/main/cases/optimization/asset-split/pipeline.ipynb).

Welcome. This is a **tutorial**, not a challenge: there is nothing to grade, and every cell runs as written.

We take **one** application, splitting 8 assets into two baskets so that correlated assets land in
different baskets, and walk it through every step a real project needs: formulate it, solve it
classically, run QAOA, compile it for a device with limited connectivity, add noise and mitigate
it, protect it with error correction, estimate what a fault-tolerant machine would need, and
finally decide. Each step uses one free tool with one job, and each step hands one number to the
next. The point is not to show that QAOA wins. It is to show **how you would know** if it did,
with free, open-source tools, for three hardware horizons: today's noisy intermediate-scale quantum devices
(NISQ), early fault-tolerant quantum computers in the near future (EFTQC), and full fault tolerance
later (FTQC).

The problem is weighted MaxCut on the asset-correlation graph:

$$\max_{z\in\{0,1\}^n} C(z) = \sum_{(i,j)\in E} w_{ij}\,[z_i \neq z_j], \qquad w_{ij}=\rho_{ij}\ \text{ for } \rho_{ij}>0.15 .$$

Cutting an edge puts two correlated assets in different baskets, so each basket ends up diversified.

By the end of this notebook you should be able to answer five practical questions:

1. **Why must the classical baseline come before the quantum algorithm?**
2. **What does compiling to a real coupling map cost, and what does noise then do to the answer?**
3. **How much does error mitigation recover, and how many extra shots does it cost?**
4. **What does error correction protect, what does it not, and what would a fault-tolerant run need?**
5. **When is it worth booking QPU time for this problem, and when is it not?**

**Scope, stated up front.** The data is a seeded synthetic sector-factor model (8 assets, 500 days);
ticker names are placeholders. Every quantum result here is a **simulation** on a laptop CPU.
Nothing ran on hardware. The noise model uses typical superconducting-like error rates, not the
calibration of any specific device.

**Reproducibility.** Every random step is seeded: the data (seed 7), the multi-start local search
(seed 0) and the Stim samplers (seed 1); QAOA starts from fixed linear ramps. A rerun gives the same
numbers, with two exceptions: wall-clock times depend on your machine, and Stim's sampled failure
counts can shift slightly with the Stim version or CPU even with the same seed, so the fitted
$\Lambda$ values in Chapter 6 may move in the second digit.

**Who this is for.** For a first pass you need only basic Python and the idea that a qubit is
measured as 0 or 1 with some probability: each chapter opens with a green 🟢 **In plain words** box,
and reading only those boxes and the chapter summaries gives you the whole story. Green 💡 **Key
takeaways** boxes explain what each result means, and blue 🔵 **Check your understanding** boxes ask
a short question; click **Show the answer** to reveal it. The full text and
the code assume an introductory quantum computing course (Pauli operators, circuits, noise). Every
technical term is defined in the [Glossary](https://github.com/MaldoAlberto/quantum-application-lifecycle/blob/main/GLOSSARY.md), and each acronym is spelled out
the first time it appears.
""")

md(r"""
## Table of Contents

- [Glossary of terms (separate page)](https://github.com/MaldoAlberto/quantum-application-lifecycle/blob/main/GLOSSARY.md)
- [Why this tutorial matters](#why-this-tutorial-matters)
- [Installation](#installation)
- [Imports](#imports)
- [Shared setup](#shared-setup)
- [Chapter 1 — Formulation: from a business question to a Hamiltonian](#chapter-1)
  - [1.1 The cost function](#sec-1-1)
  - [1.2 Reading the output](#sec-1-2)
- [Chapter 2 — Classical baseline: first, not last](#chapter-2)
  - [2.1 Exact and heuristic baselines](#sec-2-1)
  - [2.2 What the baseline tells us](#sec-2-2)
- [Chapter 3 — The algorithm: QAOA in ideal simulation](#chapter-3)
  - [3.1 Training QAOA with Catalyst and optax](#sec-3-1)
  - [3.2 Ratio, triangle removal and sampling](#sec-3-2)
- [Chapter 4 — Compilation: native gates and limited connectivity](#chapter-4)
  - [4.1 Native gates, coupling maps and the tools](#sec-4-1)
  - [4.2 What routing costs](#sec-4-2)
- [Chapter 5 — Noise and error mitigation (NISQ today)](#chapter-5)
  - [5.1 The noise model and zero-noise extrapolation](#sec-5-1)
  - [5.2 What ZNE recovers and what it costs](#sec-5-2)
- [Chapter 6 — Quantum error correction: the logical layer](#chapter-6)
  - [6.1 A repetition code on the QAOA circuit](#sec-6-1)
  - [6.2 Reading the repetition-code run](#sec-6-2)
  - [6.3 Stim + PyMatching memory experiments](#sec-6-3)
  - [6.4 What Λ tells us](#sec-6-4)
- [Chapter 7 — Fault-tolerant compilation and resource estimation](#chapter-7)
  - [7.1 Clifford+T and a documented surface-code model](#sec-7-1)
  - [7.2 Reading the model](#sec-7-2)
  - [7.3 Microsoft Resource Estimator](#sec-7-3)
  - [7.4 Two estimators, one story](#sec-7-4)
  - [7.5 How these numbers compare with published QAOA estimates](#sec-7-5)
- [Chapter 8 — Evaluation and decision](#chapter-8)
  - [8.1 One table across the layers](#sec-8-1)
  - [8.2 Verdict for this instance](#sec-8-2)
  - [8.3 Does size change the verdict? The scale curve](#sec-8-3)
  - [8.4 When to use the QPU](#sec-8-4)
  - [8.5 Verdict per hardware horizon: today, near future, later](#sec-8-5)
  - [8.6 The pipeline in one figure](#sec-8-6)
  - [8.7 Could a hybrid reach a partial GO?](#sec-8-7)
- [Wrap-up](#wrap-up)
- [What to try next](#what-to-try-next)
- [References](#references)
  - [Related work](#related-work)
""")

md(r"""
<a id="why-this-tutorial-matters"></a>

## Why this tutorial matters

> **The QPU is not a luxury: it is a tool, and you must understand when to use it.**
> *La QPU no es un lujo: es una herramienta, y hay que entender en qué momento usarla.*

The question this tutorial answers: **which quantum application is worth it, today and in the
near future, and how do you decide with open-source tools?** The answer is not a belief about
quantum computing. It is a set of numbers, computed per layer, that either pass or fail a check,
and a verdict per hardware horizon (Section 8.5).

Most quantum demos stop at an algorithm that returns a number. Real projects break **between the
algorithm and the decision**: a ratio means nothing without a classical baseline, a circuit means
nothing until it is compiled for a real device, a noisy result means nothing until you know what
mitigation recovered and what it cost, and a fault-tolerant plan means nothing without a resource
estimate. This tutorial walks that gap one layer at a time.

Each layer answers the same five questions: **what the step is**, **which tool does it**, **what it
measures**, **the number it produced in this run**, and **what the next layer needs from it**. Each
layer is also tagged with where it would run in a hybrid deployment (CPU, GPU, QPU, or the CPU+QPU
loop). Here every layer runs on a laptop CPU; the QPU parts are simulated.

Every tool is free and local, and the tools come from different vendors and communities. One job each:

| Chapter | Layer | Tool | Cross-check kept |
|---|---|---|---|
| 1 | Formulation | networkx + PennyLane `qml.dot` | Hamiltonian max = brute-force optimum |
| 2 | Classical baseline | NumPy brute force + local search | |
| 3 | Algorithm | PennyLane + Catalyst `qml.qjit` + JAX/optax | |
| 4 | Compilation | pytket (Quantinuum) | PennyLane `transpile` |
| 5 | Error mitigation | Mitiq (Unitary Fund) ZNE, executor = PennyLane `default.mixed` | `qml.mitigate_with_zne` |
| 6 | Error correction | Stim + PyMatching memory experiments | PennyLane repetition-code demo |
| 7 | FT resource estimate | Microsoft Resource Estimator (`qdk` / `qsharp`) | our surface-code formula |
| 8 | Decision | one table, one rule | |

Each layer needs the one before it, so we go in order: a QAOA ratio means little without the
classical baseline, the noise study needs the compiled circuit, and the resource estimate tells us
what the hardware roadmap must deliver. Chapter 8 turns all of this into an explicit
rule for when to use the QPU.
""")

md(r"""
<a id="installation"></a>

## Installation

Everything runs on simulators, locally or in Google Colab. No account, no API key, no cloud job.
The cell below installs only the packages that are missing, at the versions this notebook was last
tested with (2026-12-17 on Python 3.11 and 2026-12-18 on Python 3.13). Mitiq and cirq-core are installed with `--no-deps` so they do not
downgrade NumPy; their pure-Python dependencies (duet, sortedcontainers, tabulate, sympy, pandas,
scipy, tqdm) are installed separately. Every Mitiq release declares Python < 3.13, but Mitiq is
pure Python and runs fine on 3.13 (the current Colab runtime), so it is installed with
`--ignore-requires-python`. The helper modules `qfin.py` and `pipeline.py` must sit
next to the notebook; if they are missing (for example in Colab), the cell clones
[the repository](https://github.com/MaldoAlberto/quantum-application-lifecycle) and moves into
`cases/optimization/asset-split`.
""")
code(r"""
# Installs only what is missing (Google Colab, a fresh virtualenv); does nothing if everything is present.
import importlib.util, os, subprocess, sys

# The helper modules live next to this notebook in the repository; fetch them if they are missing.
REPO = "https://github.com/MaldoAlberto/quantum-application-lifecycle"
CASE_DIR = "cases/optimization/asset-split"
if not (os.path.exists("qfin.py") and os.path.exists("pipeline.py")):
    if not os.path.isdir("quantum-application-lifecycle"):
        subprocess.check_call(["git", "clone", "-q", "--depth", "1", REPO])
    os.chdir(os.path.join("quantum-application-lifecycle", CASE_DIR))
print("working directory:", os.path.basename(os.getcwd()))

packages = {"pennylane": "pennylane==0.45.1", "catalyst": "pennylane-catalyst==0.15.0",
            "jax": "jax==0.7.1", "optax": "optax==0.2.9", "networkx": "networkx",
            "matplotlib": "matplotlib", "pytket": "pytket==2.18.6", "stim": "stim==1.16.0",
            "pymatching": "pymatching==2.4.0", "qsharp": "qsharp==1.31.0", "qdk": "qdk==1.35.0"}
no_deps = {"mitiq": "mitiq==1.1.0", "cirq": "cirq-core==1.6.1"}
# runtime dependencies of mitiq / cirq-core, which --no-deps skips (none of them touches NumPy)
packages.update({"duet": "duet", "sortedcontainers": "sortedcontainers", "tabulate": "tabulate",
                 "sympy": "sympy", "pandas": "pandas", "scipy": "scipy", "tqdm": "tqdm"})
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
import numpy as np, networkx as nx, matplotlib
matplotlib.use("Agg")
from IPython.display import Image, display
import jax, pennylane as qml, catalyst
import pytket, mitiq, cirq, stim, pymatching
from importlib.metadata import version
from qfin import (brute_force, triangle_removal, random_removal, edge_arrays, triangles,
                  cost_observable, budget_rows, data)
from pipeline import *

print("pennylane", qml.__version__, "| catalyst", catalyst.__version__, "| jax", jax.__version__,
      "| numpy", np.__version__)
print("pytket", pytket.__version__, "| mitiq", mitiq.__version__, "| cirq", cirq.__version__,
      "| stim", stim.__version__, "| pymatching", pymatching.__version__,
      "| qsharp", version("qsharp"), "| qdk", version("qdk"))
print("free disk: %.2f GB" % (shutil.disk_usage("/").free / 1e9))
""")

md(r"""
<a id="shared-setup"></a>

## Shared setup

Figures go to `figures/`. The dictionary `FIG` collects the **one number per layer** that ends up in
the pipeline figure of Section 8.5. The data model, triangle removal and the repetition-code circuit
live in `qfin.py`; the pipeline helpers (classical heuristics, Catalyst QAOA loop, pytket and
PennyLane compilation, noise model, Mitiq executor, Stim experiments, resource estimators, figures)
live in `pipeline.py`.
""")
code(r"""
os.makedirs("figures", exist_ok=True)
FIG = {}   # the one number per layer that goes into the pipeline figure
""")

# ---------------------------------------------------------------- chapter 1
md(r"""
<a id="chapter-1"></a>

# Chapter 1 — Formulation: from a business question to a Hamiltonian

<div class="alert alert-block alert-success">
<b>In plain words.</b> Before any computer, quantum or classical, can help, the question "how do I
split these assets?" must become a number to maximize. We write that number as a sum over pairs of
correlated assets, then rewrite it as an energy function of qubits. Result: 8 assets become 8 qubits
and 14 pair terms.
</div>

<a id="sec-1-1"></a>

### 1.1 The cost function

**Runs on (hybrid deployment):** CPU

* **Step:** turn the business question into a cost function a quantum computer can evaluate.
  Basket assignment $z\in\{0,1\}^n$, cut value $C(z)=\sum_{(i,j)\in E}w_{ij}\,[z_i\neq z_j]$.
  With $z_i\mapsto(1-Z_i)/2$, $C=\sum_{(i,j)\in E} \tfrac{w_{ij}}{2}(1-Z_iZ_j)$ (an Ising Hamiltonian).
* **Tool:** `qfin` (data, graph) + `qml.dot` (Hamiltonian).
* **Measures:** problem size: qubits and Hamiltonian terms.
* **Next layer needs:** the exact objective, so the classical baseline and QAOA score the same thing.
""")
code(r"""
f = formulation()
n, E, W, G, tickers, H = f["n"], f["E"], f["W"], f["G"], f["tickers"], f["H"]
obs = cost_observable(E, W)          # sum w ZZ ; <C> = (sum w - <obs>) / 2
print(f"{n} assets -> {n} qubits | {f['n_zz_terms']} ZZ terms (+1 constant) | "
      f"{G.number_of_edges()} edges, {f['n_triangles']} triangles")
FIG[1] = f"{n} qubits · {f['n_zz_terms']} terms"
""")
md(r"""
<a id="sec-1-2"></a>

### 1.2 Reading the output

<!--key-->
One qubit per asset, one $Z_iZ_j$ term per correlated pair: 8 qubits and 14 terms. The graph also
has 8 **triangles** (three assets that are all pairwise correlated). A triangle can never be fully
cut: at least one of its three edges stays inside a basket. Triangles matter again in Chapter 3,
where we remove some edges from the quantum circuit, and in Chapter 4, where fewer edges means
fewer two-qubit gates.
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> Why does Chapter 2 check that the largest eigenvalue of the
Hamiltonian equals the brute-force optimum?
<details><summary>Show the answer</summary>

Because every later layer scores against that Hamiltonian. If the rewrite $z_i\mapsto(1-Z_i)/2$ had a sign or
factor error, QAOA would optimize a different problem and every ratio downstream would be wrong
while still looking plausible. The check costs nothing at 8 qubits and catches that mistake at the
first layer.

</details>
</div>
""")
md(r"""
### Chapter 1 summary

- **Problem:** split 8 assets into two baskets so correlated assets are separated: weighted MaxCut.
- **Formulation:** 8 qubits, 14 $Z_iZ_j$ terms plus a constant; 14 edges and 8 triangles.
- **Hand-off:** the exact objective that every other layer scores.
""")

# ---------------------------------------------------------------- chapter 2
md(r"""
<a id="chapter-2"></a>

# Chapter 2 — Classical baseline: first, not last

<div class="alert alert-block alert-success">
<b>In plain words.</b> Before touching a quantum computer, solve the same problem on a laptop. With
8 assets there are only 256 possible splits, so the laptop simply tries them all. Result: the exact
best split in a fraction of a millisecond. Every quantum number later is measured against this.
</div>

<a id="sec-2-1"></a>

### 2.1 Exact and heuristic baselines

**Runs on (hybrid deployment):** CPU

* **Step:** solve the same problem classically before touching a quantum computer.
* **Tool:** NumPy brute force over all $2^n$ splits (exact), plus two cheap heuristics: greedy
  placement + 1-flip local search (LS), and best of 20 random starts + local search (20-start LS).
  Goemans-Williamson is skipped because `cvxpy` is not installed.
* **Measures:** cut value and wall-clock time.
* **Next layer needs:** $C^*$, the denominator of every approximation ratio below, and a time to beat.

At 8 assets classical computing wins trivially. That is the point of doing this layer first.
""")
code(r"""
(C_max, z_opt), t_bf = timed(brute_force, n, E, W, repeat=200)
(c_greedy, z_g), t_greedy = timed(greedy_local_search, n, E, W, repeat=200)
(c_ms, z_ms), t_ms = timed(multistart_local_search, n, E, W, repeat=20)
H_max, ok = hamiltonian_check(H, n, C_max)
print(f"brute force       C* = {C_max:.4f}   {1e3*t_bf:7.3f} ms   (2^{n} = {2**n} splits)")
print(f"greedy + LS       C  = {c_greedy:.4f}   {1e3*t_greedy:7.3f} ms   ratio {c_greedy/C_max:.3f}")
print(f"20-start LS       C  = {c_ms:.4f}   {1e3*t_ms:7.3f} ms   ratio {c_ms/C_max:.3f}")
print(f"max eigenvalue of the Hamiltonian = {H_max:.4f}  (matches C*: {ok})")
print("basket A:", [tickers[i] for i in range(n) if z_opt[i] == 0])
print("basket B:", [tickers[i] for i in range(n) if z_opt[i] == 1])
FIG[2] = f"C* = {C_max:.2f} in {1e3*t_bf:.2f} ms"
""")
md(r"""
<a id="sec-2-2"></a>

### 2.2 What the baseline tells us

<!--key-->
Brute force finds $C^* = 3.186$ in a fraction of a millisecond (the printout gives your machine's time), and the Hamiltonian check passes. The greedy
heuristic alone reaches a ratio of 0.937; twenty random starts with local search reach the optimum
(ratio 1.000) in a few milliseconds. The optimal split puts one or two assets from each sector in each
basket, which is the diversification we asked for.

This sets the bar for everything that follows: a quantum method must reach a ratio close to
**1.000**, not just "high", and do it in a comparable time once every cost is counted.
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> Suppose a future QAOA run on this instance reaches an approximation
ratio of 0.95. Is that good news?
<details><summary>Show the answer</summary>

Not for this instance. A 20-start local search already reaches 1.000 in a few milliseconds, and brute force
proves it optimal in a fraction of a millisecond. A ratio of 0.95 is only meaningful at a size where the classical
methods stop reaching the optimum or become slow, which is why the baseline comes first.

</details>
</div>
""")
md(r"""
### Chapter 2 summary

- **Exact:** $C^* = 3.186$ by brute force over 256 splits in a fraction of a millisecond.
- **Heuristics:** greedy + local search 0.937; 20-start local search 1.000 in a few milliseconds.
- **Hand-off:** $C^*$ (the denominator of every ratio) and a time to beat.
""")

# ---------------------------------------------------------------- chapter 3
md(r"""
<a id="chapter-3"></a>

# Chapter 3 — The algorithm: QAOA in ideal simulation

<div class="alert alert-block alert-success">
<b>In plain words.</b> QAOA alternates two kinds of layers, one that rewards good splits and one
that mixes them, and a classical optimizer tunes their angles. We compile the whole loop once with
Catalyst so each training step is fast. Result: with 2 layers, the average split reaches 0.887 of
the optimum, and the optimal split shows up in about 7% of the shots.
</div>

QAOA (Farhi, Goldstone and Gutmann, 2014) prepares
$|\gamma,\beta\rangle = e^{-i\beta_p B}\,e^{-i\gamma_p C}\cdots e^{-i\beta_1 B}\,e^{-i\gamma_1 C}\,|+\rangle^{\otimes n}$ with the
mixer $B=\sum_i X_i$, and tunes the $2p$ angles to maximize $\langle C\rangle$.

<a id="sec-3-1"></a>

### 3.1 Training QAOA with Catalyst and optax

**Runs on (hybrid deployment):** CPU+QPU loop (here: CPU simulator; GPU optional)

* **Step:** choose an algorithm and its parameters. Here, QAOA at $p=1,2$, linear-ramp starts,
  optax Adam, 150 steps, best of 3 starts.
* **Tool:** `qml.qjit` (Catalyst) + `catalyst.value_and_grad` + optax on `lightning.qubit`.
  One compile per $p$ serves both the full and the triangle-removed (TR) phase separator, which are
  passed as padded runtime arrays.
* **Triangle removal (TR):** drop edges from the phase separator until the graph is triangle-free
  (Wilkie, Gaidai, Ostrowski and Herrman, arXiv:2402.18412). The circuit gets shorter; the score is
  still the full objective.
* **Measures:** approximation ratio $\langle C\rangle / C^*$ (ideal, noiseless). TR is
  scored on the **full** Hamiltonian. We also report the probability of sampling an optimal split.
* **Next layer needs:** a fixed circuit (gates and trained angles) to compile.
""")
code(r"""
G_tr, removed = triangle_removal(G)
E_tr, W_tr = edge_arrays(G_tr)
t0 = time.perf_counter()
qaoa, compile_s = run_qaoa(n, E, W, {"full": (E, W), "TR": (E_tr, W_tr)}, ps=(1, 2))
t_qaoa = time.perf_counter() - t0
print(f"TR removed {len(removed)} of {len(E)} edges -> triangle-free ({len(triangles(G_tr))} triangles left)")
for p in (1, 2):
    for name in ("full", "TR"):
        c, prm = qaoa[(name, p)]
        print(f"p={p} {name:4s}: <C> = {c:.4f}  ratio {c/C_max:.3f}")
P_opt = {p: optimum_probability(n, p, E, W, qaoa[("full", p)][1]) for p in (1, 2)}
for p in (1, 2):
    print(f"p={p} full: P(optimal split) = {P_opt[p]:.3f}  -> shots for 99% chance to see it: "
          f"{int(np.ceil(np.log(0.01)/np.log(1-P_opt[p])))}")
print(f"compile (first variant, incl. optimization) p=1 {compile_s[1]:.1f}s, p=2 {compile_s[2]:.1f}s | layer total {t_qaoa:.1f}s")
P_BEST = 2
r_ideal = {p: qaoa[("full", p)][0] / C_max for p in (1, 2)}
FIG[3] = f"ratio {r_ideal[P_BEST]:.3f} (p={P_BEST})"
""")
md(r"""
<a id="sec-3-2"></a>

### 3.2 Ratio, triangle removal and sampling

<!--key-->
Going from $p=1$ to $p=2$ raises the ratio from 0.852 to 0.887. Triangle removal deletes 4 of the 14
edges and costs a little quality, 0.845 at $p=1$ and 0.859 at $p=2$, because the circuit no longer
sees those four correlations. Chapter 4 shows what it buys in gates.

The ratio is an **average** over measured splits. What a user receives is a sample, and at $p=2$ only
6.9% of samples are the optimal split, so about 65 shots are needed for a 99% chance of seeing it at
least once (114 at $p=1$). Even in a perfect simulator, QAOA at this depth stays well below the
classical baseline of Chapter 2. The Catalyst compile plus training takes seconds per $p$; that is
CPU time a real CPU+QPU loop would also pay.
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> A ratio of 0.887 means "QAOA returns a split that is 88.7% as good
as the best one". True or false?
<details><summary>Show the answer</summary>

False. 0.887 is the <b>expected</b> cut over the output distribution. Individual samples range from
poor splits to the optimum; the optimal split appears with probability 0.069 at $p=2$. In practice
you take many shots and keep the best sample, and the number of shots (about 65 here for 99%
confidence) is part of the cost.

</details>
</div>
""")
md(r"""
### Chapter 3 summary

- **QAOA, ideal:** ratio 0.852 ($p=1$) and 0.887 ($p=2$); both below the classical 1.000.
- **Triangle removal:** 4 of 14 edges removed; ratio 0.845 and 0.859, scored on the full objective.
- **Sampling:** P(optimal split) = 0.069 at $p=2$, about 65 shots for 99% confidence.
- **Hand-off:** the $p=2$ circuit with trained angles.
""")

# ---------------------------------------------------------------- chapter 4
md(r"""
<a id="chapter-4"></a>

# Chapter 4 — Compilation: native gates and limited connectivity

<div class="alert alert-block alert-success">
<b>In plain words.</b> Real chips only run a few gate types, and each qubit only talks to its
neighbors. The compiler rewrites the circuit in those gates and inserts SWAPs to move qubits next to
each other. Result: on a line of 8 qubits the two-qubit gate count almost triples, from 56 to 161.
</div>

<a id="sec-4-1"></a>

### 4.1 Native gates, coupling maps and the tools

*This is the most technical part of the chapter. If you only want the result, jump to [4.2](#sec-4-2).*

**Runs on (hybrid deployment):** CPU (GPU optional)

* **Step:** map the logical circuit to what a device can run: a native gate set and limited
  connectivity.
* **Tool:** **pytket** (Quantinuum, free). The QAOA circuit is built directly in pytket
  (`ZZPhase`, `Rx`), then `FullPeepholeOptimise` → `DefaultMappingPass` (placement + SWAP routing
  on the coupling map) → `AutoRebase` to the superconducting-style native set {CZ, SX, RZ, X} (CZ: controlled-Z, the two-qubit gate; SX: square root of X; RZ: rotation about Z) →
  `RemoveRedundancies`. Routing can permute the qubits; pytket's `final_map` tells us where each
  asset ends, and the cost observable is placed there.
* **Cross-check (kept):** the PennyLane path, `qml.transforms.decompose` + `qml.transforms.transpile`
  (identity layout) + a hand-written rewrite to {CZ, SX, RZ} (`pipeline.to_native`).
* **Coupling maps:** all-to-all (no routing), an 8-qubit line, and a sparse degree-3
  fragment (a 7-qubit chain with one degree-3 branch, as in sparse superconducting lattices).
* **Measures:** 2-qubit gate count and depth before and after routing (SWAP overhead). TR is
  included here as a compilation-level optimization of the phase separator. Every compiled circuit
  is simulated exactly and must reproduce the ideal $\langle C\rangle$.
* **Next layer needs:** the routed native circuit, because that is what noise acts on.

Depth for the PennyLane path is reported three ways: all gates, without RZ (RZ is a virtual frame
change on superconducting hardware), and 2-qubit-only depth.
""")
code(r"""
COUPLINGS = {"all-to-all": None, "line": LINE_8, "degree-3 frag": SPARSE3_8}
comp, tk = {}, {}
t_tk = 0.0
print(f"{'':28s} {'---- pytket ----':>17s}   {'------ PennyLane (cross-check) ------':>38s}")
print(f"{'p':>2} {'phase sep':9s} {'coupling':15s} {'2q':>5} {'2q-depth':>9} {'check':>6}   "
      f"{'2q':>4} {'depth':>6} {'no-RZ':>6} {'2q-depth':>8} {'check':>6}")
for p in (1, 2):
    for name, (pe_, pw_) in {"full": (E, W), "TR": (E_tr, W_tr)}.items():
        prm = qaoa[(name, p)][1]
        ref = exact_expval(compile_tape(n, p, pe_, pw_, obs, prm, None), n)   # ideal, uncompiled
        for cname, cm in COUPLINGS.items():
            t = compile_tape(n, p, pe_, pw_, obs, prm, cm)
            s = tape_stats(t); val = exact_expval(t, n)
            comp[(p, name, cname)] = (t, s)
            t0 = time.perf_counter()
            cu = tk_compile(tk_qaoa_circuit(n, p, pe_, pw_, prm), cm)
            t_tk += time.perf_counter() - t0
            # the pytket circuit is scored on the FULL cost, as the PennyLane one
            tt = tk_to_tape(cu, E, W); st = tk_stats(cu); vt = exact_expval(tt, n)
            tk[(p, name, cname)] = (tt, st)
            print(f"{p:>2} {name:9s} {cname:15s} {st['2q']:>5} {st['2q_depth']:>9} {'ok' if abs(vt - ref) < 1e-9 else 'MISMATCH':>6}   "
                  f"{s['2q']:>4} {s['depth']:>6} {s['depth_no_rz']:>6} {s['2q_depth']:>8} {'ok' if abs(val - ref) < 1e-9 else 'MISMATCH':>6}")
print(f"\npytket compile time, all 12 circuits: {t_tk:.1f} s")
# the routed native circuits must give the same <C> as the ideal QNode
c_check = (f["wsum"] - exact_expval(tk[(P_BEST, "full", "line")][0], n)) / 2
print(f"pytket line-routed native p={P_BEST} <C> = {c_check:.6f} vs ideal {qaoa[('full', P_BEST)][0]:.6f}")
for p in (1, 2):
    a, l, lp = tk[(p, "full", "all-to-all")][1]["2q"], tk[(p, "full", "line")][1]["2q"], comp[(p, "full", "line")][1]["2q"]
    ta, tl = tk[(p, "TR", "all-to-all")][1]["2q"], tk[(p, "TR", "line")][1]["2q"]
    print(f"p={p}: pytket line routing {a} -> {l} CZ ({l/a:.2f}x; PennyLane {lp}, pytket saves {100*(1-l/lp):.0f}%); "
          f"TR saves {100*(1-ta/a):.0f}% all-to-all, {100*(1-tl/l):.0f}% after routing")
s0, s1 = tk[(P_BEST, "full", "all-to-all")][1], tk[(P_BEST, "full", "line")][1]
s1_pl = comp[(P_BEST, "full", "line")][1]
FIG[4] = f"{s0['2q']} → {s1['2q']} two-qubit gates on a line"
""")
md(r"""
<a id="sec-4-2"></a>

### 4.2 What routing costs

<!--key-->
Every one of the 12 compiled circuits passes the exact check: the line-routed $p=2$ circuit gives
$\langle C\rangle = 2.826588$, identical to the ideal value. So the numbers below describe the same
computation, only in different gates.

* **Routing is the dominant cost.** At $p=2$, pytket goes from 56 CZ (all-to-all) to 161 CZ on the
  line, 2.9× more, and the two-qubit depth from 34 to 98. The sparse degree-3 fragment sits between
  the two.
* **The compiler matters.** The PennyLane path needs 212 CZ on the same line; pytket saves 24% at
  $p=2$ (36% at $p=1$).
* **Triangle removal survives routing.** It saves 29% of the CZ gates all-to-all and 30% after line
  routing at $p=2$ (17% at $p=1$), for a ratio loss of 0.887 → 0.859 in Chapter 3.
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> Why does every row of the table carry an "ok" check against the
ideal $\langle C\rangle$, when the compiler is supposed to preserve the circuit anyway?
<details><summary>Show the answer</summary>

Because routing permutes qubits, and if the cost observable is not moved with them the compiled
circuit silently measures the wrong thing. Chapter 5 studies noise on this circuit; if it were not
the same computation, every noise and mitigation number would be about a different problem. At 8
qubits an exact check is cheap, so we always run it.

</details>
</div>
""")
md(r"""
### Chapter 4 summary

- **Routing on a line:** 56 → 161 CZ at $p=2$ (2.9×), two-qubit depth 34 → 98.
- **Compiler choice:** pytket uses 24% fewer CZ than the PennyLane cross-check (161 vs 212).
- **Triangle removal:** still saves 30% of CZ after routing at $p=2$.
- **Hand-off:** the pytket line-routed native circuit, verified exact.
""")

# ---------------------------------------------------------------- chapter 5
md(r"""
<a id="chapter-5"></a>

# Chapter 5 — Noise and error mitigation (NISQ today)

<div class="alert alert-block alert-success">
<b>In plain words.</b> Every gate on a real chip is slightly wrong, and the errors pull the answer
toward a random split. Zero-noise extrapolation (ZNE) runs the circuit at amplified noise levels and draws
a line back to zero noise. Result: noise drops the ratio from 0.887 to 0.769; mitigation brings it
back to 0.829, at about 16 times the shots.
</div>

<a id="sec-5-1"></a>

### 5.1 The noise model and zero-noise extrapolation

*The details below matter if you want to reproduce or change the noise study. If you only want the result, jump to [5.2](#sec-5-2).*

**Runs on (hybrid deployment):** QPU shots + CPU extrapolation

* **Step:** estimate what a noisy device would return, then mitigate.
* **Tool:** **Mitiq** (Unitary Fund, free): `mitiq.zne.execute_with_zne` with
  `zne.scaling.fold_global` and `RichardsonFactory(scale_factors=[1, 3, 5])`. Mitiq folds a Cirq
  copy of the circuit; the executor converts each folded circuit back to a PennyLane tape and runs
  it on `default.mixed` (exact density matrix, 8 qubits) with a `qml.NoiseModel` added by
  `qml.add_noise`. The circuit is the pytket line-routed one from Chapter 4.
* **Cross-check (kept):** `qml.mitigate_with_zne` (global folding + `qml.richardson_extrapolate`)
  on the same circuit.
* **Folding detail.** Folding inserts inverse gates. The noisy device decomposes `Adjoint(SX)`
  into RZ/RY before the noise model sees it, so an unrewritten $\mathrm{SX}^\dagger$ would be noiseless and
  folding would under-scale single-qubit noise. Both ZNE paths therefore write
  $\mathrm{SX}^\dagger = \mathrm{RZ}(\pi)\,\mathrm{SX}\,\mathrm{RZ}(\pi)$ (global phase aside), as hardware does.
* **Noise model (stated, not fetched):** depolarizing $p_1=3\times10^{-4}$ after every SX/X;
  depolarizing $p_2=8\times10^{-3}$ on **each** qubit after every CZ; symmetric readout bit flip
  $q=1.5\times10^{-2}$; RZ noiseless (virtual). These are order-of-magnitude values typical of current
  superconducting devices (2q error about $10^{-3}$ to $10^{-2}$, readout about $10^{-2}$). They do not describe any specific backend. No $T_1/T_2$ idling noise and no crosstalk.
* **ZNE:** global folding $U(U^\dagger U)^k$ with scale factors 1, 3, 5 and Richardson extrapolation
  (Temme, Bravyi, Gambetta, PRL 119, 180509 (2017); folding: Giurgica-Tiron et al.,
  arXiv:2005.10921). Folding amplifies gate noise only, not readout noise. So we also show ZNE
  followed by inverting the known symmetric readout flip (each $\langle Z_iZ_j\rangle$ is damped by
  $(1-2q)^2$), which is what twirled readout correction does in expectation.
* **Measures:** $\langle C\rangle$ ideal vs noisy vs mitigated (as ratios to $C^*$), and the overhead.
  These are exact expectation values with no shot noise, so real ZNE would be noisier.
* **Next layer needs:** the gap that mitigation cannot close. That gap motivates error correction.
""")
code(r"""
noise = superconducting_like_noise(p1=3e-4, p2=8e-3, readout=1.5e-2)
ndev = noisy_device(n, noise)
q = 1.5e-2
gam = richardson_weights([1, 3, 5])
to_C = lambda v: (f["wsum"] - v) / 2
zne = {}
# Mitiq is the tool; qml.mitigate_with_zne on the SAME circuit is the cross-check. (The PennyLane-
# routed circuit is not re-run here to keep the notebook under 8 min.)
runs = [("Mitiq", 2, "pytket"), ("qml ZNE", 2, "pytket")]
for tool, p, router in runs:
    t, s = (tk if router == "pytket" else comp)[(p, "full", "line")]
    t0 = time.perf_counter()
    if tool == "Mitiq":
        v_noisy, v_zne, raw = mitiq_zne(t, n, ndev, (1, 3, 5))
    else:
        v_noisy, v_zne, n_circ, raw = run_zne(t, ndev, (1, 3, 5))
    dt = time.perf_counter() - t0
    v_zne_ro = v_zne / (1 - 2 * q) ** 2
    c_id = qaoa[("full", p)][0]
    zne[(tool, p, router)] = z = dict(ideal=c_id / C_max, noisy=to_C(v_noisy) / C_max, zne=to_C(v_zne) / C_max,
                                      zne_ro=to_C(v_zne_ro) / C_max, raw=[to_C(x) / C_max for x in raw],
                                      sec=dt, cz=s["2q"], v_zne=v_zne)
    print(f"{tool:7s} p={p} {router:9s} line ({s['2q']:>3} CZ): ratio ideal {z['ideal']:.3f} | noisy {z['noisy']:.3f} | "
          f"ZNE {z['zne']:.3f} | ZNE+readout {z['zne_ro']:.3f}   (scale 1/3/5: "
          + ", ".join(f"{x:.3f}" for x in z['raw']) + f"; {dt:.0f}s)")
dm = abs(zne[("Mitiq", 2, "pytket")]["v_zne"] - zne[("qml ZNE", 2, "pytket")]["v_zne"])
print(f"\nMitiq vs qml.mitigate_with_zne on the same circuit: |difference| = {dm:.1e}")
print(f"random-split ratio (E[C] = sum w / 2) = {f['wsum']/2/C_max:.3f}  <- the floor any noisy result decays to")
n_circ = 3
print(f"ZNE overhead: {n_circ} circuits, {sum([1,3,5])}x gate executions per shot set; Richardson weights {np.round(gam,3)} "
      f"-> sum g^2 = {np.sum(gam**2):.2f}, i.e. about {3*np.sum(gam**2):.0f}x total shots for the same statistical error "
      f"(equal shots per circuit, equal per-circuit variance)")
print("free disk: %.2f GB" % (shutil.disk_usage("/").free / 1e9))
zb = zne[("Mitiq", P_BEST, "pytket")]
# per-CZ signal fidelity, calibrated here and reused by the scale curve: the gate noise damps the
# signal above the random-split floor by F1 (readout damping (1-2q)^2 divided out).
r_rand = f["wsum"] / 2 / C_max
F1 = (zb["noisy"] - r_rand) / (zb["ideal"] - r_rand) / (1 - 2 * q) ** 2
f_cz = F1 ** (1 / zb["cz"])
print(f"gate-noise signal fidelity at scale 1: F1 = {F1:.3f} over {zb['cz']} CZ -> {f_cz:.4f} per CZ "
      f"(effective error {1-f_cz:.4f} per CZ incl. its 1q gates)")
FIG[5] = f"ratio {zb['noisy']:.2f} noisy → {zb['zne_ro']:.2f} ZNE (ideal {zb['ideal']:.2f})"
""")
md(r"""
<a id="sec-5-2"></a>

### 5.2 What ZNE recovers and what it costs

<!--key-->
* **Noise.** The 161-CZ circuit drops from 0.887 (ideal) to 0.769. A random split scores 0.683, so
  noise has already erased more than half of the distance between QAOA and random guessing. The
  calibration line puts it at a signal fidelity of 0.448, that is, roughly 45% of QAOA's advantage
  over a random split survives the gate noise. Spread over 161 CZ gates, that is about 0.5% effective
  error per CZ including its single-qubit gates.
* **Mitigation.** ZNE lifts the ratio to 0.820, and inverting the readout flip adds the rest,
  to 0.829. That recovers about half of the noise loss; the extrapolation is not exact because the
  signal at scales 1, 3, 5 (0.769, 0.704, 0.689) is not a polynomial in the scale factor.
* **Tools agree.** Mitiq and `qml.mitigate_with_zne` give the same mitigated value to about
  $10^{-14}$, so the tool is not the source of the residual gap.
* **Cost.** Three circuits per estimate, 9× the gate executions, and about 16× the shots for the
  same statistical error. Keep in mind that this 16× counts only the extrapolation itself. Because
  noise also shrinks the signal you are trying to measure, the full shot bill is much larger: about
  $2\times10^3\times$ at 8 assets, and it grows exponentially with the circuit (Section 8.3).
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> Why does the notebook add a readout correction <i>after</i> ZNE,
instead of trusting ZNE to remove all of the noise?
<details><summary>Show the answer</summary>

Folding repeats gates, not measurements. The readout flip is the same at scale 1, 3 and 5, so the
extrapolation to zero gate noise still carries it. Dividing each $\langle Z_iZ_j\rangle$ by
$(1-2q)^2$ removes it separately, which moves the result from 0.820 to 0.829. Each error source needs
the tool that can see it.

</details>
</div>
""")
md(r"""
### Chapter 5 summary

- **Noisy:** ratio 0.887 → 0.769 on the routed circuit; the random-split floor is 0.683.
- **Mitigated:** 0.820 with ZNE, 0.829 with ZNE + readout correction; Mitiq = PennyLane ZNE.
- **Cost:** 3 circuits, 9× gates, about 16× shots.
- **Hand-off:** a gap of about 0.06 that mitigation cannot close, and a per-CZ error (about 0.5%)
  used by the scale curve.
""")

# ---------------------------------------------------------------- chapter 6
md(r"""
<a id="chapter-6"></a>

# Chapter 6 — Quantum error correction: the logical layer

<div class="alert alert-block alert-success">
<b>In plain words.</b> Instead of extrapolating noise away, quantum error correction (QEC) spreads each qubit over
several physical qubits and repairs errors as they happen. A simple repetition code fixes bit flips
on our circuit exactly, but it is blind to phase flips. A surface code sees both, and Stim tells us
how well it suppresses errors. Result: at the 0.8% error assumed for today's devices it barely helps ($\Lambda \approx 1.3$); at 0.1% each
step up in code size cuts errors about 10 times.
</div>

<a id="sec-6-1"></a>

### 6.1 A repetition code on the QAOA circuit

**Runs on (hybrid deployment):** QPU + real-time decoder (CPU/FPGA)

* **Step:** protect the logical qubits instead of extrapolating the noise away.
* **Tool:** **Stim + PyMatching** (free) for the code itself: memory experiments for the
  repetition code and the rotated surface code at $d=3,5,7$ ($d$ rounds each), decoded by
  minimum-weight perfect matching (Section 6.3). Output: logical error per round vs $d$, and the suppression
  factor $\Lambda$ from a fit $p_L(d)=A\,\Lambda^{-(d+1)/2}$. Chapter 7 uses this fit instead of the
  textbook formula.
* **Kept from the PennyLane path:** the 3-qubit bit-flip repetition code on the QAOA circuit itself
  (from `qfin` / `demo.ipynb`), with Catalyst mid-circuit measurement (`qml.measure` with reset) and
  `qml.cond` correction under `qml.qjit`. Counts come from `qml.specs` (`qfin.budget_rows`). It shows
  what a code does to *this* circuit, which Stim's generic memory experiment does not.
* **Measures:** what it **costs** (physical qubits, CNOTs, mid-circuit measurements for the
  8-asset $p=2$ circuit) and what it **does and does not protect**. The encoded run uses the
  4-asset sub-universe (12 data + 8 ancilla = 20 qubits; 40 qubits is too many to simulate here).
  We inject one error between the phase separator and the mixer of layer 1:
  an X error, which the code detects and corrects, and a Z error, which it cannot see. A Z on one
  data qubit is a **logical** Z, so the bit-flip code turns it into a logical error.
* **Next layer needs:** a code that protects against X **and** Z (surface code), plus a way to cost
  a full logical circuit.
""")
code(r"""
u8, e8 = budget_rows(n, P_BEST, E, W, E, W)
print(f"8 assets p={P_BEST}: unencoded {u8['physical_qubits']} qubits, {u8['two_qubit_gates']} CNOT, depth {u8['depth']} | "
      f"rep code {e8['physical_qubits']} qubits, {e8['two_qubit_gates']} CNOT, depth {e8['depth']}, "
      f"{e8['mid_circuit_meas']} mid-circuit measurements  ({e8['two_qubit_gates']/u8['two_qubit_gates']:.1f}x CNOTs)")

SUB = [0, 1, 2, 3]
Gs = nx.relabel_nodes(G.subgraph(SUB).copy(), {v: i for i, v in enumerate(SUB)})
Es, Ws = edge_arrays(Gs); ns = len(SUB)
Cs_max, _ = brute_force(ns, Es, Ws)
qs, _ = run_qaoa(ns, Es, Ws, {"full": (Es, Ws)}, ps=(1,))
c_un, prm_s = qs[("full", 1)]
t0 = time.perf_counter()
c_enc = encoded_run(ns, 1, Es, Ws, prm_s)
c_x = encoded_run(ns, 1, Es, Ws, prm_s, error=("X", data(1, 0)))
c_x_nc = encoded_run(ns, 1, Es, Ws, prm_s, error=("X", data(1, 0)), correct=False)
c_z = encoded_run(ns, 1, Es, Ws, prm_s, error=("Z", data(1, 0)))
t_enc = time.perf_counter() - t0

# unencoded reference with a Z on asset 1 at the same point (after phase separator, before mixer)
@qml.qnode(qml.device("default.qubit", wires=ns))
def unenc_z(prm):
    for i in range(ns): qml.Hadamard(i)
    for (a, b), w in zip(Es, Ws): qml.IsingZZ(-prm[0] * w, wires=[int(a), int(b)])
    qml.PauliZ(1)
    for i in range(ns): qml.RX(2 * prm[1], wires=i)
    return qml.expval(cost_observable(Es, Ws))
c_unz = (float(Ws.sum()) - float(unenc_z(prm_s))) / 2

print(f"\n4-asset sub-universe, p=1, 20 physical qubits (encoded runs {t_enc:.1f}s incl. compiles):")
print(f"  unencoded <C> = {c_un:.6f}  (ratio {c_un/Cs_max:.3f})")
print(f"  encoded, no error           <C> = {c_enc:.6f}  match: {abs(c_enc-c_un)<1e-8}")
print(f"  X error, corrected          <C> = {c_x:.6f}  match: {abs(c_x-c_un)<1e-8}")
print(f"  X error, correction off     <C> = {c_x_nc:.6f}")
print(f"  Z error (code is blind)     <C> = {c_z:.6f}  == unencoded run with logical Z ({c_unz:.6f}): {abs(c_z-c_unz)<1e-8}")
""")
md(r"""
<a id="sec-6-2"></a>

### 6.2 Reading the repetition-code run

<!--key-->
* **Cost.** For the 8-asset $p=2$ circuit the code takes 8 → 40 qubits and 56 → 200 CNOTs (3.6×),
  plus 32 mid-circuit measurements.
* **Bit flips are fixed.** On the 4-asset sub-universe the encoded run reproduces the unencoded
  $\langle C\rangle = 1.045619$ exactly, with and without an injected X error. Switch the
  correction off and the same X error drops it to 0.680.
* **Phase flips are not.** A Z error gives 0.937, exactly what the unencoded circuit gives with a
  logical Z. The code simply cannot see this kind of error.
<!--/key-->
""")
md(r"""
<a id="sec-6-3"></a>

### 6.3 Stim + PyMatching memory experiments

Does a code suppress errors at the noise level of Chapter 5? Uniform circuit-level depolarizing noise
$p$ at every location (after each 2-qubit gate, on data qubits each round, on measurement and reset).
Two noise levels:

* $p = 8\times10^{-3}$, the rate that Chapter 5 puts on each qubit of a CZ (the NISQ noise level assumed in this notebook).
  Our Chapter 5 model also has 1.5% readout error; here measurement uses the same $p$, so this is
  slightly optimistic.
* $p = 10^{-3}$, the physical error rate that Chapter 7 assumes.

Shots are chosen so most points see at least about 10 logical failures. Points with zero failures
are not used in the fit. The samplers are seeded, but Stim may give slightly different counts on
another version or CPU, so read $\Lambda$ to about two significant digits.
""")
code(r"""
t0 = time.perf_counter()
DS = (3, 5, 7)
SHOTS = {8e-3: 200_000, 1e-3: 600_000}
qec = {}
print(f"{'p':>7} {'code':8s} {'d':>2} {'fails':>6} {'shots':>8} {'p_L / round':>12}")
for p_phys, shots in SHOTS.items():
    for code_ in ("rep", "surface"):
        for d in DS:
            r = stim_memory(code_, d, p_phys, shots if code_ == "surface" else 4 * shots)
            qec[(p_phys, code_, d)] = r
            print(f"{p_phys:>7.0e} {code_:8s} {d:>2} {r['fails']:>6} {r['shots']:>8,} {r['per_round']:>12.2e}")
fits = {}
for p_phys in SHOTS:
    for code_ in ("rep", "surface"):
        A_, L_ = fit_lambda(DS, [qec[(p_phys, code_, d)]["per_round"] for d in DS])
        fits[(p_phys, code_)] = (A_, L_)
        print(f"fit p={p_phys:.0e} {code_:8s}: A = {A_:.3f}, Lambda = {L_:.2f}"
              + ("   (Lambda ~ 1: barely below threshold, distance buys almost nothing)" if L_ < 2 else ""))
A_fit, L_fit = fits[(1e-3, "surface")]
print(f"textbook formula at p=1e-3: A = 0.1, Lambda = p_th/p = {1e-2/1e-3:.0f}; "
      f"Resource Estimator default: A = 0.03, Lambda = 10")
print(f"Stim layer time {time.perf_counter() - t0:.0f} s")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3.6))
for (p_phys, code_), mk in zip([(8e-3, "surface"), (8e-3, "rep"), (1e-3, "surface"), (1e-3, "rep")], "osos"):
    ys = [qec[(p_phys, code_, d)]["per_round"] for d in DS]
    ax.semilogy([d for d, y in zip(DS, ys) if y > 0], [y for y in ys if y > 0], marker=mk,
                ls="-" if code_ == "surface" else "--", label=f"{code_}, p={p_phys:.0e}")
ax.set_xlabel("code distance d"); ax.set_ylabel("logical error per round"); ax.set_xticks(DS)
ax.legend(fontsize=8); ax.set_title("Stim + PyMatching memory experiments", fontsize=10)
fig.tight_layout()
fig.savefig("figures/stim_lambda.png", dpi=110); plt.close(fig)
display(Image("figures/stim_lambda.png", width=520))
L8 = fits[(8e-3, "surface")][1]
FIG[6] = f"surface code Λ = {L8:.1f} at 0.8% error, {L_fit:.0f} at 0.1%"
""")
md(r"""
<a id="sec-6-4"></a>

### 6.4 What Λ tells us

<!--key-->
$\Lambda$ is the factor by which the logical error per round drops each time the distance grows by 2.

* **At 0.8% error the surface code is barely below threshold:** $\Lambda \approx 1.3$. Going from $d=3$ to
  $d=7$ more than quadruples the qubits and buys almost nothing.
* **At 0.1% it works:** $\Lambda \approx 10\text{–}11$, close to the textbook value of 10 and to the
  Resource Estimator default ($A = 0.03$, $\Lambda = 10$; our fit gives $A \approx 0.03$). At $d=7$ the logical
  error is about $2\times10^{-6}$ per round.
* **The repetition code looks much better** ($\Lambda \approx 10$ at 0.8%, and far higher at 0.1%,
  where $d=7$ may see no failures at all), but only because it corrects one error type. Section 6.2 showed what that costs.
<!--/key-->
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> The encoded run reproduced $\langle C\rangle$ exactly after an X
error. Why is that not a fault-tolerant QAOA?
<details><summary>Show the answer</summary>

Three reasons from this chapter: (1) a single Z error changes the answer (0.937 instead of 1.046),
because a bit-flip code cannot see phase errors; (2) it costs 3.6× the CNOTs, which adds more
chances for error; (3) a code that sees both error types, the surface code, only helps when the
physical error is well below threshold: at 0.8% its $\Lambda$ is about 1.3. Fault tolerance needs a full
code, lower physical error, and the resource estimate of Chapter 7.

</details>
</div>
""")
md(r"""
### Chapter 6 summary

- **Repetition code on QAOA:** 8 → 40 qubits, 3.6× CNOTs; corrects X exactly, blind to Z.
- **Surface code (Stim + PyMatching):** $\Lambda \approx 1.3$ at $p = 8\times10^{-3}$, $\Lambda \approx 10\text{–}11$ at $p = 10^{-3}$.
- **Hand-off:** the fitted $p_L(d)$ at $p = 10^{-3}$, used by the surface-code model in Chapter 7.
""")

# ---------------------------------------------------------------- chapter 7
md(r"""
<a id="chapter-7"></a>

# Chapter 7 — Fault-tolerant compilation and resource estimation (EFTQC / FTQC)

<div class="alert alert-block alert-success">
<b>In plain words.</b> On a fault-tolerant machine, most gates are cheap but every small rotation
must be built from many "T" gates, and T gates need dedicated factories. We count them for our
circuit and ask two estimators how big the machine must be. Result: about 27,000 physical qubits,
95% of them in T factories, for a problem the laptop solves in a fraction of a millisecond.
</div>

<a id="sec-7-1"></a>

### 7.1 Clifford+T and a documented surface-code model

*A dense section: it documents every assumption behind the estimate. If you only want the result, jump to [7.2](#sec-7-2).*

**Runs on (hybrid deployment):** CPU

* **Step:** cost the logical circuit on a code that corrects both X and Z: a surface code where
  Clifford gates are cheap and T gates are the bottleneck.
* **Clifford+T:** `qml.clifford_t_decomposition` (Ross-Selinger gridsynth; Ross and Selinger,
  Quantum Inf. Comput. 16, 901 (2016), arXiv:1403.2975) with a total circuit error
  $\epsilon=10^{-4}$. In PennyLane this $\epsilon$ is the error budget for the **whole** circuit, so
  each rotation gets a share of it.
* **A simple surface-code model, documented here,** evaluated twice: with the textbook $p_L(d)$ and
  with the Stim + PyMatching fit from Section 6.3:
  * logical error per logical qubit per code cycle: $p_L(d)\approx 0.1\,(p/p_\text{th})^{(d+1)/2}$ with $p_\text{th}=10^{-2}$. This scaling form comes from Fowler, Mariantoni, Martinis, Cleland, PRA 86, 032324 (2012); the constants 0.1 and 1% are the rule of thumb used by Litinski, Quantum 3, 128 (2019).
  * layout: Litinski's "fast block", $2n+\sqrt{8n}+1$ tiles for $n$ logical qubits (Quantum 3, 128). Each tile is a rotated surface-code patch with $d^2$ data and $d^2-1$ measurement qubits, so $2d^2-1$ physical qubits per tile. We report data-only ($n$ patches) and with routing tiles.
  * time: one T gate consumed per logical tick of $d$ code cycles (Litinski 2019), 1 µs per code cycle. Runtime $\approx N_T \cdot d \cdot 1\ \mu\text{s}$ per shot.
  * $d$ is the smallest odd distance with $\text{tiles}\times N_T\, d \times p_L(d)\le \text{target failure}$.
  * **Not included:** magic-state factories. A single 15-to-1 factory adds on the order of $10^3$–$10^4$ physical qubits (Litinski, "Magic state distillation: not as costly as you think", Quantum 3, 205 (2019)). Classical decoding is not included either.
* **Regimes:** *EFTQC* (Katabarwa, Gratsea, Caesura, Johnson, PRX Quantum 5, 020101 (2024)): few
  logical qubits and modest distance, and the algorithm tolerates some logical failure (here 10%
  per shot). *FTQC*: target 0.1% per shot. Both use $p=10^{-3}$ physical error. We add one
  **extrapolated** FTQC row for 100 assets at the same edge density and QAOA depth $p=10$. It uses the
  Ross-Selinger scaling $\approx 3\log_2(1/\epsilon_\text{rot})$ T per rotation, which we check against
  the measured count first.
* **Measures:** logical qubits, T count, T depth, $d$, physical qubits, runtime.
* **Next layer needs:** a cost per shot to compare with the classical baseline.
""")
code(r"""
EPS = 1e-4
ft = {}
for name, (pe_, pw_) in {"full": (E, W), "TR": (E_tr, W_tr)}.items():
    tape = qml.tape.make_qscript(qaoa_body(n, P_BEST, pe_, pw_, obs))(qaoa[(name, P_BEST)][1])
    t0 = time.perf_counter()
    ft[name] = clifford_t_counts(tape, EPS)
    ft[name]["sec"] = time.perf_counter() - t0
    print(f"p={P_BEST} {name:4s}: {ft[name]['rotations']} non-Clifford rotations -> T count {ft[name]['t_count']}, "
          f"T depth {ft[name]['t_depth']}, Clifford {ft[name]['clifford']} ({ft[name]['sec']:.1f}s)")
nrot = ft["full"]["rotations"]
pred = 3 * np.log2(nrot / EPS)
print(f"T per rotation: measured {ft['full']['t_count']/nrot:.1f}, Ross-Selinger 3*log2(N_rot/eps) = {pred:.1f}")

regimes = []
for label, n_log, n_T, target in [
        ("EFTQC (this instance, 10% fail)", n, ft["full"]["t_count"], 0.1),
        ("FTQC (this instance, 0.1% fail)", n, ft["full"]["t_count"], 1e-3)]:
    regimes.append((label, n_log, n_T, surface_code_estimate(n_log, n_T, 1e-3, target)))
# extrapolation: 100 assets, same edge density, p = 10
n_big, p_big = 100, 10
dens = len(E) / (n * (n - 1) / 2)
E_big = int(round(dens * n_big * (n_big - 1) / 2))
rot_big = p_big * (E_big + n_big)
T_big = int(rot_big * 3 * np.log2(rot_big / EPS))
regimes.append((f"FTQC extrapolated ({n_big} assets, {E_big} edges, p={p_big})", n_big, T_big,
                surface_code_estimate(n_big, T_big, 1e-3, 1e-3)))
print(f"\n{'regime':52s} {'logical':>7} {'T count':>10} {'d':>3} {'phys (data)':>12} {'phys (+routing)':>15} {'runtime/shot':>13}")
for label, n_log, n_T, r in regimes:
    print(f"{label:52s} {n_log:>7} {n_T:>10,} {r['d']:>3} {r['phys_data_only']:>12,} {r['phys_with_routing']:>15,} {r['runtime_s']:>12.3g}s")
r_fit = surface_code_estimate_fit(n, ft["full"]["t_count"], 1e-3, A_fit, L_fit)
print(f"{'FTQC, same model, p_L from Stim fit (Sec. 6.3)':52s} {n:>7} {ft['full']['t_count']:>10,} {r_fit['d']:>3} "
      f"{r_fit['phys_data_only']:>12,} {r_fit['phys_with_routing']:>15,} {r_fit['runtime_s']:>12.3g}s")
shots99 = int(np.ceil(np.log(0.01) / np.log(1 - P_opt[P_BEST])))
print(f"TR at p={P_BEST} cuts the T count by {100*(1-ft['TR']['t_count']/ft['full']['t_count']):.0f}%")
""")
md(r"""
<a id="sec-7-2"></a>

### 7.2 Reading the model

<!--key-->
* **Rotations dominate.** The $p=2$ circuit has 44 non-Clifford rotations, which become 2,510 T
  gates: 57 per rotation, against 56.2 predicted by the Ross–Selinger scaling. Triangle removal cuts
  the T count by 20%.
* **Qubits and time.** With $p = 10^{-3}$, the EFTQC target (10% failure) needs $d=11$ and about 6,000
  physical qubits including routing tiles; the FTQC target (0.1%) needs $d=15$, about 11,200, and
  about 38 ms per shot. Using the Stim fit instead of the textbook $p_L(d)$ gives the same $d=15$,
  because the fitted $\Lambda$ is close to 10.
* **Scale.** The extrapolated 100-asset, depth-$p=10$ instance needs about 2.2 million T gates, $d=25$,
  about 287,000 physical qubits, and nearly a minute per shot, still without factories.
<!--/key-->
""")
md(r"""
<a id="sec-7-3"></a>

### 7.3 Microsoft Resource Estimator

* **Tool:** the **Microsoft Resource Estimator** (free, local, via the `qdk` / `qsharp` Python
  package). We pass it `LogicalCounts` taken from our QAOA instance (logical qubits, rotation count,
  rotation depth, measurement count; no explicit T or CCZ) and parameter sets on its default rotated
  surface code (`surface_code`, gate-based):
  * **EFTQC-like:** `qubit_gate_ns_e3` (gate-based, ns gate times, $10^{-3}$ physical error rates),
    total error budget 10% per shot.
  * **FTQC:** `qubit_gate_ns_e4` (same, $10^{-4}$ error rates), error budget 0.1% per shot. We also
    run `qubit_gate_ns_e3` at 0.1%, which matches the physical error of our own formula.
* Unlike our formula, it counts **T factories** (magic-state distillation) and picks its own
  rotation-synthesis accuracy from the error budget.
""")
code(r"""
# Microsoft Resource Estimator on the same logical circuit
tape_full = qml.tape.make_qscript(qaoa_body(n, P_BEST, E, W, obs))(qaoa[("full", P_BEST)][1])
LC = dict(n_qubits=n, rotations=ft["full"]["rotations"], rot_depth=rotation_depth(tape_full), measurements=n)
print("LogicalCounts:", LC)
PARAMS = [("EFTQC-like: qubit_gate_ns_e3, 10% budget", "qubit_gate_ns_e3", 0.1),
          ("FTQC: qubit_gate_ns_e4, 0.1% budget", "qubit_gate_ns_e4", 1e-3),
          ("FTQC at p=1e-3: qubit_gate_ns_e3, 0.1% budget", "qubit_gate_ns_e3", 1e-3)]
ms = {}
t0 = time.perf_counter()
print(f"\n{'parameter set':47s} {'d':>3} {'T states':>9} {'T/rot':>6} {'factories':>9} {'phys algo':>10} {'phys fact.':>10} {'phys total':>11} {'runtime/shot':>13}")
for label, qp, budget in PARAMS:
    r = ms[label] = ms_estimate(**LC, qubit=qp, budget=budget)
    print(f"{label:47s} {r['d']:>3} {r['t_states']:>9,} {r['t_per_rot']:>6} {r['factories']:>9} {r['algo_qubits']:>10,} "
          f"{r['factory_qubits']:>10,} {r['phys']:>11,} {1e3*r['runtime_s']:>11.2f}ms")
# extrapolated instance (same as above): 100 assets, same edge density, p = 10
col_big = int(np.ceil(2 * E_big / n_big)) + 1          # about average degree + 1 colours per phase separator
ms_big = ms_estimate(n_big, rot_big, p_big * (col_big + 1), n_big, qubit="qubit_gate_ns_e4", budget=1e-3)
print(f"{'FTQC extrapolated (' + str(n_big) + ' assets, p=' + str(p_big) + '), e4':47s} {ms_big['d']:>3} {ms_big['t_states']:>9,} "
      f"{ms_big['t_per_rot']:>6} {ms_big['factories']:>9} {ms_big['algo_qubits']:>10,} {ms_big['factory_qubits']:>10,} "
      f"{ms_big['phys']:>11,} {ms_big['runtime_s']:>12.3g}s")
print(f"(extrapolated rotation depth assumes {col_big} edge colors per phase separator; {time.perf_counter()-t0:.1f} s total)")

ms_e3 = ms["FTQC at p=1e-3: qubit_gate_ns_e3, 0.1% budget"]
print(f"\ncross-check at p=1e-3, 0.1% budget:")
print(f"  Resource Estimator: d = {ms_e3['d']}, {ms_e3['algo_qubits']:,} phys qubits for the algorithm + "
      f"{ms_e3['factory_qubits']:,} in {ms_e3['factories']} T factories, {ms_e3['t_states']:,} T states")
r_ft = regimes[1][3]
print(f"  our formula (textbook p_L): d = {r_ft['d']}, {r_ft['phys_with_routing']:,} phys qubits, no factories, "
      f"T = {ft['full']['t_count']:,}")
print(f"  our formula (Stim-fit p_L): d = {r_fit['d']}, {r_fit['phys_with_routing']:,} phys qubits, no factories")
print(f"  T per rotation: Resource Estimator {ms_e3['t_per_rot']} vs PennyLane gridsynth "
      f"{ft['full']['t_count']/ft['full']['rotations']:.0f} (different synthesis cost models; per-rotation accuracy is similar)")
ms_ft = ms["FTQC: qubit_gate_ns_e4, 0.1% budget"]
print(f"\nFTQC (e4), this instance: {shots99} shots for 99% chance to see the optimum -> about "
      f"{1e3*shots99 * ms_ft['runtime_s']:.0f} ms of runtime on {ms_ft['phys']:,} physical qubits, "
      f"vs brute force {1e3*t_bf:.2f} ms on a laptop")
FIG[7] = f"d={ms_ft['d']} · {ms_ft['phys']:,} phys. qubits · {ms_ft['factories']} T factories"
""")
md(r"""
<a id="sec-7-4"></a>

### 7.4 Two estimators, one story

<!--key-->
* **Factories dominate.** For the FTQC set (`qubit_gate_ns_e4`, 0.1% budget) the estimator picks
  $d=5$ and 27,250 physical qubits, of which 26,000 sit in 26 T factories: 95% of the machine. The
  algorithm itself needs 1,250.
* **The cross-check agrees where it should.** At the same physical error ($10^{-3}$) and budget, the
  estimator's algorithm part is 6,050 qubits at $d=11$, the same order as our factory-free formula.
  Adding its 251,680 factory qubits is what moves the total to about 258,000.
* **T per rotation differs** (14 vs 57). In short: both tools build each rotation to a similar
  precision, but the estimator assumes a cheaper recipe for it. The difference comes from the
  synthesis cost model, not the accuracy. Per rotation, the accuracies are similar: the estimator gives rotations a third of the
  0.1% budget, $3.3\times10^{-4}/44 \approx 7.6\times10^{-6}$ each, and PennyLane's
  $\epsilon=10^{-4}$ for the whole circuit works out to about $2.3\times10^{-6}$ each. Gridsynth
  (Ross–Selinger) costs about $3\log_2(1/\epsilon)$ T per rotation, about 51 even at the estimator's
  accuracy. The estimator uses a cheaper built-in model, about $0.53\log_2(1/\epsilon)+5.3$ T per
  rotation (14 here). Its T counts are therefore optimistic next to plain gridsynth.
* **Time to an answer.** About 65 shots for a 99% chance of seeing the optimum means about 41 ms of
  fault-tolerant runtime on 27,250 physical qubits, against a fraction of a millisecond for brute force on a laptop.
<!--/key-->

<a id="sec-7-5"></a>

### 7.5 How these numbers compare with published QAOA estimates

Two recent papers cost QAOA on fault-tolerant hardware. **They are not directly comparable** with
ours: the problem, the number of qubits, the physical error rate, the way magic states are made and
the error budget all differ. The code distances agree; the total qubit counts differ by about two
orders of magnitude, mostly because of how magic states are produced.

| | This notebook (8 assets, $p=2$) | arXiv:2511.20947 | arXiv:2609.39922 |
|---|---|---|---|
| Problem | weighted MaxCut, 8 logical qubits, 44 rotations | $p=1$ QAOA on 5-bit LABS, 5 qubits | depth-one QAOA, many sizes |
| Physical error | $10^{-4}$ (e4) and $10^{-3}$ (e3) | $p=10^{-3}$, $7\times10^{-4}$, $5\times10^{-4}$ (SI1000 circuit noise) | $10^{-3}$ (1 µs cycle, 10 µs reaction time) |
| Magic states | distillation factories (Resource Estimator default) | magic-state cultivation | cultivation or distillation, whichever needs fewer qubits |
| Error budget | 0.1% per shot (FTQC), 10% (EFTQC) | no fixed target: minimize total infidelity; break-even = QEC beats the unencoded run | $\epsilon_m + \epsilon_L \le 0.1$ per circuit (magic-state + logical memory error); 1-hour time-to-solution cap |
| Headline | $d=5$, 27,250 physical qubits (e4); $d=11$, about 258,000 at $10^{-3}$ | break-even at $d=11$, 2,517 physical qubits ($p=10^{-3}$); $d=9$, 1,737 ($p=5\times10^{-4}$) | generic rotation synthesis with cultivation exceeds the budget beyond $n\approx42$; distillation reaches $n\approx62$ |

Sources: arXiv:2511.20947 (Hao, Sullivan, Omanakuttan, Perlin, Shaydulin), abstract, Sections 4.4,
5.2 and Table 2; arXiv:2609.39922 (Finžgar, Leib, Wybo), Appendix C and Fig. 2.

What the comparison does show:

* **At $p=10^{-3}$, $d=11$ appears in both our estimate and in arXiv:2511.20947.** Our algorithm part
  alone (6,050 qubits) is already larger than their whole machine (2,517, cultivation included):
  the estimator lays out 25 logical tiles for our 8 qubits, and we ask for a 0.1% budget. The
  distillation factories then add 251,680 qubits, which is where the two totals part ways.
* **Magic states dominate the cost here and in arXiv:2609.39922.** Here factories are 95% of the machine;
  arXiv:2609.39922 finds that, at $10^{-3}$, cheap cultivated magic states stop meeting the error
  budget beyond about 42 qubits, so larger instances need distillation and its qubit cost.
* **Different estimators give different totals for the same circuit**, as Section 7.4 already
  showed inside this notebook. Always state the assumptions next to a fault-tolerant number.
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> At the same physical error and budget, our formula says about
11,000 physical qubits and the Resource Estimator says about 258,000. Which one is wrong?
<details><summary>Show the answer</summary>

Neither, they answer different questions. Our formula leaves out magic-state factories by design;
the estimator includes them. Its algorithm-only part (6,050 qubits at $d=11$) is in line with our
formula; its 26 factories add 251,680 qubits. The lesson is that for rotation-heavy circuits such as
QAOA, T-state production, not the data qubits, sets the size of the machine.

</details>
</div>
""")
md(r"""
### Chapter 7 summary

- **Clifford+T:** 44 rotations → 2,510 T at $\epsilon = 10^{-4}$; triangle removal −20% T.
- **Our model (no factories):** $d=15$, about 11,200 physical qubits, about 38 ms per shot (FTQC, $p=10^{-3}$).
- **Resource Estimator (FTQC, e4):** $d=5$, 27,250 physical qubits, 95% in 26 T factories, 0.64 ms per shot.
- **Published estimates** (arXiv:2511.20947, arXiv:2609.39922) agree on the code distance ($d=11$ at $10^{-3}$) but use different problems, error rates, magic-state methods and budgets: not directly comparable, and their totals are far smaller than our factory-based one.
- **Hand-off:** a fault-tolerant time to an answer, about 41 ms for 65 shots, to compare with under a millisecond classical.
""")

# ---------------------------------------------------------------- chapter 8
md(r"""
<a id="chapter-8"></a>

# Chapter 8 — Evaluation and decision

<div class="alert alert-block alert-success">
<b>In plain words.</b> We put every layer's number side by side and ask one question: is the QPU
worth booking for this problem? Three checks, quality, cost and fault-tolerant time, all computed
from this run. Result: all three fail at 8 assets, so the answer is no: keep it on the CPU. The scale
curve shows which numbers would have to move before that answer changes.
</div>

<a id="sec-8-1"></a>

### 8.1 One table across the layers

**Runs on (hybrid deployment):** CPU

* **Step:** put every layer's output side by side and decide.
* **Tool:** this table. The rule is simple: a quantum result counts only against the classical
  baseline on the same objective, at the same scale, with the costs of every layer included.
* **Measures:** what each layer added, what it cost, and the verdict.
""")
code(r"""
z2 = zne[("Mitiq", 2, "pytket")]
s_all, s_line = tk[(P_BEST, "full", "all-to-all")][1], tk[(P_BEST, "full", "line")][1]
rows = [
    ("1 Formulation", "CPU", f"{n} qubits, {f['n_zz_terms']} ZZ terms", "exact objective; Hamiltonian max = C*"),
    ("2 Classical baseline", "CPU", f"C* = {C_max:.3f} in {1e3*t_bf:.2f} ms; 20-start LS ratio {c_ms/C_max:.3f} in {1e3*t_ms:.1f} ms",
     "the bar; already optimal"),
    ("3 QAOA (ideal)", "CPU+QPU loop", f"ratio p=1 {r_ideal[1]:.3f}, p=2 {r_ideal[2]:.3f}; P(opt) p=2 {P_opt[2]:.3f}",
     f"below the baseline; ~{compile_s[2]:.0f} s compile+train"),
    ("4 Compilation (line)", "CPU (GPU opt.)", f"pytket 2q gates p={P_BEST}: {s_all['2q']} -> {s_line['2q']} (PennyLane {s1_pl['2q']}); 2q depth {s_all['2q_depth']} -> {s_line['2q_depth']}",
     f"{s_line['2q']/s_all['2q']:.1f}x gates from SWAPs; TR still saves {100*(1-tk[(P_BEST,'TR','line')][1]['2q']/s_line['2q']):.0f}% after routing"),
    ("5 Noise + ZNE", "QPU shots + CPU", f"Mitiq, p=2, pytket-routed: ratio {z2['noisy']:.3f} -> {z2['zne_ro']:.3f} (ideal {z2['ideal']:.3f}); = qml ZNE to {dm:.0e}",
     f"3 circuits, 9x gates, ~{3*np.sum(gam**2):.0f}x shots"),
    ("6 QEC", "QPU + decoder", f"surface Lambda {L8:.2f} at p=8e-3, {L_fit:.1f} at 1e-3; rep code {u8['physical_qubits']} -> {e8['physical_qubits']} qubits",
     "assumed 2q error barely below threshold; rep code blind to Z"),
    ("7 FT estimate", "CPU", f"d = {ms_ft['d']}; {ms_ft['phys']:,} phys qubits ({ms_ft['factories']} T factories); {1e3*ms_ft['runtime_s']:.2f} ms/shot",
     f"factories = {100*ms_ft['factory_qubits']/ms_ft['phys']:.0f}% of the qubits"),
]
rows.append(("8 Decision", "CPU", "NO-GO at 8 assets: classical wins", "go / no-go rule below"))
w0, wr, w1 = (max(len(r[i]) for r in rows) for i in (0, 1, 2))
print(f"{'layer':{w0}s} | {'runs on':{wr}s} | {'number produced':{w1}s} | added / cost")
print("-" * (w0 + wr + w1 + 40))
for a, r, b, c in rows:
    print(f"{a:{w0}s} | {r:{wr}s} | {b:{w1}s} | {c}")
FIG[8] = "NO-GO at 8 assets: classical wins"
print(f"\nwall-clock for the whole notebook so far: {time.perf_counter() - T_START:.0f} s")
""")
md(r"""
<a id="sec-8-2"></a>

### 8.2 Verdict for this instance

<!--key-->
**Not yet a speedup. This is how to know when.** At 8 assets, Chapter 2 finds the exact
optimum in well under a millisecond. QAOA at $p\le2$ does not reach it even in ideal simulation.
After routing and superconducting-like noise, ZNE recovers part of the loss but not all of it. The
Microsoft Resource Estimator puts a fault-tolerant run at tens of thousands of physical qubits (most
of them in T factories) and tens of milliseconds for the shots needed to *sample* an answer the
laptop already has. None of this says anything about large instances. It says which numbers
must move before a claim makes sense:

1. **Layer 2 must stop being trivial.** Exact methods and good heuristics must fail or slow down
   at the instance size you can run, on real (not synthetic) data.
2. **Layer 3 must beat layer 2** on the same objective at that size, with parameter-training cost
   counted.
3. **Layers 4 and 5 must preserve it.** The routed, noisy, mitigated ratio must stay above the
   classical heuristic, with ZNE's shot overhead counted in wall-clock time.
4. **Layer 7 must close the loop.** Logical runtime × shots must beat the classical time, with
   factories and decoding added to the estimate.

Each tool does one job: the baseline gives the ratio a meaning, compilation makes the noise study
run the right circuit, and the resource estimate tells us what the hardware roadmap must deliver.
<!--/key-->
""")
md(r"""
<a id="sec-8-3"></a>

### 8.3 Does size change the verdict? The scale curve

Same generator as Chapter 1 (3 sectors in proportion 3:3:2, seed 7, threshold 0.15), so $N=8$ is the
instance above. QAOA $p=2$, $N = 8,\dots,100$. One dominant cost per layer:

* **Classical (layer 2):** brute force, measured up to $N=20$ and extrapolated as
  $t \propto 2^N |E|$ beyond (hollow markers); 20-start local search, measured at every $N$.
  Local search is a heuristic: at large $N$ it is not guaranteed to be optimal.
* **Compilation (layer 4):** CZ count after pytket routing on a line (no peephole pass, for speed),
  measured up to $N=48$, power-law extrapolated beyond (hollow).
* **Mitigation (layer 5), a model:** the gate noise damps the signal at scale $\lambda$ by
  $F_\lambda = f^{\lambda N_\text{CZ}}$, with $f$ per CZ calibrated on the exact 8-qubit density-matrix run
  of Chapter 5. Shots needed relative to a noiseless device, for the same error on the extrapolated
  value: $\approx 3\sum_i g_i^2 / F_{\lambda_i}^2$ (Richardson weights $g_i$, equal shots per
  circuit). This is the usual exponential sampling cost of mitigation. It is an estimate, not a
  simulation, and a conservative one. It is not the same quantity as the 16× of Section 5.2, which
  counts only Richardson's variance amplification on the raw $\langle C\rangle$ and ignores the
  damped signal; at $N=8$ this model gives about $2\times10^3$.
* **Fault tolerance (layer 7):** the Microsoft Resource Estimator, FTQC set (`qubit_gate_ns_e4`,
  0.1% budget), from logical counts: $N$ qubits, $p(|E|+N)$ rotations, rotation depth
  $p\,(\chi'+1)$ with $\chi'$ the colors of a greedy edge coloring, $N$ measurements. This depth
  model gives 16 at $N=8$, against 19 measured on the actual circuit in Chapter 7, so the $N=8$ row
  shows 31,250 physical qubits instead of Chapter 7's 27,250 (fewer, longer layers change the
  factory count). Same instance, two depth models; the curve uses the model at every $N$.

Comparisons are only between times. Brute-force or heuristic time (CPU) versus one fault-tolerant
**shot** (a lower bound on quantum time: a real run needs many shots, plus training). No solution
quality is modeled for $N>8$.
""")
code(r"""
T0 = time.perf_counter()
NS = [8, 12, 16, 20, 24, 32, 48, 64, 100]
N_BF_MAX, N_TK_MAX = 20, 48
sc = {}
for N in NS:
    Gn, En, Wn = scale_instance(N)
    m = len(En); row = dict(edges=m, density=m / (N * (N - 1) / 2), colours=edge_color_depth(Gn))
    if N <= N_BF_MAX:
        _, row["t_bf"] = timed(brute_force, N, En, Wn, repeat=3 if N <= 16 else 1)
    _, row["t_ls"] = timed(multistart_local_search, N, En, Wn, repeat=1)
    if N <= N_TK_MAX:
        cu = tk_compile(tk_qaoa_circuit(N, 2, En, Wn, np.array([0.3, 0.6, 0.5, 0.25])),
                        [(i, i + 1) for i in range(N - 1)], optimise=False)
        row["cz"] = tk_stats(cu)["2q"]
    r = ms_estimate(N, 2 * (m + N), 2 * (row["colours"] + 1), N, qubit="qubit_gate_ns_e4", budget=1e-3)
    row.update(ft_phys=r["phys"], ft_t=r["t_states"], ft_run=r["runtime_s"], ft_d=r["d"], ft_fact=r["factories"])
    sc[N] = row
# extrapolations (marked)
c_bf = np.median([sc[N]["t_bf"] / (2 ** N * sc[N]["edges"]) for N in NS if 12 <= N <= N_BF_MAX])
fitN = [N for N in NS if 16 <= N <= N_TK_MAX]
b_cz, a_cz = np.polyfit(np.log(fitN), np.log([sc[N]["cz"] for N in fitN]), 1)
for N in NS:
    sc[N]["bf_extrap"] = "t_bf" not in sc[N]
    sc[N].setdefault("t_bf", c_bf * 2 ** N * sc[N]["edges"])
    sc[N]["cz_extrap"] = "cz" not in sc[N]
    sc[N].setdefault("cz", float(np.exp(a_cz) * N ** b_cz))
    # log10 of 3 * sum_i g_i^2 / F_i^2 with F_i = f^(lambda_i N_CZ); computed in logs (it overflows floats)
    terms = np.log(gam ** 2) - 2 * np.array([lam * sc[N]["cz"] * np.log(f_cz) for lam in (1, 3, 5)])
    sc[N]["zne_log10"] = float((np.log(3) + np.logaddexp.reduce(terms)) / np.log(10))
print(f"{'N':>4} {'|E|':>5} {'dens':>5} {'brute force':>13} {'20-start LS':>11} {'CZ (line)':>11} {'ZNE shots x':>12} "
      f"{'T states':>9} {'phys qubits':>12} {'FT shot':>9}")
for N in NS:
    s = sc[N]
    print(f"{N:>4} {s['edges']:>5} {s['density']:>5.2f} {s['t_bf']:>12.2e}{'*' if s['bf_extrap'] else ' '} {s['t_ls']:>10.2e}s "
          f"{s['cz']:>10,.0f}{'*' if s['cz_extrap'] else ' '} {'1e%d' % round(s['zne_log10']):>12} {s['ft_t']:>9,} {s['ft_phys']:>12,} {1e3*s['ft_run']:>7.2f}ms")
print(f"* = extrapolated (brute force ~ 2^N |E|; CZ ~ {np.exp(a_cz):.2f} N^{b_cz:.2f} fitted on N = {fitN})")

# where do quantum costs exceed classical ones?
cross_bf = next((N for N in NS if sc[N]["t_bf"] > sc[N]["ft_run"]), None)
SHOTS8 = shots99   # shots for a 99% chance to see the optimum at N = 8 (layer 3); held fixed, an optimistic floor
ft_lose_ls = [N for N in NS if SHOTS8 * sc[N]["ft_run"] > sc[N]["t_ls"]]
one_err = 1 / (1 - f_cz)
cz_bad = next((N for N in NS if sc[N]["cz"] > one_err), None)
zne_bad = next((N for N in NS if sc[N]["zne_log10"] > 6), None)
print(f"\nbrute force slower than ONE fault-tolerant shot from N = {cross_bf} "
      f"({'extrapolated' if cross_bf and sc[cross_bf]['bf_extrap'] else 'measured'}); "
      f"(exact enumeration; nobody uses it at that size)")
print(f"one FT shot is shorter than 20-start local search at every N here, but one shot is not an answer. "
      f"With {SHOTS8} shots (the N = 8 count, held fixed) FT time exceeds local search at "
      f"{'every N' if ft_lose_ls == NS else 'N = ' + str(ft_lose_ls)} -> no crossover claimed")
print(f"routed circuit exceeds ~1 expected gate error (1/(1-f) = {one_err:.0f} CZ) from N = {cz_bad}")
print(f"ZNE shot overhead exceeds 1e6x from N = {zne_bad}")
print(f"scale-curve time {time.perf_counter() - T0:.0f} s")
scaling_figure(sc, NS, dict(cross_bf=cross_bf, shots=SHOTS8, one_err=one_err, zne_lim=6, f_cz=f_cz),
               "figures/scaling.png")
display(Image("figures/scaling.png", width=720))
""")
md(r"""
<!--key: Reading the curve-->
* **NISQ breaks first.** The routed CZ count grows roughly as $N^3$ on a line. Already at $N=12$
  (356 CZ) the circuit carries more than one expected gate error (about 201 CZ at 0.5% each), and the
  ZNE shot overhead passes $10^6\times$. Mitigation does not scale to the sizes where classical
  methods would struggle.
* **Brute force does lose eventually, but nobody would use it at that size.** It becomes slower than one fault-tolerant shot from
  about $N=12$ to $16$ (the exact $N$ depends on the laptop's speed; the printout above gives this
  run's value). The realistic competitor, 20-start local search, stays under a quarter of a second
  up to $N=100$.
* **No crossover.** Even with the optimistic, fixed count of 65 shots, fault-tolerant time exceeds
  local search at every $N$ here, on a machine of 30,000 to 260,000 physical qubits that does not
  exist yet. We claim no crossover, because the numbers do not show one.
<!--/key-->
""")
md(r"""
<a id="sec-8-4"></a>

### 8.4 When to use the QPU

> **The QPU is not a luxury: it is a tool, and you must understand when to use it.**

The QPU enters only where a layer needs quantum samples: inside the CPU+QPU loop of layer 3 (each
cost evaluation is a batch of shots) and for the extra mitigation shots of layer 5. Formulation,
baseline, transpilation, decoding logic and resource estimation stay on CPU (GPU optional).
Before booking QPU time, the run must pass three checks, computed from this run's numbers below.
""")
code(r"""
heur = c_ms / C_max                     # classical heuristic ratio (20-start local search)
q_ideal = r_ideal[P_BEST]               # QAOA, ideal simulation
q_mit = zb["zne_ro"]                    # QAOA, routed + noisy + ZNE + readout fix
shot_x = 3 * float(np.sum(gam ** 2))    # ZNE shot overhead
ft_time = shots99 * ms_ft["runtime_s"]  # FT runtime (Resource Estimator, e4) to see the optimum once (99%)
# QPU shots to train p=2 on hardware: 3 starts x 150 Adam steps x (1 value + 2 * 2p parameter-shift
# circuits) x 1000 shots per expectation estimate (assumed), times the ZNE shot overhead.
n_circ_step = 1 + 2 * (2 * P_BEST)
qpu_shots = 3 * 150 * n_circ_step * 1000 * shot_x
checks = [
    ("quality: QAOA ratio >= classical heuristic", f"ideal {q_ideal:.3f}, mitigated {q_mit:.3f} vs {heur:.3f}",
     q_mit >= heur),
    ("cost: QPU shots (training + ZNE) < 2^n classical evals",
     f"{qpu_shots:,.0f} shots vs {2**n} evaluations", qpu_shots < 2 ** n),
    ("FT: logical runtime beats classical time", f"{1e3*ft_time:.1f} ms on {ms_ft['phys']:,} phys qubits vs {1e3*t_bf:.2f} ms",
     ft_time < t_bf),
]
for name, val, ok in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name:58s} {val}")
go = all(ok for _, _, ok in checks)
print()
print("VERDICT for this instance (8 assets):", "GO" if go else "NO-GO: keep it on CPU.")
print("The QPU becomes worth booking only when all three checks pass at the instance size the hardware can run.")
""")
md(r"""
<!--key: The three checks-->
All three checks fail, and by a wide margin, which is exactly what you want to know before spending QPU time:

* **Quality:** mitigated 0.829 (ideal 0.887) against 1.000 for the classical heuristic.
* **Cost:** training $p=2$ on hardware with ZNE would take about 63 million shots, to explore a space
  of 256 splits that brute force simply enumerates.
* **Fault-tolerant time:** about 41 ms on 27,250 physical qubits against under a millisecond on a laptop.

**Verdict for this instance: NO-GO, keep it on the CPU.** That is a useful answer, not a failure:
it tells you which numbers to watch (Section 8.2), and the same three checks apply unchanged to any
instance you can actually run.
<!--/key-->
""")
md(r"""
<a id="sec-8-5"></a>

### 8.5 Verdict per hardware horizon: today, near future, later

The checks above mix three different machines. A useful decision separates them, because each
horizon is decided by different layers and different tools. The cell below builds one table from
numbers already computed in Chapters 2 to 8; nothing new is simulated.

* **Today (NISQ):** noisy QAOA after routing and ZNE (Chapters 3 to 5) against the classical heuristic.
* **Near future (early fault tolerance):** the Stim $\Lambda$ at $p=10^{-3}$ (Chapter 6) and the
  Resource Estimator's EFTQC-like profile (`qubit_gate_ns_e3`, 10% budget, modest distance; Chapter 7).
* **Later (full fault tolerance):** the FTQC profile (`qubit_gate_ns_e4`, 0.1% budget) and the scale
  curve up to $N=100$ (Section 8.3).
""")
code(r"""
ms_eft = ms["EFTQC-like: qubit_gate_ns_e3, 10% budget"]
eft_time = shots99 * ms_eft["runtime_s"]
zne_x8 = 10 ** sc[8]["zne_log10"]
nisq_go = (q_mit >= heur) and (qpu_shots < 2 ** n)
eft_go = (L8 > 2) and (eft_time < t_bf)
ft_go = (ft_time < t_bf) and (len(ft_lose_ls) < len(NS))
horizons = [
    ("Today (NISQ)",
     "noisy QAOA + ZNE vs classical heuristic",
     "PennyLane+Catalyst, pytket, Mitiq",
     f"ratio {q_mit:.3f} vs {heur:.3f}; {qpu_shots:,.0f} QPU shots; ZNE ~{zne_x8:.0e}x at N=8",
     nisq_go,
     f"mitigated ratio >= heuristic at a size the heuristic misses; routed CZ < ~{one_err:.0f} "
     f"(exceeded from N={cz_bad}); ZNE overhead < 1e6x (exceeded from N={zne_bad})"),
    ("Near future (early FT)",
     "code suppression at device error + EFTQC cost",
     "Stim + PyMatching, Resource Estimator (e3, 10%)",
     f"Lambda {L8:.2f} at 8e-3, {L_fit:.1f} at 1e-3; d={ms_eft['d']}, {ms_eft['phys']:,} phys qubits, "
     f"{1e3*eft_time:.0f} ms for {shots99} shots vs {1e3*t_bf:.2f} ms",
     eft_go,
     "device 2q error near 1e-3 (Lambda >> 1, the 8e-3 assumed in Ch. 5 gives ~1.3); "
     "shots x runtime below the classical time at an instance classical cannot solve fast"),
    ("Later (full FT)",
     "FTQC cost + scale curve vs local search",
     "Resource Estimator (e4, 0.1%), scale curve",
     f"d={ms_ft['d']}, {ms_ft['phys']:,} phys qubits, {1e3*ft_time:.0f} ms vs {1e3*t_bf:.2f} ms; "
     f"FT time > local search at {'every N' if ft_lose_ls == NS else str(len(ft_lose_ls)) + ' of ' + str(len(NS)) + ' sizes'} up to N={NS[-1]}",
     ft_go,
     "a crossover with local search in the scale curve, with solution quality shown at that N "
     "(not modeled here for N > 8)"),
]
for h, decides, tools, nums, ok, flip in horizons:
    print(f"{h}  ->  {'GO' if ok else 'NO-GO'}")
    print(f"   decided by : {decides}")
    print(f"   tools      : {tools}")
    print(f"   numbers    : {nums}")
    print(f"   for GO     : {flip}\n")
""")
md(r"""
| Horizon | What decides it | Tool(s) | Verdict for this instance (8 assets) | What would have to change for GO |
|---|---|---|---|---|
| **Today (NISQ)** | Noisy, routed, mitigated QAOA ratio vs the classical heuristic, and the QPU shot bill | PennyLane + Catalyst, pytket, Mitiq | **NO-GO.** Mitigated 0.829 vs 1.000; about 63 million QPU shots for a 256-split space | The mitigated ratio must beat the heuristic at a size the heuristic gets wrong. The routed circuit must stay under about 200 CZ (one expected error) and ZNE under $10^6\times$ shots; both limits are crossed from $N=12$ |
| **Near future (early FT)** | Does the code suppress errors at the device's error rate, and what does an EFTQC machine cost? | Stim + PyMatching, Resource Estimator (e3, 10%) | **NO-GO.** $\Lambda\approx1.3$ at the assumed $8\times10^{-3}$; at $10^{-3}$, $\Lambda\approx 10$ and $d=7$, about 100,000 physical qubits, still slower than a laptop | Two-qubit error near $10^{-3}$ so that $\Lambda\gg1$, **and** an instance where the classical time exceeds shots × runtime |
| **Later (full FT)** | FTQC cost, and the scale curve against local search | Resource Estimator (e4, 0.1%), scale curve | **NO-GO.** 27,250 physical qubits and about 41 ms vs under 1 ms; fault-tolerant time exceeds local search at every $N$ up to 100 | A crossover with local search in the scale curve, with solution quality shown at that size (not modeled here for $N>8$) |

<!--key: Why the near future needs more qubits-->
The near-future machine is assumed to
have ten times more physical error ($10^{-3}$ instead of $10^{-4}$). Each T state then needs more
rounds of distillation, so the T factories grow much larger (about 98,000 qubits against 26,000),
even with the looser 10% error budget. Better physical qubits make the machine smaller, not just
more reliable.
<!--/key-->

<!--key: Which application is worth it?-->
Not this one at 8 assets, on any horizon. The value of the
exercise is that the same open-source chain tells you, for your own problem, *which* horizon you
are waiting for and *which number* has to move. For this problem, the first number to watch is the
classical one: until local search stops finding the optimum quickly, no quantum horizon can win.
<!--/key-->
""")
md(r"""
<a id="sec-8-6"></a>


### 8.6 The pipeline in one figure

Eight boxes, one per layer: the tool, where it runs, and the one number this run produced, in
English and Spanish.
""")
code(r"""
TOOLS = {
    "en": ["networkx + PennyLane", "NumPy", "PennyLane + Catalyst (JAX)", "pytket",
           "Mitiq", "Stim + PyMatching", "Microsoft Resource Estimator", "decision rule"],
}
TOOLS["es"] = ["networkx + PennyLane", "NumPy", "PennyLane + Catalyst (JAX)", "pytket",
               "Mitiq", "Stim + PyMatching", "Microsoft Resource Estimator", "regla de decisión"]
num_es = dict(FIG)
num_es[1] = f"{n} qubits · {f['n_zz_terms']} términos"
num_es[2] = f"C* = {C_max:.2f} en {1e3*t_bf:.2f} ms".replace(".", ",")
num_es[3] = f"ratio {r_ideal[P_BEST]:.3f} (p={P_BEST})".replace(".", ",")
num_es[4] = f"{s0['2q']} → {s1['2q']} puertas de 2 qubits en una línea"
num_es[5] = f"ratio {zb['noisy']:.2f} ruido → {zb['zne_ro']:.2f} ZNE (ideal {zb['ideal']:.2f})".replace(".", ",")
num_es[6] = f"Λ = {L8:.2f} con p = 8e-3 (casi umbral); Λ = {L_fit:.1f} con p = 1e-3".replace(".", ",")
num_es[7] = f"d={ms_ft['d']} · {ms_ft['phys']:,} qubits fís. · {ms_ft['factories']} fábricas T".replace(",", ".")
num_es[8] = "NO-GO con 8 activos: gana lo clásico"
RUNS = {"en": ["CPU", "CPU", "CPU+QPU loop", "CPU (GPU opt.)", "QPU shots + CPU", "QPU + decoder", "CPU", "CPU"],
        "es": ["CPU", "CPU", "bucle CPU+QPU", "CPU (GPU opc.)", "disparos QPU + CPU", "QPU + decodificador", "CPU", "CPU"]}
pipeline_figure([(TOOLS["en"][k], FIG[k + 1], RUNS["en"][k]) for k in range(8)], "en", "figures/pipeline.png")
pipeline_figure([(TOOLS["es"][k], num_es[k + 1], RUNS["es"][k]) for k in range(8)], "es", "figures/pipeline_es.png")
for k in range(1, 9):
    print(k, "|", FIG[k], "|", num_es[k])
display(Image("figures/pipeline.png", width=540))
print(f"total notebook wall-clock: {time.perf_counter() - T_START:.0f} s")
print("free disk: %.2f GB" % (shutil.disk_usage("/").free / 1e9))
""")
md(r"""
**Machine-readable verdict.** The cell below writes `verdict.json` next to this notebook from the
values computed above (nothing is typed by hand) and checks it against the repository schema
`schema/verdict.schema.json`. Every case in the repository emits the same format, so the cases
table in the top-level README is generated from these files. Re-run after a hardware or tool change
and commit the new file: the version history becomes a dated record of the verdict.
""")
code(r"""
import datetime, json, os
from importlib.metadata import version as _pkg_version

def _v(pkg):
    try:
        return _pkg_version(pkg)
    except Exception:
        return "not installed"

_vd = lambda ok: "GO" if ok else "NO-GO"
verdict = {
    "case_id": "optimization/asset-split",
    "domain": "optimization",
    "title": "Asset split (weighted MaxCut on a correlation graph) with QAOA",
    "last_tested": datetime.date.today().isoformat(),
    "versions": {k: _v(k) for k in ["numpy", "networkx", "pennylane", "pennylane-catalyst", "jax", "optax",
                                    "pytket", "mitiq", "cirq-core", "stim", "pymatching", "qsharp", "qdk"]},
    "instance": {"description": f"{n} assets, seeded synthetic sector-factor returns, edges with rho > 0.15, "
                                f"QAOA p = {P_BEST}",
                 "size": int(n), "qubits": int(n), "data": "synthetic"},
    "layers": [
        {"id": 1, "name": "Formulation", "phase": "pre-qpu", "tool": "networkx + PennyLane qml.dot",
         "runs_on": "CPU", "metric": "ZZ terms in the cost Hamiltonian", "value": int(f["n_zz_terms"]), "unit": "terms"},
        {"id": 2, "name": "Classical baseline", "phase": "pre-qpu", "tool": "NumPy brute force + local search",
         "runs_on": "CPU", "metric": "local-search approximation ratio", "value": round(float(heur), 4), "unit": "ratio"},
        {"id": 3, "name": "Algorithm (ideal simulation)", "phase": "pre-qpu", "tool": "PennyLane + Catalyst qjit + JAX/optax",
         "runs_on": "CPU+QPU loop", "metric": f"ideal QAOA approximation ratio (p={P_BEST})",
         "value": round(float(r_ideal[P_BEST]), 4), "unit": "ratio"},
        {"id": 4, "name": "Compilation", "phase": "pre-qpu", "tool": "pytket FullPeepholeOptimise + DefaultMappingPass",
         "runs_on": "CPU", "metric": "two-qubit gates after routing on a line", "value": int(s1["2q"]), "unit": "CZ"},
        {"id": 5, "name": "Execution + error mitigation", "phase": "qpu", "tool": "Mitiq ZNE + PennyLane default.mixed",
         "runs_on": "QPU shots + CPU", "metric": "mitigated approximation ratio (ZNE + readout)",
         "value": round(float(zb["zne_ro"]), 4), "unit": "ratio"},
        {"id": 6, "name": "Error correction + decoding", "phase": "qpu", "tool": "Stim + PyMatching",
         "runs_on": "QPU + decoder", "metric": "surface-code Lambda at p = 1e-3", "value": round(float(L_fit), 2),
         "unit": "Lambda"},
        {"id": 7, "name": "Fault-tolerant resource estimate", "phase": "estimation-decision",
         "tool": "Microsoft Resource Estimator (qubit_gate_ns_e4, 0.1% budget)", "runs_on": "CPU",
         "metric": "physical qubits", "value": int(ms_ft["phys"]), "unit": "qubits"},
        {"id": 8, "name": "Decision", "phase": "estimation-decision", "tool": "go / no-go rule", "runs_on": "CPU",
         "metric": "all three checks pass", "value": bool(go), "unit": "boolean"},
    ],
    "horizons": [
        {"horizon": key, "decides_it": decides, "tools": tools, "verdict": _vd(ok), "would_flip_if": flip}
        for key, (h, decides, tools, nums, ok, flip) in zip(["today", "near-future", "later"], horizons)
    ],
    "assumptions": [
        "Everything simulated on a laptop CPU; 'runs_on' describes a hybrid deployment",
        "Noise model stated, not calibrated: depolarizing 3e-4 (1q), 8e-3 on each qubit after a CZ (about 1.6% per CZ), 1.5% readout",
        "ZNE values are exact expectation values (no shot noise)",
        "Stim: uniform circuit-level depolarizing noise at one rate p",
        f"Resource Estimator gets logical counts, not a compiled program; {shots99} shots per solve held fixed for all N",
        "Error budget 0.1% per shot (FTQC) and 10% (EFTQC)",
    ],
    "extrapolated": [
        "Scale curve: brute force measured up to N = 20, extrapolated beyond",
        "Scale curve: pytket routing measured up to N = 48, power-law fit for N = 64 and 100",
        "Scale curve: ZNE overhead is a model from one per-CZ fidelity fitted at N = 8",
        "Scale curve: rotation depth modeled as p (edge colors + 1)",
    ],
    "references": ["arXiv:2402.18412", "arXiv:2511.20947", "arXiv:2609.39922", "arXiv:2103.02202"],
}
with open("verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=2, ensure_ascii=False)
    fh.write("\n")

schema_path = os.path.join("..", "..", "..", "schema", "verdict.schema.json")
with open(schema_path) as fh:
    schema = json.load(fh)
try:
    import jsonschema
    jsonschema.validate(verdict, schema)
    how = "jsonschema"
except ImportError:  # stdlib fallback: required keys only
    for key in schema["required"]:
        assert key in verdict, key
    assert len(verdict["layers"]) == 8 and len(verdict["horizons"]) == 3
    how = "required-key check"
print(f"wrote verdict.json, valid ({how}):",
      ", ".join(f"{x['horizon']} {x['verdict']}" for x in verdict["horizons"]))
""")
md(r"""
<div class="alert alert-block alert-info">
<b>Check your understanding.</b> In the scale curve, brute force at $N=16$ is slower than one
fault-tolerant shot (on this laptop, from $N=12$ or $16$ depending on the run). Is that a quantum advantage?
<details><summary>Show the answer</summary>

No, for three reasons. One shot is not an answer: at $N=8$ we already needed about 65 shots, plus
training. Brute force is not the real competitor: 20-start local search stays in milliseconds up to
$N=100$. And the fault-tolerant machine in the estimate, about 100,000 physical qubits at $N=16$,
does not exist yet. An advantage claim needs all three checks of Section 8.4 to pass on the same
instance.

</details>
</div>
""")
md(r"""
<a id="sec-8-7"></a>

### 8.7 Could a hybrid reach a partial GO?

At $N=8$ local search is already optimal, so QAOA can only tie. From $N=12$ one local search often misses the optimum,
which leaves room to help. Here QAOA ($p = 1, 2$) proposes the **starting split** and local search finishes it.

The controls are random starts and **Goemans-Williamson** starts (GW: a classical relaxation, then a random cut). The
rule was fixed before the run and is in the header of `warm_start.py`: PARTIAL-GO needs QAOA with noise to beat both
controls in at least 8 of 10 instances, at $N=12$ and $N=16$. The run takes about 2 minutes; this cell reads its results.
""")
code(r"""
import json
import warm_start as WS
WARM = json.load(open("warm_start.json"))
print("probability that one start + local search reaches the optimum (mean of 10 instances)")
print(f"{'N':>3} {'random':>8} {'QAOA ideal':>11} {'QAOA noisy':>11} {'GW':>7}   noisy QAOA wins vs random, vs GW")
for d in WARM["summary"]:
    print(f"{d['N']:>3} {d['random']:>8.3f} {d['qaoa_ideal']:>11.3f} {d['qaoa_noisy']:>11.3f} {d['gw']:>7.3f}   {d['vs_random'][1]}/10, {d['vs_gw'][1]}/10")
print("verdict of the hybrid, from the pre-set rule:", WS.verdict(WS.summary(WARM["rows"])))
""")
md(r"""
**Reading the output.** The hybrid stays at NO-GO. QAOA at this depth is about as good as a random start, even without
noise, so better hardware alone would not change it. There is room to improve, but a classical method uses it better.
Not tested: $p > 2$, more than 16 assets, and the time each kind of start takes.

**Two questions, two answers**

| Question | Compared with | Answer today |
|---|---|---|
| **1. Does the quantum component work?** | a random split, its own ideal version | **Yes, in simulation.** At 8 assets the ratio is 0.887 ideal, 0.769 with noise and 0.829 after mitigation; a random split gives 0.683. Not tested on hardware |
| **2. Is it worth using a QPU?** | the best classical alternative | **No (NO-GO).** Local search already reaches 1.000 at 8 assets, and QAOA as a helper of local search does no better than random starts |

Question 1 describes results that were already known; it is not a pre-set test. `verdict.json` answers question 2.
""")
md(r"""
### Chapter 8 summary

- **Table:** every layer's number side by side; the classical baseline is optimal and fastest.
- **Decision rule:** QPU only for sampling in the CPU+QPU loop and for mitigation shots, and only if
  the quality, cost and fault-tolerant time checks pass.
- **This instance:** all three checks fail: **NO-GO, keep it on the CPU.**
- **Scale curve:** NISQ costs explode from $N\approx12$; no crossover with local search up to $N=100$.
- **Hybrid:** QAOA as a start for local search does no better than random starts up to $N=16$: still NO-GO.
- **Per horizon:** NO-GO today (NISQ), NO-GO in the near future (early FT), NO-GO later (full FT)
  for this instance; each row of Section 8.5 names the number that would have to move.
""")

# ---------------------------------------------------------------- closing
md(r"""
<a id="wrap-up"></a>

# Wrap-up

In this tutorial you:

- **Formulated** a two-basket asset split as weighted MaxCut and an Ising Hamiltonian, and checked it
  against brute force.
- Set the **classical baseline first**: the exact optimum in a fraction of a millisecond.
- Trained **QAOA** with Catalyst and optax (ratio 0.887 at $p=2$) and saw that a ratio is an average,
  not a sample.
- **Compiled** it with pytket for a line of qubits: 2.9× more two-qubit gates, verified exact, and
  triangle removal still saving 30%.
- Added **noise** and **mitigated** it with Mitiq ZNE plus readout correction: 0.769 → 0.829, at
  about 16× the shots.
- Ran **error correction** two ways: a repetition code on the circuit itself (fixes X, blind to Z)
  and Stim + PyMatching memory experiments ($\Lambda \approx 1.3$ at 0.8%, about 10 at 0.1%).
- **Estimated** a fault-tolerant run with a documented formula and the Microsoft Resource Estimator:
  27,250 physical qubits, 95% in T factories.
- **Decided**: three checks, all failed, NO-GO for this instance, and a scale curve that shows why.

The broader lesson is the order of operations: **baseline first, then each layer with its own tool,
then the decision**. The QPU is a tool inside that chain, used only where a layer needs quantum
samples and only when the checks say it pays.
""")
md(r"""
<a id="what-to-try-next"></a>

# What to try next

1. **Real data.** Replace the synthetic returns in `qfin.py` with real daily returns for 8–20 assets
   and rerun. Does the classical baseline still reach the optimum instantly?
2. **Deeper QAOA.** Train $p=3$ (Chapter 3) and follow the extra gates through Chapters 4, 5 and 7.
   Does the ratio gain survive routing and noise?
3. **Better hardware.** Halve the two-qubit error in Chapter 5 ($p_2 = 4\times10^{-3}$). How much of
   the gap does ZNE close now, and where does the scale curve's "one expected error" line move?
4. **Other connectivity.** Route onto the degree-3 fragment instead of the line in Chapter 5. How many
   CZ gates and how much ratio do you save?
5. **Other mitigation.** Swap Richardson for a linear or exponential factory in Mitiq. Compare the
   mitigated ratio and the shot overhead.
6. **Other fault-tolerant parameters.** In Chapter 7, try another qubit model in the Resource
   Estimator (for example a Majorana-based one) and compare the factory share.
7. **Your own problem.** Replace the asset split with your own optimization problem and apply the
   three checks of Section 8.4 before booking any QPU time.
""")
md(r"""
<a id="references"></a>

# References

**Problem and algorithm**

- Farhi, Goldstone and Gutmann, "A Quantum Approximate Optimization Algorithm" (2014). [arXiv:1411.4028](https://arxiv.org/abs/1411.4028)
- Wilkie, Gaidai, Ostrowski and Herrman, triangle removal in the QAOA phase operator. [arXiv:2402.18412](https://arxiv.org/abs/2402.18412)
- Random edge removal in QAOA (control for triangle removal). [arXiv:2205.00118](https://arxiv.org/abs/2205.00118)
- Goemans and Williamson, "Improved approximation algorithms for maximum cut and satisfiability problems using semidefinite programming," *J. ACM* 42, 1115 (1995). [DOI](https://doi.org/10.1145/227683.227684)

**Error mitigation**

- Temme, Bravyi and Gambetta, "Error mitigation for short-depth quantum circuits," *Phys. Rev. Lett.* 119, 180509 (2017). [arXiv:1612.02058](https://arxiv.org/abs/1612.02058)
- Giurgica-Tiron, Hindy, LaRose, Mari and Zeng, "Digital zero noise extrapolation for quantum error mitigation," IEEE QCE 2020. [arXiv:2005.10921](https://arxiv.org/abs/2005.10921)

**Error correction and fault tolerance**

- Fowler, Mariantoni, Martinis and Cleland, "Surface codes: Towards practical large-scale quantum computation," *Phys. Rev. A* 86, 032324 (2012). [arXiv:1208.0928](https://arxiv.org/abs/1208.0928)
- Litinski, "A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery," *Quantum* 3, 128 (2019). [Link](https://quantum-journal.org/papers/q-2019-03-05-128/)
- Litinski, "Magic State Distillation: Not as Costly as You Think," *Quantum* 3, 205 (2019). [Link](https://quantum-journal.org/papers/q-2019-12-02-205/)
- Ross and Selinger, "Optimal ancilla-free Clifford+T approximation of z-rotations," *Quantum Inf. Comput.* 16, 901 (2016). [arXiv:1403.2975](https://arxiv.org/abs/1403.2975)
- Katabarwa, Gratsea, Caesura and Johnson, "Early Fault-Tolerant Quantum Computing," *PRX Quantum* 5, 020101 (2024). [arXiv:2311.14814](https://arxiv.org/abs/2311.14814)
- Beverland et al., "Assessing requirements to scale to practical quantum advantage" (2022), the model behind the Microsoft Resource Estimator. [arXiv:2211.07629](https://arxiv.org/abs/2211.07629)

**Tools**

- PennyLane: Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations" (2018). [arXiv:1811.04968](https://arxiv.org/abs/1811.04968)
- Catalyst: Ittah et al., "Catalyst: a Python JIT compiler for auto-differentiable hybrid quantum programs," *J. Open Source Softw.* 9(99), 6720 (2024). [DOI](https://doi.org/10.21105/joss.06720)
- JAX: Bradbury et al., "JAX: composable transformations of Python+NumPy programs" (2018). [GitHub](https://github.com/jax-ml/jax); Optax: DeepMind, "The DeepMind JAX Ecosystem" (2020). [GitHub](https://github.com/google-deepmind/optax)
- pytket: Sivarajah et al., "t|ket⟩: a retargetable compiler for NISQ devices," *Quantum Sci. Technol.* 6, 014003 (2021). [arXiv:2003.10611](https://arxiv.org/abs/2003.10611)
- Mitiq: LaRose et al., "Mitiq: A software package for error mitigation on noisy quantum computers," *Quantum* 6, 774 (2022). [arXiv:2009.04417](https://arxiv.org/abs/2009.04417)
- Stim: Gidney, "Stim: a fast stabilizer circuit simulator," *Quantum* 5, 497 (2021). [arXiv:2103.02202](https://arxiv.org/abs/2103.02202)
- PyMatching: Higgott and Gidney, "Sparse Blossom: correcting a million errors per core second with minimum-weight matching," *Quantum* 9, 1600 (2025). [arXiv:2303.15933](https://arxiv.org/abs/2303.15933)
- Microsoft Resource Estimator documentation (Azure Quantum Development Kit). [Docs](https://learn.microsoft.com/azure/quantum/intro-to-resource-estimation)

<a id="related-work"></a>

## Related work

We did not find an open tutorial that takes one application through compilation, error mitigation,
error-correction simulation and fault-tolerant resource estimation with free tools from several
communities, and ends in an explicit go/no-go decision. The closest work, by what it covers:

- **Pairwise tool tutorials.** Mitiq combined with Stim (ZNE on logical randomized benchmarking,
  Unitary Fund, 2023); pytket used inside other SDKs (Quantinuum documentation); Mitiq on cloud
  devices. *This demo:* the same tools, chained on one application, each feeding the next layer.
- **Multi-SDK infrastructure.** The qBraid transpiler [arXiv:2406.06836](https://arxiv.org/abs/2406.06836);
  the QED-C application-oriented benchmarks [arXiv:2402.08985](https://arxiv.org/abs/2402.08985),
  which measure performance, not decisions; Quantum Executor [arXiv:2507.07597](https://arxiv.org/abs/2507.07597).
  *This demo:* a method for deciding, not a platform for running.
- **Resource estimation inside the application workflow.** "Utilizing Resource Estimation for the
  Development of Quantum Computing Applications" (IEEE QCE 2024) [arXiv:2402.12434](https://arxiv.org/abs/2402.12434);
  AutoQuREO [arXiv:2608.12936](https://arxiv.org/abs/2608.12936). *This demo:* adds the classical
  baseline, NISQ mitigation and a QEC simulation before the estimate, and a scale curve after it.
- **Fault-tolerant cost of QAOA.** Shallow QAOA with cultivation vs distillation at $p=10^{-3}$
  [arXiv:2609.39922](https://arxiv.org/abs/2609.39922); an early-fault-tolerant compilation pipeline
  with a 5-qubit QAOA break-even at 2,517 physical qubits and $d=11$ [arXiv:2511.20947](https://arxiv.org/abs/2511.20947);
  a QAOA plus amplitude-amplification threshold [arXiv:2504.01897](https://arxiv.org/abs/2504.01897).
  *This demo:* a small, reproducible estimate tied to a trained circuit; compared in Section 7.5.
- **End-to-end fault-tolerant estimate for portfolio optimization.** Quantum interior point methods
  [arXiv:2211.12489](https://arxiv.org/abs/2211.12489). *This demo:* QAOA on a two-basket split, and
  every layer before fault tolerance.
- **Readiness and decision frameworks.** Application readiness levels for quantum utility
  [arXiv:2303.02138](https://arxiv.org/abs/2303.02138); a three-lens view of revenue versus advantage
  [arXiv:2612.16533](https://arxiv.org/abs/2612.16533); a pre-specified benchmark with a fixed decision
  rule [arXiv:2612.08813](https://arxiv.org/abs/2612.08813). *This demo:* computes such a rule from the
  numbers of one run, layer by layer.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "pipeline.ipynb")
print("wrote pipeline.ipynb with", len(C), "cells")

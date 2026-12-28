"""Generate pipeline.ipynb (run: python build_pipeline.py). It erases the outputs: run run_pipeline.py afterwards."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# One Application, Eight Layers: a Magnet After a Field Is Switched On

**Open-source tools to decide which quantum application is worth it, today and in the near future.**

Repository: [quantum-application-lifecycle](https://github.com/MaldoAlberto/quantum-application-lifecycle), case `cases/materials/spin-dynamics`.

This is the third case and the first one outside finance. The question:

> **How does the magnetization of a 2D magnet change after a field is switched on, and is a QPU worth using to compute it?**

A magnet can be modelled as many small spins that influence their neighbours. When a sideways field appears, the spins
start to move together. Following that motion exactly gets twice as expensive with every extra spin. That is why this
family of problems is a natural candidate for quantum computers.

**The rule was fixed before the runs.** A quantum result counts only if its error is at most 0.03 **and** it is faster than
the fastest classical method, in at least 8 of 9 instances, on both lattices (16 and 20 spins).

**What is new here and what is not.** Quantum hardware has already been compared with neutron-scattering data of a real magnetic
material (arXiv:2603.15608), and large classical methods have been compared on this model (arXiv:2511.19340). This case
does not repeat those works. It measures *what is missing for a GO*.

**Limits.** This is a model magnet, not a specific compound. Everything quantum is simulated or estimated; nothing ran on hardware.
""")
code(r"""
import importlib.util, os, subprocess, sys

REPO = "https://github.com/MaldoAlberto/quantum-application-lifecycle"
CASE_DIR = "cases/materials/spin-dynamics"
if not os.path.exists("spins.py"):
    if not os.path.isdir("quantum-application-lifecycle"):
        subprocess.check_call(["git", "clone", "-q", "--depth", "1", REPO])
    os.chdir(os.path.join("quantum-application-lifecycle", CASE_DIR))
packages = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "pytket": "pytket==2.18.6", "stim": "stim==1.16.0",
            "pymatching": "pymatching==2.4.0", "qdk": "qdk==1.35.0"}
missing = [pkg for module, pkg in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("installed now:", missing or "nothing")
""")
code(r"""
import datetime, json
from importlib.metadata import version
import numpy as np
from IPython.display import Image, display
import experiment as ex
import pipeline as pl
import spins as sp

RES = json.load(open("results.json"))          # the 15-minute experiment, stored by experiment.py
ROWS, SWEEP, FRONT = RES["rows"], RES["sweep"], RES["frontier"]
err = lambda o, key="zne": abs(o[key] - o["ref"])
SUM = {s["N"]: s for s in ex.summary(ROWS)}
assert list(SUM.values()) == RES["summary"]
print(len(ROWS), "instances,", len(SWEEP), "sweep points,", len(FRONT), "large-lattice runs")
""")

md(r"""
## 1. Formulation

*Question to keep in mind: which measurable quantity would change someone's decision?*

Energy of the model, with $J = 1$ on an open square lattice:

$$H = -\sum_{\langle i,j\rangle} Z_i Z_j \;-\; h \sum_i X_i$$

All spins start up. At time zero the field $h$ is switched on. The output is one number per time: the mean magnetization
$\frac{1}{N}\sum_i \langle Z_i\rangle$. One spin is one qubit, and one neighbour pair is one two-qubit interaction, so no encoding is lost.
""")
code(r"""
N, E = sp.lattice(4, 4)
print(f"4x4 lattice: {N} spins, {len(E)} neighbour pairs; 4x5 lattice: 20 spins, {len(sp.lattice(4, 5)[1])} pairs")
print("fields:", ex.FIELDS, " times:", ex.TIMES, " tolerance:", ex.TOL)
""")

md(r"""
## 2. Classical baseline

*Question to keep in mind: is the control the strongest one, or the easiest one to beat?*

Three classical methods that fail for different reasons:

| Method | Idea | Weak point |
|---|---|---|
| State vector | Keep every amplitude | Memory doubles with each spin |
| Matrix product state | Keep only the strongest correlations | 2D lattices and long times |
| Sparse Pauli dynamics | Follow the observable, drop small terms | The number of terms grows with time |

For each instance the control is the fastest setting that stays within the tolerance.
""")
code(r"""
h, t, r = 2.0, 1.0, 7
M = sp.mz_diag(N)
exact = sp.mag(sp.sv(N, E, h, t, 60), M)
for name, f in [("state vector", lambda: sp.mag(sp.sv(N, E, h, t, r), M)), ("matrix product state, chi = 32", lambda: sp.mps(4, 4, h, t, r, 32)),
                ("sparse Pauli dynamics, cut 1e-3", lambda: sp.spd(N, E, h, t, r, 1e-3)[0])]:
    v, s = ex.timed(f)
    print(f"{name:34s} {v:+.4f}  error {abs(v - exact):.4f}  {s:.3f} s")
CL_MED = float(np.median([o["classical_s"] for o in ROWS if o["N"] == 20]))
print(f"stored runs, 20 spins: median of the fastest classical method {CL_MED:.3f} s, slowest {max(o['classical_s'] for o in ROWS):.2f} s")
""")

md(r"""
## 3. Algorithm

*Question to keep in mind: does the algorithm fail, or does the machine fail?*

The circuit alternates two layers: the field on every spin, and the interaction on every neighbour pair (second-order Trotter).
More steps mean less algorithm error and more gates. We use the fewest steps that keep the noise-free error within half of the tolerance.
""")
code(r"""
IDEAL = max(err(o, "ideal") for o in ROWS)
print("noise-free error, worst of 18 instances:", round(IDEAL, 4))
print("steps used:", sorted({o["r"] for o in ROWS}))
""")

md(r"""
## 4. Compilation

*Question to keep in mind: does the problem fit the shape of the machine?*

On a grid of qubits every interaction joins two neighbours, so no SWAP gates are needed. Each interaction costs 2 CZ gates.
""")
code(r"""
circ, edges = pl.trotter_circuit(4, 5, 3.04, 1.0, 10)
st = pl.tk_stats(pl.tk_compile(circ))
assert st["2q"] == 2 * len(edges) * 9 == next(o["cz"] for o in ROWS if (o["N"], o["h"], o["t"]) == (20, 3.04, 1.0))
CZ = sorted(o["cz"] for o in ROWS)
print("compiled 4x5 circuit:", st)
print(f"CZ in the 18 instances: {CZ[0]} to {CZ[-1]}")
print(f"layers: {st['depth']} compiled here (virtual Rz included), {ex.STEP_LAYERS * 10} assumed in the time estimate, which favors the QPU")
""")

md(r"""
## 5. Noise and mitigation

*Question to keep in mind: would you trust this number if you did not know the exact answer?*

Noise model (stated, not calibrated): 0.8% error on each qubit after each CZ, with readout error assumed corrected.
Zero-noise extrapolation runs the circuit at 1x and 3x noise, 10,000 shots each.
""")
code(r"""
stored = next(o for o in ROWS if (o["N"], o["h"], o["t"]) == (16, 3.04, 0.5))
print("noisy value computed now, without shot noise:", round(sp.spd(N, E, 3.04, 0.5, stored["r"], 3e-4, damp=ex.damping(ex.P2))[0], 4), "| stored:", round(stored["noisy"], 4))
print("spins  raw within  mitigated within  faster  both")
for n, s in SUM.items():
    print(f"{n:5d}  {s['raw_within']} of 9      {s['within']} of 9            {s['faster']} of 9  {s['both']} of 9")
curve = [o for o in ROWS if o["N"] == 16 and o["h"] == 3.04]
start = dict(t=0, ref=1, noisy=1, zne=1)
D_ = sp.zz_diag(N, E)
exact = [(0, 1.0)] + [(float(x), sp.mag(sp.sv(N, E, 3.04, x, max(int(60 * x), 6), D_), M)) for x in np.linspace(0.05, 1.5, 30)]
pl.dynamics_figure(exact, [start] + curve, "figures/dynamics.png")
display(Image("figures/dynamics.png", width=680))
""")
md(r"""
### What if the hardware improves?

This sweep is exploratory: it does not change the verdict. It repeats the 20-spin instances with half and a quarter of the error.
""")
code(r"""
SW = {}
for p in sorted({o["p"] for o in SWEEP}, reverse=True):
    q = [o for o in SWEEP if o["p"] == p]
    fast = {(o["h"], o["t"]): o["classical_s"] for o in ROWS if o["N"] == 20}
    ok = [err(o) <= ex.TOL for o in q]
    both = sum(a and o["qpu_s"] < fast[o["h"], o["t"]] for a, o in zip(ok, q))
    SW[p] = dict(within=sum(ok), both=both, sim_error=max(o["sim_error"] for o in q))
    print(f"error {p:.1%} per qubit: {sum(ok)} of 9 within the tolerance, {both} of 9 also faster (simulation uncertainty up to {SW[p]['sim_error']:.3f})")
pl.results_figure(ROWS, SWEEP, ex.TOL, "figures/results.png")
display(Image("figures/results.png", width=900))
""")
md(r"""
Halving the error helps a lot. But accuracy alone does not give a GO: at 20 spins a laptop is still faster in almost every instance.
At 0.2% the uncertainty of our own noisy simulation is larger than the tolerance, so read that bar with care.

### What do current devices report?

Our 0.8% is pessimistic. A published median for a square-lattice device is a CZ error of 0.203% (arXiv:2611.14114), which is
about 0.13% on each qubit. This check was added after the verdict and does not change it. It has gate errors only.
""")
code(r"""
CUR = {}
for n in SUM:
    q = [o for o in RES["current"] if o["N"] == n]
    fast = {(o["h"], o["t"]): o["classical_s"] for o in ROWS if o["N"] == n}
    ok = [err(o) <= ex.TOL for o in q]
    CUR[n] = dict(within=sum(ok), both=sum(a and o["qpu_s"] < fast[o["h"], o["t"]] for a, o in zip(ok, q)))
    print(f"{n} spins: {CUR[n]['within']} of 9 within the tolerance, {CUR[n]['both']} of 9 also faster (simulation uncertainty up to {max(o['sim_error'] for o in q):.3f})")
""")
md(r"""
With that error, accuracy is no longer what fails. **What stays is the size of the problem:** at 16 and 20 spins a laptop is faster.
""")

md(r"""
## 6. Error correction

*Question to keep in mind: what do we pay to remove the noise instead of mitigating it?*

A surface code protects one logical qubit with many physical ones. Lambda says how much the logical error drops each time the code distance grows by 2.
""")
code(r"""
mem = [pl.stim_memory(d, 1e-3, 1_000_000) for d in (3, 5, 7)]
A, LAM = pl.fit_lambda([m["d"] for m in mem], [m["per_round"] for m in mem])
print("failures:", [m["fails"] for m in mem], f"| Lambda = {LAM:.1f} at a physical error of 0.1%")
""")

md(r"""
## 7. Fault-tolerant estimate

*Question to keep in mind: if the machine were perfect, would the answer arrive in time?*
""")
code(r"""
FT = {}
for name, qubit, budget in [("near-future", "qubit_gate_ns_e3", 0.1), ("later", "qubit_gate_ns_e4", 1e-3)]:
    runs = []
    for o in ROWS:
        k = pl.logical_counts(o["N"], len(sp.lattice(4, o["ny"])[1]), o["r"])
        e = pl.ms_estimate(k["n_qubits"], k["rotations"], k["rot_depth"], k["measurements"], qubit=qubit, budget=budget)
        runs.append((e["phys"], ex.SHOTS * e["runtime_s"], o["classical_s"]))
    FT[name] = dict(phys=max(x[0] for x in runs), t_min=min(x[1] for x in runs), t_max=max(x[1] for x in runs), faster=sum(x[1] < x[2] for x in runs))
    f = FT[name]
    print(f"{name:12s} up to {f['phys']:,} physical qubits, {f['t_min']:.1f} to {f['t_max']:.1f} s for {ex.SHOTS:,} shots, faster than classical in {f['faster']} of 18")
""")

md(r"""
### Where could a QPU become useful?

The state vector stops at a few tens of spins. Beyond that size the approximate methods have to agree with each other to be trusted.
Here we run them on 36 and 64 spins, on a laptop, with fixed limits.
""")
code(r"""
GAP = {}
print("spins  field  time   CZ    sparse Pauli   matrix product   difference")
for L in (6, 8):
    for h_, t_ in ((3.04, 0.5), (3.04, 1.0), (2.0, 1.0), (1.0, 1.5)):
        q = [f for f in FRONT if (f["L"], f["h"], f["t"]) == (L, h_, t_)]
        best = {m: [f["value"] for f in q if f["method"] == m and f["value"] is not None][-1] for m in ("spd", "mps")}
        GAP[L * L, h_, t_] = abs(best["spd"] - best["mps"])
        print(f"{L * L:5d}  {h_:5.2f}  {t_:.1f}  {q[0]['cz']:5d}  {best['spd']:+.3f}         {best['mps']:+.3f}           {GAP[L * L, h_, t_]:.3f}")
APART = sum(g > ex.TOL for (n, *_), g in GAP.items() if n == 64)
print(f"64 spins: the two methods differ by more than {ex.TOL} in {APART} of 4 instances")
""")
md(r"""
A difference larger than the tolerance means that at least one method has not converged **with our limits**. It does not mean that
the problem is out of reach: stronger classical methods and larger computers exist (see arXiv:2511.19340). Agreement is also not a proof.
""")

md(r"""
## 8. Decision

*Question to keep in mind: which single result would change your mind?*
""")
code(r"""
SHOT = 3 * 0.5 / ex.SHOTS ** 0.5                # three standard errors of shot noise
def ft_accuracy(budget):                        # a failed run can shift the mean by up to about its probability
    n = {N_: sum(err(o, "ideal") + SHOT + budget <= ex.TOL for o in ROWS if o["N"] == N_) for N_ in SUM}
    print(f"failure budget {budget:.1%}: instances within the tolerance {n}")
    return all(v >= ex.NEEDED for v in n.values())
BUDGET = {"near-future": 0.1, "later": 1e-3}
CHECKS = {"today": dict(accuracy=all(s["within"] >= ex.NEEDED for s in SUM.values()), speed=all(s["faster"] >= ex.NEEDED for s in SUM.values()), hard_to_simulate=False)}
for k in ("near-future", "later"):
    CHECKS[k] = dict(accuracy=ft_accuracy(BUDGET[k]), speed=bool(FT[k]["faster"] >= 2 * ex.NEEDED), hard_to_simulate=False)
def decide(c, both):
    if not (c["accuracy"] and c["speed"] and both):
        return "NO-GO"
    return "GO" if c["hard_to_simulate"] else "PARTIAL-GO"
H = {k: decide(c, all(s["passes"] for s in SUM.values()) if k == "today" else True) for k, c in CHECKS.items()}
for k in H:
    print(f"{k:12s} {H[k]:7s}", CHECKS[k])
""")
md(r"""
**The verdict is NO-GO on the three horizons, but the reason is new.** In the finance cases, removing the noise was not enough.
Here the algorithm works: without noise it meets the tolerance in all the instances. What is missing is:

1. **A larger problem.** At 16 and 20 spins a laptop is faster. The QPU needs a size where classical methods are slow or unreliable.
2. **Low noise, shown on hardware.** With our assumed error the answer misses the tolerance; with the gate error that a current device
   reports it would meet it, in simulation.
3. **Both at the same time.** A larger lattice needs more gates, so it needs even less noise.

The two later horizons use a strict sum: algorithm error, plus three standard errors of shot noise, plus the failure budget.
With 10,000 shots that sum does not fit the tolerance in enough instances. More shots or more steps would fix it, but they
add time, and time already fails. These two checks were written after the first results; the rule for today was fixed before.

They are judged on the same small lattices. They say that error correction does not pay at this size;
they say nothing about larger ones.
""")
code(r"""
layer = lambda i, name, phase, tool, on, metric, value, unit: dict(id=i, name=name, phase=phase, tool=tool, runs_on=on, metric=metric, value=value, unit=unit)
within20 = SUM[20]["within"]
verdict = {
    "case_id": "materials/spin-dynamics", "domain": "materials",
    "title": "Magnetization of a 2D Ising magnet after a transverse field is switched on",
    "last_tested": datetime.date.today().isoformat(),
    "versions": {k: version(k) for k in ("numpy", "scipy", "pytket", "stim", "pymatching", "qdk")},
    "instance": {"description": "Open 4x4 and 4x5 lattices, fields 1, 2 and 3.04, times 0.5, 1.0 and 1.5 (18 instances); model magnet, not a specific compound",
                 "size": 20, "qubits": 20, "data": "synthetic"},
    "layers": [
        layer(1, "Formulation", "pre-qpu", "NumPy", "CPU", "neighbour pairs, 4x5 lattice", len(sp.lattice(4, 5)[1]), "pairs"),
        layer(2, "Classical baseline", "pre-qpu", "state vector, matrix product state, sparse Pauli dynamics", "CPU", "median time of the fastest method within the tolerance, 20 spins", round(CL_MED, 4), "seconds"),
        layer(3, "Algorithm (ideal simulation)", "pre-qpu", "second-order Trotter, state vector", "CPU", "noise-free error, worst of 18 instances", round(IDEAL, 4), "magnetization"),
        layer(4, "Compilation", "pre-qpu", "pytket", "CPU", "CZ, largest circuit", CZ[-1], "CZ"),
        layer(5, "Execution + error mitigation", "qpu", "sparse Pauli noise model + zero-noise extrapolation", "QPU shots + CPU", "instances within the tolerance after mitigation, 20 spins", within20, "of 9"),
        layer(6, "Error correction + decoding", "qpu", "Stim + PyMatching", "QPU + decoder", "surface-code Lambda at p = 1e-3", round(LAM, 2), "Lambda"),
        layer(7, "Fault-tolerant resource estimate", "estimation-decision", "Microsoft Resource Estimator (qubit_gate_ns_e4, 0.1% budget)", "CPU", "shortest time of the 18 instances", round(FT["later"]["t_min"], 2), "seconds"),
        layer(8, "Decision", "estimation-decision", "go / no-go rule", "CPU", "all checks pass on any horizon", "GO" in H.values(), "boolean"),
    ],
    "horizons": [dict(horizon=k, decides_it="accuracy and speed in at least 8 of 9 instances per lattice, then hardness for classical methods", tools=tools, verdict=H[k], checks=CHECKS[k],
                      would_flip_if=flip) for k, tools, flip in [
        ("today", "spins.py, experiment.py, pytket", f"at least 8 of 9 instances per lattice are within {ex.TOL} and faster than classical at the same time (now {SUM[16]['both']} and {SUM[20]['both']}); a full GO also needs a size that classical methods cannot do"),
        ("near-future", "Stim, Resource Estimator (e3, 10%)", f"the 10% failure budget drops well below the tolerance, and the runs take less time than classical methods (now {FT['near-future']['t_min']:.1f} s or more, against {max(o['classical_s'] for o in ROWS):.2f} s or less), at a size that classical methods cannot do"),
        ("later", "Resource Estimator (e4, 0.1%)", f"more shots or steps bring the total error within the tolerance, and the runs take less time than classical methods (now {FT['later']['t_min']:.1f} s or more, against {max(o['classical_s'] for o in ROWS):.2f} s or less), at a size that classical methods cannot do")]],
    "assumptions": [
        "Noise model stated, not calibrated, and pessimistic for the best current devices: depolarizing 8e-3 on each qubit after each CZ; readout error assumed corrected at no cost; no idle or coherent errors",
        "Noisy values come from sparse Pauli dynamics with truncation; the two finest cuts differ by up to " + f"{max(o['sim_error'] for o in ROWS):.3f}",
        "The number of steps and the classical settings are chosen with the exact reference; a real user does not have it",
        f"QPU time = shots x ({ex.STEP_LAYERS} layers x 60 ns per step + 2 us) at 1x and 3x noise; one copy of the circuit, no queue",
        "Classical times measured on one laptop with Python code; optimized code would be faster",
        "Fault-tolerant horizons add the noise-free error, three standard errors of shot noise and the failure budget, on the same small lattices"],
    "extrapolated": [
        "Error sweep (0.4% and 0.2%) is exploratory; at 0.2% the simulation uncertainty is larger than the tolerance",
        f"With the CZ error that a current square-lattice device reports (0.203%, arXiv:2611.14114), {CUR[16]['within']} and {CUR[20]['within']} of 9 instances meet the tolerance and {CUR[16]['both']} and {CUR[20]['both']} are also faster; gate errors only, added after the verdict",
        "Lattices of 36 and 64 spins have no exact reference; only the agreement between two approximate methods is reported"],
    "references": ["arXiv:2603.15608", "arXiv:2511.19340", "arXiv:2409.03097"],
}
schema = json.load(open(os.path.join("..", "..", "..", "schema", "verdict.schema.json")))
try:
    import jsonschema
    jsonschema.validate(verdict, schema)
except ImportError:
    assert all(k in verdict for k in schema["required"])
json.dump(verdict, open("verdict.json", "w"), indent=2)
pl.pipeline_figure([
    ("NumPy", f"4x4 and 4x5 lattices, 18 instances", "CPU"),
    ("State vector, MPS, sparse Pauli", f"median {CL_MED:.3f} s at 20 spins", "CPU"),
    ("Second-order Trotter", f"noise-free error {IDEAL:.3f} or less (tolerance {ex.TOL})", "CPU"),
    ("pytket", f"{CZ[0]} to {CZ[-1]} CZ, no SWAP gates", "CPU"),
    ("Noise model + extrapolation", f"{SUM[16]['within']} of 9 and {within20} of 9 instances within the tolerance", "QPU + CPU"),
    ("Stim + PyMatching", f"Lambda {LAM:.1f} at 0.1% error", "QPU + decoder"),
    ("Microsoft Resource Estimator", f"{FT['later']['t_min']:.0f} to {FT['later']['t_max']:.0f} s per instance", "CPU"),
    ("Go / no-go rule", "NO-GO today: a laptop is faster at this size" if H["today"] == "NO-GO" else H["today"], "CPU")], "en", "figures/pipeline.png")
display(Image("figures/pipeline.png", width=560))
print("wrote verdict.json:", H)
""")

md(r"""
## Question this demo

There is no answer key here. An AI assistant can help with the general part: concepts, options, known risks. **The concrete part is yours.**

| Open question | An AI can help with (general) | Only you can say (concrete) |
|---|---|---|
| Which property of the material matters? | What is usually measured and why | Which decision depends on it, and who takes it |
| Is this model close enough to your material? | Typical simplifications and when they fail | What you know about your sample that the model ignores |
| How much error is acceptable? | How others choose a tolerance | The error that would lead you to a wrong decision |
| Which classical method must be beaten? | Known methods and their weak points | What your team already runs and trusts |
| How would you check an answer nobody can compute? | Common kinds of validation | The experiment or limit case you would accept as evidence |
| When would you stop? | Examples of stopping rules | The result that would make *you* say no |

**Be critical of us too.** Is our tolerance reasonable? Did we choose an easy or a hard moment in time? Which classical method is missing?
Is the noise model kind or unkind to the QPU? If you find something, [open a review](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=challenge-a-result.yml).

## References

- Quantum simulation compared with neutron-scattering data of a magnetic material: arXiv:2603.15608
- Large-scale classical methods on the 2D transverse-field Ising model: arXiv:2511.19340
- Sparse Pauli dynamics in two and three dimensions: arXiv:2409.03097
""")

nb = nbf.v4.new_notebook(cells=C)
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "pipeline.ipynb")
print("wrote pipeline.ipynb,", len(C), "cells")

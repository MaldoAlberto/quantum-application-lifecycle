"""Where the resources of the selected variant go, as shares of each total.

Counted from the compiled circuit: gates, layers. Estimated from the stated model: QPU time, error, physical
qubits. Measured on this CPU: XGBoost and SVM time. Shares of different totals must not be added together.
"""
import time
from collections import Counter

import numpy as np

import pipeline as pl
import variants as VR


def shares(d):
    t = float(sum(d.values()))
    return {k: (v, 100 * v / t) for k, v in d.items()}


def compiled(v, x):
    return pl.tk_compile(VR.circuit(x, None, v["k"], v["reps"], v["pairs"]), pl.line_map(v["k"])).circuit


def gates(v, x):
    name = lambda c: str(c.op.type).split(".")[-1]
    return (shares(Counter(name(c) for c in VR.circuit(x, None, v["k"], v["reps"], v["pairs"]))),
            shares(Counter(name(c) for c in compiled(v, x))))


def qpu_time(v):
    """Seconds per transaction: circuits x shots x (layers + readout and reset)."""
    n = v["circuits_per_tx"] * v["shots"]
    return shares({"gate layers": n * v["depth"] * pl.LAYER_NS * 1e-9, "readout and reset": n * pl.READ_RESET_US * 1e-6})


def error(v, X):
    """Mean squared error of the measured <X>, <Y>, <Z> when only one noise source is on (X already scaled)."""
    k, reps, pairs = v["k"], v["reps"], v["pairs"]
    f = lambda **a: VR.bloch(VR.density(X, k, reps, pairs, **a), k)
    na, ideal = VR.noise_args(k, reps, pairs, X[0]), f()
    mse = lambda e: float(np.mean((e - ideal) ** 2))
    # p2 = 0 switches all gate noise off in density(), so a tiny value isolates the one-qubit part
    return shares({"CZ gates": mse(f(**{**na, "p1": 0.0})), "one-qubit gates": mse(f(**{**na, "p2": 1e-12})),
                   "readout": mse((1 - 2 * VR.RO) * ideal), "finite shots": float(np.mean((1 - ideal ** 2) / v["shots"]))})


def physical_qubits(v, qubit, budget):
    """Fault-tolerant estimate: qubits for the algorithm and for the T-state factories."""
    from qdk.estimator import LogicalCounts
    k, n_zz = v["k"], len(VR.pairs_of(v["k"], v["pairs"]))
    r = LogicalCounts({"numQubits": k, "tCount": 0, "rotationCount": v["reps"] * (k + n_zz), "cczCount": 0,
                       "rotationDepth": v["reps"] * 3, "measurementCount": k}
                      ).estimate(params={"qubitParams": {"name": qubit}, "errorBudget": budget})
    b = r["physicalCounts"]["breakdown"]
    return shares({"algorithm": b["physicalQubitsForAlgorithm"], "T-state factories": b["physicalQubitsForTfactories"]})


def hybrid_time(v, t_xgb, share, X, y):
    """Mean seconds per incoming transaction; the second stage sees only `share` of them."""
    from sklearn.svm import SVC
    F = VR.bloch(VR.density(X, v["k"], v["reps"], v["pairs"]), v["k"])
    m, t = SVC(class_weight="balanced").fit(F, y), []
    for i in range(200):
        a = time.perf_counter(); m.decision_function(F[i:i + 1]); t.append(time.perf_counter() - a)
    return shares({"XGBoost on every transaction (CPU, measured)": t_xgb, "quantum circuits (QPU, estimated)": share * v["t_tx"],
                   "SVM on the measured values (CPU, measured)": share * float(np.median(t))})


def svm_batch_time(v, X, y, n):
    """Seconds to score n transactions with the RBF-SVM, given the measured values."""
    from sklearn.svm import SVC
    F = VR.bloch(VR.density(X, v["k"], v["reps"], v["pairs"]), v["k"])
    m, B, t = SVC(class_weight="balanced").fit(F, y), np.resize(F, (n, F.shape[1])), []
    for _ in range(9):
        a = time.perf_counter(); m.decision_function(B); t.append(time.perf_counter() - a)
    return float(np.median(t))


def processors_figure(step, flows, path):
    """Left: time of the quantum step on each processor (log scale). Right: share of compute time per workflow."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color, ink, soft = {"CPU": "#257de0", "GPU": "#f47230", "QPU": "#00b894"}, "#191919", "#666666"
    label = lambda s: f"{s * 1e3:.1f} ms" if s < 1 else f"{s:.0f} s"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9), facecolor="white", gridspec_kw={"wspace": 0.42})
    names = list(step)
    for i, p in enumerate(names):
        a.plot(step[p], i, "o", ms=11, color=color[p])
        a.annotate(label(step[p]) + (" (estimated)" if p == "QPU" else " (simulation, measured)"), (step[p], i), xytext=(0, 11),
                   textcoords="offset points", ha="right" if p == "QPU" else "left", color=ink, fontsize=10)
    a.set_xscale("log"); a.set_xlim(5e-4, 60); a.set_ylim(2.5, -0.6)
    a.set_yticks(range(3), names, fontsize=11, color=ink)
    a.set_xlabel("seconds for the batch, log scale", color=soft)
    a.set_title("Time of the quantum step", loc="left", color=ink, fontsize=12, pad=26)
    a.grid(axis="x", color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
    for i, (n, d) in enumerate(flows.items()):
        total, left = sum(v for v, _ in d.values()), 0.0
        for p, (_, s) in d.items():
            if s > 0:
                b.barh(i, s, left=left, height=0.46, color=color[p], edgecolor="white", lw=2)
                left += s
        parts = ", ".join(f"{p} {s:.1f}%" for p, (_, s) in d.items() if s > 0)
        b.text(0, i - 0.31, f"{parts}   (total {label(total)})", color=ink, fontsize=10, va="bottom")
    b.set_ylim(2.5, -0.75); b.set_xlim(0, 100)
    b.set_yticks(range(3), [n.replace("quantum step ", "quantum step\n") for n in flows], fontsize=10.5, color=ink)
    b.set_xlabel("% of compute time of the whole workflow", color=soft)
    b.set_title("Share of each processor", loc="left", color=ink, fontsize=12, pad=26)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in color.values()], labels=list(color), ncol=3, frameon=False,
             loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=10)
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(length=0, labelcolor=soft); ax.tick_params(axis="y", labelcolor=ink)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def crossover(rows, ks_max=40):
    """Simulation (measured rows) against a QPU (estimated) for the all-pairs circuit, and where the times cross.
    Beyond the largest measured size, simulation grows as k 2^k and the QPU time as a power of k."""
    out = []
    for r in rows:
        k, d = r["k"], dict(k=r["k"], cpu_s=r["cpu_s"], gpu_s=r["gpu_s"])
        x = 0.1 * np.random.default_rng(0).normal(size=k)
        for pairs in ("all", "line"):
            s = pl.tk_stats(pl.tk_compile(VR.circuit(x, None, k, 2, pairs), pl.line_map(k)))
            d.update({f"cz_{pairs}": s["2q"], f"qpu_{pairs}_s": 3 * VR.SHOTS * pl.shot_time_s(s["depth"]),
                      f"clean_{pairs}": VR.clean_run(s["2q"])})
        out.append(d)
    K, last = np.arange(out[-1]["k"], ks_max), out[-1]
    a, b = np.polyfit(np.log([d["k"] for d in out[-3:]]), np.log([d["qpu_all_s"] for d in out[-3:]]), 1)
    qpu, cross = np.exp(b) * K ** a, {}
    for p in ("cpu_s", "gpu_s"):
        sim = last[p] * (K / last["k"]) * 2.0 ** (K - last["k"])
        cross[p[:3].upper()] = int(K[np.argmax(sim > qpu)])
    return out, cross


def crossover_figure(rows, path):
    """Left: time per transaction, dense circuit. Right: chance that a run has no CZ error, dense and line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ink, soft = "#191919", "#666666"
    k = [r["k"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), facecolor="white", gridspec_kw={"wspace": 0.3})
    for key, name, c, dy in (("cpu_s", "CPU, simulated (measured)", "#257de0", 7), ("gpu_s", "GPU, simulated (measured)", "#f47230", -9),
                             ("qpu_all_s", "QPU (estimated, no queue)", "#00b894", 0)):
        a.plot(k, [r[key] for r in rows], "o-", ms=8, lw=2, color=c, label=name)
        a.annotate(name[:3], (k[-1], rows[-1][key]), xytext=(9, dy), textcoords="offset points", va="center", color=ink)
    a.set_yscale("log"); a.legend(frameon=False, fontsize=9.5, loc="lower right")
    a.set_title("Seconds per transaction, dense circuit", loc="left", color=ink, fontsize=12, pad=12)
    for key, name, ls in (("clean_line", "line (selected design)", "o-"), ("clean_all", "dense (all pairs)", "o--")):
        b.plot(k, [r[key] for r in rows], ls, ms=8, lw=2, color="#00b894", label=name)
    b.annotate("line, selected design", (k[3], rows[3]["clean_line"]), xytext=(0, 12), textcoords="offset points", color=ink)
    b.annotate("dense, all pairs", (k[2], rows[2]["clean_all"]), xytext=(4, 12), textcoords="offset points", color=ink)
    b.set_ylim(-0.03, 1); b.yaxis.set_major_formatter(PercentFormatter(1.0))
    b.set_title("Chance that a run has no CZ error (0.8% per qubit, 1.6% per CZ)", loc="left", color=ink, fontsize=12, pad=12)
    for ax in (a, b):
        ax.set_xlabel("qubits", color=soft); ax.set_xticks(k); ax.set_xlim(5, 21.6)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.minorticks_off()
        ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(length=0, labelcolor=soft)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)

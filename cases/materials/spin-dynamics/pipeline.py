"""Helpers of the spin-dynamics case: compilation, error correction, resource estimate and figures.
Most are the same functions as in cases/machine-learning/fraud-detection/pipeline.py."""
import numpy as np

LAYER_NS = 60.0          # one circuit layer (assumed, superconducting-like)
READ_RESET_US = 2.0      # readout + reset per shot (assumed)


def tk_compile(circ, coupling=None):
    """FullPeepholeOptimise -> DefaultMappingPass (placement + routing) ->
    rebase to {CZ, Rz, SX, X} -> RemoveRedundancies."""
    from pytket import OpType
    from pytket.architecture import Architecture
    from pytket.passes import (AutoRebase, DefaultMappingPass, FullPeepholeOptimise,
                               RemoveRedundancies, SequencePass)
    from pytket.predicates import CompilationUnit
    cu = CompilationUnit(circ.copy())
    passes = [FullPeepholeOptimise()]
    if coupling is not None:
        passes.append(DefaultMappingPass(Architecture([tuple(map(int, e)) for e in coupling])))
    passes += [AutoRebase({OpType.CZ, OpType.Rz, OpType.SX, OpType.X}), RemoveRedundancies()]
    SequencePass(passes).apply(cu)
    return cu


def tk_stats(cu):
    from pytket import OpType
    c = cu.circuit
    return {"2q": c.n_gates_of_type(OpType.CZ), "2q_depth": c.depth_2q(), "depth": c.depth(),
            "qubits": c.n_qubits}


def stim_memory(d, p, shots, seed=1, chunk=250_000):
    """Rotated surface-code memory (d rounds), uniform circuit-level
    depolarizing noise p, decoded with PyMatching. Returns per-round error."""
    import pymatching
    import stim
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                               after_clifford_depolarization=p, before_round_data_depolarization=p,
                               before_measure_flip_probability=p, after_reset_flip_probability=p)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    fails = 0
    for i, start in enumerate(range(0, shots, chunk)):     # chunks keep the memory use low
        det, obs = c.compile_detector_sampler(seed=seed + i).sample(min(chunk, shots - start), separate_observables=True)
        fails += int(np.sum(np.any(m.decode_batch(det) != obs, axis=1)))
    P = fails / shots
    return dict(d=d, p=p, fails=fails, shots=shots, per_round=1 - (1 - P) ** (1 / d))


def fit_lambda(ds, per_round):
    """Fit p_L(d) = A * Lam^(-(d+1)/2) on points with at least one failure."""
    ds, y = np.asarray(ds, float), np.asarray(per_round, float)
    ok = y > 0
    slope, icpt = np.polyfit((ds[ok] + 1) / 2, np.log(y[ok]), 1)
    return float(np.exp(icpt)), float(np.exp(-slope))


def ms_estimate(n_qubits, rotations, rot_depth, measurements, qubit="qubit_gate_ns_e4",
                budget=1e-3, t_count=0):
    """Physical resource estimate from logical counts (no Q# program needed)."""
    from qdk.estimator import LogicalCounts
    r = LogicalCounts({"numQubits": int(n_qubits), "tCount": int(t_count),
                       "rotationCount": int(rotations), "rotationDepth": int(rot_depth),
                       "cczCount": 0, "measurementCount": int(measurements)}
                      ).estimate(params={"qubitParams": {"name": qubit}, "errorBudget": budget})
    pc, b = r["physicalCounts"], r["physicalCounts"]["breakdown"]
    return dict(phys=pc["physicalQubits"], runtime_s=pc["runtime"] * 1e-9,
                d=r["logicalQubit"]["codeDistance"], factories=b["numTfactories"],
                logical_qubits=b["algorithmicLogicalQubits"], t_states=b["numTstates"])


def shot_time_s(depth):
    """Seconds per shot of a circuit with `depth` layers; no queue, job or
    compilation overhead (a lower bound)."""
    return depth * LAYER_NS * 1e-9 + READ_RESET_US * 1e-6


TEXT = {"en": dict(
    title="One quantum application, eight layers",
    sub="Case 3: how a 2D magnet reacts when a field is switched on. Does the QPU pay off?",
    frame="The QPU is not a luxury: it is a tool, and you must understand when to use it.",
    foot="Model magnet, not a specific compound; every quantum number simulated or estimated on a laptop CPU.",
    names=["Formulation", "Classical baseline", "Algorithm", "Compilation", "Noise + mitigation", "Error correction",
           "Fault-tolerant estimate", "Decision"])}


def pipeline_figure(rows, lang, path):
    """rows: list of 8 (tool, number_text, runs_on) tuples already in `lang`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    tx = TEXT[lang]
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1080)
    ax.set_ylim(0, 1350)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAF7")
    ink, muted = "#1F2430", "#5A6070"
    ax.text(60, 1290, tx["title"], fontsize=32, weight="bold", color=ink, va="center")
    ax.text(60, 1240, tx["sub"], fontsize=12.5, color=muted, va="center")
    colors = ["#DCE8F5"] * 2 + ["#E6F2EA"] * 2 + ["#FBEFD9"] * 2 + ["#EDE6F5"] * 2
    edge = ["#4C78A8"] * 2 + ["#3E8E5E"] * 2 + ["#C48A1C"] * 2 + ["#7B5EA7"] * 2
    top, h, gap = 1192, 122, 12
    for k, ((tool, num, runs), name) in enumerate(zip(rows, tx["names"])):
        y = top - k * (h + gap) - h
        ax.add_patch(FancyBboxPatch((60, y), 960, h, boxstyle="round,pad=0,rounding_size=18",
                                    fc=colors[k], ec=edge[k], lw=2.5))
        ax.add_patch(FancyBboxPatch((60, y), 74, h, boxstyle="round,pad=0,rounding_size=18",
                                    fc=edge[k], ec=edge[k], lw=2.5))
        ax.text(97, y + h / 2, str(k + 1), fontsize=34, weight="bold", color="white",
                ha="center", va="center")
        ax.text(160, y + h - 24, name, fontsize=19, weight="bold", color=ink, va="center")
        ax.text(160, y + h / 2 - 2, tool, fontsize=21, weight="bold", color=edge[k], va="center")
        ax.text(160, y + 21, num, fontsize=15, color=ink, va="center")
        ax.text(1000, y + h - 24, runs, fontsize=13, weight="bold", color="white", ha="right",
                va="center", bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=edge[k], ec="none"))
        if k < 7:
            ax.annotate("", xy=(97, y - gap + 1), xytext=(97, y - 1),
                        arrowprops=dict(arrowstyle="-|>", color=muted, lw=2, mutation_scale=12))
    ax.text(540, 62, tx["frame"], fontsize=14.5, weight="bold", style="italic", color=ink,
            va="center", ha="center")
    ax.text(540, 28, tx["foot"], fontsize=12, color=muted, va="center", ha="center")
    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def trotter_circuit(nx, ny, h, t, r):
    """pytket circuit of spins.sv: r field layers and r - 1 coupling layers, couplings in 4 parallel groups."""
    from pytket import Circuit
    from spins import lattice
    N, E = lattice(nx, ny)
    group = lambda e: ((e[0] // ny) % 2) if e[1] - e[0] == ny else 2 + (e[0] % ny) % 2
    c, dt = Circuit(N), t / r
    for k in range(r):
        for q in range(N):
            c.Rx(-2 * h * dt / np.pi, q)
        if k < r - 1:
            for i, j in sorted(E, key=group):
                c.ZZPhase(-2 * dt / np.pi, i, j)
    return c, E


def logical_counts(N, n_edges, r):
    return dict(n_qubits=N, rotations=r * N + (r - 1) * n_edges, rot_depth=r + 4 * (r - 1), measurements=N)


COLOR = dict(blue="#257de0", orange="#f47230", green="#00b894", ink="#191919", soft="#666666")


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(length=0, labelcolor=COLOR["soft"])
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def dynamics_figure(exact, curve, path):
    """exact: list of (time, value); curve: stored instances."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.3), facecolor="white")
    t = [c["t"] for c in curve]
    ax.plot(*zip(*exact), color=COLOR["ink"], lw=2, label="exact")
    ax.plot(t, [c["noisy"] for c in curve], "o", color=COLOR["orange"], ms=8, label="QPU, noise model")
    ax.plot(t, [c["zne"] for c in curve], "s", color=COLOR["green"], ms=8, label="QPU, after mitigation")
    ax.set_xlabel("time (1/J)", color=COLOR["soft"])
    ax.set_title("Mean magnetization after the field is switched on (4x4, h = 3.04)", loc="left", fontsize=12, color=COLOR["ink"])
    ax.legend(frameon=False)
    _axes(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def results_figure(rows, sweep, tol, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white", gridspec_kw={"wspace": 0.28})
    for N, mark, c in ((16, "o", COLOR["blue"]), (20, "s", COLOR["orange"])):
        R = [o for o in rows if o["N"] == N]
        a.plot([o["qpu_s"] / o["classical_s"] for o in R], [abs(o["zne"] - o["ref"]) for o in R], mark, ms=8, color=c,
               mec="white", label=f"{N} spins")
    a.set_xscale("log")
    a.set_ylim(bottom=0)
    a.axvline(1, color=COLOR["soft"], lw=1); a.axhline(tol, color=COLOR["soft"], lw=1)
    a.set_xlim(0.2, 300)
    a.axvspan(0.2, 1, ymax=tol / a.get_ylim()[1], color=COLOR["green"], alpha=0.18, lw=0)
    a.annotate("must land here", (0.45, tol / 2), (0.24, 0.085), fontsize=10, color=COLOR["ink"], arrowprops=dict(arrowstyle="->", color=COLOR["soft"]))
    a.set_xlabel("QPU time / fastest classical time (log scale)", color=COLOR["soft"])
    a.set_title("Error after mitigation, 18 instances", loc="left", fontsize=12, color=COLOR["ink"])
    a.legend(frameon=False, loc="upper right")
    P = sorted({o["p"] for o in sweep}, reverse=True)
    n = [sum(abs(o["zne"] - o["ref"]) <= tol for o in sweep if o["p"] == p) for p in P]
    b.bar(range(len(P)), n, width=0.5, color=COLOR["green"])
    for i, v in enumerate(n):
        b.text(i, v + 0.15, f"{v} of 9", ha="center", color=COLOR["ink"])
    b.set_xticks(range(len(P)), [f"{100 * p:.1f}%" for p in P]); b.set_ylim(0, 9.6)
    b.set_xlabel("error on each qubit after a CZ", color=COLOR["soft"])
    b.set_title("Instances within the tolerance, 20 spins", loc="left", fontsize=12, color=COLOR["ink"])
    _axes(a); _axes(b); b.grid(axis="x", visible=False)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)

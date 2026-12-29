"""Helpers for the fraud-detection case (pipeline.ipynb).

One application, scoring card transactions as fraud / not fraud on the public
ULB credit-card fraud data set, walked through the eight layers of the quantum
application lifecycle:

  1 formulation (time split, PCA to k features = k qubits)
  2 classical baseline (scikit-learn, XGBoost)
  3 algorithm (fidelity quantum kernel + SVM, PennyLane, ideal)
  4 compilation (pytket)        5 noise + ZNE (Mitiq)
  6 QEC (Stim + PyMatching)     7 FT estimate (Microsoft Resource Estimator)
  8 decision per horizon

Tools, one job each. Nothing here runs on hardware; every quantum number is a
simulation or an estimate, and every assumption is stated where it is used.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pennylane as qml

# --------------------------------------------------------------------------
# Layer 1: data and formulation
# --------------------------------------------------------------------------
DATASET = "mlg-ulb/creditcardfraud/versions/3"
PCA_INPUT = [f"V{i}" for i in range(1, 29)] + ["logAmount"]   # Time is kept out of the PCA


def load_transactions():
    """Credit-card fraud data (284,807 rows) via kagglehub. The download is
    cached; set KAGGLEHUB_CACHE to reuse an existing copy. Rows are sorted by
    Time so every split below is time-ordered."""
    import kagglehub
    import pandas as pd
    path = kagglehub.dataset_download(DATASET)
    df = pd.read_csv(os.path.join(path, "creditcard.csv"))
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df["logAmount"] = np.log1p(df["Amount"])
    return df


def time_split(n, test_frac=0.30, val_frac=0.20):
    """Index arrays (train, val, test): the earliest (1 - test_frac) of the
    rows form the pool, whose last val_frac is validation; the rest is test."""
    i_test = int(round(n * (1 - test_frac)))
    i_val = int(round(i_test * (1 - val_frac)))
    return np.arange(0, i_val), np.arange(i_val, i_test), np.arange(i_test, n)


def pca_features(df, train_idx, k, seed=0):
    """Standardize the 29 PCA inputs on train, project on the first k
    principal components (fitted on train) and rescale each component to unit
    variance on train. Returns an (n_rows, k) array and the explained variance."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = df[PCA_INPUT].to_numpy()
    sc = StandardScaler().fit(X[train_idx])
    Z = sc.transform(X)
    pca = PCA(k, random_state=seed).fit(Z[train_idx])
    P = pca.transform(Z)
    P /= P[train_idx].std(axis=0)
    return P, float(pca.explained_variance_ratio_.sum())


def quantum_subsample(y, train_idx, n=400, fraud_frac=0.20, seed=0):
    """n training rows for the quantum side: fraud_frac of them frauds (drawn
    without replacement from the train frauds), the rest legitimate."""
    rng = np.random.default_rng(seed)
    fr = train_idx[y[train_idx] == 1]
    lg = train_idx[y[train_idx] == 0]
    n_fr = int(round(n * fraud_frac))
    idx = np.concatenate([rng.choice(fr, n_fr, replace=False), rng.choice(lg, n - n_fr, replace=False)])
    return np.sort(idx)


def validation_subsample(y, val_idx, n_legit=5000, seed=1):
    """All validation frauds + n_legit legitimate rows (for model selection only)."""
    rng = np.random.default_rng(seed)
    fr = val_idx[y[val_idx] == 1]
    lg = rng.choice(val_idx[y[val_idx] == 0], n_legit, replace=False)
    return np.sort(np.concatenate([fr, lg]))


# --------------------------------------------------------------------------
# Metrics (same untouched, imbalanced test set for every model)
# --------------------------------------------------------------------------
def scores(y, s):
    """PR-AUC (average precision), recall at precision >= 0.9, and the best F1
    over all thresholds (an optimistic, oracle-threshold F1)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve
    p, r, _ = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    ok = p >= 0.9
    return dict(pr_auc=float(average_precision_score(y, s)),
                recall_at_p90=float(r[ok].max()) if ok.any() else 0.0,
                best_f1=float(f1.max()))


def bootstrap_pr_auc(y, s, n_boot=200, seed=0):
    """95% bootstrap interval of PR-AUC (resampling test rows)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() > 0:
            vals.append(average_precision_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pr_auc(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


# --------------------------------------------------------------------------
# Layer 2: classical baselines (model selection on validation, PR-AUC)
# --------------------------------------------------------------------------
def fit_classical(name, X, y, Xval, yval, n_jobs=4):
    """Fit one classical model with a small hyper-parameter grid chosen on the
    validation set. Returns (model, score_function, chosen params)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    import xgboost as xgb

    if name == "logreg":
        grid = [dict(C=c) for c in (0.01, 0.1, 1.0)]
        make = lambda g: LogisticRegression(max_iter=3000, class_weight="balanced", **g)
        score = lambda m, Z: m.decision_function(Z)
    elif name == "rbf-svm":
        grid = [dict(C=c, gamma=g) for c in (0.1, 1.0, 10.0) for g in ("scale", 0.1)]
        make = lambda g: SVC(kernel="rbf", class_weight="balanced", **g)
        score = lambda m, Z: m.decision_function(Z)
    elif name == "xgboost":
        pos = max(1.0, float((y == 0).sum()) / max(1, (y == 1).sum()))
        grid = [dict(max_depth=d, n_estimators=n) for d in (3, 5) for n in (100, 300)]
        make = lambda g: xgb.XGBClassifier(learning_rate=0.1, tree_method="hist", n_jobs=n_jobs,
                                           scale_pos_weight=pos, random_state=0, **g)
        score = lambda m, Z: m.predict_proba(Z)[:, 1]
    else:
        raise ValueError(name)
    best = None
    for g in grid:
        m = make(g).fit(X, y)
        ap = pr_auc(yval, score(m, Xval))
        if best is None or ap > best[0]:
            best = (ap, m, g)
    return best[1], (lambda Z, m=best[1]: score(m, Z)), best[2]


def latency_per_transaction(score_fn, X, repeats=3, single=200):
    """Seconds per transaction: batched (whole array at once, best of
    `repeats`) and one transaction at a time (median over `single` calls)."""
    tb = []
    for _ in range(repeats):
        t = time.perf_counter(); score_fn(X); tb.append(time.perf_counter() - t)
    ts = []
    for i in range(single):
        t = time.perf_counter(); score_fn(X[i:i + 1]); ts.append(time.perf_counter() - t)
    return dict(batched=min(tb) / len(X), single=float(np.median(ts)))


# --------------------------------------------------------------------------
# Layer 3: fidelity quantum kernel (PennyLane, ideal statevector)
# --------------------------------------------------------------------------
def embedding(kind, x, wires):
    """'iqp': ZZ-type / IQP-style embedding (H, RZ(x_i), RZZ(x_i x_j) on all
    pairs, repeated twice). 'angle': RY(x_i) on each qubit (a product state)."""
    if kind == "iqp":
        qml.IQPEmbedding(x, wires=wires, n_repeats=2)
    elif kind == "angle":
        qml.AngleEmbedding(x, wires=wires, rotation="Y")
    else:
        raise ValueError(kind)


def embed_states(X, kind, chunk=10000):
    """Statevector |psi(x)> of every row of X, with PennyLane parameter
    broadcasting on default.qubit. Each row is simulated once; kernel entries
    are then inner products (valid in ideal simulation only: on hardware every
    entry is a separate circuit, see Chapters 4 and 5)."""
    k = X.shape[1]
    dev = qml.device("default.qubit", wires=k)

    @qml.qnode(dev)
    def state(x):
        embedding(kind, x, range(k))
        return qml.state()

    out = [np.asarray(state(X[i:i + chunk])) for i in range(0, len(X), chunk)]
    return np.concatenate(out).reshape(len(X), 2 ** k)


def fidelity_kernel(Sa, Sb):
    """K_ij = |<psi(a_i)|psi(b_j)>|^2."""
    return np.abs(Sa.conj() @ Sb.T) ** 2


def concentration(K):
    """Mean and variance of the off-diagonal entries of a square kernel."""
    off = K[~np.eye(len(K), dtype=bool)]
    return dict(mean=float(off.mean()), var=float(off.var()), std=float(off.std()))


def fit_qsvm(Xtr, ytr, Xval, yval, kind, bandwidths=(0.1, 0.3, 1.0), Cs=(0.1, 1.0, 10.0)):
    """Quantum-kernel SVM with the bandwidth (feature scale) and C chosen on the
    validation subset by PR-AUC. Returns a dict with the fitted SVC, the train
    states and the chosen parameters."""
    from sklearn.svm import SVC
    best = None
    for bw in bandwidths:
        St = embed_states(bw * Xtr, kind)
        Sv = embed_states(bw * Xval, kind)
        Kt, Kv = fidelity_kernel(St, St), fidelity_kernel(Sv, St)
        for C in Cs:
            m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Kt, ytr)
            ap = pr_auc(yval, m.decision_function(Kv))
            if best is None or ap > best["val_pr_auc"]:
                best = dict(val_pr_auc=ap, model=m, bw=bw, C=C, states=St, K_train=Kt, kind=kind)
    best["n_sv"] = int(best["model"].n_support_.sum())
    return best


def qsvm_scores(q, X):
    S = embed_states(q["bw"] * X, q["kind"])
    return q["model"].decision_function(fidelity_kernel(S, q["states"]))


def shots_per_entry(K, rel=0.1):
    """Shots to estimate one kernel entry with standard error rel x (spread
    of the off-diagonal entries): S = mean[K(1-K)] / (rel * std_off)^2."""
    c = concentration(K)
    off = K[~np.eye(len(K), dtype=bool)]
    return float(np.mean(off * (1 - off)) / (rel * c["std"]) ** 2)


# --------------------------------------------------------------------------
# Layer 4: compilation of one kernel-entry circuit (pytket)
# --------------------------------------------------------------------------
def tk_overlap_circuit(a, b, kind="iqp"):
    """Compute-uncompute circuit U(a) U(b)^dagger |0>: P(all zeros) = K(a, b).
    pytket angles are in half-turns: Rz(t) = RZ(pi t), ZZPhase(t) = exp(-i pi t ZZ / 2)
    = MultiRZ(pi t), Ry(t) = RY(pi t). Gate order matches qml.IQPEmbedding."""
    from pytket import Circuit
    k = len(a)
    c = Circuit(k)

    def U(x, sign):
        if kind == "angle":
            for i in range(k):
                c.Ry(sign * float(x[i]) / np.pi, i)
            return
        layers = []
        for _ in range(2):
            layers.append(("H", None))
            layers.append(("RZ", None))
            layers.append(("ZZ", None))
        if sign < 0:
            layers = layers[::-1]
        for name, _ in layers:
            if name == "H":
                for i in range(k):
                    c.H(i)
            elif name == "RZ":
                for i in range(k):
                    c.Rz(sign * float(x[i]) / np.pi, i)
            else:
                pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
                if sign < 0:
                    pairs = pairs[::-1]
                for i, j in pairs:
                    c.ZZPhase(sign * float(x[i] * x[j]) / np.pi, i, j)

    U(a, +1)
    U(b, -1)
    return c


def line_map(k):
    return [(i, i + 1) for i in range(k - 1)]


def ladder_map(k):
    """2 x ceil(k/2) ladder: a sparse map with qubit degree <= 3."""
    m = (k + 1) // 2
    E = [(i, i + 1) for i in range(m - 1)] + [(m + i, m + i + 1) for i in range(k - m - 1)]
    E += [(i, m + i) for i in range(k - m)]
    return E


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


def tk_to_tape(cu, k):
    """pytket circuit -> PennyLane tape in {CZ, SX, RZ, X} measuring
    <|0..0><0..0|> on all qubits (routing only permutes qubits, and the
    all-zeros projector is permutation invariant)."""
    from pytket import OpType
    c = cu.circuit
    ix = {q: i for i, q in enumerate(sorted(c.qubits))}
    ops = []
    for cmd in c.get_commands():
        t, w = cmd.op.type, [ix[q] for q in cmd.qubits]
        if t == OpType.CZ:
            ops.append(qml.CZ(w))
        elif t == OpType.Rz:
            ops.append(qml.RZ(float(cmd.op.params[0]) * np.pi, w[0]))
        elif t == OpType.SX:
            ops.append(qml.SX(w[0]))
        elif t == OpType.X:
            ops.append(qml.PauliX(w[0]))
        else:
            raise ValueError(f"unexpected pytket gate {t}")
    n = len(ix)
    return qml.tape.QuantumScript(ops, [qml.expval(qml.Projector([0] * n, wires=range(n)))]), n


# --------------------------------------------------------------------------
# Layer 5: noise model + Mitiq ZNE (same noise model as the asset-split case)
# --------------------------------------------------------------------------
def superconducting_like_noise(p1=3e-4, p2=8e-3, readout=1.5e-2):
    """Depolarizing after SX/X (p1) and on both wires after each CZ (p2);
    symmetric bit flip before measurement (readout). RZ is noiseless
    (virtual Z on superconducting-like hardware). Stated, not calibrated."""
    c1 = qml.noise.op_in(["SX", "PauliX"])
    c2 = qml.noise.op_eq("CZ")

    def n1(op, **kw):
        qml.DepolarizingChannel(kw["p1"], wires=op.wires[0])

    def n2(op, **kw):
        for w in op.wires:
            qml.DepolarizingChannel(kw["p2"], wires=w)

    def ro(mp, **kw):
        for w in mp.wires:
            qml.BitFlip(kw["readout"], wires=w)

    return qml.NoiseModel({c1: n1, c2: n2}, meas_map={qml.noise.meas_eq(qml.expval): ro},
                          p1=p1, p2=p2, readout=readout)


def noisy_device(n, noise_model):
    return qml.add_noise(qml.device("default.mixed", wires=n), noise_model)


def richardson_weights(x):
    """Coefficients g_i with f(0) ~ sum g_i f(x_i) (Lagrange at 0)."""
    x = np.asarray(x, float)
    return np.array([np.prod([xj / (xj - xi) for j, xj in enumerate(x) if j != i])
                     for i, xi in enumerate(x)])


def tape_to_cirq(tape, n):
    import cirq
    qs = cirq.LineQubit.range(n)
    ops = []
    for op in tape.operations:
        w = [qs[int(x)] for x in op.wires]
        if op.name == "CZ":
            ops.append(cirq.CZ(*w))
        elif op.name == "RZ":
            ops.append(cirq.rz(float(op.data[0]))(*w))
        elif op.name == "SX":
            ops.append(cirq.X(*w) ** 0.5)
        elif op.name == "PauliX":
            ops.append(cirq.X(*w))
        else:
            raise ValueError(f"unexpected gate {op.name}")
    return cirq.Circuit(ops)


def cirq_to_tape(circ, measurements):
    """Inverse of tape_to_cirq, also for the inverse gates that Mitiq's folding
    inserts (CZ^-1 = CZ, SX^dag = RZ(pi) SX RZ(pi) up to phase), so every
    folded gate stays native and noisy."""
    import cirq
    ops = []
    for op in circ.all_operations():
        w, g = [q.x for q in op.qubits], op.gate
        if isinstance(g, cirq.CZPowGate) and abs(g.exponent % 2 - 1) < 1e-9:
            ops.append(qml.CZ(w))
        elif isinstance(g, cirq.Rz):
            ops.append(qml.RZ(float(g._rads), w[0]))
        elif isinstance(g, cirq.XPowGate):
            e = g.exponent % 2
            if abs(e - 0.5) < 1e-9:
                ops.append(qml.SX(w[0]))
            elif abs(e - 1.5) < 1e-9:
                ops += [qml.RZ(np.pi, w[0]), qml.SX(w[0]), qml.RZ(np.pi, w[0])]
            elif abs(e - 1) < 1e-9:
                ops.append(qml.PauliX(w[0]))
            else:
                raise ValueError(f"unexpected gate {g}")
        else:
            raise ValueError(f"unexpected gate {g}")
    return qml.tape.QuantumScript(ops, measurements)


def mitiq_zne(tape, n, dev, scale_factors=(1, 3, 5)):
    """mitiq.zne.execute_with_zne with fold_global + RichardsonFactory; the
    executor runs each folded circuit on the noisy default.mixed device.
    Returns (noisy value at scale 1, mitigated value)."""
    from mitiq import zne
    executor = lambda c: float(qml.execute([cirq_to_tape(c, tape.measurements)], dev)[0])
    fac = zne.inference.RichardsonFactory(scale_factors=list(scale_factors))
    v = zne.execute_with_zne(tape_to_cirq(tape, n), executor, factory=fac,
                             scale_noise=zne.scaling.fold_global)
    raw = [float(x) for x in fac.get_expectation_values()]
    return raw[0], float(v)


def exact_expval(tape, n):
    return float(qml.execute([tape], qml.device("default.qubit", wires=n))[0])


# --------------------------------------------------------------------------
# Layer 6: Stim + PyMatching memory experiment (surface code)
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Layer 7: Microsoft Resource Estimator (qdk) from logical counts
# --------------------------------------------------------------------------
def overlap_logical_counts(k, kind="iqp", n_repeats=2):
    """Logical counts of the compute-uncompute circuit U(a) U(b)^dagger on k
    qubits. IQP: each repeat has k RZ and k(k-1)/2 ZZ rotations (one
    rotation each after CNOT conjugation); ZZ layers = edge colours of the
    complete graph (k - 1 if k even, k if odd)."""
    if kind == "angle":
        return dict(n_qubits=k, rotations=2 * k, rot_depth=2, measurements=k)
    colours = k - 1 if k % 2 == 0 else k
    rot = 2 * n_repeats * (k + k * (k - 1) // 2)
    depth = 2 * n_repeats * (1 + colours)
    return dict(n_qubits=k, rotations=rot, rot_depth=depth, measurements=k)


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


# --------------------------------------------------------------------------
# Cost per transaction (stated hardware assumptions)
# --------------------------------------------------------------------------
LAYER_NS = 60.0          # one circuit layer (assumed, superconducting-like)
READ_RESET_US = 2.0      # readout + reset per shot (assumed)
LATENCY_BUDGET_S = 0.1   # real-time scoring budget per transaction (assumed, order of magnitude)


def shot_time_s(depth):
    """Seconds per shot of a circuit with `depth` layers; no queue, job or
    compilation overhead (a lower bound)."""
    return depth * LAYER_NS * 1e-9 + READ_RESET_US * 1e-6


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def scaling_figure(sc, path):
    """Six panels, paper style. Top: PR-AUC vs k; kernel concentration vs k;
    compiled CZ vs k. Bottom, vs n_train: circuits; time per transaction;
    training time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    blue, orange, green, grey, purple = "#4C78A8", "#E45756", "#54A24B", "#7F7F7F", "#7B5EA7"
    km = sc["k_main"]

    ax = axs[0, 0]
    K = sc["k_auc"]
    ax.plot(K, sc["auc_iqp"], "o-", color=orange, label="quantum kernel, IQP-style (ideal)")
    ax.plot(K, sc["auc_angle"], "s--", color=purple, label="quantum kernel, angle (product state)")
    ax.plot(K, sc["auc_matched"], "^-", color=blue, label="best classical, same k and n_train")
    ax.axhline(sc["auc_full"], color=green, lw=1.5, label="best classical, 30 features, full train")
    ax.set_xlabel("features k (= qubits)"); ax.set_ylabel("PR-AUC (test, time-ordered)")
    ax.set_title("(a) Layers 2-3: quality", fontsize=11); ax.set_xticks(K)
    ax.legend(fontsize=7.5, loc="lower left"); ax.set_ylim(0, 1)

    ax = axs[0, 1]
    ax.semilogy(sc["k_conc"], sc["var_bw1"], "o-", color=orange, label="variance, bandwidth 1.0")
    ax.semilogy(sc["k_conc"], sc["var_bwsel"], "s--", color=purple,
                label=f"variance, bandwidth {sc['bw_sel']} (chosen)")
    ax.semilogy(sc["k_conc"], sc["shots_bw1"], "o:", color=grey, label="shots per entry, bandwidth 1.0")
    ax.set_xlabel("qubits k"); ax.set_ylabel("variance of off-diagonal entries / shots")
    ax.set_title("(b) Layer 3: kernel concentration (IQP-style)", fontsize=11)
    ax.legend(fontsize=7.5, loc="center left")

    ax = axs[0, 2]
    ax.semilogy(sc["k_comp"], sc["cz_line"], "o-", color=blue, label="line")
    ax.semilogy(sc["k_comp"], sc["cz_ladder"], "s-", color=green, label="ladder (degree 3)")
    ax.semilogy(sc["k_comp"], sc["cz_full"], "^:", color=grey, label="all-to-all")
    ax.axhline(sc["cz_limit"], color=orange, lw=1, ls="--")
    ax.text(sc["k_comp"][0], sc["cz_limit"] * 1.15, "about one expected CZ error (0.8% per qubit)",
            fontsize=8, color=orange)
    ax.set_xlabel("qubits k"); ax.set_ylabel("CZ per kernel-entry circuit")
    ax.set_title("(c) Layer 4: compilation (pytket)", fontsize=11); ax.legend(fontsize=8)

    N = np.asarray(sc["n_train"], float)
    ax = axs[1, 0]
    ax.loglog(N, N * (N - 1) / 2, "o-", color=orange, label="circuits to train, n(n-1)/2")
    ax.loglog(N, sc["f_sv"] * N, "s-", color=purple, label=f"circuits per transaction, {sc['f_sv']:.2f} n (support vectors)")
    ax.axvline(sc["n_main"], color=grey, lw=0.8, ls=":")
    ax.set_xlabel("training set size n_train"); ax.set_ylabel("distinct circuits")
    ax.set_title("(d) Circuits (before shots)", fontsize=11); ax.legend(fontsize=7.5)

    ax = axs[1, 1]
    ax.loglog(N, sc["t_qpu"], "o-", color=orange, label=f"QPU today, k={km} (shots x ZNE)")
    ax.loglog(N, sc["t_ft"], "s-", color=purple, label=f"fault tolerant, k={km} (e4, 0.1%)")
    ax.axhline(sc["t_xgb"], color=green, lw=1.5, label="XGBoost, measured (batched)")
    ax.axhline(LATENCY_BUDGET_S, color=grey, lw=1, ls="--", label="assumed real-time budget, 100 ms")
    ax.axvline(sc["n_main"], color=grey, lw=0.8, ls=":")
    ax.set_xlabel("training set size n_train"); ax.set_ylabel("seconds per transaction")
    ax.set_title("(e) Layers 5-7: time to score one transaction", fontsize=11); ax.legend(fontsize=7.5)

    ax = axs[1, 2]
    ax.loglog(N, sc["train_qpu"], "o-", color=orange, label=f"QPU today, k={km}")
    ax.loglog(N, sc["train_ft"], "s-", color=purple, label=f"fault tolerant, k={km}")
    ax.axhline(sc["train_xgb"], color=green, lw=1.5, label="XGBoost, full train set, measured")
    for s, lab in [(3600, "1 hour"), (86400 * 365, "1 year")]:
        ax.axhline(s, color=grey, lw=0.7, ls=":"); ax.text(N[0], s * 1.3, lab, fontsize=7.5, color=grey)
    ax.axvline(sc["n_main"], color=grey, lw=0.8, ls=":")
    ax.set_xlabel("training set size n_train"); ax.set_ylabel("seconds to build the training kernel")
    ax.set_title("(f) Training time", fontsize=11); ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Card-fraud scoring with a quantum kernel: quality, concentration, circuit cost and time",
                 fontsize=12.5, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


TEXT = {
    "en": dict(
        title="One quantum application, eight layers",
        sub="Case 2: card-fraud scoring with a quantum kernel. Does the QPU pay off?",
        frame="The QPU is not a luxury: it is a tool, and you must understand when to use it.",
        foot="Public ULB card-fraud data; quantum numbers simulated or estimated, except one run on an IBM device.",
        names=["Formulation", "Classical baseline", "Algorithm", "Compilation",
               "Noise + mitigation", "Error correction", "Fault-tolerant estimate", "Decision"],
    ),
    "es": dict(
        title="Una aplicación cuántica, ocho capas",
        sub="Caso 2: detección de fraude con un kernel cuántico. ¿Compensa la QPU?",
        frame="La QPU no es un lujo: es una herramienta, y hay que entender en qué momento usarla.",
        foot="Datos públicos de fraude ULB; lo cuántico simulado o estimado, salvo una prueba en un equipo de IBM.",
        names=["Formulación", "Línea base clásica", "Algoritmo", "Compilación",
               "Ruido + mitigación", "Corrección de errores", "Estimación tolerante a fallos", "Decisión"],
    ),
}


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


def fit_lambda(ds, per_round):
    """Fit p_L(d) = A * Lam^(-(d+1)/2) on points with at least one failure."""
    ds, y = np.asarray(ds, float), np.asarray(per_round, float)
    ok = y > 0
    slope, icpt = np.polyfit((ds[ok] + 1) / 2, np.log(y[ok]), 1)
    return float(np.exp(icpt)), float(np.exp(-slope))

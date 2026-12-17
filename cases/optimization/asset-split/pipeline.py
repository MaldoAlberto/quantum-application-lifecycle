"""Helpers for the application-pipeline demo (pipeline.ipynb).

One application, the two-basket asset split (weighted MaxCut on a correlation
graph, see qfin.py), walked through eight layers of the quantum application
workflow:

  1 formulation      2 classical baseline   3 algorithm (QAOA, qjit)
  4 compilation      5 noise + ZNE          6 QEC (repetition code)
  7 FT resource estimate                    8 evaluation / decision

Tools, one job each: networkx + NumPy (layers 1-2), PennyLane + Catalyst + JAX
(layer 3), pytket (layer 4), Mitiq (layer 5), Stim + PyMatching (layer 6) and the
Microsoft Resource Estimator via qdk/qsharp (layer 7). The PennyLane-only path is
kept in every layer as a cross-check.
"""
from __future__ import annotations

import itertools
import math
import time

import catalyst
import networkx as nx
import numpy as np
import pennylane as qml

from qfin import (
    best_of_starts,
    brute_force,
    correlation_graph,
    cost_observable,
    data,
    edge_arrays,
    make_qjit_value_and_grad,
    pad_edges,
    synthetic_returns,
    syndrome_round,
    triangle_removal,
    triangles,
)

# --------------------------------------------------------------------------
# Layer 1: formulation
# --------------------------------------------------------------------------
def formulation(threshold=0.15, seed=7):
    """Synthetic returns -> correlation graph -> cost Hamiltonian.

    C = sum_ij w_ij (1 - Z_i Z_j) / 2, so the ground state of -C is the max cut.
    """
    tickers, R = synthetic_returns(n_days=500, seed=seed)
    G, rho = correlation_graph(R, tickers, threshold=threshold)
    E, W = edge_arrays(G)
    n = len(tickers)
    coeffs = [float(W.sum()) / 2] + [-float(w) / 2 for w in W]
    ops = [qml.Identity(0)] + [qml.Z(int(a)) @ qml.Z(int(b)) for a, b in E]
    H = qml.dot(coeffs, ops)
    return dict(tickers=tickers, rho=rho, G=G, E=E, W=W, n=n, H=H,
                n_zz_terms=len(E), n_triangles=len(triangles(G)), wsum=float(W.sum()))


def hamiltonian_check(H, n, C_max):
    """Largest diagonal entry of C must equal the brute-force optimum."""
    diag = np.real(np.diag(qml.matrix(H, wire_order=range(n))))
    return float(diag.max()), bool(abs(diag.max() - C_max) < 1e-9)


# --------------------------------------------------------------------------
# Layer 2: classical baseline
# --------------------------------------------------------------------------
def cut_value(z, E, W):
    z = np.asarray(z)
    return float(np.sum(W * (z[E[:, 0]] != z[E[:, 1]])))


def _adjacency(n, E, W):
    adj = np.zeros((n, n))
    for (a, b), w in zip(E, W):
        adj[a, b] = adj[b, a] = w
    return adj


def _local_search(z, adj):
    """1-flip local search: move an asset if that raises the cut."""
    z = z.copy()
    improved = True
    while improved:
        improved = False
        for i in range(len(z)):
            same = adj[i, z == z[i]].sum()          # adj[i, i] = 0
            diff = adj[i, z != z[i]].sum()
            if same > diff + 1e-12:
                z[i] = 1 - z[i]
                improved = True
    return z


def greedy_local_search(n, E, W):
    """Greedy placement (each asset goes to the basket that cuts more weight
    to already-placed assets), then 1-flip local search to a local optimum."""
    adj = _adjacency(n, E, W)
    z = -np.ones(n, dtype=int)
    for i in range(n):
        placed = z >= 0
        gain0 = adj[i, placed & (z == 1)].sum()   # weight cut if i -> basket 0
        gain1 = adj[i, placed & (z == 0)].sum()
        z[i] = 0 if gain0 >= gain1 else 1
    z = _local_search(z, adj)
    return cut_value(z, E, W), z


def multistart_local_search(n, E, W, starts=20, seed=0):
    """Best of `starts` random initial splits, each followed by local search."""
    adj = _adjacency(n, E, W)
    rng = np.random.default_rng(seed)
    best = (-1.0, None)
    for _ in range(starts):
        z = _local_search(rng.integers(0, 2, n), adj)
        c = cut_value(z, E, W)
        if c > best[0]:
            best = (c, z)
    return best


def timed(fn, *args, repeat=200):
    out = fn(*args)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn(*args)
    return out, (time.perf_counter() - t0) / repeat


# --------------------------------------------------------------------------
# Layer 3: QAOA (qjit + optax)
# --------------------------------------------------------------------------
def run_qaoa(n, E, W, phase_sets, ps=(1, 2)):
    """phase_sets: {name: (edges, weights)} for the phase separator. Every
    variant is scored on the FULL cost. Returns {(name, p): (<C>, params)}
    plus compile times per p."""
    out, compile_s = {}, {}
    L = max(len(e) for e, _ in phase_sets.values())
    for p in ps:
        vg, ec = make_qjit_value_and_grad(n, p, E, W)
        t0 = time.perf_counter()
        first = True
        for name, (pe_, pw_) in phase_sets.items():
            pe, pw = pad_edges(pe_, pw_, L)
            c, prm = best_of_starts(vg, ec, p, pe, pw)
            if first:
                compile_s[p] = time.perf_counter() - t0
                first = False
            out[(name, p)] = (float(c), np.asarray(prm))
    return out, compile_s


def qaoa_body(n, p, phase_edges, phase_w, obs):
    """Logical QAOA circuit; obs=None applies the gates only."""
    def body(params):
        for i in range(n):
            qml.Hadamard(i)
        for layer in range(p):
            for (a, b), w in zip(phase_edges, phase_w):
                qml.IsingZZ(-params[layer] * w, wires=[int(a), int(b)])
            for i in range(n):
                qml.RX(2 * params[p + layer], wires=i)
        return None if obs is None else qml.expval(obs)
    return body


def optimum_probability(n, p, E, W, params):
    """Probability of measuring an optimal basket split (either label)."""
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev)
    def probs(prm):
        qaoa_body(n, p, E, W, None)(prm)
        return qml.probs(wires=range(n))

    from qfin import cut_values_all
    vals, _ = cut_values_all(n, E, W)
    pr = np.asarray(probs(params))
    return float(pr[np.isclose(vals, vals.max())].sum())


# --------------------------------------------------------------------------
# Layer 4: compilation to a native gate set + limited connectivity
#   superconducting-style native set: {CZ, SX, RZ, X}; RZ is virtual (frame change).
#   Routing: qml.transforms.transpile (SWAP insertion, identity layout).
# --------------------------------------------------------------------------
LOGICAL_SET = {"CNOT", "RZ", "RX", "Hadamard"}
LINE_8 = [(i, i + 1) for i in range(7)]
# Sparse degree-3 fragment: a 7-qubit chain with one degree-3 branch (8 -> 3).
SPARSE3_8 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (3, 7)]


def _apply(transform, tape, **kw):
    (t,), _ = transform(tape, **kw)
    return t


def _h(w):
    # H = e^{i pi/2} RZ(pi/2) SX RZ(pi/2)
    return [qml.RZ(np.pi / 2, w), qml.SX(w), qml.RZ(np.pi / 2, w)]


def to_native(tape):
    """CNOT -> H CZ H, cancel adjacent H pairs, then H / RX -> RZ + SX, and
    merge RZs. Equal to the input up to a global phase."""
    ops = []
    for op in tape.operations:
        if op.name == "CNOT":
            c, t = op.wires
            ops += [qml.Hadamard(t), qml.CZ([c, t]), qml.Hadamard(t)]
        else:
            ops.append(op)
    t1 = _apply(qml.transforms.cancel_inverses, tape.copy(operations=ops))
    ops = []
    for op in t1.operations:
        w = op.wires[0]
        if op.name == "Hadamard":
            ops += _h(w)
        elif op.name == "RX":
            # RX(t) = H RZ(t) H = RZ(pi/2) SX RZ(t + pi) SX RZ(pi/2)  (global phase)
            ops += [qml.RZ(np.pi / 2, w), qml.SX(w), qml.RZ(op.data[0] + np.pi, w),
                    qml.SX(w), qml.RZ(np.pi / 2, w)]
        elif op.name in ("RZ", "CZ", "SX", "PauliX"):
            ops.append(op)
        else:
            raise ValueError(f"unexpected gate {op.name}")
    return _apply(qml.transforms.merge_rotations, t1.copy(operations=ops))


def compile_tape(n, p, phase_edges, phase_w, obs, params, coupling=None):
    """Logical tape -> {CNOT,RZ,RX,H} -> (route) -> native {CZ,SX,RZ}."""
    tape = qml.tape.make_qscript(qaoa_body(n, p, phase_edges, phase_w, obs))(params)
    tape = _apply(qml.transforms.decompose, tape, gate_set=LOGICAL_SET)
    if coupling is not None:
        tape = _apply(qml.transforms.transpile, tape, coupling_map=coupling)
        tape = _apply(qml.transforms.decompose, tape, gate_set=LOGICAL_SET)  # SWAP -> 3 CNOT
    return to_native(tape)


def two_qubit_depth(tape, count=lambda op: len(op.wires) == 2):
    """Layered depth counting only ops for which count(op) is True; the other
    ops still enforce ordering but take zero time."""
    t = {}
    depth = 0
    for op in tape.operations:
        start = max((t.get(w, 0) for w in op.wires), default=0)
        end = start + (1 if count(op) else 0)
        for w in op.wires:
            t[w] = end
        depth = max(depth, end)
    return depth


def tape_stats(tape):
    names = [op.name for op in tape.operations]
    return {
        "2q": sum(len(op.wires) == 2 for op in tape.operations),
        "sx": names.count("SX") + names.count("PauliX"),
        "rz": names.count("RZ"),
        "depth": two_qubit_depth(tape, count=lambda op: True),
        "depth_no_rz": two_qubit_depth(tape, count=lambda op: op.name != "RZ"),
        "2q_depth": two_qubit_depth(tape),
    }


def exact_expval(tape, n):
    dev = qml.device("default.qubit", wires=n)
    return float(qml.execute([tape], dev)[0])


# --------------------------------------------------------------------------
# Layer 5: noise + zero-noise extrapolation
# --------------------------------------------------------------------------
def superconducting_like_noise(p1=3e-4, p2=8e-3, readout=1.5e-2):
    """Depolarizing after SX/X (p1) and on both wires after each CZ (p2);
    symmetric bit flip before measurement (readout). RZ is noiseless
    (virtual Z on superconducting hardware)."""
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


def native_inverses(tape):
    """Rewrite the inverse gates that folding creates back into the native set
    {CZ, SX, RZ, X}. Needed because the noisy device decomposes Adjoint(SX)
    into RZ/RY before the noise model sees it, so an unrewritten SX^dag would
    be noiseless and folding would not scale single-qubit noise.
    SX^dag = RZ(pi) SX RZ(pi) up to a global phase."""
    ops = []
    for op in tape.operations:
        w = op.wires
        if op.name == "Adjoint(SX)":
            ops += [qml.RZ(np.pi, w[0]), qml.SX(w[0]), qml.RZ(np.pi, w[0])]
        elif op.name == "Adjoint(PauliX)":
            ops.append(qml.PauliX(w[0]))
        elif op.name == "Adjoint(CZ)":
            ops.append(qml.CZ(w))
        elif op.name == "Adjoint(RZ)":
            ops.append(qml.RZ(-op.base.data[0], w[0]))
        else:
            ops.append(op)
    return tape.copy(operations=ops)


@qml.transform
def fold_global_native(tape, scale_factor):
    """qml.fold_global followed by native_inverses."""
    (t,), fn = qml.fold_global(tape, scale_factor)
    return [native_inverses(t)], fn


def run_zne(tape, dev, scale_factors=(1, 3, 5)):
    """qml.mitigate_with_zne with global folding + Richardson extrapolation.
    Returns (noisy value at scale 1, mitigated value, number of circuits)."""
    tapes, post = qml.mitigate_with_zne(tape, scale_factors=list(scale_factors),
                                        folding=fold_global_native,
                                        extrapolate=qml.richardson_extrapolate)
    res = qml.execute(tapes, dev)
    return float(res[0]), float(np.asarray(post(res))), len(tapes), [float(r) for r in res]


# --------------------------------------------------------------------------
# Layer 6: QEC (3-qubit bit-flip repetition code, reuses qfin)
# --------------------------------------------------------------------------
def encoded_body_err(n, p, E, W, error=None, correct=True):
    """Same encoded QAOA as qfin.encoded_body, but one error is injected in
    layer 1 between the phase separator and the mixer: error = ("X"|"Z", wire).
    X there commutes with the XXX mixer and is caught by the syndrome round;
    Z there is a logical Z (it flips the sign of the logical mixer angle) and
    the bit-flip code cannot see it."""
    obs = qml.dot([float(x) for x in W],
                  [qml.Z(data(int(a))) @ qml.Z(data(int(b))) for a, b in E])

    def body(params):
        for j in range(n):
            qml.Hadamard(data(j, 0))
            qml.CNOT([data(j, 0), data(j, 1)])
            qml.CNOT([data(j, 0), data(j, 2)])
        for layer in range(p):
            for (a, b), w in zip(E, W):
                qml.IsingZZ(-params[layer] * w, wires=[data(int(a)), data(int(b))])
            if error is not None and layer == 0:
                (qml.PauliX if error[0] == "X" else qml.PauliZ)(error[1])
            for j in range(n):
                qml.PauliRot(2 * params[p + layer], "XXX", wires=[data(j, 0), data(j, 1), data(j, 2)])
            syndrome_round(n, correct)
        return qml.expval(obs)

    return body


def encoded_run(n, p, E, W, params, error=None, correct=True):
    body = encoded_body_err(n, p, E, W, error, correct)
    f = qml.qjit(qml.qnode(qml.device("lightning.qubit", wires=5 * n))(body))
    return (float(W.sum()) - float(f(params))) / 2


# --------------------------------------------------------------------------
# Layer 7: fault-tolerant resource estimate
# --------------------------------------------------------------------------
T_NAMES = {"T", "Adjoint(T)"}


def clifford_t_counts(tape, epsilon):
    (ct,), _ = qml.clifford_t_decomposition(tape, epsilon=epsilon)
    names = [op.name for op in ct.operations]
    n_t = sum(nm in T_NAMES for nm in names)
    n_rot = sum(op.name in ("RZ", "RX", "RY", "PhaseShift") for op in
                _apply(qml.transforms.decompose, tape, gate_set=LOGICAL_SET).operations)
    t_depth = two_qubit_depth(ct, count=lambda op: op.name in T_NAMES)
    n_cliff = sum(nm not in T_NAMES and nm != "GlobalPhase" for nm in names)
    return dict(t_count=n_t, t_depth=t_depth, clifford=n_cliff, rotations=n_rot, gates=len(names))


def p_logical(d, p_phys, p_th=1e-2, A=0.1):
    """Fowler et al. 2012 (PRA 86, 032324): p_L ~ A (p/p_th)^((d+1)/2) per
    logical qubit per code cycle."""
    return A * (p_phys / p_th) ** ((d + 1) / 2)


def litinski_fast_block_tiles(n):
    """Tiles of Litinski's fast block (Quantum 3, 128 (2019)): 2n + sqrt(8n) + 1."""
    return int(math.ceil(2 * n + math.sqrt(8 * n) + 1))


def surface_code_estimate(n_logical, t_count, p_phys, target, t_cycle_us=1.0, d_max=51):
    """Smallest odd d such that the whole computation fails with probability
    <= target. Model (documented in the notebook):
      * T gates consumed one per logical tick of d code cycles (Litinski 2019)
      * failure ~ tiles * (t_count * d cycles) * p_L(d)
      * tiles = Litinski fast block, physical per tile = 2 d^2 - 1
      * magic-state factories NOT included (stated separately).
    """
    tiles = litinski_fast_block_tiles(n_logical)
    for d in range(3, d_max + 1, 2):
        cycles = t_count * d
        fail = tiles * cycles * p_logical(d, p_phys)
        if fail <= target:
            break
    phys_data = n_logical * (2 * d * d - 1)
    phys_tiles = tiles * (2 * d * d - 1)
    runtime_s = t_count * d * t_cycle_us * 1e-6
    return dict(d=d, tiles=tiles, phys_data_only=phys_data, phys_with_routing=phys_tiles,
                fail=fail, code_cycles=cycles, runtime_s=runtime_s)


def surface_code_estimate_fit(n_logical, t_count, target, A, Lam, t_cycle_us=1.0, d_max=51):
    """Same model as surface_code_estimate, but p_L(d) = A * Lam^(-(d+1)/2)
    comes from the Stim + PyMatching fit of layer 6 instead of the formula."""
    tiles = litinski_fast_block_tiles(n_logical)
    for d in range(3, d_max + 1, 2):
        fail = tiles * t_count * d * A * Lam ** (-(d + 1) / 2)
        if fail <= target:
            break
    return dict(d=d, tiles=tiles, phys_data_only=n_logical * (2 * d * d - 1),
                phys_with_routing=tiles * (2 * d * d - 1), fail=fail,
                runtime_s=t_count * d * t_cycle_us * 1e-6)


def rotation_depth(tape):
    """Layers of non-Clifford rotations in the logical {CNOT, RZ, RX, H} circuit."""
    t = _apply(qml.transforms.decompose, tape, gate_set=LOGICAL_SET)
    return two_qubit_depth(t, count=lambda op: op.name in ("RZ", "RX", "RY"))


# ==========================================================================
# Free multi-vendor tools for layers 4-7 (one job each)
# ==========================================================================
# ---- Layer 4: pytket (routing + optimisation) ----------------------------
def tk_qaoa_circuit(n, p, E, W, params):
    """QAOA circuit built directly in pytket. pytket angles are in half-turns:
    ZZPhase(a) = exp(-i pi a/2 ZZ) = IsingZZ(pi a); Rx(a) = RX(pi a)."""
    from pytket import Circuit
    c = Circuit(n)
    for i in range(n):
        c.H(i)
    for layer in range(p):
        for (a, b), w in zip(E, W):
            c.ZZPhase(float(-params[layer] * w / np.pi), int(a), int(b))
        for i in range(n):
            c.Rx(float(2 * params[p + layer] / np.pi), i)
    return c


def tk_compile(circ, coupling=None, optimise=True):
    """FullPeepholeOptimise (optional) -> DefaultMappingPass on the coupling map
    (placement + routing) -> rebase to {CZ, Rz, SX, X} -> RemoveRedundancies.
    Returns the pytket CompilationUnit (it keeps the final qubit map)."""
    from pytket import OpType
    from pytket.architecture import Architecture
    from pytket.passes import (AutoRebase, DefaultMappingPass, FullPeepholeOptimise,
                               RemoveRedundancies, SequencePass)
    from pytket.predicates import CompilationUnit
    cu = CompilationUnit(circ.copy())
    passes = [FullPeepholeOptimise()] if optimise else []
    if coupling is not None:
        passes.append(DefaultMappingPass(Architecture([tuple(map(int, e)) for e in coupling])))
    passes += [AutoRebase({OpType.CZ, OpType.Rz, OpType.SX, OpType.X}), RemoveRedundancies()]
    SequencePass(passes).apply(cu)
    return cu


def tk_stats(cu):
    from pytket import OpType
    c = cu.circuit
    return {"2q": c.n_gates_of_type(OpType.CZ), "2q_depth": c.depth_2q(), "depth": c.depth(),
            "sx": c.n_gates_of_type(OpType.SX) + c.n_gates_of_type(OpType.X),
            "rz": c.n_gates_of_type(OpType.Rz)}


def tk_to_tape(cu, E, W):
    """pytket circuit -> PennyLane tape in {CZ, SX, RZ, X} with the cost
    observable sum w Z_a Z_b placed on the FINAL physical qubits (routing may
    permute logical qubits; cu.final_map says where each one ends)."""
    from pytket import OpType, Qubit
    c = cu.circuit
    ix = {q: q.index[0] for q in c.qubits}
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
    fm = cu.final_map
    pos = lambda a: ix[fm[Qubit(int(a))]]
    obs = qml.dot([float(x) for x in W], [qml.Z(pos(a)) @ qml.Z(pos(b)) for a, b in E])
    return qml.tape.QuantumScript(ops, [qml.expval(obs)])


# ---- Layer 5: Mitiq ZNE with a PennyLane default.mixed executor ----------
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
    inserts (CZ^-1 = CZ, X^-0.5 = SX^dag = RZ(pi) SX RZ(pi) up to phase), so
    every folded gate stays native and noisy."""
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
    """mitiq.zne.execute_with_zne with fold_global + RichardsonFactory. The
    executor converts each folded cirq circuit back to a PennyLane tape and runs
    it on the noisy default.mixed device. Returns (noisy, mitigated, raw)."""
    from mitiq import zne
    executor = lambda c: float(qml.execute([cirq_to_tape(c, tape.measurements)], dev)[0])
    fac = zne.inference.RichardsonFactory(scale_factors=list(scale_factors))
    v = zne.execute_with_zne(tape_to_cirq(tape, n), executor, factory=fac,
                             scale_noise=zne.scaling.fold_global)
    raw = [float(x) for x in fac.get_expectation_values()]
    return raw[0], float(v), raw


# ---- Layer 6: Stim + PyMatching memory experiments -----------------------
def stim_memory(code, d, p, shots, seed=1):
    """Memory experiment (d rounds) with uniform circuit-level depolarizing noise
    p: DEPOLARIZE2(p) after every 2q gate, DEPOLARIZE1(p) on data each round,
    flip p before measurement and after reset. Decoded with PyMatching.
    Returns dict(fails, shots, per_shot, per_round)."""
    import pymatching
    import stim
    task = "repetition_code:memory" if code == "rep" else "surface_code:rotated_memory_z"
    c = stim.Circuit.generated(task, distance=d, rounds=d, after_clifford_depolarization=p,
                               before_round_data_depolarization=p,
                               before_measure_flip_probability=p, after_reset_flip_probability=p)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    det, obs = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    fails = int(np.sum(np.any(m.decode_batch(det) != obs, axis=1)))
    P = fails / shots
    return dict(fails=fails, shots=shots, per_shot=P, per_round=1 - (1 - P) ** (1 / d))


def fit_lambda(ds, per_round):
    """Fit p_L(d) = A * Lam^(-(d+1)/2) on points with at least one failure."""
    ds, y = np.asarray(ds, float), np.asarray(per_round, float)
    ok = y > 0
    slope, icpt = np.polyfit((ds[ok] + 1) / 2, np.log(y[ok]), 1)
    return float(np.exp(icpt)), float(np.exp(-slope))


# ---- Layer 7: Microsoft Resource Estimator (qdk / qsharp) ----------------
def ms_estimate(n_qubits, rotations, rot_depth, measurements, qubit="qubit_gate_ns_e3",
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
                factory_qubits=b["physicalQubitsForTfactories"], algo_qubits=b["physicalQubitsForAlgorithm"],
                logical_qubits=b["algorithmicLogicalQubits"], t_states=b["numTstates"],
                t_per_rot=b["numTsPerRotation"], logical_depth=b["logicalDepth"])


# ---- Scale curve ----------------------------------------------------------
def scale_instance(N, threshold=0.15, seed=7):
    """Same generator as layer 1 (3 sectors in proportion 3:3:2, same seed and
    threshold), so N = 8 reproduces the layer-1 instance exactly."""
    from qfin import edge_arrays, synthetic_returns
    a = int(round(3 * N / 8)); b = int(round(3 * N / 8)); c = N - a - b
    tk, R = synthetic_returns(sectors={"TECH": a, "ENGY": b, "FINL": c}, n_days=500, seed=seed)
    G, _ = correlation_graph(R, tk, threshold=threshold)
    E, W = edge_arrays(G)
    return G, E, W


def edge_color_depth(G):
    """Phase-separator depth: colours of a greedy edge colouring (<= Delta + 1 typically)."""
    if G.number_of_edges() == 0:
        return 0
    return max(nx.greedy_color(nx.line_graph(G), strategy="largest_first").values()) + 1


def scaling_figure(sc, NS, marks, path):
    """2 x 2 panels vs N (log y): times, routed CZ, ZNE shot overhead, FT qubits.
    Filled markers = measured / computed by the tool; hollow = extrapolated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    NS = list(NS)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    blue, orange, green, purple, grey = "#4C78A8", "#C48A1C", "#3E8E5E", "#7B5EA7", "#5A6070"

    def series(ax, key, color, label, extrap_key=None, scale=1.0, marker="o"):
        x = np.array(NS, float)
        y = np.array([sc[N][key] * scale for N in NS], float)
        ex = np.array([bool(sc[N].get(extrap_key, False)) if extrap_key else False for N in NS])
        ax.plot(x[~ex], y[~ex], "-", color=color, marker=marker, ms=6, lw=2, label=label)
        if ex.any():
            k = np.where(ex)[0]
            k0 = max(k[0] - 1, 0)
            ax.plot(x[k0:], y[k0:], "--", color=color, lw=1.5)
            ax.plot(x[ex], y[ex], marker, color=color, ms=7, mfc="white", mew=1.8, ls="none",
                    label=label + " (extrapolated)")

    # (a) time: classical vs one fault-tolerant shot
    ax = axs[0, 0]
    series(ax, "t_bf", blue, "brute force (exact)", "bf_extrap")
    series(ax, "t_ls", green, "20-start local search (heuristic)", marker="s")
    series(ax, "ft_run", purple, "one FT shot (Resource Estimator, e4)", marker="D")
    ys = [sc[N]["ft_run"] * marks["shots"] for N in NS]
    ax.plot(NS, ys, ":", color=purple, lw=2, label=f"{marks['shots']} FT shots (N=8 count, held fixed)")
    if marks.get("cross_bf"):
        ax.axvline(marks["cross_bf"], color=grey, ls=":", lw=1.2)
        ax.annotate(f"brute force > 1 FT shot from N = {marks['cross_bf']}\n(local search stays below {marks['shots']} shots)",
                    xy=(marks["cross_bf"], 1e-5), xytext=(40, 1e-8), fontsize=8, color=grey, va="bottom",
                    arrowprops=dict(arrowstyle="->", color=grey, lw=1))
    ax.set_yscale("log"); ax.set_ylim(1e-9, 1e27); ax.set_ylabel("seconds"); ax.set_title("Layer 2 vs 7: time", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left")

    # (b) routed two-qubit gates
    ax = axs[0, 1]
    series(ax, "cz", orange, "CZ after pytket line routing (p=2)", "cz_extrap")
    ax.axhline(marks["one_err"], color=grey, ls=":", lw=1.2)
    ax.text(60, marks["one_err"] * 1.25, f"~1 expected gate error ({marks['one_err']:.0f} CZ)",
            fontsize=8, color=grey)
    ax.set_yscale("log"); ax.set_ylabel("two-qubit gates"); ax.set_title("Layer 4: compilation", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left")

    # (c) ZNE shot overhead (model)
    ax = axs[1, 0]
    series(ax, "zne_log10", "#B0413E", "ZNE shot overhead (model, f per CZ from layer 5)", "cz_extrap")
    ax.set_ylim(0, 160)
    ax.axhline(marks["zne_lim"], color=grey, ls=":", lw=1.2)
    ax.text(60, marks["zne_lim"] + 3, "10^6 x shots", fontsize=8, color=grey)
    off = [N for N in NS if sc[N]["zne_log10"] > 160]
    if off:
        ax.text(off[0] + 3, 100, f"off scale from N = {off[0]}\n(N = {NS[-1]}: 10^{sc[NS[-1]]['zne_log10']:.0f})",
                fontsize=8, color=grey, va="top")
    ax.set_ylabel("log10(shots vs noiseless)"); ax.set_xlabel("assets N")
    ax.set_title("Layer 5: mitigation cost", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left")

    # (d) fault-tolerant footprint
    ax = axs[1, 1]
    series(ax, "ft_phys", purple, "physical qubits (incl. T factories)", marker="D")
    series(ax, "ft_t", "#7A7A7A", "T states", marker="^")
    ax.set_yscale("log"); ax.set_xlabel("assets N")
    ax.set_title("Layer 7: Resource Estimator (e4, 0.1% budget)", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")

    for a in axs.flat:
        a.grid(alpha=0.3, which="major"); a.set_xlim(0, NS[-1] + 5)
    fig.suptitle("Asset-split QAOA (p=2): cost per layer vs number of assets", fontsize=13, weight="bold")
    fig.text(0.5, 0.005, "Synthetic data; all computed on a laptop CPU. Hollow markers and dashed lines are "
             "extrapolations. No solution quality is modelled for N > 8.", ha="center", fontsize=8.5, color=grey)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Pipeline figure (1080 x 1350, EN / ES)
# --------------------------------------------------------------------------
TEXT = {
    "en": dict(
        title="One quantum application, eight layers",
        sub="Open-source tools to decide which quantum application is worth it, today and in the near future.",
        frame="The QPU is not a luxury: it is a tool, and you must understand when to use it.",
        foot="Synthetic data; everything simulated on a laptop CPU. Tag = where the layer runs in a hybrid deployment.",
        names=["Formulation", "Classical baseline", "Algorithm", "Compilation",
               "Noise + mitigation", "Error correction", "Fault-tolerant estimate", "Decision"],
    ),
    "es": dict(
        title="Una aplicación cuántica, ocho capas",
        sub="Herramientas de código abierto para decidir qué aplicación cuántica vale la pena, hoy y en el futuro cercano.",
        frame="La QPU no es un lujo: es una herramienta, y hay que entender en qué momento usarla.",
        foot="Datos sintéticos; todo simulado en la CPU de un portátil. Etiqueta = dónde corre la capa en un despliegue híbrido.",
        names=["Formulación", "Línea base clásica", "Algoritmo", "Compilación",
               "Ruido + mitigación", "Corrección de errores", "Estimación tolerante a fallos", "Decisión"],
    ),
}


def pipeline_figure(rows, lang, path):
    """rows: list of 8 (tool, number_text, runs_on) tuples already in `lang`.
    Line 1: layer name + tool (bold, layer colour); line 2: the number; tag: where it runs."""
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
    ax.text(60, 1240, tx["sub"], fontsize=11.5 if lang == "es" else 12.5, color=muted, va="center")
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
        # line 1: layer name; line 2: the TOOL (bold, coloured); line 3: the number
        ax.text(160, y + h - 24, name, fontsize=19, weight="bold", color=ink, va="center")
        ax.text(160, y + h / 2 - 2, tool, fontsize=21, weight="bold", color=edge[k], va="center")
        ax.text(160, y + 21, num, fontsize=15, color=ink, va="center")
        # where the layer runs in a hybrid deployment: a small pill, top right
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

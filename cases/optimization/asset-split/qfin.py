"""Helpers for the QAOA finance demo (PennyLane + Catalyst + JAX).

Problem: two-basket asset split as weighted MaxCut on an asset-correlation
graph (w_ij = rho_ij). Cutting a heavy edge puts two correlated assets in
different baskets, so each basket ends up diversified.

Triangle removal (TR): Wilkie, Gaidai, Ostrowski, Herrman, arXiv:2402.18412.
Random-edge-removal control: in the spirit of arXiv:2205.00118.
"""
from __future__ import annotations

import itertools
import time
from functools import partial

import catalyst
import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax
import pennylane as qml

jax.config.update("jax_enable_x64", True)

# --------------------------------------------------------------------------
# Data: seeded synthetic sector-factor model
# --------------------------------------------------------------------------
SECTORS = {"TECH": 3, "ENGY": 3, "FINL": 2}


def synthetic_returns(sectors=SECTORS, n_days=500, seed=7):
    """Daily returns from a 1-market + 1-sector-factor model.

    r_i(t) = b_m * M(t) + b_s * S_sector(i)(t) + eps_i(t)
    Loadings are drawn per asset, so correlations are heterogeneous.
    Returns (tickers, returns[n_days, n_assets]).
    """
    rng = np.random.default_rng(seed)
    tickers, sector_idx = [], []
    for k, (name, cnt) in enumerate(sectors.items()):
        for j in range(cnt):
            tickers.append(f"{name}{j + 1}")
            sector_idx.append(k)
    n = len(tickers)
    market = rng.normal(0, 0.010, n_days)
    sect = rng.normal(0, 0.012, (len(sectors), n_days))
    b_m = rng.uniform(0.3, 0.9, n)
    b_s = rng.uniform(0.4, 1.2, n)
    eps = rng.normal(0, 0.011, (n, n_days))
    r = np.array([b_m[i] * market + b_s[i] * sect[sector_idx[i]] + eps[i] for i in range(n)])
    return tickers, r.T


def correlation_graph(returns, tickers, threshold=0.2):
    """Graph with an edge (i, j, weight=rho_ij) for every rho_ij > threshold."""
    rho = np.corrcoef(returns.T)
    G = nx.Graph()
    G.add_nodes_from(range(len(tickers)))
    for i, j in itertools.combinations(range(len(tickers)), 2):
        if rho[i, j] > threshold:
            G.add_edge(i, j, weight=float(rho[i, j]))
    return G, rho


def edge_arrays(G):
    e = np.array([[u, v] for u, v in G.edges()], dtype=np.int64).reshape(-1, 2)
    w = np.array([G[u][v]["weight"] for u, v in G.edges()], dtype=np.float64)
    return e, w


def triangles(G):
    return [c for c in nx.enumerate_all_cliques(G) if len(c) == 3]


# --------------------------------------------------------------------------
# Classical reference
# --------------------------------------------------------------------------
def cut_values_all(n, edges, w):
    """Cut value of all 2^n bitstrings (wire 0 = most significant bit)."""
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    diff = bits[:, edges[:, 0]] != bits[:, edges[:, 1]]
    return diff @ w, bits


def brute_force(n, edges, w):
    vals, bits = cut_values_all(n, edges, w)
    k = int(np.argmax(vals))
    return float(vals[k]), bits[k]


# --------------------------------------------------------------------------
# Edge removal
# --------------------------------------------------------------------------
def triangle_removal(G):
    """Greedy TR: repeatedly drop the edge that sits in the most triangles
    (ties broken by smallest |weight|) until the graph is triangle-free."""
    H = G.copy()
    removed = []
    while True:
        tri = triangles(H)
        if not tri:
            return H, removed
        count = {}
        for a, b, c in tri:
            for e in ((a, b), (a, c), (b, c)):
                e = tuple(sorted(e))
                count[e] = count.get(e, 0) + 1
        best = max(count, key=lambda e: (count[e], -abs(H[e[0]][e[1]]["weight"])))
        H.remove_edge(*best)
        removed.append(best)


def random_removal(G, k, seed):
    rng = np.random.default_rng(seed)
    H = G.copy()
    edges = list(H.edges())
    for i in rng.choice(len(edges), size=k, replace=False):
        H.remove_edge(*edges[i])
    return H


# --------------------------------------------------------------------------
# QAOA circuits
#   cost      C = sum_ij w_ij (1 - Z_i Z_j) / 2
#   phase     exp(-i g C)  ->  IsingZZ(-g w_ij) on (i, j)  (up to global phase)
#   mixer     exp(-i b sum X) -> RX(2b) on every qubit
# The phase separator may use a reduced edge set; the objective is always the
# FULL cost.
# --------------------------------------------------------------------------
def cost_observable(edges, w):
    """sum_ij w_ij Z_i Z_j  (so <C> = (sum w - <obs>) / 2)."""
    return qml.dot([float(x) for x in w], [qml.Z(int(a)) @ qml.Z(int(b)) for a, b in edges])


def make_qjit_value_and_grad(n, p, cost_edges, cost_w):
    """qjit-compiled (value, grad) of -<C_full>. Phase-separator edges/weights
    are runtime arrays (padded to fixed length), so one compile serves full,
    TR and random-removal circuits at a given p."""
    obs = cost_observable(cost_edges, cost_w)
    wsum = float(np.sum(cost_w))
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def circuit(params, pe, pw):
        for i in range(n):
            qml.Hadamard(i)
        for layer in range(p):
            g, b = params[layer], params[p + layer]

            @catalyst.for_loop(0, pe.shape[0], 1)
            def phase(k):
                qml.IsingZZ(-g * pw[k], wires=[pe[k, 0], pe[k, 1]])

            phase()
            for i in range(n):
                qml.RX(2 * b, wires=i)
        return qml.expval(obs)

    # Differentiate the QNode itself: wrapping it in a Python lambda before
    # catalyst.value_and_grad crashes the Catalyst 0.15 compiler for p >= 2.
    # Minimising <sum w ZZ> is equivalent to maximising <C> = (sum w - <.>)/2.
    @qml.qjit
    def vg(params, pe, pw):
        return catalyst.value_and_grad(circuit, argnums=0)(params, pe, pw)

    @qml.qjit
    def value(params, pe, pw):
        return circuit(params, pe, pw)

    def expected_cut(params, pe, pw):
        return (wsum - float(value(params, pe, pw))) / 2

    return vg, expected_cut


def make_python_value_and_grad(n, p, cost_edges, cost_w, phase_edges, phase_w):
    """Non-qjit baseline: same circuit, Python-level QNode + jax.value_and_grad."""
    obs = cost_observable(cost_edges, cost_w)
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, interface="jax", diff_method="adjoint")
    def circuit(params):
        for i in range(n):
            qml.Hadamard(i)
        for layer in range(p):
            for (a, b_), w in zip(phase_edges, phase_w):
                qml.IsingZZ(-params[layer] * w, wires=[int(a), int(b_)])
            for i in range(n):
                qml.RX(2 * params[p + layer], wires=i)
        return qml.expval(obs)

    return jax.value_and_grad(circuit)


def pad_edges(edges, w, length):
    """Pad phase edges with weight-0 dummies (IsingZZ(0) = identity)."""
    k = length - len(edges)
    pe = np.vstack([edges, np.tile([[0, 1]], (k, 1))]) if k > 0 else edges
    pw = np.concatenate([w, np.zeros(k)]) if k > 0 else w
    return jnp.asarray(pe, dtype=jnp.int64), jnp.asarray(pw)


def ramp_init(p, dt):
    """Linear-ramp initialisation (gamma rises, beta falls)."""
    s = (np.arange(p) + 0.5) / p
    return jnp.asarray(np.concatenate([s * dt, (1 - s) * dt / 2]))


def optimize(vg, params, pe, pw, steps=150, lr=0.05):
    opt = optax.adam(lr)
    state = opt.init(params)
    hist = []
    for _ in range(steps):
        v, g = vg(params, pe, pw)
        upd, state = opt.update(g, state)
        params = optax.apply_updates(params, upd)
        hist.append(float(v))
    return params, hist


def best_of_starts(vg, expected_cut, p, pe, pw, dts=(0.5, 1.0, 2.0), steps=150, lr=0.05):
    best = None
    for dt in dts:
        prm, _ = optimize(vg, ramp_init(p, dt), pe, pw, steps, lr)
        c = expected_cut(prm, pe, pw)
        if best is None or c > best[0]:
            best = (c, prm)
    return best


def time_it(fn, *args, repeat=20):
    out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(repeat):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / repeat


# --------------------------------------------------------------------------
# Resource counts (qml.specs after decomposition to CNOT + 1q gates)
# --------------------------------------------------------------------------
GATE_SET = {"CNOT", "RZ", "RX", "RY", "Hadamard", "PauliX", "MidMeasureMP", "Conditional"}


def _specs_row(qnode_fn, n_wires, *args):
    dev = qml.device("default.qubit", wires=n_wires)
    q = partial(qml.transforms.decompose, gate_set=GATE_SET)(qml.qnode(dev)(qnode_fn))
    r = qml.specs(q)(*args).resources
    gc = dict(r.gate_counts)
    return {
        "physical_qubits": n_wires,
        "two_qubit_gates": int(gc.get("CNOT", 0)),
        "depth": int(r.depth),
        "total_gates": int(r.num_gates),
        "mid_circuit_meas": int(gc.get("MidMeasureMP", 0)),
        "gate_counts": gc,
    }


def unencoded_body(n, p, phase_edges, phase_w, cost_edges, cost_w):
    obs = cost_observable(cost_edges, cost_w)

    def body(params):
        for i in range(n):
            qml.Hadamard(i)
        for layer in range(p):
            for (a, b), w in zip(phase_edges, phase_w):
                qml.IsingZZ(-params[layer] * w, wires=[int(a), int(b)])
            for i in range(n):
                qml.RX(2 * params[p + layer], wires=i)
        return qml.expval(obs)

    return body


# --------------------------------------------------------------------------
# 3-qubit bit-flip repetition code
#   logical j -> data wires 3j, 3j+1, 3j+2 ; ancillas 3n+2j, 3n+2j+1
#   |+>_L = (|000> + |111>)/sqrt2       (H then two CNOTs)
#   Z_L  = Z on any data qubit  -> logical ZZ = one physical IsingZZ  (cheap)
#   X_L  = XXX                  -> logical RX = exp(-i b XXX)        (costly)
#   one syndrome round (Z0Z1, Z1Z2) + classically controlled X per layer
# --------------------------------------------------------------------------
def data(j, k=0):
    return 3 * j + k


def anc(n, j, k):
    return 3 * n + 2 * j + k


def syndrome_round(n, correct=True):
    for j in range(n):
        a0, a1 = anc(n, j, 0), anc(n, j, 1)
        qml.CNOT([data(j, 0), a0])
        qml.CNOT([data(j, 1), a0])
        qml.CNOT([data(j, 1), a1])
        qml.CNOT([data(j, 2), a1])
        m0 = qml.measure(a0, reset=True)
        m1 = qml.measure(a1, reset=True)
        if correct:
            qml.cond(m0 & ~m1, qml.PauliX)(data(j, 0))
            qml.cond(m0 & m1, qml.PauliX)(data(j, 1))
            qml.cond(~m0 & m1, qml.PauliX)(data(j, 2))


def encoded_body(n, p, phase_edges, phase_w, cost_edges, cost_w, flip=None, correct=True):
    """flip = (layer, physical_wire): inject an X error after that layer's mixer,
    before its syndrome round."""
    obs = qml.dot(
        [float(x) for x in cost_w],
        [qml.Z(data(int(a))) @ qml.Z(data(int(b))) for a, b in cost_edges],
    )

    def body(params):
        for j in range(n):
            qml.Hadamard(data(j, 0))
            qml.CNOT([data(j, 0), data(j, 1)])
            qml.CNOT([data(j, 0), data(j, 2)])
        for layer in range(p):
            for (a, b), w in zip(phase_edges, phase_w):
                qml.IsingZZ(-params[layer] * w, wires=[data(int(a)), data(int(b))])
            for j in range(n):
                qml.PauliRot(2 * params[p + layer], "XXX", wires=[data(j, 0), data(j, 1), data(j, 2)])
            if flip is not None and flip[0] == layer:
                qml.PauliX(flip[1])
            syndrome_round(n, correct)
        return qml.expval(obs)

    return body


def budget_rows(n, p, phase_edges, phase_w, cost_edges, cost_w):
    params = np.full(2 * p, 0.3)
    unenc = _specs_row(unencoded_body(n, p, phase_edges, phase_w, cost_edges, cost_w), n, params)
    enc = _specs_row(encoded_body(n, p, phase_edges, phase_w, cost_edges, cost_w), 5 * n, params)
    return unenc, enc

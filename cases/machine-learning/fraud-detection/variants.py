"""Variants of the quantum component, used as a second stage after XGBoost.

python variants.py run <variant> <out.json>     one variant, 8 training subsamples
python variants.py collect <out.json> ...       merge the runs into variants.json
python variants.py more-qubits <out.json> ...   merge the MORE_QUBITS runs into more_qubits.json
python variants.py pilot <directory>            OpenQASM circuits for a hardware pilot (nothing is submitted)

Rule, fixed on 2026-12-21 before running the variants:
- Hardware candidate, from validation only: CZ on a line < 125, QPU time per transaction < 0.1 s, and mean
  validation PR-AUC with device noise at most 0.02 below ideal; among those, the highest one with device noise.
  (The 125 was 1 / P2. It counts one error chance per CZ, but the noise model has two, so one expected error
  comes after about 62 CZ. The rule is kept as it was fixed; 62 selects the same designs.)
- Quality check, on test: XGBoost + variant beats XGBoost alone, XGBoost + logistic regression and
  XGBoost + RBF-SVM, each with positive mean gain and in at least 7 of 8 subsamples.
- PARTIAL-GO: every check passes except "a CPU cannot simulate it". GO: every check passes.

Follow-up, fixed on 2026-12-22 before running it: MORE_QUBITS repeats the selected design with 8, 10 and 12
qubits, same subsamples and quality check. It is exploratory (the test set was already used), so it does not
replace the candidate. "More qubits help" needs the quality check to pass, ideal or noisy, at one of these sizes.

Noisy fidelity kernels use K(a, b) = Tr[rho_a rho_b]: local depolarizing noise is
self-adjoint, and it is split evenly before and after each entangling layer, so the
noisy inverse circuit is the adjoint of the noisy forward circuit. This lumps the
gate-level noise of the compiled circuit (same CZ and SX counts) per layer.
"""
import json
import sys
import time

import numpy as np

import pipeline as pl

P1, P2, RO = 3e-4, 8e-3, 1.5e-2     # P2 acts on each of the two qubits after a CZ
SHOTS, SEEDS, BAND = 1000, range(8), 0.01
BWS, CS = (0.1, 0.3, 1.0), (0.1, 1.0, 10.0)
# name: (kernel, k, repeats, pairs)
VARIANTS = {
    "fid-all-r2-k4": ("fidelity", 4, 2, "all"), "fid-line-r2-k4": ("fidelity", 4, 2, "line"),
    "fid-line-r1-k4": ("fidelity", 4, 1, "line"), "proj-all-r2-k4": ("projected", 4, 2, "all"),
    "proj-line-r2-k4": ("projected", 4, 2, "line"), "proj-line-r1-k4": ("projected", 4, 1, "line"),
    "fid-line-r2-k6": ("fidelity", 6, 2, "line"), "proj-line-r2-k6": ("projected", 6, 2, "line"),
}


MORE_QUBITS = {f"proj-line-r2-k{k}": ("projected", k, 2, "line") for k in (8, 10, 12)}


def clean_run(cz):
    """Chance that none of `cz` gates has an error: each CZ leaves an error on either qubit with probability P2."""
    return (1 - P2) ** (2 * cz)


def cone_size(kernel, k, reps, kind):
    """Largest number of qubits one circuit output depends on. One-qubit observables on a line see only
    `reps` neighbors on each side; a fidelity needs all k qubits. If this is small, a CPU can compute every
    output exactly for any k. A large value is necessary, not sufficient, for a circuit to be hard."""
    return min(k, 2 * reps + 1) if kernel == "projected" and kind == "line" else k


def pairs_of(k, kind):
    return [(i, j) for i in range(k) for j in range(i + 1, k) if kind == "all" or j == i + 1]


def circuit(a, b, k, reps, kind):
    """U(a), followed by U(b)^dagger when b is given (pytket)."""
    from pytket import Circuit
    def U(x):
        c = Circuit(k)
        for _ in range(reps):
            for i in range(k):
                c.H(i)
            for i in range(k):
                c.Rz(float(x[i]) / np.pi, i)
            for i, j in pairs_of(k, kind):
                c.ZZPhase(float(x[i] * x[j]) / np.pi, i, j)
        return c
    c = U(a)
    if b is not None:
        c.append(U(b).dagger())
    return c


def depolarize(r, k, qs, lam):
    """rho -> (1 - lam) rho + lam Tr_qs(rho) x I/d on a batch of density matrices."""
    n, D = len(r), 2 ** k
    t = r.reshape((n,) + (2,) * (2 * k))
    for_mix = t
    for q in qs:
        m = for_mix.copy()
        ix = lambda u, v: tuple([slice(None)] + [u if a == q else v if a == k + q else slice(None) for a in range(2 * k)])
        avg = (for_mix[ix(0, 0)] + for_mix[ix(1, 1)]) / 2
        m[ix(0, 0)] = avg; m[ix(1, 1)] = avg; m[ix(0, 1)] = 0; m[ix(1, 0)] = 0
        for_mix = m
    return ((1 - lam) * t + lam * for_mix).reshape(n, D, D)


def density(X, k, reps, kind, p1=0.0, p2=0.0, cz_per_zz=2.0, sx_per_qubit=4.0, readout=0.0, degree=None):
    n, D = len(X), 2 ** k
    bits = (np.arange(D)[:, None] >> np.arange(k - 1, -1, -1)) & 1
    z = 1 - 2 * bits
    H = np.array([[1.0]])
    for _ in range(k):
        H = np.kron(H, np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    pr = pairs_of(k, kind)
    phase = X @ z.T
    for i, j in pr:
        phase = phase + (X[:, i] * X[:, j])[:, None] * (z[:, i] * z[:, j])[None]
    d = np.exp(-0.5j * phase).astype(np.complex64)
    p0 = np.prod(np.where(bits == 0, 1 - readout, readout), axis=1)
    r = np.broadcast_to(np.diag(p0), (n, D, D)).astype(np.complex64)
    H = H.astype(np.complex64)
    # survival of a one-qubit Bloch vector over half a layer
    degree = np.bincount(np.ravel(pr), minlength=k) if degree is None else degree
    lam = [1 - (1 - 4 * p2 / 3) ** (cz_per_zz * g / 2) * (1 - 4 * p1 / 3) ** (sx_per_qubit / 2) for g in degree]

    def half_noise(r):
        if p2:
            for q in range(k):
                r = depolarize(r, k, [q], lam[q])
        return r
    for _ in range(reps):
        r = half_noise(H @ r @ H)
        r = d[:, :, None] * r * d.conj()[:, None, :]
        r = half_noise(r)
    return r


def bloch(r, k):
    """<X>, <Y>, <Z> of every qubit: the features of the projected kernel."""
    n, t, out = len(r), r.reshape((len(r),) + (2,) * (2 * k)), []
    for q in range(k):
        rest = [a for a in range(k) if a != q]
        m = np.transpose(t, [0, 1 + q, 1 + k + q] + [1 + a for a in rest] + [1 + k + a for a in rest])
        m = np.trace(m.reshape(n, 2, 2, 2 ** (k - 1), 2 ** (k - 1)), axis1=3, axis2=4)
        out += [2 * m[:, 0, 1].real, -2 * m[:, 0, 1].imag, (m[:, 0, 0] - m[:, 1, 1]).real]
    return np.column_stack(out)


def bloch_line(X, k, reps, **noise):
    """Same values as bloch(density(...)) for a line, from windows of at most 2 * reps + 1 qubits."""
    out = []
    for q in range(k):
        a, b = max(0, q - reps), min(k, q + reps + 1)
        degree = [(i > 0) + (i < k - 1) for i in range(a, b)]
        e = bloch(density(X[:, a:b], b - a, reps, "line", degree=degree, **noise), b - a)
        out.append(e[:, 3 * (q - a):3 * (q - a) + 3])
    return np.column_stack(out)


def noise_args(k, reps, kind, x, b=None):
    """Noise per layer from the compiled circuit that would run (b given: U(x) U(b)^dagger)."""
    from pytket import OpType
    cu = pl.tk_compile(circuit(x, b, k, reps, kind), pl.line_map(k))
    layers = reps * (1 if b is None else 2)
    return dict(p1=P1, p2=P2, cz_per_zz=pl.tk_stats(cu)["2q"] / (layers * len(pairs_of(k, kind))),
                sx_per_qubit=cu.circuit.n_gates_of_type(OpType.SX) / (layers * k))


def main(name, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    t0 = time.time()
    kernel, k, reps, kind = {**VARIANTS, **MORE_QUBITS}[name]
    df = pl.load_transactions(); y = df["Class"].to_numpy()
    tr, va, te = pl.time_split(len(df))
    P, _ = pl.pca_features(df, tr, k); P = np.asarray(P)
    v = pl.validation_subsample(y, va)
    cols = pl.PCA_INPUT + ["Time"]
    XF = df[cols].to_numpy(); XF = StandardScaler().fit(XF[tr]).transform(XF)
    _, f, _ = pl.fit_classical("xgboost", XF[tr], y[tr], XF[v], y[v], n_jobs=2)
    lo = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    xv, xt = lo(f(XF[va]).astype(float)), lo(f(XF[te]).astype(float))
    th = np.quantile(xv, 1 - BAND); bv, bt = np.where(xv >= th)[0], np.where(xt >= th)[0]
    parts = {"v": P[v], "bv": P[va[bv]], "bt": P[te[bt]]}
    qs = {s: pl.quantum_subsample(y, tr, seed=s) for s in SEEDS}
    x0 = P[qs[0][0]]; x1 = P[qs[0][1]]
    comp = pl.tk_stats(pl.tk_compile(circuit(x0, x1 if kernel == "fidelity" else None, k, reps, kind), pl.line_map(k)))
    na = noise_args(k, reps, kind, x0, x1 if kernel == "fidelity" else None)
    rng = np.random.default_rng(0)

    def rep(X, noisy, right=False):
        a = dict(na) if noisy else {}
        R = []
        for i in range(0, len(X), 1000):
            if kernel == "fidelity":
                r = density(X[i:i + 1000], k, reps, kind, readout=RO if noisy and right else 0.0, **a)
                R.append(r.reshape(len(r), -1))
            else:
                e = (bloch_line(X[i:i + 1000], k, reps, **a) if name in MORE_QUBITS
                     else bloch(density(X[i:i + 1000], k, reps, kind, **a), k))
                if noisy:
                    e = 2 * rng.binomial(SHOTS, np.clip((1 + (1 - 2 * RO) * e) / 2, 0, 1)) / SHOTS - 1
                R.append(e)
        return np.concatenate(R)

    def gram(A, B, noisy):
        K = np.clip((A @ B.conj().T).real.astype(float), 0, 1)
        return rng.binomial(SHOTS, K) / SHOTS if noisy else K

    def stack(sv, st):
        A = np.column_stack([xv[bv]] + sv); B = np.column_stack([xt[bt]] + st)
        sc = StandardScaler().fit(A)
        m = LogisticRegression(max_iter=2000).fit(sc.transform(A), y[va[bv]])
        z = m.decision_function(sc.transform(B)); full = xt.copy(); full[bt] = xt.max() + 1 + z - z.min()
        return pl.pr_auc(y[te], full)

    rows = {s: {"seed": s, "xgb": pl.pr_auc(y[te], xt)} for s in SEEDS}
    for s in SEEDS:
        for n in ("logreg", "rbf-svm"):
            h = pl.fit_classical(n, P[qs[s]], y[qs[s]], P[v], y[v], n_jobs=2)[1]
            rows[s]["+" + n] = stack([h(parts["bv"])], [h(parts["bt"])])
    for noisy in (False, True):
        c = "device" if noisy else "ideal"; best = {}
        for bw in BWS:
            E = {n: rep(bw * X, noisy) for n, X in parts.items()}
            for s in SEEDS:
                Xq, yq = bw * P[qs[s]], y[qs[s]]
                T = rep(Xq, noisy, right=True)
                if kernel == "fidelity":
                    K = gram(rep(Xq, noisy), T, noisy); K = np.triu(K, 1); K = K + K.T + np.eye(len(K))
                    G = {n: gram(A, T, noisy) for n, A in E.items()}
                else:
                    K, G = T, E
                for Cc in CS:
                    m = SVC(kernel="precomputed" if kernel == "fidelity" else "rbf", C=Cc, class_weight="balanced").fit(K, yq)
                    val = pl.pr_auc(y[v], m.decision_function(G["v"]))
                    if s not in best or val > best[s][0]:
                        best[s] = (val, bw, Cc, len(m.support_), m.decision_function(G["bv"]), m.decision_function(G["bt"]))
        for s in SEEDS:
            val, bw, Cc, nsv, a, b = best[s]
            rows[s][c] = dict(val=val, bw=bw, C=Cc, nsv=nsv, cascade=stack([a], [b]))
    nsv = float(np.mean([rows[s]["device"]["nsv"] for s in SEEDS]))
    circuits = nsv if kernel == "fidelity" else 3
    ts = pl.shot_time_s(comp["depth"])
    json.dump(dict(name=name, kernel=kernel, k=k, reps=reps, pairs=kind, cz=comp["2q"], depth=comp["depth"], shots=SHOTS,
                   circuits_per_tx=circuits, t_tx=circuits * SHOTS * ts, n_band_val=len(bv), n_band_test=len(bt),
                   fraud_band_val=int(y[va[bv]].sum()), fraud_band_test=int(y[te[bt]].sum()),
                   rows=list(rows.values()), wall_s=time.time() - t0), open(out, "w"), indent=1)


def summary(d):
    """Means over the subsamples, the selection rule and the quality check of one variant."""
    R = d["rows"]
    val = {c: float(np.mean([r[c]["val"] for r in R])) for c in ("ideal", "device")}
    out = {k: d[k] for k in ("name", "kernel", "k", "reps", "pairs", "cz", "depth", "shots", "circuits_per_tx", "t_tx")}
    out.update(val_ideal=val["ideal"], val_device=val["device"],
               eligible=bool(d["cz"] < 125 and d["t_tx"] < pl.LATENCY_BUDGET_S and val["device"] >= val["ideal"] - 0.02))
    base = {b: np.array([r[b] for r in R]) for b in ("xgb", "+logreg", "+rbf-svm")}
    out["controls"] = {b: float(x.mean()) for b, x in base.items()}
    for c in ("ideal", "device"):
        q = np.array([r[c]["cascade"] for r in R])
        gain = {b: [float((q - x).mean()), int((q > x).sum())] for b, x in base.items()}
        out[c] = dict(pr_auc=float(q.mean()), sd=float(q.std(ddof=1)), gain_wins=gain,
                      quality=all(g > 0 and w >= 7 for g, w in gain.values()))
    return out


def collect(paths):
    runs = [json.load(open(p)) for p in paths]
    assert {r["name"] for r in runs} == set(VARIANTS), "one run per variant is required"
    runs.sort(key=lambda r: list(VARIANTS).index(r["name"]))
    S = [summary(r) for r in runs]
    best = max((s for s in S if s["eligible"]), key=lambda s: s["val_device"])["name"]
    json.dump(dict(candidate=best, band=BAND, n_subsamples=len(SEEDS), summary=S, runs=runs),
              open("variants.json", "w"), indent=1)
    print("candidate:", best)


def more_qubits(paths):
    runs = sorted((json.load(open(p)) for p in paths), key=lambda r: r["k"])
    assert [r["name"] for r in runs] == list(MORE_QUBITS), "one run per size is required"
    json.dump(dict(summary=[summary(r) for r in runs], runs=runs), open("more_qubits.json", "w"), indent=1)


def pilot(out, n=40, bw=0.1):
    """n training transactions (half frauds) x 3 bases on the candidate circuit, with expected values.
    Accept the device if RMS(device - ideal) <= 1.5 x RMS(model with shots - ideal)."""
    import os
    from pytket import Circuit
    from pytket.qasm import circuit_to_qasm_str
    name = json.load(open("variants.json"))["candidate"]
    kernel, k, reps, kind = VARIANTS[name]
    assert kernel == "projected"
    df = pl.load_transactions(); y = df["Class"].to_numpy()
    tr, _, _ = pl.time_split(len(df))
    P, _ = pl.pca_features(df, tr, k)
    q = pl.quantum_subsample(y, tr, seed=0)
    idx = np.concatenate([q[y[q] == c][: n // 2] for c in (1, 0)])
    X = bw * np.asarray(P)[idx]
    ideal = bloch(density(X, k, reps, kind), k)
    model = (1 - 2 * RO) * bloch(density(X, k, reps, kind, **noise_args(k, reps, kind, X[0])), k)
    rng = np.random.default_rng(0)
    shots = 2 * rng.binomial(SHOTS, np.clip((1 + model) / 2, 0, 1)) / SHOTS - 1
    os.makedirs(out, exist_ok=True)
    for t, x in enumerate(X):
        for b in "XYZ":
            c = Circuit(k, k)
            c.append(circuit(x, None, k, reps, kind))
            for i in range(k):
                if b == "Y":
                    c.Sdg(i)
                if b != "Z":
                    c.H(i)
            for i in range(k):
                c.Measure(i, i)
            with open(os.path.join(out, f"tx{t:02d}_{b}.qasm"), "w") as f:
                f.write(circuit_to_qasm_str(pl.tk_compile(c, pl.line_map(k)).circuit))
    rms = lambda a: float(np.sqrt(np.mean((a - ideal) ** 2)))
    json.dump(dict(variant=name, bandwidth=bw, shots=SHOTS, circuits=3 * n, order="X, Y, Z of qubit 0, then qubit 1, ...",
                   bits="classical bit i = feature i", accept_rms=1.5 * rms(shots), model_rms=rms(shots),
                   ideal=ideal.tolist(), model=model.tolist()), open(os.path.join(out, "expected.json"), "w"))
    print(f"{3 * n} circuits in {out}; model RMS {rms(shots):.4f}, accept if RMS <= {1.5 * rms(shots):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "collect":
        collect(sys.argv[2:])
    elif sys.argv[1] == "more-qubits":
        more_qubits(sys.argv[2:])
    elif sys.argv[1] == "pilot":
        pilot(sys.argv[2])
    else:
        raise SystemExit(__doc__)

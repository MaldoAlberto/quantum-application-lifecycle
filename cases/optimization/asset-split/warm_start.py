"""QAOA as a start generator for the classical local search of this case.

python warm_start.py run <N> <seed,seed,...> <out.json>   some instances of one size
python warm_start.py collect <out.json> ...               merge the runs into warm_start.json

Rule, fixed on 2026-12-23 before running it:
- Metric: probability that ONE start followed by 1-flip local search reaches the optimum, computed over all 2^N splits.
- PARTIAL-GO (the method helps, on a simulator): QAOA with device noise beats random starts AND Goemans-Williamson
  starts, with positive mean gain and in at least 8 of 10 instances, at N = 12 and at N = 16. Otherwise NO-GO.
- For each instance the better of p = 1 and p = 2 counts, which favors QAOA.
- Noise: F * ideal + (1 - F) * uniform, with F = (1 - 0.008)^(2 CZ) and the CZ count routed on a line by pytket.

Goemans-Williamson starts: low-rank solution of the semidefinite relaxation, then random hyperplanes (4,000 samples).
"""
import json
import sys

import numpy as np

P2, SIZES, SEEDS = 8e-3, (8, 12, 16), range(10)


def adjacency(N, E, W):
    A = np.zeros((N, N))
    A[E[:, 0], E[:, 1]] = W
    return A + A.T


def all_splits(N):
    return ((np.arange(2 ** N)[:, None] >> np.arange(N - 1, -1, -1)) & 1) * 2 - 1


def cuts(Z, A):
    return (A.sum() / 2 - 0.5 * np.einsum("ij,ij->i", Z @ A, Z)) / 2


def local_search(Z, A):
    """1-flip local search of every row at once, same sweep order as pipeline._local_search."""
    Z, changed = Z.astype(float), True
    while changed:
        changed = False
        for i in range(len(A)):
            flip = Z[:, i] * (Z @ A[i]) > 1e-12
            if flip.any():
                Z[flip, i] *= -1
                changed = True
    return Z


def qaoa_probabilities(x, cost, N):
    """x = (gamma_1, beta_1, gamma_2, beta_2, ...); returns the probability of every split."""
    psi = np.full(2 ** N, 2 ** (-N / 2), complex)
    for g, b in np.reshape(x, (-1, 2)):
        psi = psi * np.exp(-1j * g * cost)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(N):
            t = psi.reshape(2 ** q, 2, -1)
            psi = np.stack([c * t[:, 0] + s * t[:, 1], s * t[:, 0] + c * t[:, 1]], 1).reshape(-1)
    return np.abs(psi) ** 2


def goemans_williamson(A, rng, rank=6, sweeps=300, samples=4000):
    """Indices of the splits given by random hyperplanes."""
    N = len(A)
    V = rng.normal(size=(N, rank))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(sweeps):
        for i in range(N):
            g = -A[i] @ V
            if np.linalg.norm(g) > 0:
                V[i] = g / np.linalg.norm(g)
    return (V @ rng.normal(size=(rank, samples)) > 0).T.astype(int) @ (1 << np.arange(N - 1, -1, -1))


def noisy(success, uniform, cz):
    F = (1 - P2) ** (2 * cz)
    return F * success + (1 - F) * uniform


def instance(N, seed):
    from scipy.optimize import minimize
    import pipeline as pl
    _, E, W = pl.scale_instance(N, seed=seed)
    E, W = np.asarray(E), np.asarray(W)
    A, Z = adjacency(N, E, W), all_splits(N)
    C = cuts(Z, A)
    best = C.max()
    ok = np.isclose(cuts(local_search(Z, A), A), best, atol=1e-9)
    cost = C / W.sum() * len(W) ** 0.5
    rng, x_prev = np.random.default_rng(seed), None
    r = dict(N=N, seed=seed, edges=len(E), random=float(ok.mean()))
    for p in (1, 2):
        starts = [rng.uniform(-0.8, 0.8, 2 * p) for _ in range(3)] + ([np.r_[x_prev, 0, 0]] if p > 1 else [])
        opt = min((minimize(lambda x: -qaoa_probabilities(x, cost, N) @ C, x0, method="Nelder-Mead",
                            options=dict(maxiter=120 if N == 16 else 250)) for x0 in starts), key=lambda o: o.fun)
        x_prev, P = opt.x, qaoa_probabilities(opt.x, cost, N)
        circuit = pl.tk_qaoa_circuit(N, p, E, W, np.r_[opt.x[::2], opt.x[1::2]])
        cz = int(pl.tk_stats(pl.tk_compile(circuit, [(i, i + 1) for i in range(N - 1)]))["2q"])
        r[f"p{p}"] = dict(ratio=float(P @ C / best), cz=cz, ideal=float(P[ok].sum()), noisy=float(noisy(P[ok].sum(), ok.mean(), cz)))
    r["gw"] = float(ok[goemans_williamson(A, rng)].mean())
    return r


def summary(rows):
    out = []
    for N in SIZES:
        R = [r for r in rows if r["N"] == N]
        q = np.array([max(r["p1"]["noisy"], r["p2"]["noisy"]) for r in R])
        d = dict(N=N, instances=len(R), random=float(np.mean([r["random"] for r in R])), gw=float(np.mean([r["gw"] for r in R])),
                 qaoa_ideal=float(np.mean([max(r["p1"]["ideal"], r["p2"]["ideal"]) for r in R])), qaoa_noisy=float(q.mean()))
        for control in ("random", "gw"):
            gain = q - np.array([r[control] for r in R])
            d["vs_" + control] = [float(gain.mean()), int((gain > 1e-9).sum())]
        d["passes"] = all(g > 0 and w >= 8 for g, w in (d["vs_random"], d["vs_gw"]))
        out.append(d)
    return out


def verdict(summ):
    return "PARTIAL-GO" if all(d["passes"] for d in summ if d["N"] in (12, 16)) else "NO-GO"


def collect(paths):
    rows = sorted((r for p in paths for r in json.load(open(p))), key=lambda r: (r["N"], r["seed"]))
    assert [(r["N"], r["seed"]) for r in rows] == [(N, s) for N in SIZES for s in SEEDS], "10 instances per size are required"
    s = summary(rows)
    json.dump(dict(verdict=verdict(s), summary=s, rows=rows), open("warm_start.json", "w"), indent=1)
    print(verdict(s))
    for d in s:
        print(d)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        json.dump([instance(int(sys.argv[2]), int(s)) for s in sys.argv[3].split(",")], open(sys.argv[4], "w"))
    else:
        collect(sys.argv[2:])

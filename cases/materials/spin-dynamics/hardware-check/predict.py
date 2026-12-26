"""Predictions for the hardware check in RULE.md. Nothing here contacts a device.

python predict.py <CZ error> <T1 us> <T2 us> <1-qubit gate ns> <CZ ns>
python predict.py 0.00183 253 205 32 68        example: medians of an IBM Heron r2 (arXiv:2611.14114)
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spins as sp

# A ring of 12 spins with 4 neighbours outside it. It fits heavy-hex and square lattices without SWAP gates.
N = 16
RING = [(i, (i + 1) % 12) for i in range(12)]
LAYERS = [RING[0::2], RING[1::2], [(0, 12), (4, 13), (6, 14), (10, 15)]]      # couplings that run in parallel
E = [e for layer in LAYERS for e in layer]
FIELD, TIME = 1.0, 1.0
STEPS = {"easy": 4, "hard": 16}
# Energy per coupling: mean ZZ over the couplings plus FIELD times mean X. It starts at 1 and the exact dynamics keeps it at 1.
PAIRS = ([0] * len(E), [(1 << i) | (1 << j) for i, j in E], [1 / len(E)] * len(E))
FLIPS = ([1 << q for q in range(N)], [0] * N, [FIELD / len(E)] * N)


def model(cz_error, t1, t2, t_1q, t_cz, fold=1, k=1.0):
    """Factors on Pauli strings: (per qubit and coupling, per qubit and layer). k multiplies all the noise.

    cz_error is an average gate infidelity. Times are in us (t1, t2) and ns (gates). Idle error counts only the time
    outside the CZ gates, because the reported CZ error already contains decoherence. One-qubit gate errors are taken as
    decoherence during those gates.
    """
    keep = (1 - cz_error / 0.8) ** 0.5                       # per qubit and CZ
    step = len(LAYERS) * (2 * fold * t_cz + 2 * t_1q) + 2 * t_1q
    busy = np.array([2 * fold * t_cz * sum(q in e for e in E) for q in range(N)])
    wait = (step - busy) / 1000
    p = 0.75 * (1 - (1 - 4 * (1 - keep) / 3) ** (2 * fold * k))                # one error per qubit and coupling
    return p, (np.exp(-k * wait / t2), np.exp(-k * wait / t1))


def follow(steps, damp, idle, what="energy", cut=1e-3):
    """Predicted "energy" (from two circuits, one per measurement basis) or "magnetization"."""
    parts = (PAIRS, FLIPS) if what == "energy" else (None,)
    return sum(sp.spd(N, E, FIELD, TIME, steps, cut, damp=damp, idle=idle, measure=m)[0] for m in parts)


def predict(name, device, fold=1, k=1.0, cut=1e-3, what="energy"):
    p, idle = model(*device, fold, k)
    return follow(STEPS[name], 1 - 4 * p / 3, idle, what, cut)


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    device = [float(x) for x in sys.argv[1:]]
    print("exact values: energy 1, magnetization", f"{sp.mag(sp.sv(N, E, FIELD, TIME, 60), sp.mz_diag(N)):.3f}")
    print("circuit  measured        noise-free   3x noise   1x: k=0.5   k=0.75     k=1    k=1.25    k=1.5")
    for name in STEPS:
        for what in ("energy", "magnetization"):
            v = [predict(name, device, 1, k, what=what) for k in (0.5, 0.75, 1, 1.25, 1.5)]
            print(f"{name:7s}  {what:13s}   {predict(name, device, k=0, what=what):.3f}        {predict(name, device, 3, what=what):.3f}      "
                  + "     ".join(f"{x:.3f}" for x in v), flush=True)

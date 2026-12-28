"""The experiment behind the verdict. It takes about 15 minutes; the notebook reads its results from results.json.

python experiment.py quantum <ny> <error> <out.json>   9 instances on a 4 x ny lattice, with that error per qubit and CZ
python experiment.py classical <out.json> <quantum.json> ...   times the classical methods; run it alone
python experiment.py frontier <out.json>               classical methods beyond the exact sizes
python experiment.py collect <classical.json> <frontier.json> <sweep quantum.json> ...
python experiment.py current <quantum.json> ...        add the runs with the error that current devices report

Rule, fixed on 2026-12-23 before running:
- Instances: field h = 1, 2, 3.04 (near critical) x time t = 0.5, 1.0, 1.5, on 4x4 and 4x5 lattices.
- Reference: state vector with 60 steps per unit time. Tolerance: absolute error of the mean <Z> at most 0.03.
- Quantum: the fewest steps whose noise-free error is at most 0.015 (this uses the reference, which favors quantum).
  Grid of qubits, 0.8% error on each qubit after each CZ, 2 CZ per coupling, readout error assumed corrected.
  Zero-noise extrapolation from 1x and 3x the CZ error, 10,000 shots each.
  Time = shots x (23 layers x 60 ns per step + 2 us), one copy of the circuit, no queue.
- Classical: the fastest setting of sv, spd or mps within the tolerance (chosen with the reference as well).
- Quality check: within the tolerance AND faster than the fastest classical method, in at least 8 of 9 instances, at both sizes.
- PARTIAL-GO: quality passes. GO: it also passes at a size that classical methods cannot do. Otherwise NO-GO.
The error sweep and the larger lattices are exploratory: they do not change the verdict. So are the runs with p = 0.00127,
added on 2026-12-28: a CZ error of 0.203%, the median that arXiv:2611.14114 gives for a square-lattice device (IBM Nighthawk r2). The checks of the two later
horizons were written after the first results; they are in Section 8 of the notebook.
"""
import json
import sys
import time

import numpy as np

import spins as sp

FIELDS, TIMES, TOL, NEEDED = (1.0, 2.0, 3.04), (0.5, 1.0, 1.5), 0.03, 8
P2, SHOTS, STEP_LAYERS = 8e-3, 10_000, 23


def damping(p, factor=1):
    """Factor on every Pauli string that acts on a qubit, after the 2 CZ of one coupling."""
    return (1 - 4 * p / 3) ** (2 * factor)


def extrapolate(m1, m3):
    """Zero-noise value from 1x and 3x noise: exponential if the signal shrinks, else linear."""
    if m1 * m3 > 0 and abs(m1) > abs(m3):
        return m1 * (m1 / m3) ** 0.5
    return 1.5 * m1 - 0.5 * m3


def qpu_time(r):
    layers = STEP_LAYERS * r * 60e-9
    return SHOTS * ((layers + 2e-6) + (3 * layers + 2e-6))


def two_finest(N, E, h, t, r, damp):
    """Noisy values with the two finest cuts that fit in memory, the finest one last."""
    out = []
    for d in (3e-4, 1e-3, 3e-3, 1e-2):
        try:
            out.insert(0, sp.spd(N, E, h, t, r, d, damp=damp)[0])
        except MemoryError:
            continue
        if len(out) == 2:
            return out
    raise MemoryError


def quantum(ny, p):
    N, E = sp.lattice(4, ny)
    D, M, rng, out = sp.zz_diag(N, E), sp.mz_diag(N), np.random.default_rng(N), []
    for h in FIELDS:
        for t in TIMES:
            ref = sp.mag(sp.sv(N, E, h, t, int(60 * t), D), M)
            ideal = lambda r: sp.mag(sp.sv(N, E, h, t, r, D), M)
            r = next(r for r in range(1, 40) if abs(ideal(r) - ref) <= TOL / 2)
            runs = [two_finest(N, E, h, t, r, damping(p, f)) for f in (1, 3)]
            m1, m3 = (x[1] + rng.normal() * 0.5 / SHOTS ** 0.5 for x in runs)
            out.append(dict(N=N, ny=ny, h=h, t=t, p=p, ref=ref, r=r, cz=2 * len(E) * (r - 1), ideal=ideal(r), noisy=m1,
                            zne=extrapolate(m1, m3), sim_error=max(abs(a - b) for a, b in runs), qpu_s=qpu_time(r)))
            print(out[-1], flush=True)
    return out


def timed(f, n=1):
    t = []
    for _ in range(n):
        a = time.perf_counter(); v = f(); t.append(time.perf_counter() - a)
    return v, float(np.median(t))


def classical(rows):
    for o in rows:
        N, E = sp.lattice(4, o["ny"])
        h, t, ok = o["h"], o["t"], []
        for r in sorted({max(o["r"] - 1, 1), o["r"], o["r"] + 1}):
            runs = [("sv", r, 0, lambda r=r: sp.mag(sp.sv(N, E, h, t, r), sp.mz_diag(N)))]
            runs += [("spd", r, d, lambda r=r, d=d: sp.spd(N, E, h, t, r, d)[0]) for d in (3e-2, 1e-2, 3e-3)]
            runs += [("mps", r, x, lambda r=r, x=x: sp.mps(4, o["ny"], h, t, r, x)) for x in (2, 4, 8, 16)]
            for name, r_, setting, f in runs:
                v, s = timed(f)
                if abs(v - o["ref"]) <= TOL:
                    ok.append((s, name, r_, setting, f))
        _, name, r_, setting, f = min(ok, key=lambda k: k[0])
        o.update(classical=name, classical_r=r_, classical_setting=setting, classical_s=timed(f, 5)[1])
        print(o, flush=True)
    return rows


def frontier():
    out = []
    for L in (6, 8):
        N, E = sp.lattice(L, L)
        for h, t, r in ((3.04, 0.5, 4), (3.04, 1.0, 6), (2.0, 1.0, 6), (1.0, 1.5, 6)):
            for name, settings in (("spd", (1e-2, 3e-3, 1e-3)), ("mps", (16, 32, 64))):
                for x in settings:
                    a = time.perf_counter()
                    try:
                        v = sp.spd(N, E, h, t, r, x, cap=2_500_000)[0] if name == "spd" else sp.mps(L, L, h, t, r, x)
                    except MemoryError:
                        v = None
                    out.append(dict(L=L, h=h, t=t, r=r, cz=2 * len(E) * (r - 1), method=name, setting=x, value=v,
                                    seconds=time.perf_counter() - a))
                    print(out[-1], flush=True)
    return out


def summary(rows):
    out = []
    for N in (16, 20):
        R = [o for o in rows if o["N"] == N]
        within = [abs(o["zne"] - o["ref"]) <= TOL for o in R]
        faster = [o["qpu_s"] < o["classical_s"] for o in R]
        both = sum(a and b for a, b in zip(within, faster))
        out.append(dict(N=N, instances=len(R), within=sum(within), raw_within=sum(abs(o["noisy"] - o["ref"]) <= TOL for o in R),
                        faster=sum(faster), both=both, passes=both >= NEEDED))
    return out


if __name__ == "__main__":
    load = lambda p: json.load(open(p))
    save = lambda x, p: json.dump(x, open(p, "w"), indent=1)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "quantum":
        save(quantum(int(args[0]), float(args[1])), args[2])
    elif cmd == "classical":
        save(classical([o for p in args[1:] for o in load(p)]), args[0])
    elif cmd == "frontier":
        save(frontier(), args[0])
    elif cmd == "collect":
        rows = load(args[0])
        save(dict(summary=summary(rows), rows=rows, frontier=load(args[1]), sweep=[o for p in args[2:] for o in load(p)]), "results.json")
        print(summary(rows))
    elif cmd == "current":
        save({**load("results.json"), "current": [o for p in args for o in load(p)]}, "results.json")
    else:
        raise SystemExit(__doc__)

"""Estimates of the hard circuit of RULE.md for several architectures. Nothing here contacts a device.

python estimates.py          print the table of ESTIMATES.md

Every device solves the same problem (16 spins, 16 steps) with its own gates. All errors become random Pauli errors.
Each device is (damp, fx, fz, two-qubit gates, seconds per shot):
damp     factor on a Pauli string, per qubit and coupling, from gate errors
fx, fz   factors per qubit and step while waiting or moving, on strings with X or Y, and with Z
"""
import numpy as np

import predict as pr

sp, N = pr.sp, pr.N
REPEATS = pr.STEPS["hard"] - 1                                   # coupling steps
LAYERS = len(pr.LAYERS) * REPEATS                                # 45 layers of parallel couplings
COUPLINGS = len(pr.E) * REPEATS                                  # 240 couplings


def gate(error):
    """Factor on one qubit of a two-qubit gate with this average infidelity."""
    return 1 - 4 * (1 - (1 - error / 0.8) ** 0.5) / 3


def superconducting(cz, t1, t2, t_1q, t_cz):
    """Two CZ per coupling, in parallel layers. Same model as predict.py. Times in us (t1, t2) and ns."""
    p, (fx, fz) = pr.model(cz, t1, t2, t_1q, t_cz)
    step = len(pr.LAYERS) * (2 * t_cz + 2 * t_1q) + 2 * t_1q
    return 1 - 4 * p / 3, fx, fz, 2 * COUPLINGS, step * REPEATS * 1e-9


def ion_chain(zz, one_q, t1, t2, t_1q, t_zz):
    """One ZZ per coupling, one gate at a time. Times in s."""
    step = len(pr.E) * t_zz + N * t_1q
    local = 1 - 2 * one_q                                        # average infidelity e shrinks a Pauli string by 1 - 2e
    return gate(zz), np.full(N, local * np.exp(-step / t2)), np.full(N, local * np.exp(-step / t1)), COUPLINGS, step * REPEATS


def moving(two_q, gates, fast, slow=0, t_layer=None):
    """Ions or atoms that move between gates. Average infidelity per qubit and layer: fast (any error), slow (phase only)."""
    any_error, phase = (1 - 2 * fast) ** len(pr.LAYERS), (1 - 3 * slow) ** len(pr.LAYERS)
    return (gate(two_q) ** gates, np.full(N, any_error * phase), np.full(N, any_error), gates * COUPLINGS,
            None if t_layer is None else t_layer * LAYERS)


def value(device, gates=True, waiting=True, what="energy", cut=1e-3):
    """Predicted energy per coupling, or magnetization, with one kind of noise or both."""
    damp, fx, fz = device[:3]
    one = np.ones(N)
    return pr.follow(pr.STEPS["hard"], damp if gates else 1.0, (fx, fz) if waiting else (one, one), what, cut)


def clean_runs(device):
    """Probability that no error happens in a shot. Errors cannot cancel in this number."""
    damp, fx, fz = device[:3]
    return float(((1 + 3 * damp) / 4) ** (2 * COUPLINGS) * np.prod((1 + 2 * fx + fz) / 4) ** REPEATS)


DEVICES = [
    ("IBM Heron r2", "superconducting, heavy-hex", superconducting(0.00183, 253, 205, 32, 68)),
    ("IBM Nighthawk r2", "superconducting, square", superconducting(0.00203, 176, 140, 40, 68)),
    ("IQM Emerald", "superconducting, square", superconducting(0.00418, 52, 16, 32, 68)),
    ("Rigetti Cepheus", "superconducting, chiplets", superconducting(0.01312, 25, 9, 40, 60)),
    ("IonQ Forte", "trapped ions, one chain", ion_chain(0.00464, 0.0002, 10, 1, 110e-6, 900e-6)),
    ("Quantinuum Helios, fast noise only", "trapped ions, moving", moving(0.00079, 1, 5e-4, 0, 0.055)),
    ("Quantinuum Helios, slow noise added", "trapped ions, moving", moving(0.00079, 1, 5e-4, 7e-5 * LAYERS, 0.055)),
    ("Neutral atoms (laboratory)", "neutral atoms, moving", moving(0.00146, 2, (0.00091 + 0.00033) * 2 / 3)),
]


def seconds(t):
    if t is None:
        return "not published"
    t *= 1000                                                    # 1,000 shots
    return f"{t / 60:.0f} min" if t >= 60 else f"{t:.2g} s"


def table():
    rows = ["| Device | Architecture | Two-qubit gates | Shots without any error | Energy, all noise | Gate noise only | Waiting noise only | Magnetization | Gate time, 1,000 shots |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, kind, d in DEVICES:
        p = clean_runs(d)
        clean = "under 0.1%" if p < 0.001 else f"{100 * p:.{0 if p > 0.095 else 1}f}%"
        rows.append(f"| {name} | {kind} | {d[3]} | {clean} | {value(d):.3f} | "
                    f"{value(d, waiting=False):.3f} | {value(d, gates=False):.3f} | {value(d, what='magnetization'):+.3f} | {seconds(d[4])} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())

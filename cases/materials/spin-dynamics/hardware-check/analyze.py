"""Answer of the hardware check, from counts. See RULE.md, Section 4.

python analyze.py counts.json <CZ error> <T1 us> <T2 us> <1-qubit gate ns> <CZ ns>
counts.json: {"hard_1x_z": {"0101...": 12, ...}, "hard_1x_x", "easy_1x_z", "easy_1x_x", "zeros", "ones"} and the 3x circuits;
_z and _x are the measurement bases, and the first character is spin 0.
"""
import json
import sys

import numpy as np

import predict as pr

K = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4)
A, B = np.array(pr.E).T


def table(counts):
    """Values +1 and -1 per result and spin, and the number of shots of each result."""
    if any(len(k) != pr.N for k in counts):
        raise ValueError(f"every result needs {pr.N} bits")
    return np.array([[1 - 2 * int(b) for b in k] for k in counts]), np.array(list(counts.values()))


def measure(data, name, rng=None):
    """Energy and magnetization, with the readout of each qubit corrected. rng: resample the shots."""
    def load(circuit):
        z, n = data[circuit]
        n = n if rng is None else rng.multinomial(n.sum(), n / n.sum())
        return z, n / n.sum()
    (z0, p0), (z1, p1) = load("zeros"), load("ones")
    up, down = p0 @ z0, p1 @ z1
    fix = lambda z: (2 * z - up - down) / (up - down)
    (z, p), (x, q) = load(name + "_z"), load(name + "_x")
    z, x = fix(z), fix(x)
    return dict(energy=float(p @ (z[:, A] * z[:, B]).mean(1) + pr.FIELD * (q @ x).sum() / len(pr.E)), magnetization=float((p @ z).mean()))


def noise_factor(values, curve):
    """k whose prediction gives each value; the predictions decrease with k."""
    return np.interp(-np.asarray(values), -np.asarray(curve), K)


def answer(low, high):
    if low >= 0.75 and high <= 1.25:
        return "YES"
    return "NO" if high < 0.75 or low > 1.25 else "INCONCLUSIVE"


def analyze(counts, device, repeats=1000, seed=1):
    data, rng, out = {c: table(v) for c, v in counts.items()}, np.random.default_rng(seed), {}
    for name in ("easy", "hard"):
        m, boot = measure(data, name + "_1x"), [measure(data, name + "_1x", rng) for _ in range(repeats)]
        for what in ("energy", "magnetization"):
            curve = [pr.predict(name, device, 1, k, what=what) for k in K]
            low, high = np.percentile(noise_factor([b[what] for b in boot], curve), [2.5, 97.5])
            out[f"{name} {what}"] = dict(measured=m[what], predicted=curve[K.index(1)], k=float(noise_factor(m[what], curve)),
                                         interval=(float(low), float(high)), inside=bool(curve[-1] <= m[what] <= curve[0]))
    d = out["hard energy"]
    out["answer"] = answer(*d["interval"]) if d["inside"] else "NO"
    return out


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    print(json.dumps(analyze(json.load(open(sys.argv[1])), [float(x) for x in sys.argv[2:]]), indent=1))

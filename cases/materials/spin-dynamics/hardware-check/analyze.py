"""Answer of the hardware check, from counts. See RULE.md, Section 4.

python analyze.py counts.json <CZ error> <T1 us> <T2 us> <1-qubit gate ns> <CZ ns>
counts.json: {"easy_1x": {"0101...": 12, ...}, "easy_3x", "hard_1x", "hard_3x", "zeros", "ones"}; the first character is spin 0.
"""
import json
import sys

import numpy as np

import predict as pr

K = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4)


def z_means(counts, rng=None):
    keys, n = list(counts), np.array(list(counts.values()))
    if any(len(k) != pr.N for k in keys):
        raise ValueError(f"every result needs {pr.N} bits")
    if rng is not None:
        n = rng.multinomial(n.sum(), n / n.sum())
    return n @ np.array([[1 - 2 * int(b) for b in k] for k in keys]) / n.sum()


def magnetization(data, name, rng=None):
    """Mean <Z> with the readout of each qubit corrected."""
    up, down, z = (z_means(data[c], rng) for c in ("zeros", "ones", name))
    return float(np.mean((2 * z - up - down) / (up - down)))


def noise_factor(values, curve):
    """k whose prediction gives each value; the predictions decrease with k."""
    return np.interp(-np.asarray(values), -np.asarray(curve), K)


def answer(low, high):
    if low >= 0.75 and high <= 1.25:
        return "YES"
    return "NO" if high < 0.75 or low > 1.25 else "INCONCLUSIVE"


def analyze(data, device, repeats=2000, seed=1):
    out, rng = {}, np.random.default_rng(seed)
    for name in ("easy", "hard"):
        curve = [pr.predict(name, device, 1, k) for k in K]
        boot = noise_factor([magnetization(data, name + "_1x", rng) for _ in range(repeats)], curve)
        low, high = np.percentile(boot, [2.5, 97.5])
        m = magnetization(data, name + "_1x")
        out[name] = dict(inside=bool(curve[-1] <= m <= curve[0]), measured=m, predicted=curve[K.index(1)], k=float(noise_factor(m, curve)), interval=(float(low), float(high)))
    out["answer"] = answer(*out["hard"]["interval"]) if out["hard"]["inside"] else "NO"
    return out


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    print(json.dumps(analyze(json.load(open(sys.argv[1])), [float(x) for x in sys.argv[2:]]), indent=1))

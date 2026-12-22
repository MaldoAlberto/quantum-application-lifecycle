"""The same quantum step on a CPU and on a GPU: exact simulation of the selected circuit (line, 2 repeats).

python processors.py <out.json>   needs numpy and mlx (Apple GPU); not used by the notebook, which reads the result
Both sides run the same operations in complex64 on random inputs. Median of 15 runs after a warm-up.
"""
import json
import platform
import subprocess
import sys
import time

import numpy as np


def features(xp, X, z, reps=2):
    """<X>, <Y>, <Z> of every qubit for a batch of inputs, from statevectors."""
    n, k = X.shape
    ph = X @ z.T
    for i in range(k - 1):
        ph = ph + (X[:, i] * X[:, i + 1])[:, None] * (z[:, i] * z[:, i + 1])[None]
    d = xp.cos(ph / 2) - 1j * xp.sin(ph / 2)
    psi = xp.ones((n, 2 ** k), dtype=xp.complex64) * 2 ** (-k / 2) * d
    split = lambda q: psi.reshape(n, 2 ** q, 2, 2 ** (k - 1 - q))
    for _ in range(reps - 1):
        for q in range(k):
            t = split(q); a, b = t[:, :, 0], t[:, :, 1]
            psi = (xp.stack([a + b, a - b], axis=2) * 2 ** -0.5).reshape(n, 2 ** k)
        psi = psi * d
    out = []
    for q in range(k):
        t = split(q); a, b = t[:, :, 0], t[:, :, 1]
        c = (xp.conj(a) * b).sum(axis=(1, 2))
        out += [2 * c.real, 2 * c.imag, ((xp.conj(a) * a).real - (xp.conj(b) * b).real).sum(axis=(1, 2))]
    return xp.stack(out, axis=1)


def timed(f, n=15):
    f(); t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t))


def main(out):
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    rows = []
    for k, n in ((6, 1), (6, 907), (6, 85443), (12, 907), (16, 128)):
        X = 0.1 * np.random.default_rng(0).normal(size=(n, k)).astype(np.float32)
        z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k - 1, -1, -1)) & 1)).astype(np.float32)
        Xg, zg = mx.array(X), mx.array(z)
        diff = float(np.abs(np.array(features(mx, Xg, zg)) - features(np, X, z)).max())
        rows.append(dict(k=k, batch=n, cpu_s=timed(lambda: features(np, X, z)),
                         gpu_s=timed(lambda: mx.eval(features(mx, mx.array(X), zg))), max_diff=diff))
        print(rows[-1])
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(device=chip or platform.processor(), cpu="numpy", gpu="mlx " + mx.__version__, rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

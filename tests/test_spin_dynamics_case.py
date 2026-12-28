import importlib.util
import json
from pathlib import Path
import sys
import unittest

CASE = Path(__file__).resolve().parents[1] / "cases" / "materials" / "spin-dynamics"
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    import numpy as np


def module(name):
    """Load a module of this case under its own name: other cases also have a pipeline.py."""
    spec = importlib.util.spec_from_file_location(name, CASE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class SpinMethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sp, cls.ex = module("spins"), module("experiment")
        cls.N, cls.E = cls.sp.lattice(2, 3)
        cls.M = cls.sp.mz_diag(cls.N)

    def test_lattice(self):
        self.assertEqual([len(self.sp.lattice(*s)[1]) for s in ((2, 2), (4, 4), (4, 5), (8, 8))], [4, 24, 31, 112])

    def test_state_vector_matches_exact_diagonalization(self):
        N, E, h, t = self.N, self.E, 1.3, 0.8
        X, eye = np.array([[0, 1], [1, 0]]), np.eye(2)
        H = -np.diag(self.sp.zz_diag(N, E).astype(float))
        for q in range(N):
            m = np.eye(1)
            for k in range(N):
                m = np.kron(m, X if k == q else eye)
            H = H - h * m
        w, V = np.linalg.eigh(H)
        psi = V @ (np.exp(-1j * w * t) * V[0].conj())
        self.assertAlmostEqual(self.sp.mag(self.sp.sv(N, E, h, t, 200), self.M), self.sp.mag(psi, self.M), places=3)

    def test_three_methods_agree(self):
        a = self.sp.mag(self.sp.sv(self.N, self.E, 2.0, 1.0, 5), self.M)
        self.assertAlmostEqual(self.sp.spd(self.N, self.E, 2.0, 1.0, 5, 0)[0], a, places=4)
        self.assertAlmostEqual(self.sp.mps(2, 3, 2.0, 1.0, 5, 64), a, places=4)

    def test_noise_in_sparse_pauli_matches_random_errors(self):
        p, rng = 0.03, np.random.default_rng(3)
        runs = [self.sp.mag(self.sp.sv(self.N, self.E, 2.0, 0.6, 3, p=p, rng=rng), self.M)
                for _ in range(4000)]
        expected = self.sp.spd(self.N, self.E, 2.0, 0.6, 3, 0, damp=1 - 4 * p / 3)[0]
        self.assertLess(abs(np.mean(runs) - expected), 4 * np.std(runs) / len(runs) ** 0.5)

    def test_extrapolation_recovers_exponential_decay(self):
        self.assertAlmostEqual(self.ex.extrapolate(0.8 * np.exp(-0.2), 0.8 * np.exp(-0.6)), 0.8)

    def test_extrapolation_is_linear_when_the_sign_changes(self):
        self.assertAlmostEqual(self.ex.extrapolate(0.1, -0.1), 0.2)

    def test_qpu_time(self):
        self.assertAlmostEqual(self.ex.qpu_time(2), 0.1504)          # 10,000 x (4.76 us + 10.28 us)
        for o in json.loads((CASE / "results.json").read_text(encoding="utf-8"))["rows"]:
            self.assertAlmostEqual(self.ex.qpu_time(o["r"]), o["qpu_s"])

    def test_current_error_runs_use_the_same_instances(self):
        r = json.loads((CASE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([(o["N"], o["h"], o["t"], o["r"]) for o in r["current"]], [(o["N"], o["h"], o["t"], o["r"]) for o in r["rows"]])
        self.assertEqual({o["p"] for o in r["current"]}, {0.00127})

    def test_stored_summary_follows_the_rule(self):
        r = json.loads((CASE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(self.ex.summary(r["rows"]), r["summary"])
        self.assertEqual([(o["N"], o["h"], o["t"]) for o in r["rows"]],
                         [(n, h, t) for n in (16, 20) for h in self.ex.FIELDS for t in self.ex.TIMES])
        for o in r["rows"]:
            self.assertLessEqual(abs(o["ideal"] - o["ref"]), self.ex.TOL / 2)

    def test_stored_noisy_value_is_reproduced(self):
        o = next(o for o in json.loads((CASE / "results.json").read_text(encoding="utf-8"))["rows"] if (o["N"], o["h"], o["t"]) == (16, 3.04, 0.5))
        N, E = self.sp.lattice(4, 4)
        v = self.sp.spd(N, E, o["h"], o["t"], o["r"], 3e-4, damp=self.ex.damping(self.ex.P2))[0]
        self.assertLess(abs(v - o["noisy"]), 0.02)          # four standard errors of shot noise


class SpinVerdictTests(unittest.TestCase):
    def test_verdict_matches_stored_results(self):
        s = json.loads((CASE / "results.json").read_text(encoding="utf-8"))["summary"]
        v = json.loads((CASE / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(v["layers"][4]["value"], s[1]["within"])
        self.assertEqual(v["horizons"][0]["verdict"] == "NO-GO", not all(x["passes"] for x in s))

    def test_notebook_is_executed_without_errors(self):
        cells = [c for c in json.loads((CASE / "pipeline.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
        self.assertTrue(all(c["execution_count"] for c in cells))
        self.assertFalse([o for c in cells for o in c["outputs"] if o["output_type"] == "error"])


if __name__ == "__main__":
    unittest.main()

"""Checks of the asset-split warm-start experiment. PublishedResults uses the standard library only; Physics needs
numpy and pennylane, and is skipped when they are missing unless REQUIRE_CASE_DEPS is set."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

CASE = Path(__file__).resolve().parents[1] / "cases" / "optimization" / "asset-split"
REQUIRED = bool(os.environ.get("REQUIRE_CASE_DEPS"))
MISSING = [n for n in ("numpy", "pennylane") if importlib.util.find_spec(n) is None]
mean = lambda x: sum(x) / len(x)


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((CASE / "warm_start.json").read_text(encoding="utf-8"))
        cls.readme = (CASE / "README.md").read_text(encoding="utf-8")
        cls.notebook = json.loads((CASE / "pipeline.ipynb").read_text(encoding="utf-8"))

    def test_ten_instances_per_size(self):
        self.assertEqual([(r["N"], r["seed"]) for r in self.data["rows"]], [(N, s) for N in (8, 12, 16) for s in range(10)])

    def test_verdict_follows_from_the_rows(self):
        passed = True
        for N in (12, 16):
            rows = [r for r in self.data["rows"] if r["N"] == N]
            for control in ("random", "gw"):
                gain = [max(r["p1"]["noisy"], r["p2"]["noisy"]) - r[control] for r in rows]
                passed &= mean(gain) > 0 and sum(g > 1e-9 for g in gain) >= 8
        self.assertEqual(self.data["verdict"], "PARTIAL-GO" if passed else "NO-GO")

    def test_noise_counts_an_error_on_both_qubits(self):
        for r in self.data["rows"]:
            for p in ("p1", "p2"):
                F = 0.992 ** (2 * r[p]["cz"])
                self.assertAlmostEqual(r[p]["noisy"], F * r[p]["ideal"] + (1 - F) * r["random"], places=10)

    def test_readme_shows_the_stored_numbers(self):
        for N in (8, 12, 16):
            rows = [r for r in self.data["rows"] if r["N"] == N]
            values = [mean([r["random"] for r in rows]), mean([max(r["p1"]["ideal"], r["p2"]["ideal"]) for r in rows]),
                      mean([max(r["p1"]["noisy"], r["p2"]["noisy"]) for r in rows]), mean([r["gw"] for r in rows])]
            self.assertIn(f"| {N} | " + " | ".join(f"{v:.3f}" for v in values) + " |", self.readme)

    def test_notebook_ran_without_errors(self):
        code = [c for c in self.notebook["cells"] if c["cell_type"] == "code"]
        self.assertTrue(all(c["execution_count"] for c in code))
        self.assertFalse([o for c in code for o in c["outputs"] if o["output_type"] == "error"])


@unittest.skipIf(MISSING and not REQUIRED, "numpy or pennylane is not installed")
class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        spec = importlib.util.spec_from_file_location("asset_split_warm_start", CASE / "warm_start.py")
        cls.ws = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ws)
        cls.np, cls.N = np, 5
        cls.E = np.array([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (0, 4)])
        cls.W = np.array([0.3, 0.7, 0.5, 0.2, 0.9, 0.4])
        cls.A, cls.Z = cls.ws.adjacency(cls.N, cls.E, cls.W), cls.ws.all_splits(cls.N)

    def test_noise_mixes_with_the_uniform_result(self):
        self.assertAlmostEqual(self.ws.noisy(0.5, 0.1, 10), 0.1 + 0.4 * 0.992 ** 20)

    def test_eight_wins_of_ten_are_needed(self):
        for wins, passes in ((7, False), (8, True)):
            p = lambda s: dict(ideal=0.5, noisy=0.5 if s < wins else 0.29)
            rows = [dict(N=n, seed=s, random=0.3, gw=0.3, p1=p(s), p2=p(s)) for n in self.ws.SIZES for s in range(10)]
            self.assertEqual([d["passes"] for d in self.ws.summary(rows)], [passes] * 3)

    def test_cuts_match_the_definition(self):
        want = [sum(w for (a, b), w in zip(self.E, self.W) if z[a] != z[b]) for z in self.Z]
        self.np.testing.assert_allclose(self.ws.cuts(self.Z, self.A), want, atol=1e-12)

    def test_local_search_ends_where_no_single_flip_helps(self):
        final = self.ws.local_search(self.Z, self.A)
        cut = self.ws.cuts(final, self.A)
        self.assertTrue((cut >= self.ws.cuts(self.Z, self.A) - 1e-12).all())
        for i in range(self.N):
            flipped = final.copy()
            flipped[:, i] *= -1
            self.assertTrue((self.ws.cuts(flipped, self.A) <= cut + 1e-9).all())

    def test_qaoa_matches_pennylane(self):
        import pennylane as qml
        x = [0.4, 0.3, -0.2, 0.6]

        @qml.qnode(qml.device("default.qubit", wires=self.N))
        def circuit():
            for i in range(self.N):
                qml.Hadamard(i)
            for g, b in ((x[0], x[1]), (x[2], x[3])):
                for (i, j), w in zip(self.E, self.W):
                    qml.IsingZZ(-g * w, [int(i), int(j)])
                for i in range(self.N):
                    qml.RX(2 * b, i)
            return qml.probs(wires=range(self.N))
        got = self.ws.qaoa_probabilities(x, self.ws.cuts(self.Z, self.A), self.N)
        self.np.testing.assert_allclose(got, self.np.array(circuit()), atol=1e-9)

    def test_goemans_williamson_beats_random_splits(self):
        np = self.np
        cut = self.ws.cuts(self.Z, self.A)
        self.assertGreater(cut[self.ws.goemans_williamson(self.A, np.random.default_rng(0))].mean() / cut.max(), 0.87)


if __name__ == "__main__":
    unittest.main()

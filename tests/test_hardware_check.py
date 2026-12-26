from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

CHECK = Path(__file__).resolve().parents[1] / "cases" / "materials" / "spin-dynamics" / "hardware-check"
HERON = (0.00183, 253, 205, 32, 68)
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    import numpy as np


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class HardwareCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CHECK))
        import analyze
        import estimates
        import predict
        cls.an, cls.es, cls.pr = analyze, estimates, predict

    def test_layers_do_not_share_qubits(self):
        for layer in self.pr.LAYERS:
            q = [x for e in layer for x in e]
            self.assertEqual(len(q), len(set(q)))
        self.assertEqual(len(set(self.pr.E)), 16)

    def test_shape_fits_a_square_lattice(self):
        ring = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2), (4, 1), (3, 1), (2, 1)]
        at = ring + [(0, 1), (2, 5), (5, 4), (3, 0)]
        self.assertEqual(len(set(at)), 16)
        for a, b in self.pr.E:
            self.assertEqual(abs(at[a][0] - at[b][0]) + abs(at[a][1] - at[b][1]), 1)

    def test_shape_fits_heavy_hex(self):
        # In heavy-hex only every second qubit of a 12-qubit ring has a neighbour outside it.
        self.assertTrue(all(a % 2 == 0 for a, b in self.pr.LAYERS[2]))

    def test_no_noise_gives_the_noise_free_circuit(self):
        sp = self.pr.sp
        psi = sp.sv(16, self.pr.E, 1.0, 1.0, 4)
        self.assertAlmostEqual(self.pr.predict("easy", HERON, k=0, what="magnetization"), sp.mag(psi, sp.mz_diag(16)), places=2)
        zz = sp.zz_diag(16, self.pr.E)
        psi = psi * np.exp(1j * zz / 8)                              # last half coupling layer, only for the X basis
        x = sum(2 * np.vdot(v[:, 0], v[:, 1]).real for v in (psi.reshape(2 ** q, 2, -1) for q in range(16)))
        self.assertAlmostEqual(self.pr.predict("easy", HERON, k=0), (sp.mag(psi, zz) + x) / 16, places=2)

    def test_energy_is_conserved_without_noise(self):
        self.assertAlmostEqual(self.pr.predict("hard", HERON, k=0), 1, places=2)

    def test_published_prediction(self):
        self.assertAlmostEqual(self.pr.predict("hard", HERON), 0.816, places=3)
        self.assertIn("**0.816**", (CHECK / "runs" / "ibm-heron.md").read_text(encoding="utf-8"))

    def test_phase_noise_cannot_hide_in_the_energy(self):
        worse = (0.00183, 253, 25, 32, 68)                           # T2 of 25 us instead of 205 us
        self.assertGreater(self.pr.predict("hard", worse, what="magnetization"), self.pr.predict("hard", HERON, what="magnetization"))
        self.assertLess(self.pr.predict("hard", worse), self.pr.predict("hard", HERON) - 0.05)

    def test_readout_is_corrected(self):
        def noisy(bits):                                             # each qubit flips on its own in 10% of the shots
            z = np.where(np.random.default_rng(1).random((40000, 16)) < 0.1, 1 - np.array(list(bits), int), np.array(list(bits), int))
            return self.an.table(Counter("".join(map(str, row)) for row in z))
        data = {"zeros": noisy("0" * 16), "ones": noisy("1" * 16), "c_z": noisy("0" * 12 + "1" * 4), "c_x": noisy("0" * 16)}
        m = self.an.measure(data, "c")
        self.assertAlmostEqual(m["magnetization"], 0.5, places=1)
        self.assertAlmostEqual(m["energy"], 0.5 + 1, places=1)       # the 4 outer couplings are broken, and X is 1

    def test_estimates_table_is_up_to_date(self):
        text = (CHECK / "ESTIMATES.md").read_text(encoding="utf-8")
        self.assertEqual(text.split("<!-- TABLE:START -->\n")[1].split("\n<!-- TABLE:END -->")[0], self.es.table())

    def test_estimates_use_the_same_model_as_the_prediction(self):
        self.assertAlmostEqual(self.es.value(self.es.superconducting(*HERON)), self.pr.predict("hard", HERON), places=6)

    def test_estimates_without_noise_agree(self):
        clean = self.pr.predict("hard", HERON, k=0)
        for d in (self.es.ion_chain(0, 0, 1e9, 1e9, 0, 0), self.es.moving(0, 2, 0)):
            self.assertAlmostEqual(self.es.value(d), clean, places=6)
            self.assertAlmostEqual(self.es.clean_runs(d), 1)

    def test_answers(self):
        for interval, expected in (((0.8, 1.2), "YES"), ((0.2, 0.7), "NO"), ((1.3, 1.6), "NO"), ((0.7, 0.9), "INCONCLUSIVE")):
            self.assertEqual(self.an.answer(*interval), expected)


if __name__ == "__main__":
    unittest.main()

import importlib.util
from pathlib import Path
import sys
import unittest

CHECK = Path(__file__).resolve().parents[1] / "cases" / "materials" / "spin-dynamics" / "hardware-check"
HERON = (0.00183, 253, 205, 32, 68)
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class HardwareCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CHECK))
        import analyze
        import predict
        cls.an, cls.pr = analyze, predict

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
        exact = sp.mag(sp.sv(16, self.pr.E, 1.0, 1.0, 4), sp.mz_diag(16))
        self.assertAlmostEqual(self.pr.predict("easy", HERON, k=0), exact, places=2)

    def test_published_prediction(self):
        self.assertAlmostEqual(self.pr.predict("hard", HERON), 0.258, places=3)
        self.assertIn("**+0.258**", (CHECK / "runs" / "ibm-heron.md").read_text(encoding="utf-8"))

    def test_readout_is_corrected(self):
        flip = lambda bits: {bits: 900, "".join("10"[int(b)] for b in bits): 100}
        data = {"zeros": flip("0" * 16), "ones": flip("1" * 16), "x": flip("0" * 12 + "1" * 4)}
        self.assertAlmostEqual(self.an.magnetization(data, "x"), 0.5)

    def test_answers(self):
        for interval, expected in (((0.8, 1.2), "YES"), ((0.2, 0.7), "NO"), ((1.3, 1.6), "NO"), ((0.7, 0.9), "INCONCLUSIVE")):
            self.assertEqual(self.an.answer(*interval), expected)


if __name__ == "__main__":
    unittest.main()

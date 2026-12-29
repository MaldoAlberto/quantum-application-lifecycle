"""Checks of the fraud-detection case that need neither the data set nor a QPU.

PublishedResults uses the standard library only. Physics needs numpy, pennylane and pytket; it is skipped when
they are missing, unless REQUIRE_CASE_DEPS is set (as in the GitHub checks).
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

CASE = Path(__file__).resolve().parents[1] / "cases" / "machine-learning" / "fraud-detection"
load = lambda name: json.loads((CASE / name).read_text(encoding="utf-8"))
missing = lambda *names: [n for n in names if importlib.util.find_spec(n) is None]
REQUIRED = bool(os.environ.get("REQUIRE_CASE_DEPS"))
mean = lambda x: sum(x) / len(x)
P2 = 8e-3


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verdict, cls.variants, cls.notebook = load("verdict.json"), load("variants.json"), load("pipeline.ipynb")
        cls.readme = (CASE / "README.md").read_text(encoding="utf-8")
        cls.code = [c for c in cls.notebook["cells"] if c["cell_type"] == "code"]
        cls.output = "".join("".join(o.get("text", "")) for c in cls.code for o in c["outputs"])

    def test_notebook_ran_without_errors(self):
        self.assertTrue(all(c["execution_count"] for c in self.code))
        self.assertFalse([o for c in self.code for o in c["outputs"] if o["output_type"] == "error"])

    @unittest.skipIf(missing("nbformat") and not REQUIRED, "nbformat is not installed")
    def test_notebook_matches_its_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(CASE / "build_pipeline.py", tmp)
            subprocess.run([sys.executable, "build_pipeline.py"], cwd=tmp, check=True, capture_output=True)
            built = json.loads((Path(tmp) / "pipeline.ipynb").read_text(encoding="utf-8"))
        text = lambda nb: ["".join(c["source"]) for c in nb["cells"]]
        self.assertEqual(text(built), text(self.notebook))

    def test_verdicts_follow_from_their_checks(self):
        for h in self.verdict["horizons"]:
            c = h["checks"]
            rest = all(v for k, v in c.items() if k != "needs_qpu")
            self.assertEqual(h["verdict"], "GO" if rest and c["needs_qpu"] else "PARTIAL-GO" if rest else "NO-GO")

    def test_candidate_follows_from_the_stored_runs(self):
        for cz_limit in (125, 62):          # the rule as fixed, and one expected error with the noise per qubit
            score = {}
            for r in self.variants["runs"]:
                ideal, device = (mean([x[c]["val"] for x in r["rows"]]) for c in ("ideal", "device"))
                if r["cz"] < cz_limit and r["t_tx"] < 0.1 and device >= ideal - 0.02:
                    score[r["name"]] = device
            self.assertEqual(max(score, key=score.get), self.variants["candidate"])
        self.assertEqual(self.verdict["best_variant"], self.variants["candidate"])

    def test_quality_check_follows_from_the_stored_runs(self):
        run = next(r for r in self.variants["runs"] if r["name"] == self.variants["candidate"])
        for horizon, condition in zip(self.verdict["horizons"], ("device", "ideal", "ideal")):
            passed = True
            for control in ("xgb", "+logreg", "+rbf-svm"):
                gain = [r[condition]["cascade"] - r[control] for r in run["rows"]]
                passed &= mean(gain) > 0 and sum(g > 0 for g in gain) >= 7
            self.assertEqual(horizon["checks"]["quality"], passed)

    def test_readme_shows_the_stored_verdicts_and_variants(self):
        for h in self.verdict["horizons"]:
            cells = ["pass" if h["checks"][k] else "fail" for k in ("quality", "noise", "latency", "needs_qpu")]
            self.assertIn(f"| {h['horizon']} | {' | '.join(cells)} | **{h['verdict']}** |", self.readme)
        for v in self.variants["summary"]:
            line = next(x for x in self.readme.splitlines() if x.startswith(f"| {v['name']} |"))
            self.assertIn(f"| {v['cz']} |", line)
            self.assertIn(f"| {v['device']['pr_auc']:.3f} |", line)

    def test_readme_clean_runs_count_an_error_on_both_qubits(self):
        section = self.readme.split("To find that point")[1].split("![")[0]
        rows = re.findall(r"^\| \d+ \|.*\| ([\d,]+) \| ([\d.e-]+)% \|$", section, flags=re.M)
        self.assertEqual(len(rows), 3)
        for cz, percent in rows:
            expected = 100 * (1 - P2) ** (2 * int(cz.replace(",", "")))
            self.assertLess(abs(float(percent) / expected - 1), 0.1)

    def test_readme_lambda_matches_the_notebook(self):
        self.assertIn("Lambda " + re.search(r"Lambda at p=1e-3 / 8e-3\s+([\d.]+)", self.output)[1] + " at p = 1e-3", self.readme)

    def test_no_text_gives_the_error_per_qubit_as_error_per_cz(self):
        texts = [self.readme] + ["".join(c["source"]) for c in self.notebook["cells"]]
        texts += [(CASE / f).read_text(encoding="utf-8") for f in ("resources.py", "variants.py", "pipeline.py")]
        for t in texts:
            self.assertEqual(re.findall(r"0\.8% (?:error )?per CZ|0\.8% CZ error|8e-3 per CZ", t), [])

    def test_files_named_in_the_readme_exist(self):
        for name in set(re.findall(r"`([\w/]+\.(?:py|json|ipynb|png))`", self.readme)):
            self.assertTrue((CASE / name).exists() or (CASE / "figures" / name).exists(), name)


@unittest.skipIf(missing("numpy", "pennylane", "pytket") and not REQUIRED, "numpy, pennylane or pytket is not installed")
class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CASE))
        cls.addClassCleanup(sys.path.remove, str(CASE))
        import numpy as np
        import pipeline as pl
        import processors as pr
        import variants as vr
        cls.np, cls.pl, cls.pr, cls.vr = np, pl, pr, vr
        cls.X = np.random.default_rng(7).normal(size=(4, 6))

    def test_thresholds_of_the_rule(self):
        def summary(wins=8, cz=20):
            rows = [dict({"xgb": 0.5, "+logreg": 0.5, "+rbf-svm": 0.5},
                         **{c: dict(val=0.7, cascade=0.6 if s < wins else 0.49) for c in ("ideal", "device")}) for s in range(8)]
            return self.vr.summary(dict(name="x", kernel="projected", k=6, reps=2, pairs="line", cz=cz, depth=77, shots=1000,
                                        circuits_per_tx=3, t_tx=0.02, rows=rows))
        self.assertEqual([summary(wins=w)["device"]["quality"] for w in (6, 7)], [False, True])
        self.assertEqual([summary(cz=c)["eligible"] for c in (124, 125)], [True, False])

    def test_hardware_results_follow_the_written_rules(self):
        from statistics import mean
        base = Path(self.vr.__file__).parent
        hw = json.loads((base / "hardware" / "results.json").read_text(encoding="utf-8"))
        rows = {r["seed"]: r for r in next(r for r in json.loads((base / "variants.json").read_text(encoding="utf-8"))["runs"]
                                           if r["name"] == "proj-line-r2-k6")["rows"]}
        d = hw["detection"]; p = d["pr_auc"]; h = p["kernel_hardware"]
        self.assertTrue(all(r["rms"] <= hw["pilot"]["accept_rms"] for r in hw["pilot"]["runs"].values()))
        self.assertEqual(d["simulation_holds"], abs(mean(h) - mean(p["kernel_ideal"])) <= 0.005)
        self.assertEqual(d["beats_classical"], all(a > b for n in ("+logreg", "+rbf-svm") for a, b in zip(h, p[n])))
        for n in ("+logreg", "+rbf-svm"):       # the same classical results as in simulation
            for s, value in zip(d["subsamples"], p[n]):
                self.assertAlmostEqual(value, rows[s][n], places=9)

    def test_features_match_pennylane(self):
        import pennylane as qml
        x, k = self.X[0], 6

        @qml.qnode(qml.device("default.qubit", wires=k))
        def circuit():
            for _ in range(2):
                for i in range(k):
                    qml.Hadamard(i)
                for i in range(k):
                    qml.RZ(x[i], i)
                for i in range(k - 1):
                    qml.IsingZZ(x[i] * x[i + 1], [i, i + 1])
            return [qml.expval(P(q)) for q in range(k) for P in (qml.X, qml.Y, qml.Z)]
        got = self.vr.bloch(self.vr.density(self.X[:1], k, 2, "line"), k)[0]
        self.np.testing.assert_allclose(got, self.np.array(circuit()), atol=1e-5)

    def test_processor_benchmark_computes_the_same_features(self):
        np, k = self.np, 6
        z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k - 1, -1, -1)) & 1)).astype(np.float32)
        for pairs in ("line", "all"):
            want = self.vr.bloch(self.vr.density(self.X, k, 2, pairs), k)
            np.testing.assert_allclose(self.pr.features(np, self.X.astype(np.float32), z, pairs=pairs), want, atol=1e-5)

    def test_windows_give_the_full_result_with_and_without_noise(self):
        for noise in ({}, dict(p1=3e-4, p2=P2, cz_per_zz=2.0)):
            full = self.vr.bloch(self.vr.density(self.X, 6, 2, "line", **noise), 6)
            self.np.testing.assert_allclose(self.vr.bloch_line(self.X, 6, 2, **noise), full, atol=1e-5)

    def test_each_output_depends_on_five_qubits(self):
        self.assertEqual(self.vr.cone_size("projected", 100, 2, "line"), 5)
        self.assertEqual(self.vr.cone_size("projected", 20, 2, "all"), 20)
        moved = self.X.copy()
        moved[:, 3] += 1.0                  # distance 3 from qubit 0, distance 2 from qubit 1
        f = lambda X: self.vr.bloch(self.vr.density(X, 6, 2, "line"), 6)
        change = self.np.abs(f(moved) - f(self.X))
        self.assertLess(change[:, :3].max(), 1e-5)
        self.assertGreater(change[:, 3:6].max(), 1e-3)

    def test_noise_model_acts_on_both_qubits_of_a_cz(self):
        import pennylane as qml
        tape = qml.tape.QuantumScript([qml.CZ([0, 1])], [qml.expval(qml.Z(0))])
        noisy = qml.noise.add_noise(tape, self.pl.superconducting_like_noise())[0][0]
        after = [op for op in noisy.operations if op.name == "DepolarizingChannel"]
        self.assertEqual(sorted(op.wires[0] for op in after), [0, 1])
        self.assertTrue(all(abs(float(op.parameters[0]) - self.vr.P2) < 1e-12 for op in after))
        self.assertAlmostEqual(self.vr.clean_run(1), (1 - P2) ** 2)

    def test_selected_circuit_compiles_to_the_published_size(self):
        v = next(s for s in load("variants.json")["summary"] if s["name"] == "proj-line-r2-k6")
        s = self.pl.tk_stats(self.pl.tk_compile(self.vr.circuit(0.1 * self.X[0], None, 6, 2, "line"), self.pl.line_map(6)))
        self.assertEqual((s["2q"], s["depth"]), (v["cz"], v["depth"]))
        self.assertAlmostEqual(v["t_tx"], 3 * v["shots"] * self.pl.shot_time_s(s["depth"]))


if __name__ == "__main__":
    unittest.main()

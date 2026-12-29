"""Two separate questions about every case: how far is it from a GO, and do its numbers reproduce?

python tools/scorecard.py                  write SCORECARD.md and the demos part of SECTORS.md from the stored results
python tools/scorecard.py --against HEAD   after re-running notebooks: compare verdict.json with that commit

There is no combined score on purpose: a case can be fully reproducible and still be a NO-GO.
Standard library only.
"""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.10      # relative change allowed in a layer value when a notebook is re-run


STEPS = ("Works in simulation, without noise", "With noise, matches the strongest classical method tested",
         "Beats it in quality", "Takes less time", "Needs a QPU: a CPU cannot simulate it")

QUESTIONS = ("What makes it hard?", "How far do classical methods get?", "What could a quantum computer add?",
             "What is already answered, and with what evidence?", "What is still open, and what experiment would answer it?")
CARDS = "<!-- CARDS:START -->", "<!-- CARDS:END -->"

START, END = "<!-- DEMOS:START -->", "<!-- DEMOS:END -->"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def is_tie(differences):
    """The mean difference is smaller than its standard error."""
    return abs(mean(differences)) < stdev(differences) / sqrt(len(differences))


def asset_split():
    data = load("cases/optimization/asset-split/warm_start.json")
    sizes = {s["N"]: s for s in data["summary"]}
    missed = {N: sum(r["gw"] == 0 for r in data["rows"] if r["N"] == N) for N in sizes}
    d = sizes[16]
    assert sizes[8]["gw"] > sizes[12]["gw"] > d["gw"]       # the card says that the chance falls with size
    assert d["qaoa_ideal"] < d["gw"]        # the text below says that noise is not the blocker
    return dict(case="optimization/asset-split", tested="hybrid of Section 8.7, 16 assets",
                metric="probability that one start reaches the optimum", quantum=d["qaoa_noisy"], control=d["gw"],
                control_name="Goemans-Williamson start", margin=d["vs_gw"][0], wins=d["vs_gw"][1], of=d["instances"], needed=8,
                noise="no gain to protect", latency="not measured", hard="no (16 qubits)",
                kind="QAOA start + classical local search", simple=f"{d['random']:.3f} (random start)",
                source="there is no gain",
                steps=[(d["qaoa_ideal"] > d["random"], f"{d['qaoa_ideal']:.3f}, and a random start gives {d['random']:.3f}"),
                       (d["vs_gw"][0] >= 0, f"{d['qaoa_noisy']:.3f} against {d['gw']:.3f}"),
                       (d["vs_gw"][0] > 0 and d["vs_gw"][1] >= 8, f"wins {d['vs_gw'][1]} of {d['instances']}, needs 8"),
                       (None, "not measured"), (False, "16 qubits")],
                sector="Finance", problem="Split correlated assets into two baskets", blocker="Quality",
                closer=[f"Nothing measured so far. Using QAOA as a start for local search gives {d['qaoa_noisy']:.3f}, about the "
                        f"same as a random start ({d['random']:.3f})."],
                not_enough=[f"Better hardware: without noise the result is {d['qaoa_ideal']:.3f}, still far below the classical "
                            f"{d['gw']:.3f}."],
                still_needs=["**Quality:** starts that beat Goemans-Williamson in at least 8 of 10 instances, at 12 and 16 assets. "
                        "Not tested: more QAOA layers (p > 2) or other quantum methods.",
                        "**Hard to simulate:** the same gain at sizes a CPU cannot simulate.",
                        "**Time:** measured for the whole hybrid, not only for one circuit.",
                        "**Data:** real returns; today they are synthetic."],
                hard_part="Size", card=[
                    "**Size.** The number of possible splits doubles with each asset, and the general problem (MaxCut) is NP-hard. That is "
                    "about the worst cases: at the sizes tested here, checking every split is still possible.",
                    f"The exact answer is known up to 16 assets. One Goemans-Williamson start reaches it with probability "
                    f"{sizes[8]['gw']:.2f} at 8 assets, {sizes[12]['gw']:.2f} at 12 and {d['gw']:.2f} at 16, on average. It never "
                    f"reached it in {missed[12]} of {d['instances']} instances at 12 assets and in {missed[16]} of {d['instances']} at 16. "
                    "We did not measure quality at larger sizes.",
                    "Propose good starting splits for a classical local search.",
                    f"QAOA with 1 or 2 layers does not give better starts than chance ({d['qaoa_ideal']:.3f} without noise, "
                    f"{d['random']:.3f} at random, 16 assets). Evidence: simulation, {d['instances']} synthetic instances per size.",
                    "From what size, and with what structure, do good classical solvers fail on real returns? Next experiment: run "
                    "strong classical solvers on larger instances, before any quantum circuit."])


def fraud_detection():
    base = "cases/machine-learning/fraud-detection/"
    data, verdict = load(base + "variants.json"), load(base + "verdict.json")
    v = next(s for s in data["summary"] if s["name"] == data["candidate"])
    name = max(("+logreg", "+rbf-svm"), key=lambda k: v["controls"][k])
    margin, wins = v["device"]["gain_wins"][name]
    first = next(s for s in data["summary"] if s["name"] == "fid-all-r2-k4")
    more = load(base + "more_qubits.json")["summary"]
    assert not v["ideal"]["quality"] and not any(s[c]["quality"] for s in more for c in ("ideal", "device"))
    rows = next(r for r in data["runs"] if r["name"] == v["name"])["rows"]
    base_pr = mean(r["xgb"] for r in rows)
    hw = load(base + "hardware/results.json")["detection"]
    ms, on_device = 1e3 * hw["s_per_transaction"], mean(hw["pr_auc"]["kernel_hardware"])
    assert hw["simulation_holds"] and not hw["beats_classical"]      # the text below says so
    ends = [v["device"]["pr_auc"], *(v["controls"][k] for k in ("+logreg", "+rbf-svm"))]
    assert max(ends) - min(ends) < 0.005        # the card says that they end at almost the same score
    tie = is_tie([r["device"]["cascade"] - r[name] for r in rows])
    cpu = next(r["cpu_s"] for r in load(base + "processors.json")["rows"] if (r["k"], r["batch"]) == (v["k"], 907))
    assert min(v["controls"][k] for k in ("+logreg", "+rbf-svm")) > base_pr        # a classical second stage also improves XGBoost
    c, word = verdict["horizons"][0]["checks"], lambda ok: "pass" if ok else "fail"
    return dict(case="machine-learning/fraud-detection", tested=f"{v['name']}, second stage after XGBoost",
                metric="PR-AUC", quantum=v["device"]["pr_auc"], control=v["controls"][name], control_name="XGBoost " + name,
                margin=margin, wins=wins, of=data["n_subsamples"], needed=7,
                noise=f"{word(c['noise'])} (drop {v['val_ideal'] - v['val_device']:.3f}, limit 0.02)",
                latency=f"{word(c['latency'])} ({1e3 * v['t_tx']:.0f} ms estimated, {ms:.0f} ms on hardware without queue, limit 100 ms)",
                hard="yes" if c["needs_qpu"] else "no (each output depends on 5 qubits)",
                kind="XGBoost + quantum kernel", simple=f"{base_pr:.3f} (XGBoost alone)",
                source="from adding a second stage; a classical one gives the same",
                steps=[(v["val_ideal"] > 0.1, f"validation PR-AUC {v['val_ideal']:.3f}; chance gives 0.006"),
                       (margin > 0 or tie, f"{v['device']['pr_auc']:.3f} against {v['controls'][name]:.3f}, a tie in simulation; on hardware {on_device:.4f} "
                                            f"against {mean(hw['pr_auc'][name]):.4f}, slightly below"),
                       (margin > 0 and wins >= 7, f"wins {wins} of {data['n_subsamples']}, needs 7"),
                       (907 * v["t_tx"] < cpu, f"907 transactions: {907 * hw['s_per_transaction']:.0f} s on a QPU, at the measured rate, "
                                               f"{1e3 * cpu:.1f} ms simulated on a CPU"),
                       (c["needs_qpu"], "each output depends on 5 qubits")],
                sector="Finance", problem="Rank card transactions by fraud risk", blocker="Quality",
                closer=[f"A new kernel design cut the estimated QPU time per transaction from {first['t_tx']:.1f} s to {v['t_tx']:.2f} s.",
                        f"A line of {v['k']} qubits needs {v['cz']} CZ gates instead of {first['cz']}, and passes the noise check.",
                        "Sending only the most suspicious 1% to the quantum step makes the workload small.",
                        f"It ran on an IBM device: PR-AUC {on_device:.3f}, as the ideal kernel gives, at about {ms:.0f} ms per transaction without queue."],
                not_enough=[f"More qubits: {', '.join(str(s['k']) for s in more)} qubits do not pass the quality check.",
                            "Less noise: the ideal, noise-free version does not pass it either."],
                still_needs=[f"**Quality:** beat both classical second stages in at least 7 of 8 subsamples (now {wins} against the strongest).",
                        "**Hard to simulate:** outputs that depend on more than 30 qubits (now 5), without losing the result to noise.",
                        "**Evidence:** a hardware run with 8 subsamples and the queue included, and more validation frauds (now 24 in the second stage)."],
                hard_part="Data (hypothesis)", card=[
                    "**Probably the data, not the computation.** Fraud is rare (0.17% of the transactions), and three different second "
                    f"models end at almost the same score ({min(ends):.3f} to {max(ends):.3f}). This is a hypothesis: the three used the same "
                    "400 training rows and 6 features, so the limit can also come from that choice.",
                    f"XGBoost alone reaches a PR-AUC of {base_pr:.3f}, and {v['controls'][name]:.3f} with a classical second model. We did not "
                    "test every strong classical model.",
                    "Compare the most suspicious 1% in a different way (a quantum kernel).",
                    f"A second model helps, and a classical one helps as much as the quantum one. Evidence: simulation with {data['n_subsamples']} "
                    f"training samples, and one IBM device with {len(hw['subsamples'])}.",
                    "Is there information that no model is using? Next experiment: give the classical second models more rows and all "
                    "the features. If the score rises, the limit was our choice and not the data."])


def spin_dynamics():
    data = load("cases/materials/spin-dynamics/results.json")
    small, big = data["summary"]
    n, tol = big["instances"], 0.03
    within = {p: sum(abs(o["zne"] - o["ref"]) <= tol for o in data["sweep"] if o["p"] == p) for p in (8e-3,)}
    now = {N: [abs(o["zne"] - o["ref"]) <= tol for o in data["current"] if o["N"] == N] for N in (16, 20)}
    fast = {(o["N"], o["h"], o["t"]): o["classical_s"] for o in data["rows"]}
    assert not any(abs(o["zne"] - o["ref"]) <= tol and o["qpu_s"] < fast[o["N"], o["h"], o["t"]] for o in data["current"])
    ideal = max(abs(o["ideal"] - o["ref"]) for o in data["rows"])
    assert within[8e-3] == big["within"] and ideal < tol
    cz = sorted({f["cz"] for f in data["frontier"] if f["L"] == 8})
    best = {}           # 64 spins: the most precise setting that fits in memory, for each classical method
    for f in (f for f in data["frontier"] if f["L"] == 8 and f["value"] is not None):
        now_best = best.setdefault((f["h"], f["t"]), {}).get(f["method"])
        if now_best is None or (f["setting"] > now_best["setting"]) == (f["method"] == "mps"):
            best[f["h"], f["t"]][f["method"]] = f
    apart = sum(abs(b["mps"]["value"] - b["spd"]["value"]) > tol for b in best.values())
    t = [o["qpu_s"] for o in data["rows"]], [o["classical_s"] for o in data["rows"]]
    return dict(case="materials/spin-dynamics", tested="Trotter circuit with error mitigation, 20 spins",
                metric=f"share of instances within {tol} of the exact value", quantum=big["within"] / n, control=1.0,
                control_name="fastest of three methods", margin=big["within"] / n - 1.0, wins=big["both"], of=n, needed=8,
                noise=f"fail (within {tol} in {big['within']} of {n}, needs 8)",
                latency=f"fail (faster than classical in {big['faster']} of {n}, needs 8)", hard="no (20 qubits)",
                kind="quantum circuit + classical mitigation", simple="not defined", source="there is no gain",
                steps=[(ideal < tol, f"error at most {ideal:.3f}, tolerance {tol}"),
                       (big["within"] >= 8, f"{big['within']} of {n} within the tolerance, needs 8; {sum(now[20])} of 9 with the lower "
                                            "error of a current device, in simulation"),
                       (big["within"] > n, "the classical methods meet the tolerance in all instances"),
                       (big["faster"] >= 8, f"faster in {big['faster']} of {n}, needs 8"), (False, "20 qubits")],
                sector="Materials", problem="Follow a magnet after a field is switched on", blocker="Size",
                closer=[f"The algorithm works without noise: the error is at most {ideal:.3f}, and the tolerance is {tol}.",
                        "The magnet has the same shape as a grid of qubits, so the circuit needs no SWAP gates.",
                        f"Our assumed error is pessimistic. In simulation, with the CZ error that a current device reports (0.2%, gate errors only), "
                        f"{sum(now[16])} of 9 instances at 16 spins and {sum(now[20])} of 9 at 20 spins meet the tolerance."],
                not_enough=[f"Error mitigation alone: {small['within']} of 9 instances at 16 spins and {big['within']} of 9 at 20 spins.",
                            f"Less noise alone: with that lower error, no instance is also faster. At these sizes a laptop needs {min(t[1]):.3f} to {max(t[1]):.2f} s, and the QPU an "
                            f"estimated {min(t[0]):.2f} to {max(t[0]):.2f} s."],
                still_needs=["**Size:** a larger lattice where strong classical methods become slow or stop agreeing, checked with "
                             "better methods than ours.",
                             "**Noise:** at least 8 of 9 instances within the tolerance on real hardware, not only in simulation.",
                             f"**Both at once:** 64 spins need {cz[0]:,} to {cz[-1]:,} CZ gates, so they need even less noise.",
                             "**Data:** the parameters of a real material; today it is a model magnet."],
                hard_part="Physics and size", card=[
                    "**The physics.** The spins become more correlated with time, and an exact description doubles with each spin.",
                    f"Up to 20 spins a laptop needs at most {max(t[1]):.2f} s. At 64 spins, with our laptop limits, two classical methods differ "
                    f"by more than the tolerance in {apart} of {len(best)} tests. That shows the limit of our settings, not of classical computing.",
                    "Imitate the magnet directly: one qubit for each spin.",
                    f"The algorithm is precise enough without noise (error at most {ideal:.3f}, tolerance {tol}), and a laptop is faster at these "
                    "sizes. Evidence: simulation and time estimates; nothing has run on hardware.",
                    "Where do the best classical methods stop being reliable? Next experiment: repeat the 64-spin tests with stronger "
                    "classical methods and more memory, until they agree or clearly fail."])


def reached(steps):
    """Steps passed in a row from the first one."""
    return next((i for i, (ok, _) in enumerate(steps) if not ok), len(steps))


CASES = [fraud_detection, asset_split, spin_dynamics]


def render():
    R = [f() for f in CASES]
    line = lambda name, f: "| " + " | ".join([name] + [f(r) for r in R]) + " |"
    today = {r["case"]: load(f"cases/{r['case']}/verdict.json")["horizons"][0]["verdict"] for r in R}
    return "\n".join([
        "# Scorecard: how far is each case from a GO?", "",
        "Generated by `python tools/scorecard.py` from the stored results; do not edit by hand. Everything quantum is",
        "simulated or estimated, except where it says hardware. Margins use different metrics, so do not compare them between cases.", "",
        line("Today", lambda r: f"[{r['case']}](cases/{r['case']}/)"), "|---" * (len(R) + 1) + "|",
        line("Tested", lambda r: r["tested"]), line("Metric", lambda r: r["metric"]),
        line("Quantum, with noise", lambda r: f"{r['quantum']:.3f}"),
        line("Strongest classical control", lambda r: f"{r['control']:.3f} ({r['control_name']})"),
        line("**Margin**", lambda r: f"**{r['margin']:+.4f}**"),
        line("Wins against that control", lambda r: f"{r['wins']} of {r['of']} (needs {r['needed']})"),
        line("Noise", lambda r: r["noise"]), line("Time", lambda r: r["latency"]),
        line("Hard to simulate", lambda r: r["hard"]), line("**Main blocker**", lambda r: f"**{r['blocker']}**"), line("**Verdict**", lambda r: f"**{today[r['case']]}**"), "",
        "What has moved each case closer to a GO, and what is still needed: [SECTORS.md](SECTORS.md).", "",
        "A margin above zero is not enough: the wins must also reach the limit that was fixed before each run.", "",
        "## Simple classical, hybrid, strongest classical", "",
        "A hybrid can beat a simple classical method and still give no quantum advantage. The fair control is the strongest",
        "classical method **that we tested**; better ones may exist.", "",
        line("", lambda r: r["case"]), "|---" * (len(R) + 1) + "|",
        line("Metric", lambda r: r["metric"]), line("Simple classical", lambda r: r["simple"]),
        line("Quantum part, with noise", lambda r: f"{r['quantum']:.3f} ({r['kind']})"),
        line("Strongest classical tested", lambda r: f"{r['control']:.3f} ({r['control_name']})"),
        line("Where the gain comes from", lambda r: r["source"]), "",
        "## The ladder: how far did each case get?", "",
        "This ladder describes the results. It was added after them and does not decide the verdict.", "",
        line("Step", lambda r: r["case"]), "|---" * (len(R) + 1) + "|",
        *[line(f"{i + 1}. {name}", lambda r: f"**{ {True: 'yes', False: 'no', None: '?'}[r['steps'][i][0]] }**: {r['steps'][i][1]}")
          for i, name in enumerate(STEPS)],
        line("**Steps reached in a row**", lambda r: f"**{reached(r['steps'])} of {len(STEPS)}**"), "",
        "- A tie means that the mean difference is smaller than its standard error. It is not an advantage.",
        "- Time only: money and energy were not measured. QPU times do not include the queue, and are estimates except where it says hardware.",
        "- The asset case tests QAOA as a start for local search. Alone, at 8 assets, QAOA does beat a random split in simulation.", "",
        "**Do the numbers reproduce?** Run a case's `run_pipeline.py`, then `python tools/scorecard.py --against HEAD`. It",
        f"compares the verdicts and the value of every layer ({TOLERANCE:.0%} tolerance). It does not repeat the long experiments",
        "whose results the notebooks read from JSON files, and it says nothing about hardware or other data.", ""])


def demos():
    out = []
    for r in (f() for f in CASES):
        verdict = load(f"cases/{r['case']}/verdict.json")["horizons"][0]["verdict"]
        out += [f"### {r['sector']}: {r['problem']}", "",
                f"Demo: [{r['case']}](cases/{r['case']}/). Today: **{verdict}**. Main blocker: **{r['blocker'].lower()}**.", ""]
        for title, key in (("What moved it closer to a GO", "closer"), ("What was tested and is not enough", "not_enough"),
                           ("What it still needs", "still_needs")):
            out += [f"**{title}**", ""] + [f"- {x}" for x in r[key]] + [""]
    return "\n".join(out)


def cards():
    R = [f() for f in CASES]
    today = {r["case"]: load(f"cases/{r['case']}/verdict.json")["horizons"][0]["verdict"] for r in R}
    out = ["| Problem | Where the difficulty is | QPU today |", "|---|---|---|"]
    out += [f"| [{r['problem']}](cases/{r['case']}/) | {r['hard_part']} | {today[r['case']]} |" for r in R] + [""]
    for r in R:
        out += [f"### {r['problem']}", ""] + [f"{i}. *{q}* {a}" for i, (q, a) in enumerate(zip(QUESTIONS, r["card"]), 1)] + [""]
    return "\n".join(out)


def sectors(text):
    """SECTORS.md with the parts between the markers rebuilt; the rest is written by hand."""
    for (start, end), build in ((CARDS, cards), ((START, END), demos)):
        before, rest = text.split(start)
        text = before + start + "\n" + build() + end + rest.split(end)[1]
    return text


def compare(new, old):
    """List of (check, passed) between two verdict.json contents."""
    out = [("verdicts", [h["verdict"] for h in new["horizons"]] == [h["verdict"] for h in old["horizons"]])]
    before = {x["id"]: x["value"] for x in old["layers"]}
    out.append(("same layers", [x["id"] for x in new["layers"]] == list(before)))
    for x in new["layers"]:
        a, b = x["value"], before.get(x["id"])
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        out.append((f"layer {x['id']}: {b} -> {a}", abs(a - b) <= TOLERANCE * abs(b) if numbers else a == b))
    return out


def against(ref):
    good = True
    for f in CASES:
        path = f"cases/{f()['case']}/verdict.json"
        if not subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "--name-only", ref, "--", path]):
            print(f"{path}: new case, not in {ref}; nothing to compare")
            continue
        old = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"]))
        checks = compare(load(path), old)
        print(f"{path}: {sum(ok for _, ok in checks)} of {len(checks)} checks agree with {ref}")
        for name, ok in checks:
            if not ok:
                print("   differs:", name)
        good &= all(ok for _, ok in checks)
    return good


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--against":
        sys.exit(0 if against(sys.argv[2]) else 1)
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    (ROOT / "SCORECARD.md").write_text(render(), encoding="utf-8")
    path = ROOT / "SECTORS.md"
    path.write_text(sectors(path.read_text(encoding="utf-8")), encoding="utf-8")
    print("wrote SCORECARD.md and SECTORS.md")

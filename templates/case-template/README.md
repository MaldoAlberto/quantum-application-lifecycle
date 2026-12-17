# <Domain> / <Case name>

> One sentence: the application question, in plain words.

**Status:** last tested YYYY-MM-DD. Runtime: N min on a laptop CPU.

## Problem

- Business or science question.
- Data: real or synthetic, source, seed.
- Instance size used in the notebook, and sizes in the scale curve.

## Layers (one tool, one job, one number)

Fill every row. If a layer does not apply, say why in one line.

| # | Layer | Phase | Tool (cross-check) | Runs on | Number (this run) |
|---|-------|-------|--------------------|---------|-------------------|
| 1 | Formulation | Pre-QPU | | CPU | qubits, terms |
| 2 | Classical baseline | Pre-QPU | | CPU | optimum, heuristic quality, time |
| 3 | Algorithm (ideal sim) | Pre-QPU | | CPU+QPU loop | quality, success probability |
| 4 | Compilation | Pre-QPU | | CPU | routed 2q gates, depth |
| 5 | Execution + mitigation | QPU | | QPU shots + CPU | noisy / mitigated quality, shot overhead |
| 6 | Error correction + decoding | QPU / Post-QPU | | QPU + decoder | logical error per round, Λ |
| 7 | Fault-tolerant estimate | Estimations | | CPU | d, physical qubits, time per shot |
| 8 | Decision per horizon | Decision | | CPU | verdicts below |

## Verdict per horizon

| Horizon | What decides it | Verdict (this instance) | What would have to change for GO |
|---------|-----------------|-------------------------|----------------------------------|
| Today (NISQ) | | | |
| Near future (early FT) | | | |
| Later (full FT) | | | |

## Assumptions

- Noise model and physical error rates:
- Error budget (per shot / per circuit):
- Shot counts:
- Synthesis / magic-state cost model:
- Extrapolated values (and how they are labeled):

## Known limitations / future work

-

## Files and run

```
python build_<case>.py   # optional: regenerate the notebook from source
python run_<case>.py     # execute the notebook in place
```

Pinned versions: list every package used.

## verdict.json

Every case must emit `verdict.json` in its directory, written by the notebook from executed
values and matching `schema/verdict.schema.json` (8 layers, 3 horizons). Re-run the case after
hardware or tool changes and commit the changed file: its history is the dated record of the
verdict.

## Checklist before opening a pull request

- [ ] All 8 layers filled, one number each, printed by the notebook.
- [ ] Verdict table per horizon, each NO-GO names the number that would have to change.
- [ ] Assumptions listed next to the numbers they affect.
- [ ] Classical baseline is the best practical heuristic you can run, not only brute force.
- [ ] Free, local, vendor-neutral tools; no account or API key needed.
- [ ] Versions pinned; installation cell installs only missing packages.
- [ ] Runs on a laptop CPU in under 10 minutes with 0 errors; executed notebook committed.
- [ ] Seeds fixed; no secrets or personal paths in any file.
- [ ] Last notebook cell writes `verdict.json` from executed values and validates it against
      `schema/verdict.schema.json`.
- [ ] `python tools/build_cases_table.py` run from the repository root (Cases table regenerated);
      new terms added to GLOSSARY.md.

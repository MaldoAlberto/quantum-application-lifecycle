# Contributing a case

Not ready to build a case? You can propose a problem from your sector or challenge a result: see [SECTORS.md](SECTORS.md).

The repository grows one application at a time. A case is a directory
`cases/<domain>/<case>/` that takes one application through the 8 layers of the lifecycle
(see [LIFECYCLE.md](LIFECYCLE.md)) and ends with a verdict per horizon.

## Steps

1. Copy `templates/case-template/` to `cases/<domain>/<case>/` (for example
   `cases/chemistry/h2-ground-state/`). Use lowercase names with hyphens.
   Publish the decision rule in `RULE.md` before the runs that decide the verdict: see [OPEN_PAPER.md](OPEN_PAPER.md#the-rule-goes-first).
2. Fill the 8 layers in a notebook, following the checklist in the template README. One tool, one
   job and one number per layer.
3. Write the case README from the template: problem, layer table, verdict table, assumptions,
   known limitations, files, and how to run.
4. Make the notebook write `verdict.json` in the case directory (see below), then run
   `python tools/build_cases_table.py` from the repository root. It rebuilds the Cases table in the
   top-level [README.md](README.md); do not edit that table by hand.
   Add the case to `tools/scorecard.py` with its sector, main blocker, what moved it closer to a GO and what it
   still needs. Then run it to update [SCORECARD.md](SCORECARD.md) and [SECTORS.md](SECTORS.md).
5. Add any new term to [GLOSSARY.md](GLOSSARY.md).

## Required outputs

- **One number per layer**, printed by the notebook and repeated in the case README.
- **A verdict table per horizon** (today, near future, later), each row with the number that
  would have to change for a GO.
- **An assumptions list**: noise model, physical error rates, error budget, shot counts, data
  source (real or synthetic), and anything extrapolated.
- **Known limitations / future work** in the case README.
- **`verdict.json`**, written by the notebook's last cell from executed values (never typed by
  hand) and validated against [schema/verdict.schema.json](schema/verdict.schema.json): case id,
  domain, title, date, tool versions, instance, the 8 layers (phase, tool, runs on, metric, value,
  unit), the 3 horizons (verdict GO / NO-GO / INCONCLUSIVE and what would flip it), assumptions,
  extrapolated values and references. `cases/optimization/asset-split/build_pipeline.py` has a
  working example.

## Re-running a case

Hardware, error rates and tools change. Re-running a case after such a change, and committing the
changed `verdict.json` (and the regenerated table), is encouraged. The version history of each
`verdict.json` is the dated record of how the verdict moved.

## Rules

- **Vendor-neutral.** Use free, open-source tools that run locally. Mixing tools from different
  communities is encouraged. Do not require an account, an API key or a paid cloud job to run the
  notebook. Keep the tone balanced across vendors.
- **Pin versions.** List every package with its version in the case README and in the notebook's
  installation cell. If a case needs a package not in `requirements.txt`, add it there pinned.
- **Laptop CPU, under 10 minutes.** The notebook must run end to end on a laptop CPU in less than
  10 minutes, with 0 errors. Use small instances; put larger sizes in a scale curve.
- **Reproducible.** Fix every random seed. Commit the executed notebook with its outputs.
- **Honest claims.** Write "we did not find", never "first". Limit every verdict to the instance
  studied. Label extrapolations.
- **No secrets and no personal paths** in any committed file.

## Optional decision evidence (v0.2 draft)

For cases using the proposed [methodology specification](METHODOLOGY.md), register a protocol
and store an optional decision evidence sidecar. See [decision evidence schema](schema/decision-evidence.schema.json).
Run `python -m pip install -r requirements-methodology.txt` and
`python tools/evaluate_decision.py examples/asset-split.evidence.json` to inspect the illustrative
retrospective example. Run `python -m unittest discover -s tests -v` before submitting changes.
This optional evaluator does not replace the existing case verdict or table generation.

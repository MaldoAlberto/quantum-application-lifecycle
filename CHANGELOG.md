# Changelog

## Unreleased

Added
- Case 1: a hybrid test (QAOA as a start for local search, against random and Goemans-Williamson starts) with a rule
  fixed before the run, and separate answers to "does it work" and "is a QPU worth it". The verdict stays NO-GO.
- Tests for that experiment (`tests/test_asset_split_warm_start.py`).

## 0.2.0 (2026-12-23)

Added
- Case 2, `machine-learning/fraud-detection`: quantum kernels alone and as a second stage after XGBoost, 8 variants,
  a follow-up up to 12 qubits, resource shares, a CPU/GPU/QPU view and open questions for the reader.
- Verdict schema: `PARTIAL-GO`, and optional `checks`, `variants` and `best_variant`. Earlier verdicts stay valid.
- Methodology v0.2 (draft) and its decision tools.
- Tests for case 2 (`tests/test_fraud_detection_case.py`), also run by the GitHub checks.

Fixed in case 2, after its first publication (the verdict did not change)
- The noise model puts 0.8% on each qubit after a CZ, about 1.6% per CZ. The text and the crossover figure said 0.8%
  per CZ, so the shares of clean runs were too high and the hardware improvement needed was half of the right value.
- "Needs a QPU" counted all qubits; it now counts the qubits that each circuit output depends on.
- QPU times now state that they assume one copy of the circuit at a time.
- Lambda at p = 1e-3 now uses 3,000,000 shots instead of 200,000 (it had 3 failures at distance 7).

Clarified in case 1
- Two labels now say that the 0.8% error acts on each qubit of a CZ. Its results were already computed that way.

## 0.1.0 (2026-12-17)

- Lifecycle method, verdict schema and case 1, `optimization/asset-split`.

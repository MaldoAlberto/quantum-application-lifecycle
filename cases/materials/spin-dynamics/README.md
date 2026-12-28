# Materials / Spin dynamics: one application, eight layers

> Compute how the magnetization of a 2D magnet changes after a field is switched on, and decide whether a QPU is worth using.

**Verdict: NO-GO** today, in the near future and later, at 16 and 20 spins. Everything quantum is simulated or estimated;
nothing ran on hardware. This is a model magnet, not a specific compound.

![The 8-layer pipeline for this case](figures/pipeline.png)

## Two questions, two answers

| Question | Answer today |
|---|---|
| **Does the quantum algorithm work?** | **Yes, without noise.** The error is at most 0.015 in the 18 instances (tolerance: 0.03) |
| **Is it worth using a QPU?** | **No.** With noise and mitigation, 4 of 9 instances (16 spins) and 2 of 9 (20 spins) meet the tolerance, and none of them is also faster than a laptop |

## The rule, fixed before the runs

A quantum result counts if its error is at most 0.03 **and** it is faster than the fastest of three classical methods
(state vector, matrix product state, sparse Pauli dynamics), in at least 8 of 9 instances, at 16 and at 20 spins.
A full GO also needs a size that classical methods cannot do. The complete rule is at the top of [experiment.py](experiment.py).

The rule was written before the runs, but it was not public at that time: it is published here together with the results, so
nobody outside can check the order. New cases publish their rule first (see [OPEN_PAPER.md](../../../OPEN_PAPER.md#the-rule-goes-first)).

| | 16 spins | 20 spins |
|---|---|---|
| Within the tolerance, after mitigation | 4 of 9 | 2 of 9 |
| Faster than the fastest classical method | 0 of 9 | 1 of 9 |
| **Both** | **0 of 9** | **0 of 9** |

![Results](figures/results.png)

## What would move it closer to a GO

- **A larger problem, the main blocker.** At 16 and 20 spins a laptop is faster. With 64 spins and our laptop limits, two classical methods differ by more than 0.03 in 3 of 4
  instances, so at least one has not converged. Stronger methods and computers exist, so this is not proof of a hard problem.
- **Low noise, shown on hardware.** Our assumed error is pessimistic. With the CZ error that a current square-lattice device
  reports (0.203%, arXiv:2611.14114), 8 of 9 instances meet the tolerance at both sizes, and none is also faster. This is a
  simulation with gate errors only, added after the verdict; its uncertainty reaches 0.040.
- **Both at once.** Those 64-spin circuits need 672 to 1,120 CZ gates, so they need even less noise.

## Limits

- The noise model is stated, not calibrated, and pessimistic for the best current devices: 0.8% error on each qubit after each CZ, readout assumed corrected.
- Noisy values are approximate. In the sweep at 0.2% error, the simulation uncertainty (0.041) is larger than the tolerance.
- The number of steps and the classical settings were chosen with the exact answer, which a real user does not have.
- QPU times are estimates without queue. Classical times come from one laptop.
- The later horizons are judged on the same small lattices, and their checks were written after the first results. They
  say nothing about larger ones. With 10,000 shots they also miss the strict error limit; more shots would add time.

## Next: a check on hardware

Nothing has run on hardware yet. [hardware-check/RULE.md](hardware-check/RULE.md) is a draft rule to test whether the
errors that a provider reports predict the real result. It is written so that anyone with a device can take part.
[hardware-check/ESTIMATES.md](hardware-check/ESTIMATES.md) estimates the same circuit for superconducting, trapped-ion and
neutral-atom devices.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # the notebook, less than one minute; reads results.json
```

`experiment.py` repeats the long experiment (about 15 minutes); its header lists the commands.

## Prior work

- arXiv:2603.15608 compares a quantum simulation on hardware with neutron-scattering data of a magnetic material.
- arXiv:2511.19340 compares large-scale classical methods on this model.
- arXiv:2409.03097 presents sparse Pauli dynamics in two and three dimensions.

This case does not claim a new method. It measures what is missing for a GO.

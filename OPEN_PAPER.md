# An open paper, built in public

**The question:** how far is each quantum application from a GO, what blocks it, and what measured change would bring it closer?

We share one case at a time, we ask people to challenge it, and we write the paper in this repository. There is no paper
yet. This page is the plan, and it can change.

## Where we are

- The published cases are simulated or estimated, except the fraud case, whose circuit also ran on one IBM device.
- The cases were chosen by us, not by someone who owns the problem.
- The rules of the current cases were published together with their results, so nobody outside can check which came first.
- We know of no independent repetition of a result.

Current numbers: [SCORECARD.md](SCORECARD.md). Closest published work, and what we do not claim:
[Related work](README.md#related-work).

## What would help most, in order

1. **A real problem from someone who has it.** [Propose a problem](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=propose-a-problem.yml); no quantum knowledge is needed.
2. **An independent repetition**, or a stronger classical method. [Repeat or challenge a result](https://github.com/MaldoAlberto/quantum-application-lifecycle/issues/new?template=challenge-a-result.yml); a result that does not reproduce is just as useful.
3. **A run on quantum hardware** of a circuit from a published case, with its raw counts.
4. **A new case**, best from a sector without a demo: see [SECTORS.md](SECTORS.md).

## The rule goes first

For every new case:

1. Publish a file `RULE.md` in the case folder **before** the runs that decide the verdict. It says the question, the classical
   methods to beat, the metric, the tolerance, the instances and what counts as GO, PARTIAL-GO and NO-GO.
2. Run the experiment and publish the results in a later commit.
3. If the rule has to change, keep the old one, and write what changed, why, and whether results were already known.

Trial runs are allowed. Say in `RULE.md` which ones were made and what they showed.

## When we would write it

A draft makes sense when all of these are true:

- [ ] Five or more cases, from at least four sectors
- [ ] At least one problem brought by someone who has it
- [ ] The rule of every new case published before its results
- [ ] At least one result repeated by someone outside the project
- [x] At least one run on quantum hardware (fraud case, one IBM device)
- [ ] The closest published work read in full and compared case by case

If the cases show nothing beyond the closest published work, we will say so here and keep the repository as a learning resource.

## Open decisions

These are proposals. Comment on them in an issue.

- **Credit.** Authorship for people who contribute a case, a hardware run, an independent repetition or a substantial part of
  the analysis or text, and who approve the final version. Acknowledgement, with permission, for other help.
- **License.** Code is MIT. Proposal for the text and figures of the paper: CC BY 4.0. Data keeps the license of its owner.
- **AI use.** State in the paper which parts used an AI assistant. The authors answer for all the content.

## How we will know if this works

We count problems proposed, results repeated and results corrected, not likes or stars. If three shared cases bring none
of them, we will change how we invite people before we build more cases.

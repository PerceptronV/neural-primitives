# Pre-norm and embedding scales in the local compositional NLI

## Architecture

The local composition training launcher now selects `local-prenorm`. Both G encoder layers already normalise before attention and feed-forward. Both D layers now do the same, with the original GELU, attention implementation, value/instruction pathways and residuals. The historical `local-11010` entry reproduces post-norm D. The pre-norm class records a buffer to distinguish its checkpoints on strict loading. Value and instruction initialisation standard deviations are independent options. Both use the same underlying local random draws multiplied by the requested scale divided by 0.02. The non-experimental default stays at 0.02 for both until there is joint-training evidence. Shared symbolic, unrelated domains and the author architecture keep their original protocols.

## Does scale help an interpreter acquire addition?

The historical learned hard programs failed all 8,856 validation queries involving a nonzero increment. We expected increasing the initial scale of the value representation relative to position signals to improve arithmetic acquisition, with a possible interaction with the instruction signal. The D-only diagnostic supplies distinct fixed instruction IDs for eight equally frequent operations (add one through five modulo 100, reverse, rotate left one and adjacent swaps). Each training batch has eight fresh length-20 lists per operation. The test bank has 256 fresh lists per operation and is shared across seeds and arms. Optimise D for 2,048 updates with deterministic relaxed-state execution, one supplied hard symbol, Adam at 0.001 and gradient clipping at 1. The bank seed is 2026120601. Training data seeds are 2026120700 plus model seed. These are supervised instruction meanings, distinct from unsupervised program induction.

Exact addition counts for seeds 0, 1 and 2, each out of 1,280. Reordering counts are out of 768 per seed.

| D residual order | Initial value / instruction SD | Addition at 128 | Addition at 512 | Addition at 2,048 | Reordering at 2,048 |
|---|---|---|---|---|---|
| Post | .02 / .02 | 0, 0, 0 | 1280, 1280, 1280 | 1280, 1280, 1280 | 516, 767, 768 |
| Pre | .02 / .02 | 0, 0, 0 | 1163, 1232, 937 | 1261, 1192, 1272 | 663, 765, 736 |
| Pre | 1 / .02 | 0, 0, 0 | 1279, 1279, 1280 | 1280, 1280, 1280 | 712, 733, 720 |
| Pre | .02 / 1 | 0, 0, 0 | 1169, 1262, 1280 | 1280, 1280, 1280 | 740, 768, 765 |
| Pre | 1 / 1 | 1280, 1280, 1280 | 1280, 1279, 1279 | 1280, 1280, 1280 | 753, 727, 729 |

At 128 updates all five arms scored zero exact reordering lists in all three seeds. Higher scales together accelerated acquisition of supplied arithmetic instructions. The post-norm control learned the supplied additions by 512 steps, so it can represent them. The joint experiment asks whether G and D actually discover usable arithmetic. Script: `scripts/nli_composition_scale_probe.py`. Raw results: `runs/nli-composition-scale-20261206-v1/probe/`. The fixed validation bank is a development readout.

## Joint composition experiment

Cross value and instruction SDs 0.02 and 1 with seeds 0, 1 and 2 under pre-norm. Match all other production settings, including the original two-million-specification corpus, eight slots, batch 512, 200,000 updates, G 8 to 0.1, D 2 to 0.5, and the existing optimiser and reuse objective. The post-norm production comparison uses the archived three seeds. In each pre-norm seed the four arms have identical initial weights except for the two embedding multipliers and the same minibatch order. The validation panel and full-split scorer stratify exact-list counts by the evaluator-defined target function after predicting. Report all seeds and both G readouts. The main outcome is hard-program exact accuracy on the 8,673 mixed and 183 add-only ID validation query lists, with 6,144 reorder-only queries as a control. Each condition also receives the existing familiar and OOD tests at the final update. An isolated source checkout supplies a common, immutable training implementation to the queued jobs.

All 105 NLI tests passed. A real two-step CPU training and evaluation smoke passed for the 1/1 setting on the final source. The regression test checks both pre-norm residuals, both G layers, and equality of initial weights up to the specified embedding multipliers.

The full queue is live in `runs/nli-composition-scale-20261206-v1/cohort.json`. It uses the archived training source from commit `0220b9f` and a separate clone of the pinned release. The first four startup attempts stopped before training because the release verifier rejected a symlink path; their terminal records are in `initial-source-path-failures/`. The corrected 12-run queue launched small/small and unit/unit seed 0 on separate GPUs and both recorded finite optimiser updates. The remaining ten arms run from the same archive. The existing author replicates continued alongside these workers. Each joint run records the three behaviour groups in validation and final reports.

## Post-norm with both initial SDs set to 1

We repeated the supplied-symbol D-only probe with post-norm at unit value and instruction SD, matching all 2,048 updates, input banks, optimiser, and seeds. Before training we verified exact equality to the pre-norm unit-scale arm for every corresponding parameter and equality to the old post-norm initial weights apart from the two 50-fold embedding multipliers. For seeds 0, 1 and 2 the addition scores at 128 updates were 1,280, 1,280 and 1,280 out of 1,280. The post-norm .02/.02 control scored zero for every seed then. Unit SD gave the same early addition result with either residual order. At 512 updates the unit post-norm arm solved 1,279, 1,280 and 1,280 additions, and zero reordering lists in every seed. Unit pre-norm had solved 162, 257 and 114 of 768 reordering lists by then. At 2,048 updates unit post-norm solved all additions and 761, 739 and 767 of 768 reordering lists. See `scripts/nli_composition_scale_probe.py --arms post_both` and `runs/nli-composition-postnorm-unit-20261206-v1/`.

The requested local joint configuration already has three distinct seeds in the scale cohort. Seed 0 reached update 20,000 of 200,000; seeds 1 and 2 have unit SDs for both tables in the queue. At update 20,000, on the shared validation panel, unit-scale seed 0 solved 3/27 addition-only, 0/831 mixed and 0/678 reorder-only hard-program queries. Matched small-scale seed 0 scored zero in each group. This is an interim single-seed measurement.

## Completed joint runs

At 08:32 UTC on 6 December all twelve local pre-norm runs and all three author reference seeds had completed 200,000 updates. The local queue reported no terminal failures. Both GPUs were idle. We used the final checkpoints, four demonstrations, hard inferred programs and relaxed D state. Every test split has 30,000 query lists per seed. Entries below give the three-seed mean percentage of exactly correct lists.

| Architecture and initial D SDs (value / instruction) | Familiar test | Held-out-function test |
|---|---:|---:|
| Local historical post-norm, .02 / .02 | 3.34 | 0.83 |
| Local pre-norm, .02 / .02 | 12.13 | 5.90 |
| Local pre-norm, .02 / 1 | 17.48 | 11.68 |
| Local pre-norm, 1 / .02 | 21.65 | 20.90 |
| Local pre-norm, 1 / 1 | 22.61 | 21.57 |
| Author reference | 16.84 | 14.72 |

The unit/unit held-out scores were 21.36%, 22.96% and 20.38% in seed order. Increasing only value SD had a similar mean and a wider range (32.53%, 17.18%, 12.99%). On the full hard-program ID validation queries requiring both reordering and addition (8,673 per seed), the mean was 0.70% for small/small, 0.00% for small/unit, 31.23% for unit/small and 29.16% for unit/unit. On pure reordering (6,144 per seed) the respective means were 27.84%, 41.65%, 7.69% and 13.76%. The effect depends on the operation family. The unit/unit model has the highest mean overall in this sweep; its 0.67-point held-out advantage over unit/small is descriptive across three seeds. Full counts for both program readouts and each function group are in the completed cohort and per-seed final evaluations.

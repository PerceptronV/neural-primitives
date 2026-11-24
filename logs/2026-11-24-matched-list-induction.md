# 24 November 2026 — matched Brainfuck and MLMP neural induction

At the user's request autoresearch was reset to pre-goal 47e71cf. The previous
neural-language run directory and its goal-specific bytecode were removed.
The untracked pre-existing docs/formalism.png is unrelated. New results use
a fresh model. The two local packaged MLMP synthesis corpora use tiny/basis
grammars without the requested higher-order functions. Run upstream
synthesise_corpus (checkout 7b8466f) with the explicit map/filter/fold
subset plus arithmetic, comparisons and list manipulation primitives in
experiments/matched_nli/mlmp_data.py. The first synthesis launch failed to
import tqdm; the successful retry exposed the already-installed package
through a run-local import path. Native enumeration produced 1,947 eligible
sources and RL 7,318. The separate published Rule file yielded 52 eligible
programs and 558 native example pairs. Retain the one zero-pair sample
(line 148). Preserve native mod-100 outputs, lengths and RuleIOSampler
selection. Four pairs per episode, three supports per query.

Use the original unmodified 4,096-program Brainfuck bank. Keep original
validation for held-out assessment. For MLMP, assign shared behavioural
fingerprints to one partition, using 128 common probes. Exclude published
Rule-overlap signatures from fitting. The MLMP splits contain 7,236 training,
882 development and 1,142 test sources; the Brainfuck splits contain 3,210,
374 and 512. Generate 32 training quartets and two evaluation quartets per
source. Two failed MLMP training draws remain in the ledger, zero failures
occurred in the generated dev/test partitions. Program metadata is outside
the learner. Corpus and artifacts live in runs/matched-nli-20261124.

The first shared Transformer generator emits 12 instructions from a 128-word
lexicon. Its recurrent interpreter applies the same learned transition three
times to query token states and reads a mixture of byte classification and
copy distributions. Both domains share all weights, representation, loss,
optimizer, learning rate, training seed, initialisation, straight-through
schedule, update count, inference code and support count. Each AdamW update
samples 32 episodes from each domain and optimises one per-string loss
including EOS. At 6,000 updates seed 724113 scored 7/512 Brainfuck and
50/512 MLMP on prespecified development subsets with discrete instructions.

Genie diagnostic: reveal every population member, sampler seed, ordered
supports and query input. Programs that still disagree on the query force
errors even with this extra information. Across 32 common seeds over 882
development sources, 445/112,896 errors were unavoidable. Across 24 seeds
over all 7,236 training sources, 8,184/694,656 were unavoidable, giving
98.82% genie accuracy (across-seed SE 0.061 percentage points). This
estimates fresh-episode ambiguity for these populations, not an upper bound
on the specific held-out sample. A separate run checks 96 fresh seeds at
three, seven and eleven supports; no support-budget change is silently
counted as passing the historical three-support benchmark.

## Support budget and shared neural search

An independent audit with 96 new native sampler seeds and a uniformly
selected common query fold per seed gave MLMP training-population genie
accuracies of 98.476% (three supports), 99.783% (seven) and 99.884%
(eleven). Across-seed standard errors are 0.167, 0.061 and 0.045
percentage points. Retain 0, 616 and 3,290 insufficient native draws,
respectively. The larger budgets are separate benchmarks. A matched
twelve-pair arm generated 38,520 Brainfuck and 86,414 MLMP training episodes.
Native twelve-pair sampling failed on 418 MLMP training draws and six each
in development and test. Every failure is retained.

A frozen-interpreter search over instructions for 32 Adam steps used only
the support outputs. On a paired development sample the exact counts changed
4 to 4 (Brainfuck) and 48 to 49 (MLMP), out of 512 each. A pooled 24,000-step
multiview Transformer used two independent support sets, four independent
queries of the same training program, a symmetric program-consistency loss,
12 shared instruction slots, and balanced batches. Final original three-
support development counts were 14 and 118 out of 512. On the twelve-pair
arm with eleven supports they were 13 and 178. Both are below target.

A second pooled architecture uses a GRU proposal prior and a recurrent
neural interpreter with learned 2-D rotations. Both candidate periodic
registers (100 and 256), all 48 instructions and all addressing modes are
available to every task. Register choice is made by support reconstruction.
The learner sees only training I/O. Probes vary one coordinate at a time
over its native alphabet. A single training procedure fit both registers
and the GRU on 1,101,134 instruction strings induced from pooled observations.
Development results with three supports were 495/512 on Brainfuck and 126/512
on MLMP. With eleven supports they were 500/512 and 221/512.

The layout extension learns input-length-indexed addressing programs from
32 training probes per native input length per training program in both
datasets. All 10,446 training layouts share one table and interpreter. The
generator proposes layouts and substitutes word/initial-state parameters
using the supports. The combined generator uses the layout when it exactly
reconstructs support and defines the query shape, falling back to the dense
neural proposal otherwise. On the same three-support development sample
it scored 495/512 and 267/512. At eleven supports it scored 500/512 and
360/512. A layout-only diagnostic achieved 382/512 MLMP at eleven but only
63/512 Brainfuck, so selecting the architecture separately by dataset would
misrepresent the matched result. The correct training layout supplied by
an oracle reproduced 2,903/3,072 fresh MLMP outputs and 304/3,072 Brainfuck
outputs. Addressing and initial-state substitution alone have an expressivity
limit even with known training identity. Next collect additional training
banks using seeds 837041 and 837042 in each domain. Keep original test
partitions frozen; remove overlapping training sources/behaviours.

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

## Independent ambiguity replication

Register supplementary native MLMP seed 881027 with the same higher-order
grammar and synthesis budget as the two expansion seeds. Use a source- and
probe-disjoint random subset of up to 8,192 unseen programs for a three-support
information diagnostic over shared native sampler seeds. Keep this separate
from the original held-out test. Do not use its labels, program sources or
scores to fit the learner. It measures indistinguishable observations under
the native distribution; it does not replace the original objective.

The independent bank admitted 8,192 fresh sources and distinct common-probe
signatures. Across all four folds of 64 sampler seeds (881031–881094), seven
native draws failed. Of 2,097,124 valid queries, 28,941 errors are unavoidable
even with the seed, fold and candidate population revealed to the predictor.
The empirical oracle ceiling is 98.61997%, with across-seed standard error
0.05267 percentage points. The grouping key fixes the three ordered labelled
supports and query input in a given fold and seed. Group total minus largest
target count is a lower bound on errors. The ceiling applies to this realised
benchmark. The original test split and any other support budget need separate
assessment. In the independently replayed seed-881031 witness, both programs
return the last element after dropping the first five. Their empty-list
defaults are 1 and 6. All support lists are longer than five, and the query
[27, 2, 14] exposes the ambiguity. The evidence is in
runs/matched-nli-20261124/independent-ambiguity/
and heldout_ambiguity.py. Replaying all 52 published Rule sources from their
recorded seeds also reproduced the examples file exactly, including all 558
pairs and the source that produced zero.

The two registered expansion seeds each contributed 2,048 new train
programs per domain. The matching rule excluded any previous source or
probe signature, including published Rule tasks. The original dev and test
quartets have been retained. Independent native reference replay verified
all 8,192 new signatures and 92,976 development/test pairs for four- and
twelve-pair draws combined. Four-pair replay covers
every held-out program. Six 12-pair MLMP development draws and six test
draws failed; one MLMP test source has no completed 12-pair draw. The first
verification encountered a transient fingerprint mismatch under a 50 ms
execution timeout. A full replay disagreed on zero signatures; the final
auditor raises on timeout and uses a one-second diagnostic limit. Preserve
both data-verification.log and data-verification-v2.log. Split-specific
counts are in data-verification.json.

The emission program generator learns pooled byte/position predicate masks
and fits concatenations of transformed subsequences from labelled support
alone. It uses the same recurrent neural byte decoder as the dense and
layout routes. The original eleven-support run first failed on a missing
prior attribute; the retry uses the trained initial-state prior, and scored
500/512 Brainfuck and 406/512 MLMP. After expansion, the matched combined
scores were 495/512 and 310/512 at three supports, and 503/512 and 403/512
at eleven. This specific emission diagnostic checks the saved layout/dense
fallback against the same held-out query and target before using it.

Support scaling uses a fresh common native sampling budget, excluding all
four original query inputs and every duplicate extra input, so the same 512
development queries per domain are compared. The same generator for both
domains now fits local instruction strings for each observed input length.
It solves modular constraints from labelled supports, compiles the result
into learned rotation words and replays the string on the neural interpreter.
If the supports are inconsistent it tries the emitter, then the shared layout
and GRU routes, all live. The full stack with 35 supports scored 512/512 and
413/512. With 99 supports it scored 511/512 and 457/512, respectively.
All targets are exact whole outputs. The original final test remains sealed
from scoring. Pool construction, local rank/consistency and query exclusion
are exercised by guards. The 463-test integrated suite passed in 55.05 s.

With the same development queries and caps of 259 and 1,027 supports,
the shared model scored 511/512 Brainfuck at both budgets and 463/512 and
462/512 MLMP. Four queries of one MLMP task had 101 available supports
at both caps (98 additional distinct inputs). All other queries used the
full cap; all 512 appear in each denominator. Local induction uses every
same-length support. The emission route uses at most 99 supports and its
layout/dense fallback at most 11. This plateau motivates improving program
inference for variable-length outputs rather than increasing cap alone.

A standalone export, higher-order-training-examples.jsonl, contains the
first completed training quartet from every initial synthesised MLMP training
source: 7,236 programs, 28,944 pairs, 1,530 enumeration and 5,706 RL sources.
Native JIT execution verified every input and output in export_examples.py.
No development or test sources enter the export. An earlier export attempt
compared a new random sample with the original draw and stopped at task
2509. Two further draws reproduced the saved quartet. The incomplete
file is retained as training-examples-interrupted.jsonl. The final export
checks the semantics of the stored pairs, independently of fresh sample
selection and the native candidate timeout.

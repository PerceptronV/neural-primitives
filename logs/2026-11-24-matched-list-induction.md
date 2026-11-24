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

## Conditional programs and disjoint development replication

The previous plateau motivated addressing input subsequences by learned
value predicates, byte bits and data-dependent lengths. The generator fits
a shared initial state and unary instruction for each emitted field of a
branch. Branch predicates, words, registers, support policy and routing
are identical across domains. The 1,027-support cap used the original 128
development sources per domain. A separate draw, seed 971063, excluded
those entire programs before selecting 128 additional sources per domain.
The second draw also excluded all four query inputs from the extra bank.
Both samples retained the complete 512-query denominator per domain.

The conditional generator changed the first MLMP result from 462/512 to
482/512 (23 gained, three lost); Brainfuck was 511/512. Live inference
reproduced these counts, then scored 508/512 Brainfuck and 487/512 MLMP in
the disjoint replication. On MLMP the two samples contained 43 and 39 empty
query inputs respectively. The conditional model solved 21 in each. Its
nonempty exact counts were 461/469 and 466/473. Empty-input accuracy reflects
a missing input length under query exclusion.

A pooled 64-wide Transformer attempted to impute all instructions at a
masked length. Seed 901093, 3,000 AdamW updates, 32 training sources from
each domain per update, cosine LR 0.001 to 0.0001, gradient norm clip 1.
Its loss predicts length, register, address, instruction word, and initial
byte, with a pointer for initial bytes. Generator inputs omit the target
length, words, initial states and output length. Native queries replay
generated instructions on the frozen neural interpreter. Substituting the
Transformer at missing lengths decreased MLMP accuracy to 475/512 and
481/512. Brainfuck had no missing lengths. The complete training checkpoint
and both negative results are retained. A separate support-verified search
for concatenations of composed candidate views scored 479/512 and 487/512
MLMP, leaving the Brainfuck scores intact. Neither candidate was adopted
in the integrated predictor.

A length-transfer generator projects instructions from adjacent observed
lengths, fits modular finite differences to initial states and run lengths,
and requires at least three equal differences at the fitted degree. It
obtained 488/512 and 492/512 MLMP. A subsequent support-induced unary-word
table improved the first result by three to 491/512, with 492/512 on the
replication. The table generates latent state tokens and executes the
shared neural readout. Brainfuck stayed at 511/512 and 508/512. The scorer
and predictor are separated in experiments/matched_nli/evaluate.py.

A separate information experiment on 8,192 disjoint MLMP programs, shared
seeds 881031–881038, compared actual ordered native transcripts at support
caps 3, 35, 259 and 1,027. One native quartet failed among 65,536 draws.
Across 262,140 valid queries the respective unavoidable error counts are
3,378, 613, 569 and 564, corresponding to empirical upper bounds of
98.7114%, 99.7662%, 99.7829% and 99.7848%. Oracles observe the shared draw
seeds and lower-budget prefix identities. Exact byte comparisons decide
collisions. Refreshed draws at three supports differ by up to two errors
per seed from the earlier separate 64-seed experiment under the native 50 ms
timeout; these are different realised transcripts. See long-ambiguity/.

Independently generated native demonstration banks separate actual native
draws from the query-excluded study. Generation receives program identities
and seed 327011 but cannot inspect any query. Natural repeats are retained
and audited separately in scoring. On the same two 512-query panels with
1,024 native extra demonstrations and three original supports, Brainfuck
scored 511 and 508; all inputs were novel. MLMP scored 505 and 510. Primary
novel 426/433, repeated 79/79. Replication novel 438/440, repeated 72/72.
Across panels MLMP thus exceeded 99% overall (1,015/1,024) but its novel
subset was 864/873. The stricter query-excluded scores above stay primary.
The fully held-out test has not been opened for model scoring. Register a
further native demonstration budget of 4,096 with the same seed, evaluator,
queries, model and novelty accounting.

Before opening any final model targets, the native 4,099-support development
gate is fixed at strictly above 99% for each domain both on all queries and
on previously unseen query inputs, pooling the two disjoint development panels.
Both panels and repeated-input counts will still be reported separately.
Passing that gate authorises one frozen full-partition assessment; it does
not itself establish the requested result. The original three-support and
query-excluded studies remain separately labelled. The full-partition
worker and merger retain both native quartets per test program, every fold,
support provenance, program-cluster bootstrap intervals and source/data
bindings. A failing gate leaves the model test targets sealed.

The 4,099-support native gate passed. Brainfuck primary 511/512, replication
509/512, all 1,024 query inputs novel. MLMP primary 508/512 (412/416 novel,
96/96 repeated), replication 510/512 (425/427 novel, 85/85 repeated).
Pooled Brainfuck 1,020/1,024 and MLMP 1,018/1,024, including 837/843 novel
MLMP. Freeze all weights, generator logic and support settings now. The
strict end-to-end raw-I/O evaluator also independently reproduced 511/512
and 491/512 on the first panel and 508/512 and 492/512 on the second at
the 1,027-support query-excluded cap. Both two-episode, four-fold partition
smokes completed (each 8/8 per domain). Register exactly three readouts
in one closed test assessment: native independent 4,099 (the gated arm);
4,099 with all four quartet inputs excluded from the extra bank; and the
original three supports with no extra labels. No changes between conditions
or on the basis of partial test outcomes. Score all 512 Brainfuck and 1,142
MLMP test programs, two quartets each and all four query folds. Save actual
nonempty support banks and binding hashes. Separate the rates and identify
the protocol in any performance claim.

## Frozen full test — complete

Frozen commit 534cb2e7da85bf65c2261c27188b5f4417c76f7e on autoresearch,
one shared checkpoint, support-only generator and recurrent neural interpreter.
The scorer presented both original native quartets of every test program,
using every fold. No architecture, checkpoint or inference setting changed
between domains. The 4,099-support native bank used seed 327011 and was
generated before reading the query episodes. Every native-arm query received
exactly 4,099 labelled examples. The complete three readouts are:

| Context | Brainfuck exact outputs | MLMP exact outputs |
| --- | ---: | ---: |
| Independent native bank plus three original supports | 4,071/4,096 (99.39%) | 9,071/9,136 (99.29%) |
| Up to 4,099, excluding quartet inputs from the extra bank | 4,068/4,096 (99.32%) | 8,874/9,136 (97.13%) |
| Original three supports | 3,855/4,096 (94.12%) | 5,296/9,136 (57.97%) |

On independent native banks every Brainfuck query input was new. MLMP
scored 7,517/7,582 (99.14%) for novel inputs and 1,554/1,554 for repeated
inputs. Two-thousand-resample program-cluster bootstrap intervals for all
queries were [99.14%, 99.61%] Brainfuck and [98.89%, 99.62%] MLMP. The
threshold is verified as exact performance on the specified finite test.
In MLMP the 668 empty-list queries scored 668/668 in the independent context
and 480/668 in the excluded context. Nonempty counts were 8,403/8,468 and
8,394/8,468. The excluded bank reached its cap for 9,048 MLMP queries; the
remaining 88 received 101–103 supports, exhausting the native draw budget.
Within-quartet repeats were retained in every condition.

All 48 workers exited successfully. Each of the three mergers verified all
512 Brainfuck and 1,142 MLMP test programs and every target and fold exactly
once. Independent verification replayed all 13,232 original target pairs
for each protocol, checked all 4,962 nonempty saved bank hashes and replayed
24,810 bank pairs through the native reference implementations. Novelty,
support counts and all exact totals agreed. The three protocol bindings
listed the same 105 source, model and data hashes; all 105 were checked
against frozen files before the post-run reporting change. The full reports,
per-query ledgers, bank bytes, uncertainty and independent audit are under
runs/matched-nli-20261124/full-test-frozen/. The supervisor moved process
logs/PID files into execution/ so the frozen merger saw only shard directories.
After completion the merger was made tolerant of sibling shard-prefixed
log files and the completeness guard exercises this case. The inference code
is identical to the frozen assessment. No final targets were used to tune it.

Post-report integrated suite: 469 passed in 52.53s.

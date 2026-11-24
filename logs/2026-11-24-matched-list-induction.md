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

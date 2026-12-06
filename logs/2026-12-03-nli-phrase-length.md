# Seed 0 phrasebooks fitted for shorter programs

Slide 19 of the research talk reports this experiment. We tested whether the frozen seed-0 generator emits recurring symbol sequences that can be replaced with a single dictionary entry. We expected the repeated skip symbol to explain part of any gain. The fit sees only emitted symbol IDs from 10,000 training-calibration specifications (sample seed 20261201, seed-0 63k checkpoint).

For each run, the dictionary includes every training singleton as a literal fallback. The budget counts additional multi-symbol phrases. Every contiguous substring of a training program is eligible. We enumerate every segmentation of each distinct program and select one per program using a shared binary variable for each macro. The primary MILP objective minimises the number of encoded entries summed over training specifications, retaining their empirical frequencies. Ties prefer smaller total expanded macro length. Dictionary storage and per-symbol bit lengths are outside this token-count objective. The held-out partitions had no influence on the fits.

The main condition retains the original four slots, including skips. The diagnostic removes skip 0 before fitting and evaluation, so an all-skip sequence costs zero entries. Only the main condition reconstructs skip locations. The two conditions have 16 and 15 literal entries respectively. We use budgets of 0, 1, 4, 8 and 16 extra phrases and additionally allow one entry per distinct multi-symbol training program to expose the whole-program memorisation limit.

| Input | Extra phrase budget | Training | Validation | Familiar test | Composition test |
|---|---:|---:|---:|---:|---:|
| four_slots | 0 | 4.0000 | 4.0000 | 4.0000 | 4.0000 |
| four_slots | 1 | 3.0889 | 3.0790 | 3.0865 | 2.9765 |
| four_slots | 4 | 2.3487 | 2.3442 | 2.3484 | 2.1606 |
| four_slots | 8 | 1.9551 | 1.9490 | 1.9653 | 2.4300 |
| four_slots | 16 | 1.3099 | 1.2964 | 1.3065 | 1.3148 |
| four_slots | 29 | 1.0000 | 1.0000 | 1.0000 | 1.0045 |
| skips_removed | 0 | 1.2611 | 1.2648 | 1.2558 | 1.0059 |
| skips_removed | 1 | 1.2169 | 1.2182 | 1.2148 | 1.0008 |
| skips_removed | 4 | 1.0847 | 1.0830 | 1.0835 | 0.9725 |
| skips_removed | 8 | 0.9163 | 0.9062 | 0.9140 | 0.9325 |
| skips_removed | 11 | 0.9147 | 0.9054 | 0.9134 | 0.9324 |
| skips_removed | 16 | 0.9147 | 0.9054 | 0.9134 | 0.9324 |

All 12 solves terminated optimally with zero reported MIP gap. Reloading every dictionary and independently enumerating all cut masks reproduced all 48 split/budget length histograms. Exhaustively trying every individual candidate reproduced both one-extra-phrase optima. Each code was covered and decoded exactly in its own representation across all 35,000 specifications per fit. Neural prediction accuracy was not re-evaluated.

The four-extra-phrase four-slot fit selected [0,0], [0,0,0], [56,0] and [433,0,0]. The four-extra-phrase skip-removed fit selected [84,56], [433,84], [433,475] and [475,56]. At eight extra phrases the skip-removed fit also selected [433,56], used 439 times in the training encodings. Its behavioural interpretation as rotate-left-two comes from a separate interpreter probe. Corpus frequency alone does not establish semantics. Held-out length is not necessarily monotone in budget: the four-slot test composition mean rises from 2.1606 at budget four to 2.4300 at budget eight. The training objective favours phrases prevalent in its own corpus.

The solver uses SciPy/HiGHS and the existing PhraseDictionary shortest-parse encoder. Reproduction from repository root uses a new destination:

    PYTHONPATH=. python scripts/nli_minimum_encoded_length.py runs/nli-minimum-phrase-vocabulary-20261202-v1 NEW_OUTPUT_DIRECTORY

The saved run is runs/nli-minimum-encoded-length-seed0-20261203-v1. Its summary binds the source script, checkpoint and original corpus archives by checksum and records every fitted dictionary, per-split length distribution and entry usage.

## Accuracy after projection at the fitted boundaries

We evaluated the frozen 63k seed-0 interpreter on the archived hard programs and all validation and familiar-test query lists at checkpoint temperatures. The phrase dictionaries had already been fitted using training codes only. Each dictionary chooses its shortest exact parse. We project each list position to its one-hot argmax after a phrase. Projections before the first active instruction, after the last active instruction and duplicate projections separated solely by skip cannot change the final argmax. Relaxed-state predictions matched the archived original outputs exactly. Every-symbol validation accuracy reproduced the original hard-state result. The weights were unchanged.

| Projection | Validation correct / 15,000 | Familiar test correct / 30,000 |
|---|---:|---:|
| every_symbol | 10,741 | 22,197 |
| four_slots-0 | 10,741 | 22,197 |
| four_slots-1 | 10,741 | 22,197 |
| four_slots-16 | 13,515 | 27,257 |
| four_slots-29 | 13,527 | 27,275 |
| four_slots-4 | 10,741 | 22,197 |
| four_slots-8 | 10,741 | 22,197 |
| relaxed | 13,527 | 27,275 |
| skips_removed-0 | 10,741 | 22,197 |
| skips_removed-1 | 11,440 | 23,426 |
| skips_removed-11 | 13,527 | 27,275 |
| skips_removed-16 | 13,527 | 27,275 |
| skips_removed-4 | 12,102 | 24,725 |
| skips_removed-8 | 13,515 | 27,257 |

With eight skip-removed phrases, hardening fell between active instructions on 12 validation queries and 18 familiar-test queries. In each split all these previously correct queries were lost. Consequently the near-baseline aggregate reflects how rarely this parse interrupts active instructions. All conditions, including the literal-only comparator, remain in the archive. Slide 20 shows only exact accuracy, as requested.

Reproduce with PYTHONPATH=.:src .venv/bin/python scripts/nli_phrase_boundary_accuracy.py runs/nli-minimum-encoded-length-seed0-20261203-v1 NEW_OUTPUT_DIRECTORY. Saved per-query predictions and targets are in runs/nli-phrase-boundary-accuracy-seed0-20261203-v1. The presentation release check independently rescores every cell from these arrays.

## Supervised operation-boundary reference on slide 20

Both ID evaluator sidecars assign a single operation to every episode (5,000 validation and 10,000 familiar-test episodes). On these queries, projecting after the labelled operation means projecting only at the end of the generated program. This preserves every output argmax, so the matched reference is exactly the archived relaxed-state result of 13,527/15,000 and 27,275/30,000. No separately trained supervised model is involved. Slide 20 now uses this reference in place of the skips-retained and four-extra-phrases rows. The release check verifies every represented task has a single-operation witness in each split.

Slide 19 now groups its three numeric columns under “Average program length”, with the unit given as phrasebook entries.

Slide 19 replaces the three explanatory sentences with the complete eight added phrases for each input condition. The release check compares all sixteen rendered cells with their respective saved fits.

Retitled slide 19 “Learning phrases” and removed its subtitle.

## All held-out programs and all supplied operation pairs

Extended the matched frozen seed-0 evaluator to every composition-test episode. The 30,000 composition queries comprise 3,334 two-operation and 3,333 each three- and four-operation specifications with three queries apiece. Relaxed, every-symbol hardening and the skip-removed eight-extra-phrase condition each solve 2/30,000. Pooling the 15,000 validation, 30,000 familiar-test and 30,000 composition-test queries gives 40,804/75,000 relaxed and 40,774/75,000 learned-boundary exact accuracy. Distinct query predictions were each scored against the dataset targets. The supervised operation-boundary row is undefined on the directly inferred compositions because their four slots have no labelled alignment to source operations. A single-operation episode allows end-only projection. The new inferred archive is runs/nli-phrase-boundary-all-programs-seed0-20261203-v1.

For a matched test of internal boundaries, concatenated the two training-modal task programs for all 23×23 operations, retaining the 88 pairs involving either failed operation. Parsed each complete concatenation with the frozen skip-removed +8 dictionary, with no forced cut at the known join. Used the original 128 inputs per pair. All 67,712 query predictions were retained. The relaxed, every-symbol, supervised-join and learned-boundary conditions yield 56,688, 37,245, 56,696 and 56,312 correct outputs respectively. Of the supervised-join successes, 56,440/56,448 come from the 441 pairs of individually competent operations and 256/11,264 from the remaining 88. The release check independently rescores saved outputs. During evaluation the learned condition also agrees exactly with each archived control wherever their projection offsets coincide. Programs supplied for this diagnostic have access to the identities of the two component operations. This is a different input condition from direct inference and its percentages must not be pooled with direct inference.

Reproduce with PYTHONPATH=.:src .venv/bin/python scripts/nli_phrase_supplied_pairs.py runs/primitive-semantics-replication-methodcheck-20261203-v2 runs/nli-minimum-encoded-length-seed0-20261203-v1/skips_removed-8.dictionary.json NEW_OUTPUT_DIRECTORY. The saved pair identities, targets and predictions are in runs/nli-phrase-all-supplied-pairs-seed0-20261203-v1. Slide 20 reports all task sets; slide 21 now names the 441-pair subset above its table.

## Matched interpreter-only tables on slides 20 and 21

Both slides now use the same seed-0 code sequences, inputs and exact target lists from the saved all-pairs archive. All 23 × 23 ordered operation pairs are retained. Each sequence is a concatenation of two previously fixed operation programs; evaluation provides the entire code to the frozen interpreter. The four conditions score 56,688 relaxed, 37,245 hardened after every symbol, 56,696 hardened at the supplied join and 56,312 hardened at learned phrase boundaries, out of 67,712. The slide verifier rescores both tables from the same query arrays and checks the complete Cartesian product.

## Slide 20 restores inferred-program results

At the speaker’s request, the accuracy table again groups validation, familiar test, composition and pooled inferred-program results alongside the supplied-program benchmark. The supplied-only slide and the repeated benchmark subtitle were removed. The table uses the existing saved predictions for both experiments. The supervised cells for inferred compositions and the pooled set are unavailable because there is no labelled internal join in an inferred composition. No training or evaluation was rerun.

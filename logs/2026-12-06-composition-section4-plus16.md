# Composition-only training across the four Section 4 analyses

The author asked how the four Section 4 results change on composition-only training and requested an additional dictionary budget of 16. We evaluated the existing local pre-norm unit/unit models with eight slots, 512 instruction symbols and generator/interpreter temperature endpoints 0.1/0.5. This architecture was chosen for its previously measured three-seed mean held-out-function accuracy. The three models share the same dataset. All three independently peak at step 190,000 by hard-program, relaxed-state exact ID validation accuracy among their 20 saved checkpoints. Training remains unchanged.

## Generator diversity and compression

All counts refer to the same 10,000 distinct fit specifications and four support pairs per specification. A raw program contains all eight hard symbol choices. Removing skip (0) can merge programs. The +8 and +16 fits see the same skip-stripped strings with their observed frequencies. All 30,000 per-seed encodings reconstruct their original instruction strings. Both budgets minimise the frequency-weighted number of entries and break ties by total added phrase length. Every +16 integer fit closed with a zero optimality gap. Shortest-parse usage counts include literals. A larger phrase budget can absorb occurrences of literals into multi-symbol entries.

| Seed | Distinct raw | Distinct stripped | Used literals + multi at +16 | Mean fit length +8 / +16 | Mean familiar-test length +8 / +16 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,173 | 1,131 | 229 + 16 | 1.5701 / 1.4951 | 1.5580 / 1.4847 |
| 1 | 1,303 | 1,300 | 328 + 16 | 1.6220 / 1.5403 | 1.6071 / 1.5281 |
| 2 | 760 | 742 | 243 + 16 | 1.5277 / 1.4647 | 1.5201 / 1.4552 |

## 4.1 Program hardening

Exact full validation accuracy at each H/R-selected checkpoint. R/H describes the program first and recurrent list state second. In H state mode the argmax is taken over all 101 categories at internal slot boundaries. The final readout uses the native 100 value categories. All four combinations were also evaluated across the full trajectory; both relaxed-program modes peaked at 180k in all three seeds. The experiment evaluates one training schedule.

| Seed | R/R | H/R | R/H | H/H |
|---:|---:|---:|---:|---:|
| 0 | 26.300% | 22.767% | 26.220% | 22.807% |
| 1 | 29.720% | 28.033% | 29.507% | 28.033% |
| 2 | 21.767% | 21.640% | 21.787% | 21.640% |

## 4.2 Interpretable execution

Score a proposed operation against its exact target. Require at least 973 correct entire lists on each of two independent 1,024-list uniform banks. All three seeds recover 21 of the 23 source operations in their used entries: add 1–9 modulo 100, rotate left 1–9, reversal, swapping adjacent pairs and even-indexed entries followed by odd-indexed entries. Reversing the first five or the last five elements was missing in all three. Of 16 multi-symbol phrases in each seed, 13, 15 and 15, respectively, match actions in the familiar annotation panel. Requiring the binary bank as well leaves 10, 11 and 10 recovered source operations; only the nine source rotations are common to all three seeds. This tests target accuracy; Section 4.4 measures agreement between models.

Seed 0 has two different kinds of example. [144] adds three, [444] adds two, and [144,444] adds five on all 1,024 fresh uniform lists. Projecting internally gives identical outputs on this bank. With [144,96,96], cutting after 144 changes 1/1,024 whole lists; cutting after the first 96 changes 1,024/1,024. On one list beginning [6,63,70,36], the relaxed output starts [28,82,94,57] and the latter cut gives [26,82,89,55]. The intervention detects a dependence on the soft intermediate state; its task semantics remain unresolved.

## 4.3 Execution boundaries

All inferred-program comparisons use the same queries and the same hard generator outputs. Each seed has 15,000 validation, 30,000 familiar-test and 30,000 held-out-function query lists. Both test sets cover depths 2–4; the held-out set excludes the training functions. Cuts are at internal gaps only. The matched control draws one random set of gaps per specification with the same number of cuts as +16, shared across the three query lists in that specification. Fitted phrases operate on active symbols. Unseen test literals receive only their singleton fallback. No alignment between the eight inferred slots and the source operation sequence is supplied.

| State projection | Validation | Familiar test | Held-out functions |
|---|---:|---:|---:|
| Relaxed | 24.1467% | 23.2356% | 22.2600% |
| After every slot | 24.1600% | 23.2433% | 22.2656% |
| After every active symbol | 24.1600% | 23.2478% | 22.2656% |
| After +8 phrases | 24.1578% | 23.2478% | 22.2656% |
| After +16 phrases | 24.1556% | 23.2400% | 22.2622% |
| Random internal cuts matched to +16 count | 24.1467% | 23.2411% | 22.2622% |

For the supplied-program experiment we inferred modal skip-stripped components from 512 independent four-support specifications, then supplied all ordered pairs to D on 128 common lists each. The known join follows from construction. We kept all 529 pairs in each of two cohorts. For two depth-one source operations (component tasks outside training), the equal-seed means were 39.347% relaxed, 39.516% projected at the join, 39.516% after every symbol and 39.516% at +16 boundaries. Using a fixed stratified sample of 23 familiar depth-2–4 component functions instead gave 7.761%, 7.772%, 7.774% and 7.773%, respectively; their compositions can exceed depth four. Accuracy is insensitive to these placements at this resolution. This does not imply agreement on the location of the joins.

## 4.4 Cross-seed consistency

The full +16 comparison covers 236,831 pairs among 245, 344 and 259 used entries. We executed every entry with soft intermediate states in its own frozen interpreter. We require at least 973 whole-output matches per 1,024-list bank. A three-seed correspondence requires all three pairings to pass. There were 400 qualifying cross-seed pairs on both uniform banks and 148 of those also met the binary threshold. Of the 245 seed-0 entries, 60 had counterparts in both other seeds on uniform inputs; 11 of these 60 were multi-symbol seed-0 entries. Twenty-one seed-0 entries also matched on binary lists, all single-symbol rotations representing 11 different shifts. The earlier +8 fit yielded 59/241 on both uniform banks and 21/241 including binary. These counts allow more than one phrase to realise the same action.

## Reproduction

Results, code, PDFs, CSVs, per-query correctness, intervention outputs, manifests and certificates are under runs/nli-composed-prenorm-section4-k16-20261206-v1. The select.py in the earlier +8 run generated the identical checkpoint selections and fit codes. For the new analysis, fit.py, probe.py, report.py, inferred.py, hardening/score.py, hardening/report.py, interpretation/ and supplied/ contain the scripts and outputs. All pairwise counts were recounted from phrase executions. The four-way validation trajectory reproduced the original relaxed-state panel counts and the final full-validation results. The supplied-program controls additionally verified native execution across the common inputs. Earlier single-operation and composition-only +8 results are retained.

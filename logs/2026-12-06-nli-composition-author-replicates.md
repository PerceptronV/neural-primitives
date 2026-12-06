# Author architecture replicates and the composition accuracy gap

On 6 December we launched fresh author seeds 1 and 2 on physical H100s 0 and 1, respectively. Both use the pinned author model at 2edac827b21bfa02513bc9445aa3eba76dddf9cc. Their saved configuration matches author seed 0 in every field except seed, including 200,000 updates, four supports, batch 512, eight slots, and linear G 8 to 0.1 and D 2 to 0.5. The base and extra-pair manifests and all six release files match. The local training wrapper digest changed since seed 0 to support selectable architectures and seeds. The first launcher omitted the repository import path and both processes stopped before training. Their logs are retained. The corrected workers passed 4,800 updates with finite losses. The run namespace is `runs/nli-composition-author-seeds12-20261206-v1`, with worker identities in `launch-retry.json` and per-seed status, recovery, validation and final-evaluation files.

## Scope of the earlier win

The best three local switches scored 29.30% against the author's 24.70% on the balanced six-operation early pilot. Every pilot task permuted ten digits. The local winner solved shifts, reversals and adjacent swaps, with zero exact lists on the other three operations. The composition corpus includes modular arithmetic, 100 values, 20 positions, deeper tasks and eight slots. No pilot measurement established success on this setting. On the same 1,536 validation query lists at 100,000 updates, hard-program exact counts were 77 for author seed 0 and 0, 0 and 8 for local seeds 0, 1 and 2.

## Where exact-list errors arise

We executed the final 200,000-update checkpoints on all 15,000 ID validation query lists with four supports, a hard inferred program and relaxed interpreter states. We grouped queries using the evaluator's canonical permutation and increment only after prediction. CPU totals matched the original GPU evaluations for all four checkpoints.

| Target function | Query lists | Author 0 correct | Local 0 correct | Local 1 correct | Local 2 correct |
|---|---:|---:|---:|---:|---:|
| Reorder only | 6,144 | 666 | 672 | 106 | 731 |
| Add only | 183 | 80 | 0 | 0 | 0 |
| Reorder and add | 8,673 | 1,465 | 0 | 0 | 0 |

The difference between local 0 and author 0 is concentrated in functions that change values. This count measures G and D together. See `check_full_validation.py` and `full-validation-by-function.json` under the replicate run directory.

## Architectural hypotheses for a paired test

1. Isolate initial embedding scale in D. Our value and instruction tables start at standard deviation 0.02, against roughly 1 for the author's tables. A local test can rescale the two independently while leaving G, embedding sharing, positions and attention initialisation fixed. The original pilot separately bundled tying the value table with its scale and changing the instruction scale with attention initialisation.
2. Isolate residual normalisation order in D while keeping its weights and activation matched, then test ReLU versus GELU separately. The author normalises before each attention and feed-forward transformation, while our executor normalises each residual sum afterwards. This difference was outside the five-switch grid.
3. Use a 100-way state in the fixed-length corpus as a smaller control. The local executor includes a 101st padding category at all eight steps. Its mass is removed from the output before scoring. Check intermediate padding mass to assess this hypothesis.
4. A separate task-informed architecture could learn a position-routing matrix and a value transformation from each instruction. This would supply a routing/value decomposition explicitly, changing the interpretation of primitive discovery. Keep this comparison separate from replication.

Score any proposed change on matched full composition training and validation, keeping the offset-bearing groups visible. These interventions were not added to the author runs.

## Direct one-symbol interpreter probe

We then bypassed G and ran all 512 individual hard symbols in each frozen interpreter, starting from one-hot lists. With probe seed 20261206, all models saw the same 32 random length-20 lists of uniform values. A hit required every position to increase by the same nonzero offset modulo 100. The probe considered all 99 possible offsets. Across all three local seeds, no single symbol achieved a hit on even one screening list. For the author model we selected the highest-hit symbol per offset on the screen (smallest ID breaks ties) and evaluated on 1,024 fresh common lists. Symbol 131 added 1 on 1,024 lists, 24 added 2 on 845, 36 added 3 on 1,024, 102 added 4 on 1,011, and 55 added 5 on 457. No other offset received a screening hit. This establishes an interpreter-level difference for standalone symbols on these inputs. Multi-symbol arithmetic in local D remains open. The script and counts are in `probe_single_add.py` and `single-add.json` under the same run directory.

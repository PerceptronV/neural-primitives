# Complete remaining joint grid —26 October2026


## 26 October 2026 —remaining joint grid, prospective

The user now authorises finishing the entire displayed slots{4,8,16,32}×alphabet{2,4,8,16,32} grid. Preserve the earlier explicit4×2 exclusion. Nine original cells exist, leaving TEN (not the initially misstated11):4×16,4×32,8×16,8×32,16×16,16×32,32×2,32×4,32×8,32×32. No existing cells are rerun or overwritten; original and repeated16×8/32×16 results remain distinct. This request lifts the previous hold for these untested cells. Stay on main.

Configs configs/object_selection/slots{S}_alphabet{A}_grid_complete_v1.json for the ten registered pairs keep seed0,balanced k7 fit+outer data,24,000 Adam updates,batch128,softmax STE,per-slot LayerNorm eps1e-4/no affine/scale1,no noise,clip1,warmup600/peak1e-3/cosine final1e-4. Retain immutable checkpoints every2,000 updates and evaluate complete ID/OOD accuracy,cross-entropy and no-code controls. Final grid uses24,000-update scores; posthoc maxima remain separately labelled diagnostics, never replacements. No test-ID inference, OOD updates, meta-learning or replacement-decoder training. One-seed exposed OOD and observed non-bitwise GPU replay limit conclusions; no deterministic-kernel intervention is silently added.

Namespace runs/object-selection-20261026-complete-grid-v1. New scripts/run_selection_complete_grid.py owns a fixed ten-cell bounded queue, one training/evaluation child per GPU, source/config/corpus verification, durable child logs and completed-cells.json updated atomically under a lock. A failed child is retained and causes failed_or_interrupted after independently running work drains; no automatic replacement or result dropping. Prior source snapshots remain intact. Unrelated GPU jobs are retained.

The existing curve evaluator now permits first-run cells without a historical reference (reference-comparison fields null), and derives its ages/endpoint from declared snapshot_interval/joint_updates. Existing reference-pair behaviour is unchanged; old curves retain their frozen wrapper. Model/data/training code is unchanged. New coverage checks will exercise short end-to-end archived evaluation for a previously unseen cell, sealed test boundaries and full-source binding. The complete grid report will merge only the nine original endpoints with these ten final endpoints, leaving4×2 excluded and separate repeat scores explicit. Tests, preflight and launch evidence follow.


Prelaunch verification:278 integrated tests passed in47.68s, including the new first-run end-to-end archived-evaluation and corrupted-source guard (focused two-test pass4.15s). Ruff/whitespace checks pass. All ten real-image CUDA0 forward/backward preflights produced correct hard shapes and finite nonzero producer-head gradients; no optimiser updates or final-test inference. Largest32×32 has114,496 producer and130,113 consumer parameters. Evidence:runs/object-selection-20261026-complete-grid-preflight.json contains every shape/gradient/config hash/parameter count. Exhaustive set comparison verifies ten cells exactly fill the20-cell grid minus nine original results and the4×2 exclusion. Config comparison confirms only dimensions/descriptive fields differ from the registered curve recipe. No active prior selection job remains.


Launch verified: commit a109f15 started supervisor2468063. First children4×16 PID2468110/CUDA0 and4×32 PID2468111/CUDA1 are alive and passed2,900 updates with finite loss; early immutable snapshots are retained. Remaining eight cells are queued. Source-bound request/process logs and adjacent launch JSON are saved. Do not restart or modify bound scripts/configs/model/data source while this queue runs. The separately prepared report_grid.py artifact will audit120 snapshots/480 complete control arrays and merge the nine original endpoints with ten new endpoints after completion.


## 26 October 2026 — remaining joint grid complete

Supervisor 2468063 completed all ten authorised new cells normally in `runs/object-selection-20261026-complete-grid-v1`; every training/evaluation child and the supervisor have exited. Each fresh seed-0 model completed 24,000 joint updates and evaluations at all twelve 2,000-update ages. There were no failed, censored or replacement runs. The complete grid now contains 19 cells; 4×2 remains excluded at the user's request because its 16 messages cannot distinguish all 64 goals. The nine original endpoints are preserved; the separate 16×8 and 32×16 curve reruns do not overwrite them. Stay on main.

Every grid entry below is **ID / OOD with the jointly trained decoder at the fixed 24,000-update endpoint**. ID has 5,824 records and OOD has 1,024. No checkpoint was selected by OOD, and there were no OOD updates, test-ID inference, replacement-decoder training or meta-learning.

| Slots / alphabet | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Excluded | 99.76% / 71.09% | 100.00% / 59.28% | 100.00% / 72.75% | 97.87% / 66.21% |
| 8 | 95.35% / 72.27% | 100.00% / 81.74% | 100.00% / 76.27% | 99.90% / 83.01% | 99.95% / 78.32% |
| 16 | 97.05% / 59.57% | 100.00% / 70.80% | 100.00% / 92.58% | 100.00% / 88.38% | 100.00% / 70.41% |
| 32 | 100.00% / 78.22% | 99.73% / 77.34% | 100.00% / 76.76% | 100.00% / 88.38% | 100.00% / 90.14% |

The original 16×8 remains the highest final OOD result at 948/1,024 = 92.5781%. The strongest addition is 32×32 at 923/1,024 = 90.1367%, with 100% ID. Increasing either interface dimension does not produce monotonic OOD improvement in these observed runs. Each configuration has only one original seed-0 run, and earlier same-seed GPU reruns were not bitwise reproducible. Between-run uncertainty is unestimated; these are exposed development results and cannot establish a robust capacity ranking or causal explanation.

The retained curves reveal late deterioration that the final grid hides. For 32×4, OOD falls from 948/1,024 = 92.5781% at 12,000 to 792/1,024 = 77.3438% at 24,000 (15.2344 points), while ID rises from 97.9396% to 99.7253%. There are 175 correct-to-wrong and 19 wrong-to-correct transitions, net 156 additional errors; OOD cross-entropy rises 0.281770 → 2.329179. This is evidence of late OOD deterioration in this run, not a cross-seed mechanism claim. For 32×32 the measured peak is 943/1,024 = 92.0898% at 18,000, followed by 90.1367% at 24,000 (20 additional errors). For 16×16 the peak is 91.9922% at 14,000, followed by 88.3789%. These posthoc peaks are diagnostic only and do not replace fixed endpoints.

| New cell | Final ID correct / 5,824 | Final OOD correct / 1,024 | Highest measured OOD | Update | Final OOD CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4×16 | 5,824 | 745 | 74.6094% | 8,000 | 1.961239 |
| 4×32 | 5,700 | 678 | 70.9961% | 16,000 | 1.277806 |
| 8×16 | 5,818 | 850 | 83.0078% | 24,000 | 1.165057 |
| 8×32 | 5,821 | 802 | 86.1328% | 10,000 | 0.927183 |
| 16×16 | 5,824 | 905 | 91.9922% | 14,000 | 0.970263 |
| 16×32 | 5,824 | 721 | 76.2695% | 10,000 | 3.174306 |
| 32×2 | 5,824 | 801 | 81.0547% | 12,000 | 2.406444 |
| 32×4 | 5,808 | 792 | 92.5781% | 12,000 | 2.329179 |
| 32×8 | 5,824 | 786 | 82.0312% | 10,000 | 2.095936 |
| 32×32 | 5,824 | 923 | 92.0898% | 18,000 | 0.537448 |

Verification: 278 integrated tests passed in 47.68 s before launch; Ruff and whitespace checks passed. All ten real-RGB CUDA preflights produced valid hard messages and finite nonzero producer-head gradients. The new test exercises first-run archived evaluation without a historical reference and rejects a corrupted copied source. Bound model/data/training source was unchanged throughout the queue. The production evaluator checks source/config/corpus bindings, saved Adam ages and scheduled learning rates, finite values, hard messages, no parameter mutation and final-checkpoint/final-ID agreement.

The independent `report_grid.py` audit passed all 120 snapshot hashes, 240 complete split trial files and 480 identity/no-code control arrays against the declared ordered record identities, exact targets, predictions, correctness and cross-entropies. All ten source snapshots match, final recovery files match their 24,000-update archives, and all 490 fixed training-batch gradient diagnostics are finite. `terminal-verification.json` records exited processes and peak-to-final transitions. The 19-cell set exactly matches the requested grid minus 4×2. No records or failures were omitted.

Costs: the complete two-GPU queue took 56.13 minutes. Each model used 3,072,000 training record visits over 9,464 canonical fit+outer examples, fresh Adam and zero inherited updates; the ten new models total 240,000 updates and 30,720,000 visits. Whole-worker times range 511.37–627.25 s; checkpoint evaluation adds 34.43–41.35 s per model. Supported-operation training FLOPs total 3,945,740,358,254,592; unsupported operations and separate evaluation overhead are not included. Shared unrelated GPU workloads preclude a controlled speed comparison.

Evidence: root `summary.json`, `completed-cells.json`, `grid.json`, `terminal-verification.json`, source bindings and child logs; per-cell checkpoints, recoveries, `training-code-usage.json`, curve summaries and ordered trial arrays. `complete-grid.pdf`, `complete-grid.titled.pdf`, `complete-grid.csv` and `complete-grid.png`, plus `new-cell-curves.pdf`, `new-cell-curves.titled.pdf` and `new-cell-curves.csv`, were exported through `analysis.figures.save_figure`. The PNG grid was visually checked. All artifacts remain local; no uploads. Original endpoints remain separately bound by their report hashes. No further training has launched.

Motivation and observed effect: completing the capacity grid tested whether the earlier 16×8 result was exceeded elsewhere and whether intermediate OOD checks exposed late deterioration. No new final endpoint exceeds the original 16×8, while several curves decline materially after earlier peaks. The change was limited to ten dimension configs, the bounded queue and generalised archived evaluation; scientific model/data/training code was unchanged. Source launch commit was a109f15; launch record commit was ddf724c. No model restart or reporting correction was needed during this queue.

Untried next steps: replicate promising configurations across independent seeds, examine the code/prediction changes around the 32×4 decline, and predeclare an independent validation-based stopping strategy. These are ideas only; none has been launched or substituted for the completed fixed-budget results.

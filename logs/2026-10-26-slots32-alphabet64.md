# 32×64 joint-decoder extension

## 26 October 2026 — 32×64 joint-decoder extension, prospective

The user requests 32 slots × 64 symbols. Run one fresh seed-0 producer/resident decoder for 24,000 updates, preserving the completed 19-cell grid and all prior reruns. Config `configs/object_selection/slots32_alphabet64_24k_curve_v1.json` keeps the balanced k7 corpus, batch 128, deterministic softmax STE, per-slot LayerNorm with scale 1, Adam, clip 1, warmup 600/peak LR 1e-3/cosine final 1e-4. Only alphabet size and descriptive fields differ from 32×32. Retain checkpoints every 2,000 updates and evaluate complete ID/OOD identity/no-code curves after training. The fixed 24,000 endpoint remains primary; posthoc peaks cannot replace it. No OOD gradients, test-ID inference, replacement decoders or meta-learning.

Namespace `runs/object-selection-20261026-joint-slots32-alphabet64-v1`, GPU 0. `scripts/run_selection_complete_grid.py` now supports `--single-config PATH --gpu {0,1}` for this one-cell use; its default ten-cell/two-GPU queue remains unchanged. Source/config/corpus bindings, immutable outputs, failure retention and full curve auditing are preserved. Model/data/training implementation is unchanged. Motivation: test whether doubling the 32×32 alphabet improves its 90.1367% final OOD result or its late deterioration; improvement is a hypothesis. One seed and exposed OOD limit inference, and same-seed GPU replay is not assumed bitwise reproducible. Tests, preflight and launch evidence follow. Stay on main; no uploads.

Preflight passed on CUDA 0 with 128 real training records: hard message shape (128, 32, 64), finite loss 1.94592893, finite gradients and nonzero producer-head gradient norm 2.74410e-5. Producer/consumer parameter counts are 181,056/195,649. No optimiser updates or test inference occurred. Evidence: `runs/object-selection-20261026-slots32-alphabet64-preflight.json`. Exact config comparison finds only alphabet and three descriptive fields differ from 32×32.

The initial bare `uv run pytest -q` failed during collection with 16 import errors (`experiments.object_selection`/`scripts` not found), before tests ran. The integrated selection suite requires the repository root on PYTHONPATH; rerun with `PYTHONPATH=. MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q`. This is an invocation correction, not a model/source fix. Ruff passes. The failed collection remains recorded here; the corrected result follows.

Corrected integrated verification: 278 tests passed in 48.05 s; Ruff and whitespace checks pass. Single-config launch is ready on CUDA 0 with unchanged scientific model/data/training code.

Launch verified: source commit ceb130f started supervisor 2508566 and the sole training child 2508637 on CUDA 0. It passed 1,200 updates with finite reported loss. Namespace `runs/object-selection-20261026-joint-slots32-alphabet64-v1`; adjacent launch JSON and supervisor log are durable. No other grid cells were launched. Do not change the bound runner, configuration or scientific source while this job runs.


## 26 October 2026 — 32×64 joint-decoder extension complete

Supervisor 2508566, training child 2508637 and curve evaluator 2513866 completed and exited normally. The model reached all 24,000 updates with its twelve archived checkpoints evaluated. Namespace `runs/object-selection-20261026-joint-slots32-alphabet64-v1`; source launch commit ceb130f. No model failure, restart, censoring or omitted trial occurred. The earlier grid and reruns remain unchanged on main. No further training is queued.

| Joint decoder | Final ID | Final OOD |
| --- | ---: | ---: |
| 16×8, original | 100% (5,824/5,824) | 92.5781% (948/1,024) |
| 32×32, original | 100% (5,824/5,824) | 90.1367% (923/1,024) |
| 32×64, new | 100% (5,824/5,824) | 84.9609% (870/1,024) |

The new run is 5.1758 percentage points below 32×32 and 7.6172 points below the original 16×8 at the fixed endpoint. Doubling the 32-slot alphabet did not improve OOD in this seed. One original seed per configuration, exposed development OOD and previously observed non-bitwise GPU replay prevent a robust capacity or causal claim. Between-run uncertainty is unestimated; no additional seed was launched. No OOD updates, sealed test-ID inference, replacement-decoder training or meta-learning occurred.

Highest measured 32×64 OOD is 894/1,024 = 87.3047% at 14,000 updates, versus 84.9609% at the final endpoint: 2.3438 points lower, with 63 correct-to-wrong and 39 wrong-to-correct transitions (net 24 additional errors). ID rises from 98.9526% to 100% across that interval, while OOD cross-entropy rises 0.531485 → 1.014979. OOD accuracy recovers after a later dip, so deterioration is not monotonic. Minimum OOD cross-entropy is 0.390253 at 4,000, where accuracy is 81.0547%. The posthoc peak is diagnostic only; it does not replace the fixed 24,000-update endpoint. Even its peak is below 32×32's fixed endpoint in these runs.

| Updates | ID accuracy | OOD accuracy | OOD cross-entropy |
| --- | ---: | ---: | ---: |
| 2,000 | 83.1559% | 69.6289% | 0.741986 |
| 4,000 | 91.8956% | 81.0547% | 0.390253 |
| 6,000 | 94.0762% | 76.0742% | 0.475896 |
| 8,000 | 97.2012% | 82.4219% | 0.434100 |
| 10,000 | 98.3173% | 82.9102% | 0.808370 |
| 12,000 | 99.9657% | 82.3242% | 1.067617 |
| 14,000 | 98.9526% | 87.3047% | 0.531485 |
| 16,000 | 99.9141% | 82.6172% | 0.983149 |
| 18,000 | 100.0000% | 79.5898% | 1.384623 |
| 20,000 | 99.9141% | 79.7852% | 1.638403 |
| 22,000 | 99.9485% | 82.0312% | 1.147546 |
| 24,000 | 100.0000% | 84.9609% | 1.014979 |

Verification: after the retained initial import-path collection failure, the corrected integrated command passed all 278 tests in 48.05 s; Ruff and whitespace checks passed. Real-RGB CUDA preflight verified hard (128, 32, 64) messages and finite nonzero gradients with no optimiser updates. Actual initial producer/consumer hashes exactly match preflight. The config differs from 32×32 only in alphabet and descriptive fields; scientific model/data/training code was unchanged.

Production evaluation checks source/config/corpus bindings, saved Adam ages/LR, finite values, hard messages, no parameter mutation and exact final-checkpoint/final-ID agreement. Independent `report.py` passes all twelve snapshot hashes, 24 full split trial files and 48 identity/no-code control arrays against declared ordered identities, targets, predictions and cross-entropies. All 49 fixed training-batch gradient diagnostics are finite. Final recovery and 24,000-update archive hashes agree; copied sources match their bindings. Every experiment process exited normally. The initial bare `uv run pytest -q` collection failure remains in the chronology; use `PYTHONPATH=.` for this repository's integrated selection suite.

Costs: 24,000 fresh Adam updates, 3,072,000 record visits over 9,464 canonical fit+outer examples, and zero inherited updates. Training/diagnostics/recovery took 502.68 s; the whole training worker took 512.88 s and checkpoint evaluation 36.27 s. Full queue time was 9.43 minutes. Producer/consumer counts are 181,056/195,649 parameters. Supported-operation training FLOPs are 398,859,227,037,696; unsupported operations and separate evaluation overhead are not included. Unrelated shared GPU workloads mean timings are not controlled speed comparisons.

Evidence: root `request.json`, `summary.json`, `comparison.json`, `report.py`, launch JSON/source snapshots and process logs; the child retains checkpoint, recoveries, initial verification and gradient diagnostics. The curve directory retains all target/code/prediction/loss arrays, ordered record identities and summary hashes. `comparison.pdf`, `comparison.titled.pdf`, `comparison.csv` and `comparison.png` were generated through `analysis.figures.save_figure`; the PNG was visually inspected. All artifacts remain local. No uploads or further experiments.

The expected benefit from the larger alphabet was not observed in this seed. Cross-seed replication and analysis of the changing hard codes remain untried follow-ups; no stopping rule or model setting was changed after inspecting OOD.

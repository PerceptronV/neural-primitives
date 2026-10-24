# 24 October 2026 — warmup and cosine decay for selection

The user requested warmup plus decay for both gradient estimators,6,000 steps each, one GPU per run, and asked how long training takes. The previous six6,000-update loops took123.88–134.18s each including diagnostics (roughly2.1–2.2minutes); concurrent GPU workloads mean this is not an isolated throughput benchmark.

Prospectively use seed0 for both, matching initial parameters/data order, softmax on CUDA0 and identity on CUDA1. Warm up linearly for600 updates to1e-3 and cosine-decay over the remaining5,400 to1e-4. Motivation: a gentler start may reduce premature commitment or excessive score growth, while decay may stabilise later updates. These are expectations, not observed improvements. Keep hard-forward messages, CNNs, Adam, task-only loss, batch128 and clipping1 unchanged. The exact one-based rate formula and boundaries are registered in SPEC. Final-only ID validation, full failure retention and sealed final tests remain binding.

Implementation/config references: `experiments/object_selection/continue_training.py`, `estimator_comparison.py`, `configs/object_selection/warmup_decay_v1.json`, `tests/selection/test_selection.py`. Constant-rate defaults remain unchanged. Recovery/progress includes the schedule and applied rates. A new output namespace preserves old failures: `runs/object-selection-20261024-warmup-decay-v1/`. Runtime will be recorded for setup, training, validation and full subprocess lifetime. At this initial entry training has not launched. Two unrelated GPU jobs, PIDs584643/587652, remain running and will not be altered.

Prelaunch verification: all205 integrated tests passed in21.69s. Ruff and whitespace checks passed. Schedule guards verify peak/final boundaries, monotonic warmup/decay, applied rates and recovery metadata; constant-rate equivalence guards remain passed. These are implementation checks, not task competence.

## Completed outcomes and runtime

Committed source `7f7a32f` launched supervisor807416, softmax807529 on CUDA0 and identity807530 on CUDA1. Both completed6,000 steps and exited0; the supervisor is complete. Initial producer/consumer weights, minibatch order and diagnostic record IDs match between estimators and the historical constant-rate seed0 pair. Source/config bindings stayed unchanged throughout. All26 Adam states per checkpoint reached6,000; final model/recovery tensors match. Schedule metadata and all13 recorded rates per condition agree with the declared formula, ending at1e-4. All26 gradient probes are finite and satisfy the analytic estimator identities.

| Estimator | ID correct /1,120 | ID accuracy | No-code accuracy | ID codes | Training loop | Entire subprocess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 881 | 78.66% | 16.70% | 10 | 129.82s | 138.09s |
| identity | 215 | 19.20% | 15.00% | 4 | 122.12s | 131.08s |

The concurrent pair finished in138.31s wall time. Training-loop timings include training-only diagnostics and recovery writes; subprocess timings include imports, startup, checksum verification, model/data setup, training, validation and final saving, measured with0.2s polling resolution. Validation itself took0.098s (softmax) and0.068s (identity); setup excluding imports took1.68s/1.63s. Other GPU workloads remained present, so these are observed runtimes, not isolated throughput estimates.

Softmax scored881/1,120, retaining239 failures. Its62.0-point code-use gap passes, but78.66% remains below80%:15 additional correct selections would be needed to reach896/1,120. Identity scored215/1,120, retaining905 failures, and fails both competence and the ten-point code-gap gate. The current softmax result exceeds the historical55.80% pilot,39.91% longer run, and fresh constant-rate seed0 control21.79%; the same-seed identity constant-rate control scored21.70%. These are single development outcomes with known non-bitwise CUDA behaviour. Do not infer a replicated schedule effect or precision from repeated render/category reuse; no across-seed uncertainty is estimable from this scheduled pair. Final tests and later stages remain unopened.

## Gradient interpretation

Scheduled softmax retains an active score gradient (final fixed-training-probe L2=0.04602), with median winning margin2.81 and maximum absolute score81.58. Its probe-implied clipping scale is0.334. This supports continued learning in this run, without asserting all logits stay unsaturated.

Identity correctly passes the code gradient to scores (L2=0.09847), but its final median winning margin is7.85e10 and maximum absolute score2.67e11. Its probe-implied clipping scale is2.11e-10. Warmup/decay therefore did not repair the unbounded identity-score behaviour under this setting. These clipping factors are from the fixed training probe, not per-update optimiser logs; Adam moment scaling prevents equating them directly with effective update magnitudes.

## Evidence and next steps

`summary.json` and retained `summarise.py` recount every validation target/prediction/failure, verify record identities, source bindings, paired/historical initialisations, Adam steps, schedule state, model/recovery agreement and all26 gradient probes. Each run retains checkpoints, recovery, full training traces and complete validation NPZ/IDs. `id-comparison{,.titled}.pdf`/CSV and `training-diagnostics{,.titled}.pdf`/CSV use `analysis.figures.save_figure`. Checkpoint/recovery hashes and timings are in the summary. All205 integrated tests passed before launch; subsequent work only ran and analysed the frozen protocol.

The scheduled softmax recipe is a promising development candidate, not an adopted successful gate. Replicating it or allocating longer scheduled training would be separate prospective work; identity still motivates controlling score scale. No additional training, final test or later stage was launched after this pair. Preserve every result and the prior failures.

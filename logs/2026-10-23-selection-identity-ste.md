# 23 October 2026 — identity straight-through selection comparison

The user explicitly requested trying the identity-gradient proposal. The motivation is the retained6k/30k gradient audit: large attenuation through the softmax surrogate and ineffective late producer steps. Expectation: removing that local Jacobian may preserve a stronger producer signal and allow more useful code changes. Neither stronger gradients nor more occupied codes guarantees better selection; unstable score growth, biased update directions and global clipping are plausible failure modes.

The prospective method/budget is appended to SPEC and PLAN and frozen in `configs/object_selection/identity_ste_v1.json`. Compare softmax/identity backward rules with identical hard one-hot forward semantics, model shape, task-only loss and optimiser settings. Three matched fresh seeds0/1/2 run6,000 updates each, with final-only ID validation. The three seeds are development replications, not the full acquisition comparison. Old runs, failures and corpus remain intact on main. Final tests and stages2–5 remain unopened. No new training has started at this initial entry.

Implementation: `experiments/object_selection/model.py` adds the opt-in estimator; `run.py` reconstructs it from config; `continue_training.py` adds an optional diagnostic callback; `estimator_comparison.py` records training-only gradients and complete identity/no-code validation trials. Numeric implementation uses hard plus a parenthesised score-minus-detached-score zero, avoiding cancellation of the hard1 at large scores. Recovery payloads retain optimiser/sampler/RNG and source/config identities. Tests are in `tests/selection/test_selection.py`.

The GPUs already contain two unrelated training jobs (PIDs584643/587652, about15GiB each); do not stop or modify them. Selection jobs fit in remaining memory, but concurrent utilisation means wall-clock times are not isolated throughput measurements. No source-bound selection or robotics process was found live before editing.

Prelaunch verification: all203 integrated tests passed in21.16s; Ruff and whitespace checks passed. Focused selection tests passed14/14. These checks establish implementation behaviour, not a competence improvement.

## Completed fixed-budget outcomes

Committed source `d1a1adf` launched supervisor PID760628 and seed0 workers760668/760669. All six commands exited0 and the supervisor completed; exit0 means completed measurement, not a passed competence gate. Each run completed6,000 updates with768,000 example visits. The three seed pairs began with exactly matching producer/consumer tensors, data-order seeds and diagnostic record IDs. GPU assignment alternated by seed. Every final checkpoint was checked against its recovery model; all26 saved Adam states report6,000 steps. No active selection process remains and no restart is intended.

All results below are **ID validation**,1,120 records per run, using the predeclared final update. Full predictions and every failure are retained in each run's `validation-trials.npz` and ordered `validation-records.json`.

| Seed | Softmax correct /1,120 | Softmax ID | Identity correct /1,120 | Identity ID | Identity minus softmax |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 244 | 21.79% | 243 | 21.70% | -0.09 pp |
| 1 | 639 | 57.05% | 274 | 24.46% | -32.59 pp |
| 2 | 255 | 22.77% | 267 | 23.84% | +1.07 pp |

Across three development seeds, mean ID accuracy was33.87% for softmax (sample SD20.08percentage points; range21.79–57.05%) and23.33% for identity (SD1.45points; range21.70–24.46%). The paired mean difference is−10.54points; individual differences span−32.59 to+1.07points. These are descriptive seed statistics, not a precise population-effect estimate. All six conditions fail the80% competence gate. Identity no-code scores are15.89%,16.07%,15.36%; its code gaps also fail ten points. The old55.80% pilot and39.91% continuation remain separate retained outcomes, not substituted controls for this comparison. No final ID/OOD test or later stage was opened.

## What happened to the gradients

All78 recorded gradient probes (six runs ×13 checkpoints) have finite parameter gradients and satisfy the declared analytic estimator derivative. For identity, score-gradient L2 equals upstream code-gradient L2 exactly throughout. The final identity norms are0.04044,0.01488,0.004499 for seeds0/1/2. Thus the intended bypass works computationally.

However, the identity producer's final median winning-score margins are approximately1.12e13,6.19e11 and1.77e11. Parameter gradients on the fixed training probe become so large that the unchanged global norm1 clipping rule would multiply them by1.98e-11,1.81e-10 and2.77e-9, respectively. These are measured probe-implied scales, not the recorded clipping factors of every training minibatch. Adam's moment normalisation means this alone does not quantify effective parameter-update suppression. The runs retain2/5/5 ID codes and near-chance task accuracy. The failure is therefore not a missing gradient or a numerical NaN: bypassing the softmax Jacobian without controlling score geometry produces extreme score growth and fails competence. This evidence does not establish a unique causal decomposition among surrogate bias, score growth and clipping.

## CUDA repeatability limitation and retained diagnostic failure

The new CPU guard showed bitwise-identical updates with versus without gradient probes, and the existing CPU guard matches continuation and ordinary training. That does not establish bitwise CUDA equivalence. Because fresh softmax seed0 differed from historical seed0, a ten-update real-data CUDA comparison was retained under `cuda-update-verification/`: probed continuation versus ordinary training had maximum parameter differences0.00332 (producer) and0.00555 (consumer). Do not claim exact real-CUDA replay of the historical training trajectory.

A subsequent strict-determinism check failed before training: `adaptive_avg_pool2d_backward_cuda` has no deterministic implementation in this environment. Its script and partial directory `deterministic-cuda-verification/` remain retained; it is not a successful comparison. Five repeated backward passes with unchanged weights and the exact same batch then produced non-bitwise gradients, maximum differences8.14e-11–1.06e-10. See `cuda-repeatability.json` and `check_cuda_repeatability.py`. This establishes numerical non-repeatability, but does not prove it alone explains the historical accuracy difference. No deterministic setting was applied to the active comparison. The contemporary paired controls share the runner and diagnostics; all initial weights/orders match, while exact CUDA trajectories are not guaranteed. Further causal reproducibility work is separate from this completed estimator trial.

## Retained artefacts and decision

`runs/object-selection-20261023-identity-ste-v1/summary.json` and `summarise.py` verify source bindings, initialisation pairing, validation IDs/targets/counts, all26 final optimiser steps, model/recovery agreement, diagnostic coverage and gradient identities. `id-comparison{,.titled}.pdf`/CSV and `training-diagnostics{,.titled}.pdf`/CSV were exported with `analysis.figures.save_figure`. Every model/recovery checksum appears in the summary. Total six training-loop times sum to772.18s; these overlap in paired GPU execution and include diagnostics, with unrelated GPU workloads present.

The direct identity estimator is **not adopted as the default**; it remains an explicit experimental option. A future controlled proposal could constrain score scale or use normalised VQ/commitment, and separately test stochastic exploration. Those ideas remain untried; no extra recipe was launched. Keep the hard-forward boundary, all failed runs, the sealed final tests and the later-stage gate.

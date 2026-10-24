# 24 October 2026 — normalisation without scheduling


## 24 October 2026 amendment: normalisation without learning-rate scheduling

The user authorised an ablation of the successful normalised, no-noise selection recipe with no learning-rate scheduling. Run three fresh paired seeds 0/1/2 for 12,000 updates at constant Adam learning rate $10^{-3}$, equal to the scheduled recipe's peak. Omit `lr_schedule`; neither warmup nor decay is used. Keep fixed per-slot LayerNorm (epsilon $10^{-4}$, no affine parameters), hard argmax forward/softmax backward, temperature 1, no exploration noise, existing CNNs, task-only cross entropy, batch 128 and gradient clip 1. Initial weights, minibatch order, training probes and data partitions match the prior normalised no-noise runs. Adam moments remain adaptive; “constant” refers to its configured learning rate.

Config: `configs/object_selection/normalised_constant_v1.json`. Fresh namespace: `runs/object-selection-20261024-normalised-constant-v1/`; command `scripts/run_selection_exploration.py --constant-lr-ablation`, with at most one job per GPU. All three seeds run regardless of outcomes; final-only evaluation covers all 1,120 ID-validation records and no-code controls. Keep failed outcomes, diagnostics every 500 steps and recovery every 1,000. Final tests and later stages remain unopened. Compare all seeds, mean/range and paired differences with the completed `noise_none` runs (1113/1120/1078 correct). This isolates removing warmup and decay together at fixed peak rate; it does not separate their effects or match cumulative learning rate. CUDA non-bitwise trajectories and three-seed uncertainty remain limitations. No new result exists at registration.

Motivation: determine whether the strong normalised-score result requires warmup/cosine decay. Expectation: scale control may suffice, but constant peak LR may destabilise late training or lose the benefit of gentle initial updates. No direction is presumed. The existing training implementation is reused; only a labelled configuration and bounded queue mode are added. Three seeds will be reported, not just the best run.

Prelaunch verification: all213 integrated tests passed in26.11s with `PYTHONPATH=.`; Ruff passed. The initial selection-only pytest invocation omitted the repository import path and failed at collection (`ModuleNotFoundError: experiments.object_selection`), before running any tests. Retain this operational failure: use `PYTHONPATH=.` for selection scripts/tests on this host. The generalised recovery audit reproduced the historical scheduled seed0 count1113, and an exhaustive configuration check confirms all12,000 ablation rates equal0.001; only schedule and descriptive labels differ from `noise_none_v1.json`. No training outcome yet.

Launch: committed source `d8fc09e` started supervisor903068/session71177, initial workers903200/CUDA0 (seed0) and903210/CUDA1 (seed1), with seed2 queued. `scheduled-reference.json` freezes the previous scheduled summary/checkpoint/trial/config/request hashes before outcomes. This is fresh constant-rate training, not a continuation. No optimiser outcome at this observation.


## Terminal results — 24 October 2026

All three registered runs completed 12,000 updates; supervisor903068/session71177 exited0. Seed2 ran as PID907353 on CUDA0 after seed0 finished. The queue took533.29s (8min53.29s); individual training loops252.89/253.62/260.19s, subprocesses262.04/263.10/269.99s. Nothing remains running in this ablation and no restart is needed.

All figures are final ID-development validation out of1,120, not training or final/OOD tests:

| Recipe | Seed0 | Seed1 | Seed2 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: |
| Normalised, warmup + cosine (existing) | 1,113 (99.38%) | 1,120 (100%) | 1,078 (96.25%) | 98.54% |
| Normalised, constant0.001 (new) | 1,075 (95.98%) | 1,103 (98.48%) | 1,110 (99.11%) | 97.86% |

Constant-minus-scheduled paired differences are−3.39/−1.52/+2.86 percentage points (mean−0.68). All three constant-rate runs exceed95% and pass the80% resident/ten-point code-gap checks. No-code correct counts237/238/185 are retained. Final tests and later stages remain unopened. The result establishes that warmup/cosine scheduling is not required for high ID competence under score normalisation at this12k budget. It does not establish equivalence of schedules, a consistent schedule benefit, or the causal contribution of normalisation alone. Three seeds, reused development data and non-bitwise CUDA trajectories limit precision. A full matched12k normalisation-by-schedule factorial still lacks fresh unnormalised constant-rate runs; no such additional experiment is launched here. Scheduled/default configurations remain unchanged.

The main observed failure mode is delayed learning in constant-rate seed0: at5,500 updates it scores26.61% on the deterministic training probe, uses one code, and raw/transformed score-gradient norms are $4.71\times10^{-7}$/$3.81\times10^{-6}$. It recovers to48.75% at6k,89.11% at8k and96.61% at12k, ending with15 ID codes. Seeds1/2 finish with21/16 codes and98.13%/99.20% training-probe accuracy. The75 probes remain finite and transformed absolute scores stay below1.73204; normalisation does not guarantee immediate useful code learning. Final raw gradients are0.01006/0.00791/0.00811. Training-prefix code collisions are7.77%/2.41%/1.34%, a proxy because consumer vision is independent.

All45/17/10 validation failures are retained. Seed0 errors:33 shape,7 colour,5 size; seed1:14 shape,3 colour; seed2:10 shape. Against scheduled counterparts, constant-rate seeds fix6/0/39 records and regress44/17/7; both-wrong counts1/0/3. This mixture is why the small mean difference should not be treated as a universal schedule improvement.

Terminal verification: complete ordered validation IDs and manifest targets/predictions match all recorded counts; checkpoint/recovery weights match, all26 Adam states reach12k, all optimiser groups retain0.001, all75 probes record0.001 and zero noise, and initial weights/order/probe identities match scheduled controls. Every scientific training source and corpus binding matches the old comparison; changed files are the queue and new labelled config/docs. Pre-outcome scheduled summary/checkpoint/trial/config/request hashes remain unchanged. `terminal-verification.json` records these checks and analysis hashes; `outcome-analysis.json` retains per-seed/factor/paired outcomes. `schedule-comparison{,.titled}.pdf`/CSV and `training-comparison{,.titled}.pdf`/CSV use the standard figure exporter. All files, including the reproducible analysis script, are under `runs/object-selection-20261024-normalised-constant-v1/`.

All213 integrated tests passed before launch; Ruff/whitespace checks passed. Subsequent work only analysed and documented outcomes. No additional training or final test is authorised by this result alone. Next untried questions include separating warmup from decay, lower constant rates, and the full normalisation/schedule interaction; they are proposals, not executed comparisons.

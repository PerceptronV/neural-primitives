# 24 October 2026 — fixed normalised-score scales


## 24 October 2026 amendment: fixed normalised-score scale sweep

The user explicitly requested scales0.1,0.5,1 after discussing smaller normalised scores. Run nine fresh trials: all three scales with paired seeds0/1/2. For each four-symbol slot, let $b=\operatorname{LayerNorm}(a)$ with epsilon $10^{-4}$ and no affine parameters; send $h=\operatorname{onehot}(\arg\max sb)$ forward and use $p=\operatorname{softmax}(sb)$ in $h-\operatorname{sg}(p)+p$ backward. Fixed positive scale $s$ is0.1,0.5 or1; no gradient compensation is applied. Thus $\partial p/\partial b=s[\operatorname{diag}(p)-pp^\top]$: flatter probabilities compete with the smaller chain-rule factor. These scales correspond to relaxation temperatures10,2,1 relative to the normalised scores, with unchanged ideal hard winners for fixed weights and no sampling.

Use the recent constant-rate recipe:12,000 updates, Adam LR0.001 from beginning to end, batch128, clip1, task-only cross entropy, unchanged independent CNNs/hard three-by-four message, no noise, no auxiliary losses or visual pretraining. Pair initial parameters, minibatch order and diagnostic identities across scales. Re-run scale1 within this sweep; keep previous scale1 trials as historical evidence and acknowledge non-bitwise CUDA trajectories. Select the final checkpoint only and assess every1,120 ID-validation record with identity/no-code. Retain all outcomes regardless of competence, training probes every500 steps and recovery every1,000. Final tests and later stages remain unopened.

Configs `configs/object_selection/score_scale_{01,05,10}_v1.json`; namespace `runs/object-selection-20261024-score-scale-v1/`; command `scripts/run_selection_exploration.py --score-scale-sweep` with at most one job per GPU. Audit complete source/config/corpus/record/recovery identities and all seeds, including scaled score bounds $s\sqrt3$. Probes hook scores after scaling for the softmax derivative, retain raw-head gradients through LayerNorm and scale, and add probability confidence/entropy. Report means/ranges, paired changes and learning dynamics without interpreting more uniform relaxation as guaranteed stronger task gradients. Three reused development seeds do not establish a universal optimum or OOD performance. No result exists at registration.

Motivation: test whether reducing normalised-score magnitude further improves the successful hard-softmax interface. Smaller scales reduce saturation but also shrink the raw-score Jacobian and change its directional weighting; an improvement is not assumed. The earlier half-scale discussion was interrupted after read-only inspection, with no launch or edits. This explicit three-scale request supersedes it. All prior outcomes remain unchanged.

Prelaunch verification: all217 integrated tests passed in26.34s with `PYTHONPATH=.`; Ruff and whitespace checks passed. Four new guards cover scales0.1/0.5/1 and invalid settings, including exact hard values, paired initial states, complete raw-score surrogate derivatives through normalisation/scaling, and post-scale probe consistency. No prior selection job remains active; unrelated GPU workloads remain untouched. No training result at this observation.

Launch: committed source `ae3bd0f` started supervisor919170/session81115, initially scale0.1 seed0 PID919269/CUDA0 and scale0.5 seed0 PID919279/CUDA1. All nine scale/seed runs are unconditional; the third arm and remaining seeds are queued. Source/config/corpus identities are frozen. No optimiser outcome at this observation.


## Terminal results — 24 October 2026

All nine registered12k runs completed; supervisor919170/session81115 exited0. Total queue1,335.55s (22min15.55s); individual training loops249.72–272.28s, subprocesses260.15–282.37s. No sweep worker remains active and no restart is needed. Unrelated GPU workloads were not changed.

All scores are final ID-development validation out of1,120. Final tests, including OOD, and replacement-consumer stages remain unopened.

| Score scale | Seed0 | Seed1 | Seed2 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: |
| 0.1 | 1,080 (96.43%) | 1,016 (90.71%) | 1,105 (98.66%) | 95.27% |
| 0.5 | 1,119 (99.91%) | 1,007 (89.91%) | 1,119 (99.91%) | 96.58% |
| 1.0 | 1,114 (99.46%) | 1,032 (92.14%) | 1,111 (99.20%) | 96.93% |

All nine pass the80% resident/ten-point code-gap checks. Scale0.5 seed1 falls just below90%; all other trials exceed90%. Relative to scale1, scale0.1 changes accuracy by−3.04/−1.43/−0.54points (mean−1.67), and scale0.5 by+0.45/−2.23/+0.71 (mean−0.36). Halving helps two seeds slightly but harms the third; scale0.1 is lower on all three. Three development seeds do not establish universal superiority or schedule-independent ranking. Keep default scale1; this experiment supplies no consistent reason to reduce it. No automatic follow-up or later-stage launch occurs.

This is a fresh internally paired comparison. Its scale1 outcomes differ from the prior constant-rate1075/1103/1110 (mean97.86%); current1114/1032/1111 average96.93%. Initial-state and full-gradient guards establish implementation behaviour, not bitwise CUDA trajectories. Preserve both sets; do not replace the old result or interpret the between-run difference as a scale effect. All current scales share initialisations, minibatch/probe identities and the same source/config framework.

Mechanism evidence: final deterministic-probe mean maximum softmax probabilities are0.282–0.285 at scale0.1,0.427–0.446 at0.5,0.623–0.647 at1. Entropies are1.9928bits,1.819–1.831bits and1.360–1.393bits respectively (maximum2bits). Scores therefore became flatter as intended. Maximum absolute scaled scores across all225 probes were0.173202/0.866024/1.732041, within $s\sqrt3$. Every raw/score/parameter gradient remained finite. Flatter probabilities do not guarantee a better surrogate: $\partial\operatorname{softmax}(sb)/\partial b=s[\operatorname{diag}(p)-pp^\top]$, with both a smaller factor and different directional weighting. Adam's adaptive moments and LayerNorm's Jacobian mean task learning is not simply proportional to $s$. The experiment supports no monotonic improvement from further flattening; it does not isolate which gradient component causes the outcome differences.

Seed1 was weakest for every scale. All begin with a one-code phase; scale0.1 remains at25.54% training-probe accuracy at3k, then recovers to66.43% at6k. Late trajectories fluctuate under constant LR: scale0.1 falls from95.80% training probe at11.5k to87.86% at12k, scale0.5 from94.91% to90.09%, scale1 from94.46% to93.39%. These are training diagnostics, not intermediate validation/checkpoint selection. Fixed final outcomes remain primary. No permanent final one-code collapse occurs. Final ID code occupancies for seeds0/1/2 are18/19/29 at0.1,21/25/19 at0.5 and14/15/14 at1; greater occupancy is not automatically better for this task.

All failures are retained. Error counts (colour/size/shape) are scale0.1:10/9/21,20/34/50,0/5/10; scale0.5:0/0/1,27/42/44,0/0/1; scale1:0/0/6,42/11/35,0/0/9. No-code correct counts are294/296/246 at0.1,253/244/276 at0.5 and338/178/298 at1. Final training-prefix candidate-code collisions are2.50%/14.82%/0.09%,0%/5.45%/0%, and1.61%/10.54%/1.43% respectively. These producer-code proxies are not a unique attribution of consumer visual errors.

Terminal audit verifies all113 source/config bindings, complete ordered validation identities and manifest targets/predictions, all checkpoint/recovery weights and26 Adam states at12k per run, constant0.001 LR across optimiser groups and all225 probes, zero noise, paired initialisation/order/probe identities and scaled score bounds. Post-analysis checkpoint hashes are unchanged. `terminal-verification.json` records the source commit and script/report hashes. `outcome-analysis.json` retains all factor errors and paired repairs/regressions; `id-comparison{,.titled}.pdf`/CSV and `training-comparison{,.titled}.pdf`/CSV use the standard figure exporter. All outputs and the reproducible analysis script are in `runs/object-selection-20261024-score-scale-v1/`.

All217 integrated tests passed before launch; Ruff/whitespace checks passed. Subsequent work only analysed and documented outcomes. Smaller scales with scheduled learning rates, gradient-compensated temperatures and additional seeds remain untried ideas, not follow-up runs authorised by this result alone.

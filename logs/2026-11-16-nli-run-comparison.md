# NLI run comparison — 16 November 2026

Scope: seven substantive NLI list-transformation training runs in this conversation, excluding installation checks, resource preflights, recovery repeats and other experiment families. All use one training seed (0). These are exploratory outcomes, not replicated estimates of architecture superiority. Accuracy means an entire query output list is correct, not individual-value accuracy.

| Run | Interface | Training channel / endpoint | Updates | Peak familiar validation | Direct familiar test | Direct composition test |
| --- | --- | --- | --- | --- | --- | --- |
| Initial workspace |4×64|Hard softmax STE, fixed1|10k|0%|0/2,760|0/2,760|
| Workspace soft control |4×64|Deterministic softmax, fixed1|20k|0%|0/2,760|0/2,760|
| Paper-shaped hard control |4×512|Normalised hard STE, fixed1|100k|0%|0/30,000|0/30,000|
| Paper-shaped Gumbel |4×512|Soft Gumbel, endpoints0.5|100k|14,887/15,000 =99.2467% at79k|29,088/30,000 =96.96%|2/30,000 =0.00667%|
| Eight-slot Gumbel |8×16|Soft Gumbel, intended endpoints0.1|Stopped at51.4k reported|0% hard-program validation|Not assessed at stop|Not assessed at stop|
| Four-slot colder Gumbel |4×16|Soft Gumbel, endpoints0.1|100k|5,832/15,000 =38.88% at23k|0/30,000|0/30,000|
| Four-slot warmer Gumbel |4×16|Soft Gumbel, endpoints0.5|100k|12,185/15,000 =81.2333% at64k|19,046/30,000 =63.4867%|0/30,000|

The first two runs used latent workspace execution, a smaller11,500-specification corpus, batch64 and task-only loss; their final-test assessments use the earliest tied best checkpoint (1k), not final weights. Their complete development curves and final development diagnostics remained zero. Later runs use recurrent categorical distributions, two million training specifications, batch512 and full leave-one-out NLL/reuse regularisation. Thus the first two rows are historical failures, not matched capacity controls. The later completed tests use fixed100k checkpoints. Primary validation and direct execution are soft except the explicitly hard runs and8×16 hard validation. The8×16 model also scored0/15,000 under soft validation at its separately tested40k checkpoint; this is not a terminal estimate. Its51k recoverable state and400reported later updates/in-flight censoring are retained.

All Gumbel runs begin at producer8/interpreter2 and exponentially anneal both over100k updates to the stated endpoint. Normalisation, width128, two layers per network, eight heads and FF512 are retained among the paper-shaped runs. No4×256 training run was found. Reducing4×512 to4×16 reduces the full pair from1,096,933 to969,461parameters (about11.6%), despite32×fewer vocabulary entries; most parameters are elsewhere.

## Matched larger search evaluation

Both final100k endpoint0.5 checkpoints were evaluated on the exact same200familiar tasks (600queries) and1,000composition tasks (3,000queries), with the same seeds,8,192Gaussian starts and100gradient updates per start. No model weights or query targets enter search optimisation. Hard searched programs still execute through soft interpreter states.

| Condition |4×512 familiar|4×16 familiar|4×512 composition|4×16 composition|
| --- | --- | --- | --- | --- |
| Direct |579/600 (96.50%)|373/600 (62.17%)|0/3,000|0/3,000|
| Sampling only |586/600 (97.67%)|411/600 (68.50%)|250/3,000 (8.33%)|3/3,000 (0.10%)|
| Gradient search |586/600 (97.67%)|401/600 (66.83%)|446/3,000 (14.87%)|4/3,000 (0.13%)|
| Hardened searched program |370/600 (61.67%)|228/600 (38.00%)|284/3,000 (9.47%)|0/3,000|

Direct hard-program full familiar-test scores, without search, were66.6133% for4×512 and45.5933% for4×16 endpoint0.5. The4×16 endpoint0.1 model scored0%. These are distinct from searched hard-program results and all retain soft list states.

The earlier48-task4×512 pilot's28/96composition-query search success (29.17%) was a different small subset, not another trained model; the larger14.87% estimate is primary for this comparison. Two-task preflights and five-example HTML traces are not additional accuracy benchmarks. Peak validation checkpoints were saved but the completed large searches used final weights, not those peak checkpoints.

## Interpretation and evidence

The4×512 Gumbel recipe is strongest on familiar operations and yields some searched composition success, but reliable general composition is not established. The matched4×16 endpoint0.5 run avoided the endpoint0.1 run's zero terminal familiar accuracy, yet both deteriorated after peak validation. Changing the schedules also changes evaluation temperatures, so training versus execution-temperature effects are not isolated. The stopped8×16 result cannot establish that eight slots never work. Every comparison is single-seed; no claim that512symbols are intrinsically necessary follows.

Data read from `runs/nli-compose-20261102-v1/{hard-analysis,relaxed-analysis}/summary.json`, each later run's `training/{config.json,validation.json,assessment/summary.json,status.json}`, and both completed large search summaries. Terminal audits are recorded alongside the later runs and in the dated logs. No new experiment or source-code change was made for this comparison.

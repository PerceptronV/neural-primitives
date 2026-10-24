# Verification scope

Implementation verification is separate from the five scientific stages. Unit tests, diagnostic training and physical calibration establish specific machinery and feasibility properties; they do not establish that acquisition training produces a better interface.

**Historical 22 October integrated suite: 151 tests passed in 9.60 seconds with `.venv/bin/python -m pytest -q`, run outside the macOS rendering sandbox. G0 implementation verification passed.** Ruff check and formatting checks also passed on the final 120-file code tree. Intermediate focused suites passed, including deliberately failing tests written before boundary repairs. The [completion review](audits/2026-10-22-completion-review.md) maps SPEC requirements to code and reports the original failures.

## What has been exercised

| Area | Evidence | What it does not establish |
| --- | --- | --- |
| Source preservation | `test_spec_source.py` checks the complete proposal digest before its separate registration addendum. | The proposal is not a report of measured outcomes. |
| Symbolic data | Exact Seq-v1 algebra/BFS, typed round trips, malformed-record rejection, final-first generation, accepted quotas, canonical source/input exclusions and semantic-overlap guards. | Full production manifests for all fresh DeepCoder splits have not been generated. |
| Released DeepCoder | All 6,000 pinned programs, 18,000 published I/O pairs and 18,000 two-support folds were checked against the vendored interpreter. | Exact neural-output scores are not ExeDec source-program synthesis scores. |
| Models | Hard-forward channel checks, independent embeddings, exported-code replay, support-only candidate selection and declared original-objective/VQ variants. | Adapted NLI/NEO are not asserted to reproduce original-domain numerical results. |
| Acquisition | Differentiable Adam/SGD, finite-difference through-learning gradients, frozen producer/buffers, independent seeds, overlap rejection and complete consumer construction. | A meta-gradient existing does not establish a useful learning objective. |
| Memory scheduling | Streamed per-learner gradients and non-reentrant checkpointing agree with the full retained-graph objective in the tested small SGD/Adam cases. | Full registered 128-step runtime/memory has not been validated. |
| Reset procedures | Actual reset smoke saved interfaces at updates 0/2/4 and ran two fresh acquisition learners each; traces include usage/collisions and raw/aligned drift. | Smooth semantic change or an acquisition improvement is not established. |
| Symbolic CLI | Joint/reset/acquisition diagnostics cross NLI/NEO and hard/continuous channels; direct/original controls and search have separate entry points. | Low or zero smoke accuracy does not pass G1. |
| Physics expert | Independent 80/80 separated and 112/112 clutter grasps, with frozen source and all attempts retained. | Small per-cell samples do not provide a lower confidence bound above 90%, or real-robot validity. |
| Physical data/replay | A planned diagnostic collected 3/4 training and 2/2 validation attempts; successful trajectories carry hashes; replay reproduced a saved 200-frame episode. | Filtering and small sample counts do not establish a full scientific dataset. |
| ACT training | A full one-update ACT path, all four controls on real collected frames, and one exact outer update with two fresh learners completed. | The one-update learned policy's 0/1 lift does not establish student competence. |
| Reporting | Failure/censoring retention, paired hierarchical uncertainty, finite code/factor diagnostics, titled/untitled PDF and plotted CSV guards. | Utilities do not supply generator replication or scientific uncertainty without actual runs. |
| Packaging | The final wheel contains 118 members and 100 Python modules. All 114 packaged source/asset files were checked byte-for-byte; every Python module imported in isolation, typed DeepCoder semantics executed, and MuJoCo constructed with seven actuators. | A local wheel smoke is not a cluster deployment check. |

E5 grounding/length ablations, E6 explicitly inherited observation embeddings, and symbolic/physical intervention runners have executable guarded paths. Complete replacement remains the primary acquisition condition. The final physical-loader review additionally verified retained failed trajectories while excluding them from BC, rejected missing successful demonstrations, and bound frozen-VQ warm starts to their representation provenance.

The full-model resource preflight was censored after crossing a 4 GiB host-memory cap; a smaller width-16 diagnostic completed. Preflight retains the requested inner budget and records limits, rather than substituting an easier experiment. Host RSS does not include accelerator allocations. Full production campaigns require hardware-specific preflight and ID-only budget decisions.

## Evidence locations and limits

Compact source/protocol evidence is tracked in `docs/references/` and dated logs. Local diagnostic artefacts remain in `/private/tmp` and are not durable research-result bundles. They include `/private/tmp/language-regularisation-reset-audit-6zwncmh4`, `/private/tmp/lr-vq-real-v1`, `/private/tmp/lr-manip-controls-v1-*`, `/private/tmp/lr-manip-meta-v1`, and the physical calibration namespaces recorded in `logs/2026-10-22-manipulation.md`. Scientific runs and full data belong on the cluster; preserve their complete manifests and outcomes there.

Confirmatory comparisons require registered accepted counts, configurations locked using ID development, resident competence/code dependence, independent final learners, and preserved final splits. Report all generator runs with consumers nested inside them, warm-start/representation/selection compute, censored runs and failure rates. Current verification supports implementation claims and finite expert feasibility only.

## 23 October 2026: current Linux/H100 host

The prescribed `uv sync --python 3.12 --extra dev --extra sim` completed with Python 3.12.3, PyTorch 2.9.1+cu128 and MuJoCo 3.3.7. `MUJOCO_GL=egl uv run pytest -q` passed all 151 tests in 24.31 seconds. An additional seed-20261023 diagnostic rendered actual 128×128 MuJoCo scene/exemplar RGB and completed a forward/backward/Adam update of the full default V=4, L=3, four-layer, horizon-20 model on each H100. Both produced finite gradients, a nonzero producer gradient and a 1×20×7 prediction; sampled PyTorch peak allocated memory was approximately 241 MiB per device for this batch-one check. This is not a full-budget or higher-order resource measurement.

Graphics uses Mesa llvmpipe through EGL, not the CUDA devices. DRM permission warnings did not prevent rendering. The first diagnostic harness attempted to reset CUDA memory statistics before initialising a device context and failed; its script/output remain alongside the corrected successful version. No model implementation was changed. Evidence: cluster `runs/cube-20261023/{pytest.log,hardware.json,hardware.log,hardware-v2.log,graphics.json,scene.png,exemplar.png}`. The current physical-expert recheck is a separate Stage 1 gate, reported in the dated research log.

### Grasp approach repair verification

Revision `d68ec3c` fixes the seed-922200 failure by interpolating wrist orientation and validating candidate approach/descent paths before selection. The new regression was observed failing before repair. All 155 tests passed in 16.62 seconds, including collision rejection, scratch-state immutability, candidate fallback and failed-attempt retention. The same 192 expert scenes then all succeeded; an additional frozen 192-scene confirmation at new seeds also succeeded. Every shape–size cell passed; all records reported correct selection and no wrong pickup. The source manifest is identical across all four checks. A rendered 200-command repaired-cube trajectory independently replayed with zero state/pixel error and physical success. These finite expert checks restore the expert gate; they do not establish universal reachability or student competence. Full records and uncertainty are in `logs/2026-10-23-grasp-feasibility.md` and cluster `runs/cube-20261023/grasp-repair/verification-summary.json`.

### Parallel collection, stage gates and manipulation resource budget

The current suite passed **167 tests in 25.08 seconds** on the H100 host. Added guards check exact serial-prefix inheritance and preserve failed attempts, reject corrupt/reordered/partial inputs, and prevent stage promotion from missing strata, incomplete/duplicate trial IDs, non-boolean outcomes, insufficient policy competence or insufficient code dependence. Real serial/two-worker physical collection produced exactly equal ledgers, arrays and NPZ checksums; copied prefix records were verified without rerunning them. Ruff checks and formatting passed for the Stage 1 runner and its tests.

A bounded full-default manipulation resource diagnostic completed one producer update through four independently initialised consumers, eight differentiable Adam updates each, checkpoints 1/4/8 and 32 outer query records. The full four-layer width-256 ACT and horizon 20 were retained. Objective 1.1572654 and producer gradient norm 0.00718244 were finite; producer hashes changed after Adam. Peak CUDA allocated/reserved memory was 12,009/12,088 MiB, sampled process-tree host RSS 2,134 MiB, outer-update execution 77.3 seconds and total monitored runtime 91.1 seconds. Limits were 32 GiB host RSS, 300 seconds wall time and 90% CUDA allocator capacity; none was reached. Evidence: cluster `runs/cube-20261023/manipulation-resource-check/{request.json,worker.json,process/resource.json}`.

This diagnostic used a stopped checksum-verified training prefix and fit-only normalisation; it saved no usable checkpoint and cannot establish student competence. Scientific training still requires completed train/validation collections. The earlier symbolic resource censoring remains a separate unresolved result. A one-update capacity test does not guarantee full-campaign runtime or scientific success.

### Complete validation-corpus verification

The two-worker Stage 1 ID-validation collector exited with code 0 after all 721 declared attempts, including 720 successes and one retained failure. A separate `verify_collection(..., "val_id")` invocation completed successfully in the subsequent audit, checking the complete declared identity set, trajectory hashes, episode metadata and retained failure files. Its manifest SHA-256 is `c777d0d24d2e0daba52e0d4dfb359d0164126c7ac56c7eca47d10c7138fd89bf`; the attempt-ledger SHA-256 is `ef01f12b0d1954dd2514115a907d44604c0ab90971424e0796684376ba482c56`. Every shape-size cell passed the 90% empirical expert threshold; the lowest was 55/56. This verifies the validation collection only, not the incomplete training collection or student competence. Full counts and a seeded whole-family bootstrap are retained in cluster `runs/cube-20261023/stage1-validation-verification.json`.


### Complete training-corpus verification

The eight-worker Stage 1 training collector exited with code 0 after all 6,944 declared attempts: 6,928 successes and 16 retained failures across 5,600 families. The independent Stage 1 runner completed `verify_collection` for both train and validation before publishing passing expert gates and launching the full-budget seed-0 oracle/direct control jobs. Verification covers every declared identity, scene binding, retained trajectory hash, episode metadata, exact success/failure file sets and summary counts. All 16 shape-size cells passed in each corpus; the lowest training cell was 498/501.

Training manifest SHA-256 is `19f4db8547105a8d39c98755742ef0a86b789da5ba690e38efaef908478fb991`; ledger SHA-256 is `a377fd770110a612c44d902a38120725e31090dbb9bef158810babe685027e36`. The audit and seeded descriptive whole-family bootstrap are in cluster `runs/cube-20261023/stage1-training-verification.json`; the runner's per-cell results are in `stage1-seed0/expert-gates.json`. All 103 bound source/configuration files still match their queued hashes. Launched control jobs do not establish completed optimisation or student competence. No source changed and the existing 167-test verification remains the current implementation check.


### 23 October 2026: control training completed

On 23 October 2026, both seed-0 control jobs completed all 10,000 updates and saved checkpoints. The runner reaped both training jobs successfully and launched concurrent full 721-goal ID evaluations (oracle PID 340628, direct-exemplar PID 340629). Selected updates are 10,000 and 6,528 respectively; selected action-L1 values are 0.029323 and 0.039497. These cloning metrics do not establish physical competence. Evaluation is incomplete; retain all failures and wait for the complete control gates before progression. Evidence: `runs/cube-20261023/stage1-control-training-verification.json`. All 103 bound source/configuration files still match; no scientific source changed.


### Original control physical gate: failed

The original seed-0 physical control evaluations are complete and failed the 80% gate: oracle 7/721 successes (0.97%), direct-exemplar 0/721. Oracle recorded 26 wrong-object pickups and four grasp failures after correct selection; direct recorded four wrong-object pickups and zero correct-selection grasp failures. Every declared ID record appears exactly once and both evaluated checkpoint hashes match the saved training checkpoints. The original runner stopped at `task_controls`; no learned-interface training or Stage 2 was launched by it. Source evidence is `runs/cube-20261023/stage1-seed0/{control-gates.json,status.json}` and both `*-id/summary.json` files. Separate cached warm-start continuations remain live at 6,200/10,000 additional updates each; their physical competence is not measured.

### 23 October 2026: compact recipe and end-only validation

`MUJOCO_GL=egl .venv/bin/python -m pytest -q`: **185 passed in 17.78 s**. Added checks cover compact learned/direct/oracle goal gradients, zero-latent inference unaffected by supplied actions, masked CVAE posterior targets, same-endpoint temporal averaging/reset, exact higher-order producer gradients, AdamW schedule endpoints and exact interruption/recovery including sampler/prefetch state. Shard-merging checks reject missing, duplicate, foreign, mixed-source and mixed-checkpoint evidence and retain failures.

An initial higher-order test failed because checkpoint recomputation restored a different attention backend after `meta_objective` exited. The fix scopes differentiable math attention and disabled MHA fast paths inside each recomputed loss, retaining full higher-order dependencies. No test or horizon was weakened. A benchmark's first configuration was rejected because its diagnostic 50-update budget retained a 128-update checkpoint; the diagnostic checkpoints were corrected to [1,50], leaving the full recipe unchanged.

Real-data batch-128 updates ran on both H100s, then both short-trained checkpoints completed one real MuJoCo/EGL rollout with eight-step predictions, one-step execution and decay 0.1. Both diagnostic grasps failed and are retained. These checks establish implementation execution only. Artifacts: `runs/cube-20261023/compact-recipe-preflight/`; no new competence gate has passed.

### 23 October 2026: interrupted compact-run recovery

The full suite passed **189 tests in 18.74 s**. Four additional orchestration checks cover preserved total budgets and rejection of incompatible source, modified budget or completed recovery states. Ruff passed. The package source is unchanged from the frozen compact run; only the supervisor adds `--resume-from` into a new output directory. Actual surviving states were inspected at oracle update 52,000 and direct update 49,000, with matching source/configuration hashes. Recovery is not a new scientific budget or competence finding.

### 23 October 2026: compact full-budget execution and evaluation launch

Both compact controls finished 62,500 updates and end-only demonstration validation with exit code 0. Independent checkpoint loading verified selected update 62,500, configuration and producer/consumer hashes; all package source hashes match the queued request. Eight physical workers were verified alive, with four disjoint assignments per control covering all 721 declared ID goals. Completed trial records confirm real MuJoCo/EGL rollout execution despite the known DRM warning. Initial 0/16 outcomes per policy do not pass the physical gate; full outcomes remain pending. Evidence is in the recovery namespace's `control-training-and-evaluation-launch-verification.json` and checkpoint verification files.

### 23 October 2026: separate object-selection implementation

The integrated suite passed196 tests in20.68s, including seven new selection guards:
partition/role isolation, unique hard-negative matching and balanced positions,
non-oracle label/target exclusion, permutation equivariance, complete fresh-consumer
replacement, nonzero finite exact higher-order visual-producer gradients, and
canonical distinct-example accounting. This verifies implementation boundaries,
not dataset completion, selection competence or an acquisition result. The new
experiment lives outside the unchanged source-bound robotics package.

Final selection prelaunch suite: **197 passed in22.00s**, Ruff passed. The additional
runner-level test verifies all per-trial acquisition outcomes and their agreement
with aggregate accuracy. Full dataset declaration validates6,400 render identities
and16,800 records; rendering and training are subsequent execution, not test results.

### 23 October 2026: longer selection continuation

**200 tests passed in18.85s**; Ruff and diff whitespace checks passed. New guards
verify bitwise equality of continuation and existing task-only updates, saved
Adam/sampler state and rejection of altered source/corpus bindings. A mathematical
ontology guard verifies that four checksum codes suffice for single-factor
negatives; code occupancy alone is not a competence metric. The continuation
preserves architecture/loss and adds end-only evaluation plus training-only
confusion diagnostics. No longer-training outcome is established by these checks.

### 23 October 2026: selection gradient diagnosis

The scientific model/training sources remain unchanged from the200-test-verified
continuation. Two new standalone diagnostic scripts passed Ruff and executed on
H100 using paired checkpoint copies. Internal checks verified all26 parameter
gradients present/finite across eight batches per checkpoint, maximum analytic
straight-through gradient discrepancy3.51e-9, loaded source/model identities and
unchanged original checkpoint/recovery hashes. Forty-eight primary controlled
Adam-step probes and56 follow-up producer-step probes were retained, including
zero-effect and loss-increasing outcomes. Every plotted result was exported via
`analysis.figures.save_figure` to titled/untitled PDFs and CSV. This validates the
audit execution, not a repair, new competence gate or causal training comparison.

Prelaunch verification: all203 integrated tests passed in21.16s; Ruff and whitespace checks passed. Focused selection tests passed14/14. These checks establish implementation behaviour, not a competence improvement.

### Identity-estimator execution and outcome audit — 23 October 2026

All six registered runs completed6,000 updates; all1,120 validation trials per run were recounted, paired initialisation/order/diagnostic identities matched, model and recovery states agreed, all26 Adam states reached6,000, and all78 recorded gradient probes were finite with correct analytic derivatives. All six scientific gates failed. PDFs and CSVs use the standard exporter. This confirms estimator execution, not a successful repair.

The CPU guards remain passed, but an additional real-data CUDA10-update equivalence check was non-bitwise. Strict determinism failed at adaptive-average-pooling backward, and fixed-weight/batch repeated backward differences around1e-10 were measured. This limitation and the failed diagnostic are retained in `logs/2026-10-23-selection-identity-ste.md`; no comparison source or recipe changed during its queue.

Prelaunch verification: all205 integrated tests passed in21.69s. Ruff and whitespace checks passed. Schedule guards verify peak/final boundaries, monotonic warmup/decay, applied rates and recovery metadata; constant-rate equivalence guards remain passed. These are implementation checks, not task competence.

### Scheduled estimator pair verification — 24 October 2026

Both6,000-update commands completed with unchanged source/config bindings. Audits matched initial producer/consumer hashes, order seeds and probe identities between runs and historical seed0; recounted every1,120-record validation outcome; checked26 Adam states at6,000, model/recovery equality, final LR1e-4 and schedule position; verified all26 finite gradient probes and13 scheduled-rate records per run. The standard exporter produced both PDF variants and CSVs for accuracy and training diagnostics. Both competence gates fail; verification does not establish a scientific schedule benefit or bitwise CUDA replay. Details are in the dated warmup/decay log.

### Frozen softmax failure audit — 24 October 2026

The ID-only analysis verifies bound source/corpus/model identities, reconstructs all1,120 original predictions exactly, checks per-record single-factor-negative semantics and confirms unchanged checkpoints. Exhaustive64-code scores at actual codes match ordinary consumer scores. Every training/validation record and failure is retained, with standard PDF/CSV exports. Actual forward hooks avoid a measured near-tie cache/layout discrepancy; failed diagnostic attempts remain preserved. No training implementation changed;205 integrated tests were last passed before the scheduled pair. The audit is descriptive and does not repair competence or establish causal failure attribution. See the dated failure-analysis log and finalv4 artefacts.

Prelaunch verification: all209 integrated tests passed in22.72s; Ruff and whitespace checks passed. Sampling guards verify hard messages, the analytic derivative through noisy scores, deterministic evaluation, bounded schedule, isolated RNG recovery, CPU diagnostic non-interference and strict conditional progression. These are implementation checks, not evidence of improved accuracy.

### Complete staged schedule/exploration audit — 24 October 2026

All nine registered runs completed, with source/config/corpus bindings unchanged; ordered ID identities, manifest targets and every prediction/failure recounted. Each final checkpoint equals its recovery model; all26 Adam states reach6k/12k, final LR is1e-4 and sampling amplitude0. All sampling recoveries retain isolated RNG states. Paired initialisations/order/probe identities agree. The conditional decision records all six non-perfect schedule outcomes before sampling launches. Standard accuracy/training PDF pairs and CSVs retain all seeds.209 tests passed before launch; subsequent work only analysed outcomes. Two individual ID gates pass (6k seed1,12k seed1); the sampling recipe fails all three and no later-stage or final-test gate is opened. The report distinguishes actual ID results from training-prefix gradient/collision diagnostics. See `logs/2026-10-24-selection-longer-exploration.md`.

Prelaunch verification:24 focused selection tests passed in12.01s, and all213 integrated tests passed in27.55s. Ruff and whitespace checks passed after correcting the test import order. The new guards verify normalised winners/bounds, Gaussian hard-forward/full surrogate gradients, deterministic evaluation and exact CPU probe/RNG non-interference for both noise families. These are implementation checks, not a training outcome.


### Normalised-noise sweep terminal verification — 24 October 2026

All nine registered12k runs completed and supervisor867762/session78071 exited0. Source binding remains113 files froma7567c2. Audits recount all1,120 validation identities/targets/predictions per run, preserve every failure, verify checkpoint/recovery equality,26 Adam states at12k, final LR1e-4 and zero final noise, isolated recoverable RNG and paired initialisation/order/probe identities. All225 gradient probes are finite; maximum normalised score1.732035756 respects the four-score bound, with no diagnostic softmax confidence above99%. Checkpoint hashes remain unchanged after analysis. Standard titled/untitled PDF pairs and CSVs retain all seeds.

`runs/object-selection-20261024-normalised-noise-v1/terminal-verification.json` records nine verified runs and analysis hashes. All213 integrated tests passed before launch; subsequent work only analysed/documented outcomes. All nine individual ID competence/code-gap gates pass; only no noise reaches90% on every seed. This is development evidence, not a final-test or replacement-consumer finding. Detailed limitations and raw/transformed gradient distinctions are in `logs/2026-10-24-selection-normalised-noise.md`.

Prelaunch verification: all213 integrated tests passed in26.11s with `PYTHONPATH=.`; Ruff passed. The initial selection-only pytest invocation omitted the repository import path and failed at collection (`ModuleNotFoundError: experiments.object_selection`), before running any tests. Retain this operational failure: use `PYTHONPATH=.` for selection scripts/tests on this host. The generalised recovery audit reproduced the historical scheduled seed0 count1113, and an exhaustive configuration check confirms all12,000 ablation rates equal0.001; only schedule and descriptive labels differ from `noise_none_v1.json`. No training outcome yet.


### Constant-rate ablation terminal audit — 24 October 2026

All three12k runs completed and supervisor903068/session71177 exited0. Complete ID identities/manifest targets/predictions were recounted, retaining all45/17/10 failures. Checkpoint/recovery weights agree; all26 Adam states reach12k, every optimiser group has LR0.001, and all75 finite probes record constant0.001/zero noise with normalised score bounds respected. Paired initialisation/order/probe identities and scientific training-source/corpus bindings agree with frozen scheduled controls; their pre-outcome checkpoint/trial/config/request/summary hashes remain unchanged. All three individual ID competence/code-gap gates pass. No final tests or later-stage evidence follows. `terminal-verification.json` and `outcome-analysis.json` in the constant-rate namespace record full checks and script/report hashes; comparison figures use the standard titled/untitled PDF and CSV exporter.213 integrated tests passed before launch; subsequent work only analysed/documented outcomes.

Prelaunch verification: all217 integrated tests passed in26.34s with `PYTHONPATH=.`; Ruff and whitespace checks passed. Four new guards cover scales0.1/0.5/1 and invalid settings, including exact hard values, paired initial states, complete raw-score surrogate derivatives through normalisation/scaling, and post-scale probe consistency. No prior selection job remains active; unrelated GPU workloads remain untouched. No training result at this observation.


### Fixed-score-scale terminal verification — 24 October 2026

All nine registered12k trials completed and supervisor919170/session81115 exited0. All113 bound files remain unchanged. Full ID identities/targets/predictions and failure counts were verified; checkpoint/recovery weights match; all26 Adam states per run reach12k with LR0.001, zero noise and paired initialisation/order/probe identities. All225 gradient probes are finite and match scaled bounds, with saved scale and confidence/entropy diagnostics. Checkpoint hashes remain unchanged after analysis. `terminal-verification.json` records source/script/report identities; standard titled/untitled PDFs and CSVs retain all seeds. All nine individual resident/code-gap gates pass, but no final-test or acquisition result follows.217 integrated tests passed before launch; subsequent work only analysed/documented outcomes. See the dated score-scale log for the retained historical-repeatability limitation.


### Frozen code-atlas verification — 24 October 2026

The standalone analysis verifies all bound source-snapshot files and corpus identity, imports the frozen model/data implementation, and reproduces every ordered validation prediction/target and original17-code count for scheduled seed1. Producer/consumer module hashes and checkpoint SHA256 remain unchanged. All421 unique goal images are from validation; final-test inputs are never encoded or plotted. All56 category totals sum to1,120, code/category fractions retain every outcome, and repeated-image contexts show no code differences. Exhaustive228 one-factor category comparisons have no observed goal-code overlap. Visualv2 improves label spacing with byte-identical record codes to retainedv1. PDF pairs/CSV use the standard exporter; verification.json binds script/output/checkpoint hashes. Ruff/whitespace checks pass;217 integrated tests previously passed and training sources are unchanged.


Completed verification —24 October2026: the separate full-choice corpus is materialised at `runs/object-selection-20261024-full-choice-v1/dataset/`. Its manifest SHA256 is `bc6660033ac1b39315a33b6f5aa53b76d92686da32c76fcebe450aa14741823b`. Train-fit/outer-query/ID-validation counts are215040/2240/1344, with8960/280/168 distinct canonical labelled candidate sets respectively. Final partitions are declared at1344 ID and1152 OOD records, not evaluated. The production loader with `final=False` verifies the complete corpus and exposes only development records; actual batches have56 candidates of128×128 RGB. Every ID board includes all1540 unordered category pairs and every target goal view. The old corpus manifest and image hashes remain exactly unchanged; the new image bank is an independent byte-identical copy. All new source snapshots match current source. Full audit and its retained script are `runs/object-selection-20261024-full-choice-v1/{verification.json,verify.py}`.

All223 integrated tests passed in27.09s, including six new full-choice guards; Ruff and whitespace checks passed. A fresh separately named resident config retains the selected numerical recipe. This establishes dataset/implementation correctness only: no new training, resident accuracy, code vocabulary, OOD score or acquisition result exists. The original17-code atlas remains evidence about the old four-way task. Benchmark full-choice resource use next, before resident training; later stages and final model evaluations remain unopened.


Completed dataset and verification —24 October2026: `runs/object-selection-20261024-pair-cover-k7-v1/dataset/` is complete, with manifest SHA256 `203f8329b71c6a34457143e47aa871a6f66af8e33ab96fe561eeaa309517abc1`. Every record has7 candidates: one correct target and6 distractors. The train-fit greedy cover uses100 class blocks, covers all1540 ID pairs, and requires16800 records including all24 goal views. Twelve distinct candidate-view repetitions produce201600 records and8400 canonical labelled candidate sets, satisfying the8192-label requirement. The four other splits use one cover each: outer-query101 blocks/5656 records/707 labels; ID validation101/5656/707; test ID100/5600/700; test OOD45/992/124. All budgets are at least the complete-cover requirement and match actual generated counts. These are minima for the chosen greedy covers, not globally optimal covering numbers.

The independent retained audit groups records by actual ordered candidate image IDs rather than declared board IDs, verifies every allocated goal view for every included target, and witnesses all1540 target-class pairs in each ID split and28 held-out-target pairs in OOD. The corpus validator additionally checks all476 OOD target-involving pairs. The normal `final=False` loader exposes only development records; actual batches contain7 real128×128 RGB candidates. Both old corpus manifests and all three image banks retain expected hashes; the new bank is an independent byte-identical copy, and new source snapshots match current source. An actual generation request with sample budgets1/1/1/1/1 fails before destination creation with `test_id: sample budget 1 is below the 5600 records required for this complete greedy cover (including all goal views)`. This expected failure is recorded in `verification.json`, not discarded. Final examples are inspected only as declaration metadata; no final input enters a model.

All242 integrated tests passed in32.63s; all25 focused pair-cover/full-choice tests passed in7.36s. Ruff and whitespace checks passed. Audit/script: `runs/object-selection-20261024-pair-cover-k7-v1/{verification.json,verify.py}`. Candidate count is configurable, with tests at2/3/7/56 and rejection below2. No optimiser training, new accuracy/code-vocabulary outcome, final evaluation or later-stage experiment has run. The new resident config matches the selected numerical recipe exactly except its experiment and condition labels. Next work is resident resource verification/training if requested, retaining this source-bound corpus and all historical evidence.


Prelaunch checks: all244 integrated tests passed in35.96s; Ruff, whitespace and supervisor CLI checks passed. Both H100s completed25 real batch128/seven-candidate updates with the production schedule's first25 rates and finite full-batch gradient probes. Peak CUDA allocation837.60MiB each; measured loop times0.03199s/update on CUDA0 and0.02797s/update on CUDA1 include extra finiteness checks. These short diagnostics suggest about6–7min for12k updates before setup/probe/recovery/validation overhead and shared-GPU variability; they are not runtime guarantees or competence results. Both preflight source maps match current source, and no usable diagnostic policy was saved.

Launch: source commit1b36a49 started supervisor1002421/session61544, with seed0 PID1002599 on CUDA0 and seed1 PID1002600 on CUDA1; seed2 is queued. Inspect durable status/identities before restarting. At the first status audit the queue was alive, with no completed run. Existing unrelated GPU processes584643/587652 remain untouched. No final tests or later stages launched.

Retained operational failure: the first helper to append prelaunch observations used system `python` and failed importing `language_regularisation`. The shell then committed the already-registered implementation/protocol and launched the verified queue normally. The failure changed no experiment source, data or optimiser state; rerunning the helper with `PYTHONPATH=. uv run python` verified both preflight source maps and records these observations. Always use the project environment for helpers importing the package.


Terminal results —24 October2026: all three12,000-update runs completed; supervisor1002421/session61544 exited0, including the later seed2 worker1007739. No training workers remain, and unrelated GPU jobs584643/587652 are unchanged. Source-bound queue elapsed536.53s (8min56.53s); optimiser-loop/probe/recovery times were246.77/255.52/261.68s for seeds0/1/2, with process times259.07/269.19/274.98s. The early6–7min estimate was conservative; measured training was4min7s–4min22s per seed.

Final ID validation (all5656 records): seed0=5163 correct (91.2836%), seed1=5172 (91.4427%), seed2=5104 (90.2405%); mean90.9889%, range90.2405–91.4427%. Each no-code evaluation is808/5656 (14.2857%, exactly1/7). All three individual80% resident/ten-point code-gap gates pass. These are three development seeds on the new seven-choice corpus, not an isolated comparison against the previous four-choice accuracy and not an acquisition or OOD finding. No final test or later scientific stage ran; no new tuning run follows automatically.

Checkpoint replay exactly reproduces every ordered ID prediction/target and verifies unchanged checkpoint/source/corpus hashes. All26 Adam states reach12k at final LR1e-4 with zero noise; the supervisor audits all75 finite gradient probes and configured score bounds. Standard titled/untitled PDF and data CSV figures are under the queue namespace. All244 integrated tests passed before launch; subsequent work only records/audits outputs.

The final code audit uses actual forward codes in the original128-record validation layout. Seeds0/1/2 use33/33/29 codes across56 classes, with84/89/78 unordered class pairs sharing at least one observed code. Single-code classes number33/29/38; no repeated goal image changes code between contexts. All observed forward messages equal exact one-hot values, and exact-one-hot consumer replay changes zero predictions, ruling out a floating-point soft-message explanation on these records. Grouping identical candidate inputs by message yields an unavoidable-error lower bound418/416/508 records for the observed fixed codes, against actual errors493/484/552. Thus at least1342/1529 (87.77%) of pooled errors are already forced by code collisions; this is a descriptive finite-validation bound, not a generalisation estimate. Perfect class separation remains unachieved despite >90% accuracy.

Complete audit: `runs/object-selection-20261024-pair-cover-resident-v1/terminal-verification.json`, retained `terminal_audit.py`, and per-seed `validation-code-audit.json` containing every code/category/record, shared pair and actual prediction. All outputs and failures are retained. Next scientific decisions should distinguish improving injectivity from fresh-consumer acquisition; this rerun authorises neither an extra optimisation recipe nor opening final tests.


Completed balanced corpus —24 October2026: all255 integrated tests passed in41.28s; Ruff and whitespace checks passed. Actual target counts are exactly equal in every split: train-fit209664 records (3744 per56 targets), outer-query/validation/test-ID5824 each (104 per56 targets), and test-OOD1024 (128 per8 targets). Each ID cover contains104 blocks; fit repeats12 times and supplies8736 canonical labels. OOD contains46 blocks and128 canonical labels. Selected restart indices in fit/outer/validation/test-ID/test-OOD order are13/8/10/7/9, adding7/5/3/6/1 balancing blocks respectively. All1540 ID pairs and476 OOD target-involving pairs remain covered, with every allowed target and allocated goal view present on the same actual candidate image/order context. Target-count spread is0, including after repeats. Pair-frequency equality is not guaranteed.

Independent audit `runs/object-selection-20261024-pair-cover-balanced-k7-v1/verification.json` verifies actual records, canonical labels, target-view witnesses, candidate shapes, balanced-search selection, insufficient-budget rejection, original corpus hashes and source snapshots. The first audit incorrectly treated every available OOD goal image as an allowed target; the copied bank contains all64 classes, whereas only8 are allowed targets. The retained failed assertion is in audit-first-failure.txt; the corrected audit uses allowed target roles and passes without changing the corpus. New manifest SHA256: ce788eb0f1eaa1a942e6810598379111049291d6c4ac3f8adcfbf851133df500. The original/frozen four-choice, full-choice and pair-cover corpora are unchanged. No new model accuracy is yet available. The user's subsequent message authorises one discrete and one continuous training run on separate GPUs; that comparison will receive its own prospective protocol and namespace.

Prelaunch verification: all257 integrated tests passed in41.05s, including51 focused selection checks in21.93s. Ruff, whitespace and supervisor CLI checks passed. CUDA0/1 retain unrelated processes584643/587652; the new jobs are bounded to one perGPU and use the existing small CNN architecture. Continuous probe tests establish actual finite gradient propagation and unchanged optimiser updates; no competence result exists before launch.


Completed balanced channel comparison —24 October2026: both12000-update seed0 runs completed and supervisor1086617/session65795 exited0. Discrete worker1086810 and continuous worker1086811 have exited; no restart is needed. Whole queue elapsed275.80s (4min35.80s). Discrete optimiser/probe/recovery time258.84s (4min18.84s), process267.60s; continuous243.55s (4min3.55s), process251.91s. The original unrelated GPU processes584643/587652 remain alive and untouched.

Balanced ID validation, all5824 records (104 per56 targets): discrete5439/5824=93.3894%, continuous5823/5824=99.9828%. Difference6.5934percentage points in favour of continuous. Both no-code controls score832/5824=14.2857%, exactly1/7, and both resident80%/ten-point-gap gates pass. Discrete uses42 observed messages out of64; continuous has unrestricted12-dimensional real values and no discrete code count. Its single error is recordval_id/pair-cover/47/c3s0h3/1, target factors[3,0,3], selected distractor[3,0,2]; all failures are retained. These are single-seed ID-development results, not OOD or fresh-consumer acquisition. Continuous near-perfect performance suggests the task is learnable with these visual encoders; the comparison does not isolate quantisation alone because the selected discrete arm has slot normalisation whereas the existing continuous control is unnormalised.

Audits verify every validation record identity/order/actual target, both intervention outcomes, all26 Adam states reaching12000, final LR1e-4,50 finite gradient probes across the two runs, checkpoint/recovery equality, reconstructed model hashes, source/configuration/corpus bindings, identical initial parameters and training-probe identities, and exactly equal final minibatch sampler states and sets of seen canonical examples. No final ID/OOD record entered a model. The balanced dataset's source snapshot remains its generation provenance; this queue binds subsequent training changes separately. Standard titled/untitled PDFs and data CSV were saved through analysis.figures.save_figure.

Evidence: `runs/object-selection-20261024-balanced-channel-comparison-v1/{summary.json,terminal-verification.json,terminal_audit.py,status.json}`, both complete worker folders and retained trial arrays. All257 integrated tests passed before launch; no source-bound code changed during training. No further training is launched. A matched continuous normalisation control or more seeds would be separate, currently unlaunched experiments.


Completed first balanced OOD opening —24 October2026: evaluator session56177 exited0; both frozen seed0 checkpoints were evaluated on all1024 balanced held-out-combination records. Discrete725/1024=70.8008% (299 errors); continuous944/1024=92.1875% (80 errors), a21.3867percentage-point continuous advantage. Relative to their ID-validation results93.3894%/99.9828%, drops are22.5886/7.7953points. These are descriptive single-seed figures on different partitions, not paired ID-to-OOD trials or across-seed estimates.

No-code controls scored8/1024=0.78125% discrete and40/1024=3.90625% continuous. These constant-channel scores are not the uniform-random1/7 baseline: OOD boards contain ID distractors while only held-out categories are targets, so a learned constant-message preference can perform below random. The intervention results alone do not identify which preference causes this. Discrete OOD outputs contain8 observed messages; that count alone does not establish one distinct message per held-out class.

Per-class correct counts, all denominators128, in c2s2h2/c2s2h3/c2s3h2/c2s3h3/c3s2h2/c3s2h3/c3s3h2/c3s3h3 order: discrete104/81/76/88/64/128/88/96; continuous128/117/120/128/128/128/94/101. The continuous control's largest remaining error count is34 on green65mm cubes; discrete's is64 on green55mm cubes. All errors and ordered predictions are retained. No optimiser updates, model adaptation, checkpoint reselection, final test-ID model evaluation or acquisition stage occurred. OOD is now observed for these models and this corpus; later tuning must acknowledge that exposure.

Evidence: `runs/object-selection-20261024-balanced-channel-ood-v1/{request.json,summary.json,verification.json,verify.py,status.json}` and per-condition reports/trials/record IDs. Independent audit verifies all1024 ordered actual targets and predictions, eight balanced target counts, exact hard discrete forward messages, per-class totals, unchanged checkpoint/source hashes and evaluator snapshot identity. The evaluator also verifies reconstructed parameter hashes before/after inference and finite consumer scores. Existing training outputs remain unchanged. Both standard PDFs and data CSV were saved. Ruff/whitespace checks passed; the257-test pretraining suite remains the latest integrated run, with no training/model/data source changes for this separate evaluator. Further training and additional seeds remain unlaunched.


Completed24000-step discrete run —24 October2026: worker1125212 exited after all24000 updates and fixed-final ID validation. Process duration622.61s (10min22.61s), including611.88s of optimisation/probes/recovery. No worker remains; do not restart. Final ID validation5554/5824=95.3640%, versus5439/5824=93.3894% for the retained12k seed0 run:115 additional correct records, a1.9760percentage-point gain. Observed validation messages increase42→47 out of64. No-code remains832/5824=14.2857%. The final training probe scores97.1429% on1120 records; this is not full-training accuracy. Resident competence/code-gap gates pass.

The retained terminal audit verifies all5824 ordered validation identities and actual targets, identity/no-code counts, all26 Adam states at24000, final LR1e-4, all49 finite gradient probes, checkpoint/recovery equality, initial weights/order/probe IDs matching12k, and unchanged current/snapshotted source/config/corpus bindings. Evidence: `runs/object-selection-20261024-balanced-discrete-24k-v1/{terminal-verification.json,terminal_audit.py}`, complete `learned-seed0/{training.json,status.json,checkpoint.pt,recovery.pt,validation-trials.npz}`. No source implementation changed; latest integrated suite remains257 passed. All old runs remain retained.

These are single-seed ID results for a longer budget with stretched cosine schedule, not an isolated equal-rate-history duration effect. No OOD inference has yet run for this24k checkpoint, so the earlier70.8008% discrete OOD result still describes only the12k checkpoint. No final test-ID or replacement-consumer acquisition ran. OOD assessment of the24k checkpoint remains outstanding; no additional training is active or launched by this status audit.

Prelaunch verification: all258 integrated tests passed in42.61s. The recovery-equivalence regression passed, as did Ruff, whitespace and continuation CLI checks. No production optimiser update was run before these checks.


Completed48000-total continuation —24 October2026: detached worker1159106 exited normally after24000 additional updates and end-only ID validation. The continuation took709.20s optimisation/probes/recovery and718.89s total process time (11min58.89s). No training process remains. Final ID validation5633/5824=96.7205%, versus5554/5824=95.3640% at24k:79 additional correct examples and1.3565percentage points gained. Observed ID messages increase47→49 out of64. The retained12k reference is5439/5824=93.3894%,42 codes. No-code remains832/5824=14.2857%; the resident competence/code-gap gate passes. Final fixed1120-record training probe is97.4107%, not full training accuracy.

The continuation-aware terminal audit verifies all5824 ordered actual validation targets and predictions, checkpoint/recovery/binding equality, reconstructed producer/consumer hashes, all26 Adam state steps at48000,49 finite segment gradient probes over cumulative24000–48000, constant LR1e-4, unchanged parent checkpoint/recovery hashes, and all current/snapshotted source hashes. The initial model hashes equal the completed24k parent. Evidence: `runs/object-selection-20261024-balanced-discrete-48k-continuation-v1/{terminal-verification.json,terminal_audit.py}` and complete learned-seed0 outputs. Latest integrated suite remains258 tests passed; only evidence/docs are updated after training. All earlier runs and failures remain retained.

No OOD inference has run for either the24k or48k checkpoint; earlier70.8008% discrete OOD accuracy still describes the12k model. Improved ID scores do not establish improved OOD. The exposed OOD split, single seed, fixed-final selection and inherited-cost accounting remain binding. No final test-ID, acquisition stage, further training or optimiser reset occurred during this status audit. Do not restart the completed continuation.


Prelaunch checks/outcomes —24 October2026: all261 integrated tests passed in41.85s. Real128px training-bank preflight verifies grouped versus repeated predictions and every parameter gradient, complete finite mining losses and direct-record/miner agreement, with no optimiser updates or saved policy. Mining215488 training records took1.05s in the warmed check. Initial five-iteration timing (grouped40.72ms/repeated8.99ms) included cold-start effects and is retained; after five warmups and20 measured forward/backward iterations, grouped6.33ms/repeated4.64ms. Thus this preflight does not establish an execution speedup from feature sharing; grouped gathering/metadata overhead and shared-GPU variability remain included. Both production arms use the same grouped path, so the learning comparison is matched. Do not claim fewer FLOPs automatically reduced wall time. Evidence: runs/object-selection-20261024-balanced-hard-sampling-preflight/{initial-timing.json,warmed-verification.json,check.py,warmed_check.py}.

The frozen24k/48k OOD assessment completed before training changes:716/1024 (69.9219%) and733/1024 (71.5820%), with8 and6 observed messages respectively. No-code scores136/1024 (13.28125%) and216/1024 (21.09375%). All targets/predictions/class totals, hard messages and checkpoint/source bindings independently passed verification in runs/object-selection-20261024-longer-ood-v1/verification.json. The original12k OOD score remains725/1024 (70.8008%).24k/48k final-test exposure is now recorded; no new training accuracy or sampling benefit exists yet.

scripts/run_selection_hard_sampling.py runs uniformCUDA0 and priorityCUDA1, audits all14 gradient probes per6240-step segment (initial,500–6000,6240), all26 Adam states at54240, actual target counts14040/class, complete5824 ID trials and identical initialisation/target sequence. It then evaluates both fixed final checkpoints on all1024 OOD records and stops. All failures and outputs remain retained. CLI/Ruff/whitespace checks pass. Configuration/script hashes and source commit are recorded in the queue launch. Inspect durable status before any restart.

# Implementation plan

Kind: experiment. Registered 22 October 2026. The source proposal is preserved in SPEC.md; implementation resolutions live here.

## Architecture and ownership

Use a Python package under `src/language_regularisation/` with separate `data`, `models`, `training`, `experiments`, `evaluation`, `analysis` and `common` packages. Data adapters expose typed observations and evaluator-only metadata. Producer and consumer abstract interfaces define the sole communication channel. Fresh consumer factories are the only acquisition construction route. Shared runners implement joint, reset and higher-order acquisition training; domain adapters define prediction and losses.

## Initial decisions

- Preserve the user's project name, including underscore, in the directory/repository/package.
- Implement NLI from its paper unless official code is verified. Do not present LPN as NLI.
- Use the pinned official NEO and ACT implementations as read references. The sequence/list NEO adaptation and deterministic goal-conditioned ACT are explicit extensions.
- MuJoCo is mandatory for manipulation. Existing PyBullet policy-surprise code is reference material only. Physical constants are calibration candidates and do not constitute validated grasp feasibility.
- Fixed slot interface uses explicit masks and a reserved no-op where applicable. Discrete alphabet includes all control symbols. Continuous controls are unrestricted learned vectors, not soft choices over an operator bank.
- Full symbolic defaults are SPEC §9.6.6. Small smoke configurations verify machinery and are labelled diagnostic, never used to claim scientific gates.
- Primary optimisation uses functional differentiable Adam with exact unrolled dependencies and a categorical hard-forward surrogate. CPU mathematical attention is used for higher-order derivatives. Generator optimiser initially Adam at 2e-4; reset lifetime initially 128 updates. Lock after ID-only pilots.
- Reference clones and binary papers are kept outside versioned method files. Version pins, licenses and implementation notes will be recorded under docs/references. Generated data, checkpoints and runs are ignored and intended for the cluster.

## Run matrix and budget

Three Seq-v1 splits and six DeepCoder splits run separately. Cross NLI/NEO, discrete/continuous and joint/reset/acquisition; use matched latent-workspace controls plus separately labelled categorical-state NLI and whole-code consumers. Five independent generator seeds, ten independent final consumer seeds, one/three-support comparisons, published DeepCoder folds, and nine manipulation V/L settings are configured separately. Core starts at Seq-v1 and V=4,L=3 for manipulation; full experiments require competence and physical-expert gates.

Outer symbolic default: 2000 iterations × 4 learners × 128 updates = 1,024,000 consumer updates per condition/generator, plus query/producer cost. Final fixed-update acquisition extends to 2048. Nested sample budgets are 128/512/2048/8192 records, ten passes each. This is accounting, not a runtime promise. No expensive campaign is launched automatically by installation/tests.

## Verification and campaign work

Track actual progress in logs, README and docs/verification.md; do not mark components verified from their presence alone. Final integration tests, full-budget resource feasibility, fresh production manifests and scientific training outcomes remain separate from code validation. Finite expert calibration and real-data policy/meta-training diagnostics have run; they do not establish student competence.

## Resolutions from reference and adversarial review

NLI uses a paper-based reimplementation; no official repository was verified. The categorical-state condition follows soft intermediate distributions and an explicit skip, while the latent workspace is a named extension. Appendix H supplies the token-reuse formula; the paper's two inconsistent temperature schedules are not silently conflated.

The NEO producer owns its reference executor. Primary grouped E-Joint uses that reference as its persistent resident workspace consumer. For independent-consumer acquisition, gradients must reach the reference through its effect on later program choices, so the adapted programmer does not detach reference states. The official detach convention remains configurable as a source-control condition. Reference weights are never copied into fresh acquisition consumers. A matched continuation comparison must separate reference and query consumers identically on both branches.

A predicted EOS terminates neural output: the evaluator clears subsequent positions and then performs strict typed decoding. Missing EOS, malformed type/value structure, wrong lengths and wrong values fail. Serialised data files themselves require a canonical padding tail and reject non-padding after EOS.

DeepCoder semantic-overlap audits use 256 fixed typed probes and require at least 16 valid executions to exclude matching fingerprints. Cases below that evidence floor are preserved in `semantic_unresolved.metadata.jsonl`. Probe agreement is not a proof of equivalence. Probe generation varies sampled input ranges so short list domains cannot trap distinct-probe generation. The source-program sampler retains upstream structural and whole-search-batch rejection rules, including the writer's isolated-Scanl1 enrichment.

Execution records and distinct labelled examples are different identities. Records retain episode/query identity for all-query accuracy; distinct-example accounting hashes canonical function/source and input. Nested sample budgets deduplicate those example identities before taking prefixes. Multiple support specifications do not create new labelled query examples.

Manipulation action normalisation uses only the inner fit allocation. Complete scene families are assigned to fit versus outer query before chunking; validation uses separately collected families. Lazy batches avoid materialising the full float image corpus. Physical simulator settings are documented calibration candidates until independent confirmation; failed calibration attempts remain in logs.

## Closing implementation resolutions, 22 October 2026

The adversarial completion review is tracked at `docs/audits/2026-10-22-completion-review.md`. Reproduced defects included duplicate-label sample budgets, partition relabelling, repeated evaluator IDs, cross-manifest/diagnostic warm starts, unmatched NEO parameter separation and caller-directory-dependent source provenance. Guards preceded the repairs. These corrections preserve the registered information boundaries; they do not change the scientific hypotheses.

Reset diagnostics now use fixed development probes before/after resets and at validation. They report resident task performance, active-mask-aware raw and aligned code changes, token usage and cross-task collisions. The symbolic default saves initial/final eligible interfaces and every ten consumer lifetimes, with two fresh development learners per snapshot and an inner budget equal to the largest configured acquisition checkpoint. The interval, learner count and diagnostic training budget are explicit configuration fields. Snapshot scores never select a joint/reset producer. Warm-start persistent continuation uses the same separated NEO query/reference convention as the reset branch.

Exact meta-training now accumulates one learner's averaged producer gradient at a time and uses non-reentrant activation checkpointing by default. Tested small SGD/Adam gradients match the retained-graph implementation. A bounded subprocess preflight retains the requested architecture, horizon and learner count, measures one outer update, and records memory/time censoring. The width-128, 128-update diagnostic crossed a 4 GiB host-memory limit; this is a resource constraint, not permission to truncate gradients. Full default feasibility needs the intended hardware and an explicit ID-only pilot decision. Development selection, reset diagnostics, inherited training and representation pretraining contribute to reported costs.

The manipulation condition factory makes learned exemplar, direct exemplar, privileged factor oracle and frozen unsupervised VQ explicit. VQ representation training uses only inner-fit RGB reconstruction plus its declared codebook/commitment terms, then freezes producer/codebook/decoder for policy training. Oracle/frozen controls have no producer acquisition update; their consumers use ordinary task training and the common acquisition evaluator. Labels reach only the named privileged adapter. Shared scene perception is not silently inherited by fresh consumers.

Physical candidate choices were frozen and independently confirmed on 80 separated and 112 clutter expert attempts, all successful in those finite samples. The method uses MuJoCo 3.3.7, the pinned YAM model, the declared distal contact-pad approximation and the no-slip solver settings. These idealisations remain sensitivity questions. Planned collection and real-data policy/meta-training controls are diagnostic; the learned-policy one-update lift check was 0/1. No acquisition or compositionality finding follows.

The wheel contains the vendored licensed ExeDec subset and the YAM/gripper MJCF/mesh assets. Isolated imports execute symbolic semantics and construct the MuJoCo model without a source checkout. Full generated data, diagnostic artefacts and future research runs remain outside tracked method files. Population/EMA variants, new-mechanism acquisition, visual NEO transfer and DAgger remain separately labelled later extensions.

### 2026-10-22 — E5/E6 closure

E5 uses an explicit `objective: grouped_with_grounding` label and nonzero `model.grounding_weight`. It adds the reference decode–encode agreement loss to the ordinary grouped task objective, or to each scored checkpoint of the acquisition objective. The primary `task_only` runner rejects a nonzero grounding weight instead of silently ignoring it. The fresh consumer's updates remain task learning: the producer-only auxiliary term has no derivative with respect to independent consumer parameters. `length_penalty: 1` removes multiplicative length pressure; exact-prefix stopping remains part of induction. Vary these two settings independently under otherwise matched configurations and report the auxiliary condition separately.

E6 is implemented as `inheritance: reference_io_embeddings` in the acquisition configuration. It copies and freezes only the NEO reference's observation vocabulary embedding and affine output readout; transitions, observation Transformer layers, code embeddings and optimiser are fresh. Copies have independent storage. This is explicitly labelled partial inheritance, separate from the complete replacement used by the primary claim. Population learning and visual rendering transfer remain later extensions.

### 2026-10-23 — hardware verification and Stage 1 stop rule

Run the cube series as the current four-shape manipulation protocol at V=4, L=3. On the cluster, first verify the declared environment, integrated suite, actual EGL rendering and a full-default ACT CUDA update on both H100s. Recheck the frozen expert on the previously logged separated/clutter seeds and complete each fixed budget while retaining all failures. The user requested a report and pause on bad results before later stages. A failed expert check therefore holds corpus collection and policy training pending that report; it cannot be bypassed by aggregate success or a smaller/easier scene distribution. No scientific hyperparameters, physics or acceptance thresholds are changed by hardware verification.

### 2026-10-23 — authorised grasp-feasibility repair

The user requested feasible grasp scenes or less restrictive IK orientations after the failed expert gate. The retained scene's contact pose is reachable; the original expert demanded an abrupt wrist rotation at the first approach waypoint. Amend the expert to interpolate orientation during approach and check candidate approach/descent paths rather than only the final grasp pose. Keep the original scene sampler, physical constants and collision/lift/retention thresholds. Reused seeds are development regressions; independently seeded fixed expert checks follow a frozen repair. Failed attempts and rejected planning candidates remain auditable.

### 2026-10-23 — collection scheduling amendment

The full declared corpus is retained. Serial CPU rendering was taking approximately 14 seconds per goal, so collection may use bounded spawned workers after serial/parallel physical equivalence verification. Every completed serial attempt, including failures, is copied with verified scene/source identities and checksums; interrupted in-flight work remains explicitly censored in the original run. No expert, sampler, physics, model budget or success threshold changes. New parallel runs retain original source snapshots and provenance rather than overwriting an earlier run.

### 2026-10-23 — queued Stage 1 ID development and resource evidence

Continue the complete declared train/ID corpus in bounded workers. Queue seed 0 at the unchanged joint defaults (10,000 updates, batch 32, four-layer horizon-20 ACT; learned V=4,L=3). Run oracle-factor and direct-exemplar controls on the two GPUs, then complete held-out ID physical rollouts. Stop and report if either control is below 80%; this conservative development stop rule diagnoses task/control feasibility before the bottleneck. Require the complete train and validation expert collections to achieve at least 90% in every shape-size cell separately. These decisions are made before any student training or final testing.

If controls pass, train the learned interface and evaluate all declared ID goals under resident identity and no-code interventions. Require the registered 80% correct-object lift/retention and ten percentage-point gap. Goal swaps remain included in the declared rows. Stop on failed/incomplete evidence and report before Stage 2. No final test partitions or acquisition trials are launched by the Stage 1 queue. This initial development seed does not replace five-generator/ten-consumer confirmatory replication.

The full-default manipulation inner budget now has a successful bounded one-outer-update hardware check: four learners, eight exact Adam updates each, batch four, query 32, checkpoints 1/4/8. It used 12,009 MiB CUDA allocation and 2,134 MiB sampled host RSS, and completed in 91 seconds including startup. This labelled resource diagnostic used the stopped checksum-verified collection prefix, saved no usable policy and does not establish competence or full-campaign runtime. Preserve the earlier symbolic memory-censored preflight separately.


## 23 October 2026 amendment: isolated cached control continuation

The user authorised continued training after the sibling review. Isolated branch `training-speed` at commit `53e99d5` supplies optional decoded-episode caching and progress reporting, with unchanged scientific source in the primary checkout. Launch 10,000 additional updates for each saved control with a new Adam optimiser and seed 1, keeping batch 32, learning rate 2e-4, selection interval 128, query batch 32, complete corpora and physical/model settings. Each process has a 96 GiB NumPy-payload cache and reports progress every 100 updates. This is development warm-start training with inherited costs, not exact optimiser resumption, Stage 2 or confirmation. Original controls cannot reach their 80% gate mathematically; retain their full evaluations. Prospective details, measurements and launch evidence are in `logs/2026-10-23-training-throughput.md`.

## 23 October 2026: authorised compact competence recipe

The complete original control gate failed; cached continuation jobs were stopped at the user's request, with their last reported 7,500 additional updates retained as censored runs. They produced no completed continuation checkpoint. Start the newly labelled architecture from scratch, retaining previous failures/cost records and the same verified demonstrations. SPEC's dated compact-CVAE amendment defines the prospective scientific choices.

Implementation: `models/manipulation/compact.py`, `experiments/competence.py`, `configs/manipulation/compact_competence.yaml`. The dedicated `train-manipulation-competence` command always uses scheduled AdamW; shared `TrainConfig.optimiser` remains the ordinary/acquisition optimiser selector and is not used by this dedicated loop. Fixed final-update selection replaces intermediate validation. Recovery saves model, optimiser, scheduler, sampler/prefetch position and CPU/CUDA RNG state every 1,000 updates; resumption requires identical source/configuration/corpus bindings and a new output directory. Validation and closed-loop inference use highest float32 precision; training uses PyTorch `high` float32 matmul precision. No AMP, EMA or augmentation is introduced without separate evidence.

The cache implementation from isolated commit `53e99d5` is now integrated in primary source, with a 96 GiB NumPy-payload cap per control (Python/runtime overhead additional). One CPU prefetch thread stages pinned batches for each GPU. The prospective runner `scripts/run_cube_compact.py` launches oracle on CUDA 0 and direct exemplar on CUDA 1, each for 62,500 updates of 128. After both complete, it evaluates four disjoint shards per control with four Mesa threads per process, verifies all checkpoint/source/scene bindings and complete ID coverage, and writes the 80% gates. It launches neither learned-interface training nor Stage 2; review complete results first. Source changes while the queue runs cause subsequent launches to refuse.

Preflight: all 185 tests passed; real 64-episode, 50-update batch-128 diagnostics were finite on both H100s. Two real MuJoCo single-goal checks exercised zero-latent checkpoint inference and the new controller; both failed physically and remain recorded, not counted as a competence estimate. Full run namespace: `runs/cube-20261023/stage1-compact-cvae-v1/`. Detailed evidence and limitations: `logs/2026-10-23-compact-act-restart.md`.

### 23 October 2026 — separately named object selection on main

The user authorised a new selection dataset and all five stages, explicitly retaining robotics and requiring main rather than a separate branch. `experiments/object_selection/` owns the new data/model/runner without altering source-bound robotics package files. `configs/object_selection/v1.json` freezes the new budgets, seeds and controls; SPEC's dated amendment gives the prospective task and boundaries. `python -m experiments.object_selection.run generate` creates a fresh corpus; `campaign` runs the ID pilot, full exact-meta resource preflight, five-stage generators and complete nested final assessment, stopping on pilot failure. Every output directory is new. Existing robot evaluations continue independently. No new experiment result exists until measured; see `logs/2026-10-23-object-selection.md`.

### 23 October 2026 — user-authorised longer selection training

`experiments/object_selection/continue_training.py` adds an explicit continuation command with `--checkpoint`, `--dataset`, `--output` and optional `--config`/`--device`. `configs/object_selection/longer_v1.json` declares24,000 additional updates, seed1, fixed final evaluation, and fresh Adam because v1 lacks optimiser state. Verify every predecessor-bound source and the corpus before loading; create a new immutable output namespace. New training-only code-usage traces and durable optimiser/sampler/RNG payloads diagnose progress and preserve work. This adds a runner without changing the model or original campaign sources. Keep the five-stage campaign stopped until the revised competence evidence and remaining gates exist.

### 23 October 2026 — authorised identity-gradient comparison

`SelectionProducer` now accepts `estimator="identity"` for learned discrete messages; default `softmax` preserves prior semantics and parameter shapes. The producer factory reads the explicitly saved estimator configuration. `experiments.object_selection.estimator_comparison` runs a fresh paired seed/condition with training-only gradient audits and complete final-ID-validation outcomes; it never evaluates final test partitions. The existing continuation loop accepts an optional diagnostic callback, verified not to change updates. SPEC's dated amendment and `configs/object_selection/identity_ste_v1.json` define the prospective budget. No shared symbolic/manipulation model sources change. Prior source-bound continuations require their retained source snapshots after this version change; do not bypass predecessor hash guards.

### 24 October 2026 — scheduled selection pair

`continue_training.update_learning_rate` implements an opt-in, one-based linear-warmup/cosine schedule applied before Adam updates. Missing `lr_schedule` keeps constant rates. Recovery records schedule configuration, completed update, applied rate and next rate; progress/probe traces record the actual configured rate. `estimator_comparison` additionally reports setup and total main-function runtime. The new warmup config declares two seed0 runs,6,000 steps,600 warmup and final/peak ratio0.1. No standalone scheduler state or implicit continuation is assumed; exact schedule position accompanies the optimiser recovery. Tests cover boundaries, monotonicity, invalid specs, actual per-step rates and recovery. Use the existing estimator-comparison CLI with the new config. The unchanged CUDA repeatability limitation remains binding.

### 24 October 2026 — staged schedule/exploration development

Implement optional training-only Gumbel perturbations in `SelectionProducer`, with a dedicated RNG and zero-noise defaults. `train_more` applies the prospective cosine noise schedule, saves its state and RNG, and preserves deterministic diagnostics. `GradientProbe` temporarily evaluates the producer so it measures the deterministic deployment estimator without altering exploration draws. The new `scripts/run_selection_exploration.py` queues six fresh schedule runs across two GPUs, followed by three fresh sampling runs unless all three longer runs score100% ID. Audit complete trials, initialisations/order, source/config/corpus identities and recovery states. Configs and exact formula are in the dated SPEC amendment; no final tests or later scientific stages launch. No new outcome exists at registration.

### 24 October 2026 — authorised matched noise sweep

`SelectionProducer(score_normalisation="slot_layernorm")` applies fixed per-slot LayerNorm with epsilon1e-4, no affine parameters; defaults remain unchanged. The factory reads this saved option. Gaussian exploration uses standard deviation pi/sqrt(6), matching standard Gumbel variance, and the existing schedule/RNG recovery mechanism. `GradientProbe` hooks the transformed score boundary for the analytic softmax derivative and separately records raw-head gradient/norm, preventing hidden attenuation by normalisation. The frozen failure audit respects this configuration. `run_selection_exploration.py --noise-sweep` runs all three new noise configs for seeds0/1/2, verifies paired initialisations and complete outputs, and bounds transformed diagnostic scores. The prospective SPEC amendment fixes the design. This is not full NEO VQ and launches no final tests or later stages.


### 24 October 2026 — constant-rate normalisation ablation

Use the existing constant-rate training path with `normalised_constant_v1.json`; no model or optimiser algorithm changes. `run_selection_exploration.py --constant-lr-ablation` queues three seeds, mutually exclusive with `--noise-sweep`. Its recovery audit derives the expected final rate from the saved configuration instead of assuming1e-4, and checks all optimiser groups. No historical output changes. Compare against the completed normalised no-noise scheduled runs after verifying paired initialisations/order and common training-source identities. Prospective method/limits are in SPEC and `logs/2026-10-24-selection-normalised-constant.md`.


### 24 October 2026 — normalised-score scale sweep

`SelectionProducer(score_scale=1.0)` adds a fixed positive post-LayerNorm scale; non-unit scales require learned-softmax slot normalisation. `ScaledSlotLayerNorm` has no parameters and bypasses multiplication at1 to preserve historical default computation/state dictionaries. Model factory and frozen failure audit read the saved scale. `GradientProbe` sees the final scaled scores, reports the scale and softmax confidence/entropy, and keeps raw-head gradients. `run_selection_exploration.py --score-scale-sweep` queues all nine registered scale/seed conditions and enforces the scaled bound. Existing modes/defaults remain unchanged. Mathematical guard tests cover hard-winner/state equality, exact scale1 LayerNorm output, full raw-score surrogate derivatives including scaling and normalisation, probe consistency and invalid scales. Detailed method and limits are registered in SPEC and `logs/2026-10-24-selection-score-scale.md`.


## 24 October 2026 — selected resident recipe and Stage 2 status

The user selected score scale1 and requested the best observed learning schedule. Adopt `configs/object_selection/selected_resident_v1.json` for subsequent resident joint-training development: learned hard softmax STE, fixed slot LayerNorm epsilon $10^{-4}$, explicit score scale1, no noise, Adam/clip1/batch128,12,000 updates,600 linear warmup to $10^{-3}$ then cosine decay to $10^{-4}$. This is numerically the completed `noise_none_v1.json` recipe with explicit default scale and new descriptive labels. Do not change any old config or source-bound run. Its three-seed ID results1113/1120/1078 (mean98.54%, minimum96.25%) are the highest mean among the registered recent three-seed recipes, not proof of an optimal schedule. The constant-rate mean97.86% and scale sweep outcomes remain binding history. The choice uses development evidence only; no final test or new optimiser run is part of this adoption.

Stage audit: the original campaign and pilot still record `stopped_bad_result` at learned625/1120, correctly preserving that historical failure. The later development sweeps demonstrate resident competence/code dependence but do not run Stage2. No selection Stage2 consumer curves or exact-meta preflight artefact exists. Stage2 freezes the learned producer and trains wholly independent consumers, including fresh visual encoders, recording acquisition curves. The registered development assessment uses consumers2000/2001 through2,048 updates at checkpoints0/1/8/32/128/512/1024/2048; the five-generator/ten-consumer final comparison remains separate. The original continuous pilot and selection-specific exact-meta resource preflight remain pending. No replacement-consumer acquisition or OOD claim can be inferred from resident accuracy.

Runner gotcha: the tested schedule is implemented in `continue_training.train_more`, used by `experiments.object_selection.estimator_comparison`. The original five-stage `run.py` joint path uses `ordinary_training`, and `config_train` does not read `lr_schedule`; pointing that campaign at a schedule-bearing JSON would silently retain constant LR. Therefore the chosen resident config is explicitly for the tested development runner. Before a resumed campaign, wire and verify the intended stage-specific scheduling and remaining gates in a new protocol/run; do not merely relabel an old constant-rate run or assume resident scheduling has been validated for frozen-producer acquisition. Existing final partition boundaries remain intact.

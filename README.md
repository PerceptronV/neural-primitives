# language-regularisation

Repository: [`PerceptronV/language-regularisation`](https://github.com/PerceptronV/language-regularisation). The Python package is `language_regularisation`; the command is `language-regularisation`.

**Kind: experiment.** This project tests whether a learned interface can make independently initialised consumers learn useful behaviour faster. It implements the three programmes in Vincent's 22 October proposal: Seq-v1/DeepCoder NLI and NEO extensions, and visual-exemplar-conditioned YAM manipulation in MuJoCo. The full proposal is preserved at the start of [SPEC.md](SPEC.md), followed by a separately labelled implementation registration. [PLAN.md](PLAN.md) records implementation decisions and [logs/](logs/) preserves the work, including failures.

The executable data, model, training and evaluation paths are implemented. The current integrated suite passes 406 tests, and G0 implementation verification has passed. Diagnostic training runs and physical expert checks are separate from scientific results. No acquisition advantage, compositionality result or paper reproduction is claimed. [RESULTS.md](RESULTS.md) tracks those gates; the [completion review](docs/audits/2026-10-22-completion-review.md) records the adversarial findings and repairs.

## Install and verify

Python 3.12 is the tested interpreter; `uv.lock` pins the environment. Run these commands from this repository:

```bash
uv sync --python 3.12 --extra dev --extra sim
uv run pytest -q
uv run language-regularisation --help
```

The `sim` extra adds MuJoCo and Pillow. Symbolic data, training and tests use PyTorch; no TensorFlow/JAX runtime is required. The minimal ExeDec interpreter and sampler are vendored with their Apache-2.0 licence. YAM assets retain their MIT licence and source hashes. CUDA runs use the same Python modules with `device: cuda` in configuration; memory for full higher-order unrolls must be budgeted separately. No campaign starts during installation or tests.

## A complete symbolic diagnostic

```bash
uv run language-regularisation generate --domain sequence --split SHIFT-L --diagnostic-episodes 8 --output runs/smoke-data
uv run language-regularisation train --config configs/symbolic/smoke.yaml --data runs/smoke-data --output runs/smoke-joint
uv run language-regularisation acquire --config configs/symbolic/smoke_acquire.yaml --data runs/smoke-data --checkpoint runs/smoke-joint/checkpoint.pt --output runs/smoke-acquisition
uv run language-regularisation evaluate --checkpoint runs/smoke-joint/checkpoint.pt --data runs/smoke-data --partition val_id --search-steps 2 --output runs/smoke-search
uv run language-regularisation plot --acquisition runs/smoke-acquisition/acquisition.json --output runs/smoke-acquisition/curve.pdf
```

These tiny runs exercise the machinery. They are deliberately marked diagnostic and cannot become confirmatory checkpoints by changing an evaluation flag. Run directories are immutable: choose a new directory rather than overwriting an earlier attempt.

The primary regimes are `joint`, `reset` and `acquisition`; set `architecture: nli` or `neo` and `model.channel: discrete` or `continuous`. `train-direct` runs the raw-specification conditional baseline, `evaluate-direct` supports separately budgeted test-time training, and `train-original` runs labelled original-objective controls on the adapted architectures. [Symbolic models](docs/symbolic-models.md) and [baseline protocols](docs/symbolic-baselines.md) document their differences from the papers.

Use `configs/symbolic/seq_nli_joint.yaml`, `seq_nli_acquisition.yaml` and `acquire.yaml` for registered symbolic model/budget defaults. DeepCoder uses four encoder layers. Change the architecture/regime in a copied configuration, and record the resolved configuration with every run. `matrix --output runs/core-matrix.json` writes the full core allocation without launching it. Separate structural splits are never pooled.

Reset training keeps the producer and its optimiser state while replacing the complete query consumer. NEO warm-start reset and persistent-continuation branches both separate the query executor from the producer's reference. The default reset diagnostics save the initial interface, one snapshot every ten lifetimes, and the final eligible fixed-age interface; each gets two fresh development learners. `snapshot_interval`, `snapshot_learners` and `snapshot_training` configure this diagnostic budget. Probe traces contain resident performance, code usage/collisions, and raw/aligned changes. Acquisition diagnostics never select reset or task-only checkpoints.

Warm starts are explicit and require matching data manifests, evidence counts, model configuration and verified weights. Their source checkpoint, training record and compute are retained. Ordinary task training omits token-reuse, grounding and quantiser objectives. The optional NEO normalised-VQ source-objective control belongs to `train-original`; it is not silently substituted into the primary categorical acquisition condition.

E5 uses `objective: grouped_with_grounding` with an explicit nonzero `model.grounding_weight`; `length_penalty: 1` removes multiplicative length pressure. These are named auxiliary conditions, and primary `task_only` rejects a nonzero grounding weight. E6 uses `inheritance: reference_io_embeddings` in an acquisition config to copy and freeze only the NEO reference observation embedding and output readout. Transitions, code embeddings and optimiser are fresh. This partial-inheritance control is reported separately from complete replacement.

`intervene` and `intervene-manipulation` run paired controls for symbol renaming, finite whole-program recoding, constant/random/shuffled codes and slot edits. Their config contains explicit intervention declarations and seeds. Maps fit inner-training evidence only; finite recoders report uncovered codes instead of fitting on test evidence. The removed-goal control fixes both token values and masks. Use each command's `--help` for the domain-specific data/checkpoint arguments.

## Resource preflight

Exact higher-order acquisition is expensive even when training code works. The default symbolic configuration has four learners, 128 updates per learner and a 16-slot recurrent consumer. The runner accumulates each learner's exact averaged producer gradient separately and uses non-reentrant activation checkpointing by default. This preserves higher-order dependence; it does not establish that the registered default fits the intended hardware.

```bash
uv run language-regularisation preflight --config configs/symbolic/seq_nli_acquisition.yaml --data runs/full-seq-data --memory-mib 4096 --wall-seconds 120 --output runs/seq-resource-preflight
```

Preflight preserves the configured architecture, inner horizon, batch and learner count and measures one outer update in an isolated subprocess. It records censored memory/time limits and never silently shrinks a budget. Its monitor samples host process-tree RSS; accelerator memory requires separate device monitoring. A diagnostic width-128, 128-update attempt crossed a 4 GiB host limit within seconds. Full default campaigns are **not resource-validated**. Any smaller pilot must remain explicitly diagnostic or receive an ID-development protocol amendment before final evaluation.

## Full data and final evaluation

Omit `--diagnostic-episodes` to request the accepted counts in SPEC §9.6. The writer constructs final data first, then audits source identities, typed semantic probes and source/input overlaps before accepting training or validation episodes. Learner files contain observations only; `.metadata.jsonl` sidecars contain source programs and evaluator labels. Partition-specific seeds, dependency versions, generator hashes, accepted counts and rejections are in `manifest.json`.

```bash
uv run python scripts/fetch_references.py --output references
uv run language-regularisation generate --domain deepcoder --split LENGTH_GENERALIZATION --published-dir references/exedec/data/test_data/deepcoder --workers 8 --output runs/deepcoder-length
```

DeepCoder generation retains the actual upstream search and rejection procedure. It is expensive: even a single source search can take many minutes. Worker results are consumed in deterministic order. There is no faster substitute distribution hidden behind a smoke flag. [Data protocol and verification](docs/references/symbolic-data.md) records tested paths and limitations.

`acquire --final` evaluates untouched ID/OOD data with independent final consumer seeds. Primary evaluation requires the exact training dataset manifest. Consumer checkpoints are saved for later support-only search and replay. `evaluate --partition test_published --support-count 2` runs the released DeepCoder leave-one-out folds; each fold starts independent search state. Published tests remain byte-preserved. Observation exactness includes type, length and values.

The acquisition config accepts `consumer_overrides` for separately labelled architecture transfer and `sample_budgets: [128, 512, 2048, 8192]` for nested distinct-label budgets, each trained for ten passes by default. Final-test choices must be locked from ID development beforehand.

## MuJoCo YAM workflow

The environment uses the pinned YAM v1 arm and linear 4310 gripper, actual MuJoCo actuator/contact dynamics, four circumscribed diameters and the strict eight-category holdout. The learned policy receives a scene image, seven measured state coordinates and the exemplar's code. It receives neither object labels nor reference hidden features. The primary ACT variant is deterministic, with no action-derived CVAE latent or temporal ensembling.

```bash
uv run python -m language_regularisation.evaluation.manipulation calibrate --output runs/expert-calibration --trials 5 --seed 800000
uv run python -m language_regularisation.evaluation.manipulation clutter --output runs/expert-clutter --trials 1 --seed 910000
uv run python -m language_regularisation.evaluation.manipulation prepare --output runs/scenes.json --seed 10000000
uv run python -m language_regularisation.evaluation.manipulation collect --manifest runs/scenes.json --split train --output runs/demonstrations-train
uv run python -m language_regularisation.evaluation.manipulation collect --manifest runs/scenes.json --split val_id --output runs/demonstrations-validation
uv run language-regularisation train-manipulation --config configs/manipulation/joint.yaml --train-data runs/demonstrations-train --validation-data runs/demonstrations-validation --output runs/act-joint
uv run python -m language_regularisation.evaluation.manipulation evaluate --checkpoint runs/act-joint/checkpoint.pt --manifest runs/scenes.json --split test_ood --output runs/act-ood
```

Prepare declares all final scenes before collection. Family identities include paired goals and render variants, so frames from a trajectory cannot leak between partitions. Attempts and failures remain in the ledger. Training uses only successful demonstrations and reports the filtering rates. `acquire-manipulation` measures action-loss and closed-loop lift/retention at every acquisition checkpoint; it saves each independently trained consumer for replay. Its arguments are shown by `--help`.

Set `condition` to `learned_exemplar` (default), `direct_exemplar`, `privileged_oracle` or `frozen_vq`. The oracle is the only labelled path accepting category factors, and is reported as privileged. `pretrain-representation` learns the VQ control from inner-fit exemplar RGB reconstruction only; `representation_checkpoint` supplies it to `frozen_vq`. Its producer, codebook and decoder stay frozen during policy training. Frozen/oracle controls train consumers through ordinary task training and use the same fresh-consumer acquisition evaluator; they cannot receive a nonexistent producer meta-update. Representation-pretraining cost is retained.

Finite independent expert confirmations reached 80/80 separated grasps and 112/112 clutter grasps across the declared shape/size cells. A small planned collection, all four policy controls, a one-step exact ACT meta-update and closed-loop checkpoint evaluation have run. The one-update learned-policy check achieved 0/1 lift, so student competence remains unestablished. These are implementation and finite expert checks, with failed attempts preserved; they do not establish real-robot performance or an acquisition advantage.

The current Linux/H100 host passed the integrated 151-test suite and full-default ACT CUDA updates on both GPUs on 23 October 2026. `MUJOCO_GL=egl` renders real RGB through Mesa llvmpipe here; rendering is CPU-based even when policy training uses CUDA. A subsequent repair smoothly interpolates wrist orientation and checks grasp approach paths; all 384 development/independent grasps passed, restoring the finite expert gate. See [the repair and resumed Stage 1 log](logs/2026-10-23-grasp-feasibility.md).

On headless Linux, configure a working MuJoCo OpenGL backend such as EGL before rendering. macOS rendering requires access to its window server; physics-only tests do not. The CPU calibration settings and known failures are documented in [YAM references](docs/references/yam.md) and the experiment logs. The original ACT details and deliberate changes are in [the ACT audit](docs/references/act.md).

## Package organisation

| Directory | Responsibility |
|---|---|
| `common/` | Abstract producer/consumer boundary, hard Program contract, hashing and seed namespaces |
| `data/` | Exact semantics, episode sources, typed codecs, split audits and manipulation scene/trajectory records |
| `models/symbolic/` | Shared attention/executors, NLI pair pooling and NEO interleaving |
| `models/manipulation/` | Independent CNN producer and goal-conditioned ACT consumer, labelled controls |
| `environments/manipulation/` | Pinned YAM assets, MuJoCo physics, rendering and collision-aware expert |
| `training/` | Lazy record protocol, domain adapters, fresh acquisition, resets, functional higher-order updates |
| `experiments/` | Configuration, executable workflows, immutable run/checkpoint provenance |
| `evaluation/` | Exact output, support-only search/adaptation, physical collection and closed-loop evaluation |
| `analysis/` | Code interventions, fixed factor probes, nested uncertainty and learning curves |

Every figure uses `analysis.figures.save_figure`, producing titled and untitled vector PDFs plus the plotted CSV. Run data and checkpoints are ignored and belong on the cluster. The repository versions the method, source references, tests, configuration and compact research chronology. See [verification scope](docs/verification.md) before interpreting any diagnostic output.

The final built wheel has 118 members, including 100 Python modules, and all 114 packaged source/asset files were checked byte-for-byte against the settled tree: it contains the vendored ExeDec modules/licence and both YAM MJCF files, all nine mesh files and their licence. Isolated wheel imports covered every Python module, executed DeepCoder semantics and constructed the seven-actuator MuJoCo environment without source-tree assets.

For large planned collections, `python -m language_regularisation.evaluation.manipulation collect-parallel --manifest scenes.json --split train --output train-parallel --workers 8 --render-threads 4` uses bounded spawned workers. `--resume-from stopped-serial-directory` preserves and verifies every completed serial attempt, including failures, before collecting the remaining declared goals. Stop and verify the original process first. Parallel partial runs retain per-attempt sidecars and require reconciliation before any restart; do not pass them as serial prefixes. The full scene declaration and scientific method remain unchanged.

### Authorised cube Stage 1 continuation

For the current cluster campaign, `scripts/run_cube_stage1.py` queues the unchanged full-budget seed-0 ID-development controls and learned interface behind verified complete collections. It records a source snapshot, commands, PIDs, gates and terminal status under `runs/cube-20261023/stage1-seed0/`. Inspect existing processes and that directory before launching: a new namespace is mandatory and failed runs are never silently resumed. The current live collector PIDs are recorded in the continuation log; the following command validates the plan without launching work:

```bash
uv run python scripts/run_cube_stage1.py --root runs/cube-20261023   --train-pid TRAIN_PID --validation-pid VALIDATION_PID --validate-only
```

Omitting `--validate-only` explicitly queues training and complete ID rollouts. It stops on collection/control/student failures and never launches Stage 2 or final tests. See [the continuation log](logs/2026-10-23-stage1-continuation.md) for the authorised run, full budgets and resource evidence.

### Compact ACT development restart

The separately labelled compact CVAE recipe uses scheduled AdamW and a fixed final checkpoint, followed by validation. Its prospective architecture/budget and training-only latent are declared in the 23 October SPEC amendment. Existing `act` recipes retain their old defaults.

```bash
uv run language-regularisation train-manipulation-competence \
  --config configs/manipulation/compact_competence.yaml \
  --train-data runs/cube-20261023/stage1-train-parallel \
  --validation-data runs/cube-20261023/stage1-val-id-parallel \
  --output runs/NEW-competence-run
```

The dedicated command uses AdamW irrespective of the shared acquisition `optimiser` setting. It emits `progress.json`, `training-state.pt` (model, optimiser, scheduler, order and RNG), `latest.pt` and a final `checkpoint.pt`. For recovery, add `resume_from: /absolute/path/to/training-state.pt` to an otherwise identical config and use a new output directory. Source and corpus bindings must match. Completed training states cannot restart another budget under the guise of recovery.

The authorised two-control runner is `python scripts/run_cube_compact.py --root runs/cube-20261023 --output runs/NEW-compact-controls`; it reserves two GPUs, trains each control once, then evaluates all 721 ID goals with four physical workers per control. It freezes source/configuration, preserves failures and stops before learned-interface training or Stage 2. Do not duplicate an already live run. Individual physical evaluation accepts `--shard-index I --shard-count N`; a shard is incomplete evidence until the full declared partition is merged and verified.

For an interrupted two-control compact run with intact incomplete recovery states, use `python scripts/run_cube_compact.py --root runs/cube-20261023 --resume-from runs/STOPPED-compact-controls --output runs/NEW-recovery-output`. This restores the original total update budget and queues the same full ID assessment after both finish. Preserve the stopped directory and any work lost after the last atomic recovery checkpoint. Both old workers must be stopped before recovery; verify live command identities first.

### Separate object-selection experiment

This is an additional visual matching task on main; it does not overwrite robotics.
The independent exemplar specifies a colour/size/shape, and the consumer selects
among four independently rendered object candidates. See the dated SPEC amendment
and `configs/object_selection/v1.json` for all five stages and replication budgets.
Run explicitly from the repository root, using a fresh output directory each time:

```bash
MUJOCO_GL=egl LP_NUM_THREADS=2 OMP_NUM_THREADS=1 uv run python -m experiments.object_selection.run generate --output runs/object-selection-20261023-v1/dataset --workers 8
MUJOCO_GL=egl OMP_NUM_THREADS=1 uv run python -m experiments.object_selection.run campaign --dataset runs/object-selection-20261023-v1/dataset --output runs/object-selection-20261023-v1/campaign
```

The campaign checks an ID-only pilot before the five-generator/ten-consumer
comparison and records every stage in `status.json`. A failed pilot stops the
queue. Selection accuracy is not physical grasp competence. Frozen run sources
must not change while this queue executes; all old robotics records remain intact.

For the separately registered longer learned-interface development run:

```bash
uv run python -m experiments.object_selection.continue_training --checkpoint runs/object-selection-20261023-v1/campaign/pilot/learned/checkpoint.pt --dataset runs/object-selection-20261023-v1/dataset --output runs/object-selection-20261023-longer-v1
```

This adds24,000 updates to the6,000-update weights with newly initialised Adam
(the predecessor lacks optimiser state), preserving the old run. It saves full
optimiser/sampler/RNG payloads every1,000 updates and evaluates ID only at the end.


### Selected object-selection resident recipe (24 October 2026)

`configs/object_selection/selected_resident_v1.json` adopts score scale1, fixed slot
LayerNorm, no noise and600-step warmup/cosine decay over12,000 updates. Its source
recipe achieved98.54% mean ID development accuracy across three seeds. Use the
tested development runner with a new output directory:

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m experiments.object_selection.estimator_comparison --dataset runs/object-selection-20261023-v1/dataset --output runs/selection-selected-resident-new-seed0 --config configs/object_selection/selected_resident_v1.json --estimator softmax --seed 0 --device cuda:0
```

This is a resident training recipe, not a completed Stage2 acquisition comparison.
The original `campaign` joint-training path does not read `lr_schedule`; do not
pass this config to it expecting the tested schedule. Campaign integration and
remaining gates must be verified before restarting that separate comparison.
See `logs/2026-10-24-selection-recipe-adoption.md`.

### Full-choice object selection (separate development experiment)

The original four-way corpus remains unchanged. The full-choice variant presents
all 56 ID categories on each board (64 candidates for the eight held-out OOD target
categories). Each fixed board is paired with every available target goal view:
perfect ID selection requires distinct category code supports and at least 56 codes.

```bash
PYTHONPATH=. uv run python -m experiments.object_selection.full_choice \
  --source-dataset runs/object-selection-20261023-v1/dataset \
  --output runs/object-selection-20261024-full-choice-v1/dataset
```

The destination must be new; the recorded dataset at this path is already complete.
The command verifies and copies the real rendered image bank and records its origin.
It does not train or evaluate a model. The selected numerical training recipe is
prepared under `configs/object_selection/full_choice_resident_v1.json`; benchmark
resources before training with 56 candidates. Use the schedule-aware development
runner, not the original campaign path that ignores `lr_schedule`. Full protocol,
canonical sample counts and limitations are in
[the full-choice log](logs/2026-10-24-selection-full-choice.md).

### Configurable pair-cover selection (current dataset design)

This supersedes the full-choice task for future development and preserves both old
corpora. Each example has `--candidate-count` objects, including one correct object.
The default is7; any integer from2 to56 is supported by the present category pool.
Greedy blocks cover every pair, and each fixed board is paired with every included
target's goal views, ruling out cross-class code aliases in a perfect ID solution.

```bash
PYTHONPATH=. uv run python -m experiments.object_selection.pair_cover \
  --source-dataset runs/object-selection-20261023-v1/dataset \
  --output runs/object-selection-20261024-pair-cover-k7-v1/dataset \
  --candidate-count 7
```

Always use a fresh destination. Optional `--sample-budgets FIT OUTER VAL_ID TEST_ID
TEST_OOD` sets upper limits, checked against the complete greedy cover and every
required goal view before writing. Insufficient limits fail with required counts;
extra budget is not filled with padding. With no limits, budgets equal planned
counts. `--min-fit-labels` defaults to8192 distinct labelled candidate sets; repeated
goal views do not increase that count. This generates data only. See the
[pair-cover protocol](logs/2026-10-24-selection-pair-cover.md).


### Simplified 27-category selection corpus (29 October 2026)

The current simplified setup uses sphere/tetrahedron/cube × red/green/blue ×
small/medium/large (35/50/65 mm). The four OOD combinations are blue large cube,
blue large tetrahedron, green large cube and blue medium cube. The remaining 23
combinations are ID; held-out combinations never appear as training or ID-validation
candidates. Seven-candidate balanced pair covers retain every relevant competing pair.
Historical 64-category datasets remain separate.

```bash
MUJOCO_GL=egl LP_NUM_THREADS=2 OMP_NUM_THREADS=1 PYTHONPATH=. uv run python -m experiments.object_selection.grid3 \
  --config configs/object_selection/grid3_data_v1.json \
  --output runs/object-selection-20261029-grid3-v1/dataset --workers 8
```

The output directory must be new. Generation retains source snapshots, render
identities and checksums; it does not launch training. Dense category labels use the
manifest's ontology, so historical four-level atlas scripts need adaptation before
analysing this corpus. See [the protocol log](logs/2026-10-29-selection-grid3.md).


## Minimal self-play experiment

[experiments/self_play](experiments/self_play/README.md) reuses the existing continuous causal Transformer for a program generator and byte learner. A small executor interface initially supplies modified Brainfuck and permits alternative program semantics. It implements the paper's alignment reward, replay/mutation and generator objectives, with explicit untuned development settings.

```bash
PYTHONPATH=. uv run python -m experiments.self_play --config configs/self_play/minimal.json --output runs/self-play-NEW --device cuda:0
```

This starts only the explicitly requested development run. The README documents loss equations, protocol choices and resource limits; no transfer or ICL result is established.

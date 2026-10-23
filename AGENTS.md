# AGENTS.md: language-regularisation

## Orientation

The repository and vault directory are `language-regularisation`; Python imports remain `language_regularisation`.

This is an experiment testing whether optimising a learned interface improves acquisition by independently initialised consumers. The data/model/training/evaluation procedures are implemented and G0 implementation verification passed; the current suite has 189 passing integrated tests after compact training, collection/stage-gate and recovery guards. No scientific acquisition result exists. Read SPEC.md, PLAN.md, RESULTS.md, docs/verification.md and recent logs before working. SPEC preserves the complete 22 October proposal and a pre-implementation addendum; change choices in PLAN and append dated amendments before confirmatory data.

## Research chronology (binding)

Maintain version-controlled `logs/` entries for ideas, changes, failures, outcomes and next steps, including untried ideas and incomplete work. Record motivation, expectation, observed effect and code/config references. Append corrections rather than rewriting history. Commit logs with changes. Run data belongs on the cluster, with local ignored diagnostic runs only.

## Code map

- common: producer/consumer interfaces, seeds and provenance.
- data: typed symbolic episodes, exact Seq-v1/DeepCoder semantics, final-first manifests and separated evaluator sidecars; manipulation categories, scenes and trajectories.
- models: independent producers/consumers, NLI, NEO and goal-conditioned ACT; labelled direct, privileged-oracle and frozen unsupervised-VQ controls.
- environments/manipulation: pinned YAM/linear-gripper assets, MuJoCo dynamics, rendering and collision-aware physical expert.
- training: lazy/materialised record API, domain adapters, fresh acquisition, joint/reset snapshots, exact functional meta-updates and inherited-cost accounting.
- experiments: CLI/configuration, immutable runs, source/scene bindings, representation pretraining and bounded resource preflight.
- evaluation: typed task execution, support-only code search/parameter adaptation, competence checks, physical collection/replay and closed-loop rollouts; bounded parallel collection can reuse a checksum-verified stopped serial prefix without dropping failures.
- analysis: finite code interventions, development-fitted factor probes, hierarchical uncertainty and PDF/CSV figures.

## Invariants and guards

SPEC I1–I12 are binding. Deliberate-break tests live under tests/guards; domain and learning checks also live under tests/data, tests/models, tests/manipulation and tests/training. The shared API is docs/interfaces.md. G0 passed the final integrated suite recorded in docs/verification.md; passed smokes never establish G1. Do not remove failing/censored cases to improve an aggregate.

## Running things

Use `uv sync --python 3.12 --extra dev --extra sim` to install and `uv run pytest -q` to verify. CLI entry is `language-regularisation`; README records data, training, acquisition, original/direct controls, representation pretraining and preflight commands. `python -m language_regularisation.evaluation.manipulation` provides scene preparation, expert calibration, collection, replay and resident evaluation. Never launch a full campaign as an installation/test side effect.

## Gotchas

The NLI implementation is paper-based unless official source is verified. NEO reference includes its executor/codebook/decoder and must freeze completely. Historical default ACT has no CVAE or temporal ensemble; the separately labelled compact development recipe below enables both; scene and exemplar CNNs share architecture only. Simulation must use MuJoCo, not the older PyBullet environment. Never supply evaluator labels/source programs to models.

E5 grounding/length ablations and E6 partial observation-embedding inheritance are explicit controls. `intervene` and `intervene-manipulation` run development-fitted code controls with recorded coverage. Complete consumer replacement remains primary. The primary NEO categorical implementation permits reference-state gradients; its optional normalised-VQ source-objective control is restricted to `train-original`. NEO warm-start reset and persistent continuations separate reference/query parameters identically. Fresh acquisition always constructs a new consumer and optimiser. Snapshot acquisition is diagnostic only; ordinary/reset selection remains resident ID performance at a fixed consumer age.

Full symbolic acquisition retains exact higher-order dependencies. Per-learner gradient accumulation and activation checkpointing reduce simultaneous storage, but a 128-step width-128 diagnostic crossed a 4 GiB host-memory preflight cap. Full symbolic defaults are not resource-validated. Preserve censored preflights; never silently shrink the inner horizon or detach higher-order terms. The resource monitor measures host RSS, not accelerator memory.

DeepCoder uses the pinned ExeDec sampler, including whole-search-batch rejection and exact 25% isolated-Scanl1 enrichment. A small accepted budget can still require a long source search. Do not replace this distribution to speed up tests. Published records stay unchanged; their folds are independent. Distinct sample budgets count canonical task/input labels, not repeated episode specifications. Loader identities, partition labels, source hashes and warm-start costs are checked explicitly.

MuJoCo 3.3.7 and the frozen physical settings are pinned. The expert passed finite 80/80 separated and 112/112 clutter confirmations; student competence remains unestablished. Training loads checksum-verified successful attempts only, retaining failed attempts in the ledger. Complete scene families stay together and normalisation uses inner-fit demonstrations. Rendering requires a functioning platform graphics backend; do not substitute a fake renderer.

On 23 October 2026 the Linux H100 host passed all 151 tests and a full-default ACT forward/backward/Adam update on each of two GPUs. Use `MUJOCO_GL=egl` here: real RGB rendering works through Mesa llvmpipe (software OpenGL); NVIDIA EGL libraries are absent and DRM device permissions produce warnings. CUDA training works independently. This verifies execution, not full-budget meta-training capacity. The original Stage 1 recheck scored 80/80 separated and 111/112 clutter; the retained failure at seed 922200 exposed an abrupt first-waypoint wrist rotation. The user authorised the repair. Revision v4 interpolates measured wrist orientation and checks candidate approach/descent paths with commanded jaw openings, retaining rejected candidates. It passed 80/80 separated and 112/112 clutter on both the original and independent new seeds (384/384 total); the finite expert gate is restored. Tests cover the failed scene, live-state immutability, candidate rejection and collision enforcement. Full Stage 1 train/validation collection was launched under `runs/cube-20261023/` (execution handles and outputs are in the repair log); verify live jobs and their terminal manifests before restarting or training; no student competence or acquisition finding exists. See `logs/2026-10-23-grasp-feasibility.md`.

The v4 path precheck covers static approach/descent IK, not the dynamically realised lift. A passed static precheck also does not guarantee collision-free dynamic descent: retained 45 mm sphere attempts at seeds 10000937 and 10000968 failed the collision guard during descent. Full collection retained a lift-phase IK failure at seed 10000107 (blue 35 mm octahedron, step 127 after correct selection). Diagnose it without changing a running collection's frozen method or treating the 384/384 finite checks as universal scene feasibility.

`python -m language_regularisation.evaluation.manipulation collect-parallel` adds bounded spawned workers and `--render-threads` for Mesa. `--resume-from` accepts a stopped serial collection only, verifies every complete attempt (including failures), scene/source identities and episode bytes, and copies the original source snapshot. Parallel per-attempt sidecars preserve out-of-order completed outcomes; do not resume a parallel partial run as a serial prefix without reconciliation. This scheduler changes no expert/scene/model semantics. Serial/two-worker collection produced identical attempt ledgers, arrays and NPZ checksums. Training collection completed using eight workers with four Mesa threads each in `stage1-train-parallel`. The two-worker `stage1-val-id-parallel` collection has completed and its collector exited normally. Serial prefixes of 433/432 attempts were inherited, including both completed training failures. The serial processes were deliberately stopped and their in-flight attempts recorded as censored. Inspect the continuation log and current processes before any restart.

A full-default manipulation acquisition resource diagnostic completed on H100: four independent learners, eight exact differentiable Adam updates each, horizon 20 and four-layer width-256 ACT, with 32 outer query records and checkpoints 1/4/8. One outer update used 12,009 MiB peak CUDA allocation and 2,134 MiB sampled process-tree host RSS, completing in 91 seconds including startup. It used a verified stopped collection prefix, saved no usable policy and establishes resource feasibility only. Symbolic resource limits above remain unresolved.

`scripts/run_cube_stage1.py` explicitly queues the full-budget seed-0 ID-development run behind complete checksum-verified collections. It checks at least 90% expert success in every shape-size cell in each collection, runs full 10,000-update oracle/direct controls, checks their complete ID rollouts at 80%, then trains the learned V=4,L=3 interface and evaluates resident identity/no-code conditions. The learned gate requires 80% success and a ten-point code gap. Missing/duplicate trial identities, dead collectors, changed queued source and failed commands stop progression. No Stage 2 or final test is launched by this runner; inspect its durable `stage1-seed0/status.json` and logs before continuing. Initial seed 0 is development, not the five-generator/ten-consumer confirmatory comparison. New failures remain in collection ledgers, including seed 10000459 (65 mm tetrahedron, all candidate grasp IK poses rejected); do not infer universal scene feasibility from finite expert confirmations.

Exploratory radial-tilt diagnostics succeeded on the four investigated v4 training failures at both 5° and 10° in the tested direction, while straight-down controls reproduced the failures. These are failure-selected development cases only. The candidate exists under ignored `runs/cube-20261023/tilt-diagnosis/`; it is not the production expert, has no independent confirmation/RGB replay, and must not be mixed into the frozen v4 corpus. See the continuation log for angle convention and retained negative outcomes.

The complete Stage 1 ID-validation expert collection passed loader/checksum verification: 720/721 successes across 560 scene families, with all 16 shape-size strata above 90% (lowest 55/56, 35 mm cube). The failed seed 11000418 and its trajectory remain retained. Evidence is `runs/cube-20261023/stage1-validation-verification.json`. Training collection subsequently completed at 6,928/6,944 successes across 5,600 families, retaining all 16 failures. The Stage 1 runner independently verified both complete corpora and all 16 shape-size cells passed in each; the lowest training cell was 498/501 for 35 mm octahedra. Evidence is `runs/cube-20261023/stage1-training-verification.json` and `stage1-seed0/expert-gates.json`. Both collectors exited with code 0: training PID 3878445/session 59513 and validation PID 3878509/session 37359; neither should be restarted. Runner PID 3894486 launched the full-budget seed-0 oracle/direct control jobs as PIDs 23994/23995. Revalidate those processes and the runner status before acting; launched jobs do not establish completed optimiser updates, student competence or a Stage 1 pass.

On 23 October 2026, both seed-0 control jobs completed all 10,000 updates and saved checkpoints. The runner reaped both training jobs successfully and launched concurrent full 721-goal ID evaluations (oracle PID 340628, direct-exemplar PID 340629). Selected updates are 10,000 and 6,528 respectively; selected action-L1 values are 0.029323 and 0.039497. These cloning metrics do not establish physical competence. Those evaluations subsequently completed and failed, as recorded below; retain all failures before progression. Evidence: `runs/cube-20261023/stage1-control-training-verification.json`. All 103 bound source/configuration files still match; no scientific source changed.

An instrumented repeat of the first ID trial reproduced both control failures, with exact initial RGB/state agreement against the successful expert demonstration and exact primary outcome fields against the running evaluation. Both policies issue commands and move the robot; this single-case diagnostic does not establish the cause of failure or a final competence rate. Evidence: `runs/cube-20261023/control-diagnosis/`; no source-bound policy or evaluator was changed.

A sibling-repository comparison found a checkpoint-selection caveat: `ManipulationAdapter.metrics` supplies only demonstration `action_l1`, and `ordinary_training` selects by its negative even though metadata says “resident ID task performance”. Physical rollout success is checked only afterwards by the Stage 1 gate; do not describe these checkpoints as selected by physical success. The current 10,000-by-32 budget samples 320,000 starts from 1,385,600 successful training frames (about 0.231 passes). Undertraining and execution cadence are hypotheses, not established failure causes. See `logs/2026-10-23-policy-surprise-comparison.md` for verified sibling evidence and proposed, unlaunched matched diagnostics. At that comparison, no temporal ensemble, CVAE, extra state input or new optimisation recipe had been adopted; the subsequent dated compact amendment below supersedes that status.

CPU collection is dominated by real Mesa/llvmpipe rendering on this host. An isolated 24-goal diagnostic measured 21% higher throughput with twelve workers/four renderer threads than eight/four; one renderer thread was slower. The completed production collection used eight/four. The expert currently renders each recorded state twice: `run` observes before each command and discards the observation returned by `step`. An isolated observation-reuse candidate saved about 44% collection time across four development cases with exact saved episode bytes/outcomes; it is not deployed. Evidence and limitations are in `runs/cube-20261023/cpu-parallel-benchmark/` and the continuation log. Do not silently apply these candidates to frozen workers or the source-bound queue; changing worker count requires controlled partial-parallel migration, and changing expert source requires a new verified source binding. MuJoCo Warp currently lacks the `noslip` solver used by this pinned configuration, so a GPU backend is not a drop-in substitute.

The user authorised continued training on 23 October after the sibling comparison. An isolated `training-speed` branch/worktree at `/home/ubuntu/vincent-in-georgia/language-regularisation-training-speed`, commit `53e99d5`, implements an optional bounded episode cache and atomic progress reporting; all 171 tests pass there. At that launch, primary code and its 103 queued hashes remained unchanged; after that queue terminated, the compact restart below integrated the cache into primary source. Real-data batches match exactly, with preparation falling from 0.7794 s to 0.01034 s after warming a 64-episode cache; this is not an end-to-end runtime promise. Separate control warm starts launched in `runs/cube-20261023/stage1-continuation-cache-v1/` as oracle PID 383251/CUDA 0 and direct PID 383252/CUDA 1. Each requests 10,000 additional updates with new seed 1, unchanged batch/LR/selection settings and a 96 GiB payload cache. Both reported finite losses but were subsequently stopped by the user before completion, as recorded below. Old checkpoints omit optimiser state, so Adam is newly initialised and inherited costs are recorded. These jobs are now stopped; do not edit their isolated source or relaunch them. Original evaluations subsequently completed below the 80% gate; their complete outcomes are retained below. No Stage 2 or new physical-competence claim follows. See `logs/2026-10-23-training-throughput.md`.

The original seed-0 physical control evaluations are complete and failed the 80% gate: oracle 7/721 successes (0.97%), direct-exemplar 0/721. Oracle recorded 26 wrong-object pickups and four grasp failures after correct selection; direct recorded four wrong-object pickups and zero correct-selection grasp failures. Every declared ID record appears exactly once and both evaluated checkpoint hashes match the saved training checkpoints. The original runner stopped at `task_controls`; no learned-interface training or Stage 2 was launched by it. Source evidence is `runs/cube-20261023/stage1-seed0/{control-gates.json,status.json}` and both `*-id/summary.json` files. Those cached warm starts were subsequently stopped at the user's request, with last progress 7,500/10,000 and no completed continuation checkpoint; their physical competence is not measured.

Use British English, LaTeX maths in documentation, full-path vault links where relevant. Record seeds and uncertainty; never drop censored or failed runs. Route figures through analysis.figures.save_figure with two PDFs and data CSV.


## Compact development restart — 23 October 2026

At the user's explicit request, both cached continuation jobs were stopped (last reported 7,500 updates; no completed new checkpoint). The original oracle 7/721 and direct 0/721 failures remain binding history. The separately labelled `compact_cvae` architecture and `train-manipulation-competence` command now implement a goal-conditioned compact CVAE-ACT, scheduled AdamW, end-only validation and exact recoverable optimiser/sampler/RNG state. Existing `act` defaults remain deterministic. `configs/manipulation/compact_competence.yaml` declares width 128, 2 layers, 4 heads, horizon 8, zero dropout, latent 16/KL 10; batch 128×62,500 updates, LR 3e-4, warmup 1,000, cosine final 0.1, weight decay 1e-4, clip 1. This dedicated runner always uses AdamW; the shared `TrainConfig.optimiser` selector remains for ordinary/acquisition training.

Only the training posterior sees masked actions; inference always uses zero latent. No evaluator labels enter learned/direct models. The posterior is a declared potential goal shortcut, so the learned/no-code physical gate remains necessary. Scene/exemplar CNN weights remain independent. The controller replans every command and averages same-endpoint predictions with decay 0.1; history resets each episode. Rollout observation reuse removes duplicate renders without fake images. MuJoCo/scenes/observations and physical thresholds are unchanged.

The bounded 96 GiB episode cache is now integrated into main source, with CPU prefetch/pinned transfers. Recovery files bind all source/configuration/corpus identities and include the next prefetched indices; resume into a new output directory with only `resume_from` added. Attention checkpoint recomputation must locally select math attention and disable MHA fast paths: leaving those contexts only around the outer objective caused a recomputation metadata failure. Do not remove this local scope or detach higher-order gradients.

All 185 tests passed, including `test_compact_recipe.py`, `test_competence_recipe.py`, `test_compact_runner.py` and cache guards. Real 50-update batch 128 checks ran on both H100s; two real MuJoCo rollout smokes failed physically and are retained as diagnostics. The new source-bound namespace is `runs/cube-20261023/stage1-compact-cvae-v1/`. Committed source `25465e8` launched supervisor PID 512437 and oracle/direct PIDs 512668/512675 on CUDA 0/1; initial audit found both alive in corpus verification/loading, with no optimiser progress yet. Check its request/status/progress and revalidate process identities before acting. `scripts/run_cube_compact.py` trains the two controls, then assesses all 721 ID goals using four shards/control and four Mesa threads/worker; strict merging rejects missing/duplicate/foreign records or different checkpoint/source provenance. It stops before learned-interface training/Stage 2, even if controls pass. Do not change bound source while this queue runs. No new physical competence or acquisition result exists. SPEC/PLAN contain the prospective amendment; `logs/2026-10-23-compact-act-restart.md` records evidence, failures and remaining work.

## Compact interruption recovery — 23 October 2026

At 19:53 UTC the compact supervisor and both workers were absent without terminal records; the cause is unknown. Intact full training states retain oracle 52,000 and direct 49,000 updates. The last direct progress reported 49,100: its additional 100 updates and any unknown in-flight work are censored in `stage1-compact-cvae-v1/interruption-observation.json`. No new physical evaluation exists. The user allowed deletion/restart if easier; recover intact state to avoid discarding completed work.

`scripts/run_cube_compact.py --resume-from STOPPED_RUN --output NEW_RUN` restores the original total budget and queues the same full assessment. Verify old workers are absent first. The supervisor rejects incompatible source/configuration/scene bindings or completed states; package sources must stay identical. Recovery namespace is `runs/cube-20261023/stage1-compact-cvae-v1-recovery1/`. Supervisor PID 591006 launched oracle/direct PIDs 591247/591249 from commit `07792f0`; initial identities were verified alive in corpus verification/loading. Inspect its request/status/progress and revalidate processes before acting. All 189 tests passed after four new recovery guards. Original run evidence and censored costs remain retained; resumption does not establish student competence.

Compact intervention gotcha: `intervene-manipulation` retains a legacy five-step default; compact temporal aggregation requires an explicit `execution_steps: 1` in its config. The current `evaluate` command already reads checkpoint execution settings. Unlaunched learned V=4,L=3 and identity/no-code configs are prepared in `runs/cube-20261023/compact-next-stage-preparation/`; both complete control gates must pass before using them. This is remaining Stage 1 work, not Stage 2. At 20:20 UTC the oracle had completed 62,500 updates and end-only demonstration validation (action L1 0.0058473224), with verified final checkpoint hashes and exit code 0. Direct exemplar remained live at 60,800. No new physical result exists; inspect current status before acting.

## Compact full-budget completion and physical evaluation — 23 October 2026

Both recovered controls completed 62,500 updates and one final demonstration validation with exit code 0. Final action L1 is 0.0058473224 oracle and 0.0057447167 direct; final checkpoint hashes/configurations and package sources were independently verified. Supervisor PID 591006 launched oracle physical PIDs 618822/618832/618834/618835 and direct PIDs 618836/618837/618838/618839. Their four shards per control assign all 721 IDs once. Check current process identities and terminal summaries before acting. At the early 20:27 observation both were 0/16 successful rollouts: concerning, incomplete evidence, with full assessment still running. No new competence claim or stage advancement follows. Retain all outcomes and report a failed gate before later stages; the original failures and censored recovery work remain preserved. Evidence: `stage1-compact-cvae-v1-recovery1/control-training-and-evaluation-launch-verification.json` and the compact restart log.

An isolated compact diagnostic on the first failed ID scene reproduced both physical outcomes with exact initial RGB/state agreement. Both controllers move through approach/descent/close/lift at the wrong horizontal location and stay at least 6.8 cm from the target in XY, despite low error on recorded expert states. Swapping between the scene's two goal categories changes predictions, so do not claim complete goal invariance. This is one failure-selected case, not a general causal conclusion or competence estimate. Artifact/script/checkpoint/source hashes are retained in `runs/cube-20261023/compact-control-diagnosis/audit.json`; the running evaluator is unchanged. The 20:32 prefix (oracle 1/85, direct 0/84) remains incomplete; finish and retain all physical outcomes before stage progression.

ViT proposal (23 October): the user requested considering a ViT backbone. Recommended as an unlaunched scene-encoder control: pretrained DINOv2 ViT-S/14 with spatial tokens, optionally compared with a pretrained CNN to separate architecture from pretraining. Current ACT already has a Transformer decoder. No backbone/dependency/training change has been made. Pretrained consumer vision would change the primary independent complete-consumer initialisation rule; declare and match such inheritance before later acquisition experiments rather than silently copying weights. See the compact restart log for primary-source evidence and limitations.

## Keeping this file true (binding; do not delete this section)

**This file must describe the repository as it actually is.** It is a contract,
not a description written once. Treat it as 100% source of truth: if AGENTS.md
and the repository disagree, the file is wrong and fixing it is the immediate
task, not a chore for later.

**Update it in the same commit as the change it describes**, never as a
follow-up. A separate "update the docs" commit is a commit that does not happen.

**Update it whenever any of these change**, and add anything else you judge a
future agent would need:

- a module is added, removed, or changes responsibility;
- an invariant is added, or a guard test is added, moved, or weakened;
- a command changes, or the environment gains a requirement;
- you discover a gotcha, a load-bearing constant, or a quirk that cost you time;
- the line's status changes, or a phase gate passes or fails;
- a decision is taken that a future session might otherwise reverse by accident.

**Add what you judge important, not only what is listed above.** The list is a
floor. If you learned something while working here that you would have wanted to
know at the start, it belongs in this file, in your own words, now.

**This instruction is recursive and survives edits.** Whatever else changes,
this section stays, and it applies to itself: if the way this repository should
be worked on changes, update these rules too. An AGENTS.md that has drifted is
worse than none, because it is trusted.

`CLAUDE.md` is a symlink to this file, so both names reach the same contract.
Edit `AGENTS.md`; never replace the symlink with a second copy, because two
copies drift and neither is then the source of truth.


## Changelog

- 2026-10-22: created before model implementation; three domain modules delegated with shared API.
- 2026-10-22: updated to the implemented pipelines, adversarial boundary repairs, exact meta-training resource constraints, finite expert outcomes and package verification. Scientific gates remain separate from implementation checks.
- 2026-10-22: renamed the GitHub repository and vault directory to `language-regularisation`, retaining the Python package name `language_regularisation`.
- 2026-10-23: verified Linux/H100 installation, integrated tests, CUDA updates and real EGL rendering; current Stage 1 clutter recheck found a physical-expert failure and later stages are on hold.

- 2026-10-23: user authorised grasp-feasibility repair; v4 checks candidate approach paths and interpolates wrist orientation, preserving scene sampling and physical success checks.

- 2026-10-23: frozen v4 restored the finite expert gate with 384/384 development/independent grasps; full Stage 1 scenes declared for resumed collection.

- 2026-10-23: added bounded parallel collection and strict serial-prefix inheritance; 161 tests and exact physical serial/parallel equivalence passed before campaign migration.

- 2026-10-23: full-budget manipulation meta-gradient resource diagnostic passed; Stage 1 continuation has explicit full-corpus and resident-policy gates, with 167 integrated tests passing.

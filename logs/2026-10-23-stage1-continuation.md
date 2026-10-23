# 23 October 2026: continuing the complete cube series

## Live-state audit and intended work

The user requested proceeding and reactivated the complete stages 1–4 goal. The preceding turn made progress by identifying current collection status and an additional failure; it did not establish Stage 1 competence. At continuation, both original collectors were confirmed live at approximately 90 minutes: train PID 3794727, validation PID 3794652. Each had 384 recorded attempts; training had 382 successes and validation 384. No terminal collection manifest or policy checkpoint exists. Both H100s are idle while CPU rendering collects data.

At approximately four goals per minute, the remaining 6,944-goal training collection would take roughly another day. Investigate bounded process parallelism and renderer threading rather than reduce the declared corpus or model budget. Any migration must preserve every completed successful and failed attempt, their checksums, original source snapshot and costs; in-flight work must be recorded as censored. Reuse the identical global scene declaration. Verify a parallel scheduler against serial physical/state/RGB results before stopping a known-live collector for performance reasons. Do not restart because of observation timeouts.

## Lift failure diagnosis

The two retained training failures at seeds 10000107 (blue 35 mm octahedron) and 10000283 (yellow 35 mm cube) reproduce without rendering, at steps 127 and 128 after correct selection. Both involve far-corner targets and the third arm joint reaching its upper limit of approximately pi during the vertical lift. This is a reach-envelope failure, not the first-waypoint orientation bug. Full diagnostics are in `runs/cube-20261023/lift-diagnosis/`. The frozen expert and live scientific collections remain unchanged. A later inward or tilted lift is an untried option; do not mix repaired demonstrations into the existing fixed-method collection or drop its failures. Evaluate full per-cell rates before a scientific gate decision.

A single-thread Mesa replay preserved exact states/pixels and physical success but took 36.09 seconds, so one renderer thread alone is not assumed faster. Benchmark an intermediate setting and preserve its timing.

## Parallel collection verification and migration decision

The new `collect-parallel` command uses a bounded queue of spawned processes, deterministic declaration-order ledger writes and per-attempt sidecars for out-of-order completions. A stopped serial prefix can be imported only after checking every complete success/failure against the original declaration, frozen source and episode checksum. The original snapshot and prefix hash are copied. Changed scientific source, reordered/partial ledgers and un-reconciled parallel outcomes are rejected. Only the CLI dispatcher may differ from inherited source; the expert, simulation, scene sampler and model sources must match.

All 161 integrated tests passed in 23.36 seconds. Matched serial/two-worker collection of two real scene goals passed full loader verification; attempt ledgers, all episode arrays and NPZ checksums are exactly equal. A real completed serial collection was also imported without re-running its attempts. Four-thread Mesa replay preserved exact pixels/states and physical success (20.98 seconds on the loaded host); it is a measured scheduling setting, not a change to rendering semantics.

Migrate the original collectors for throughput, not because they stopped or observations timed out: deliberately interrupt their known live Python processes after verifying command identities, preserve their complete outputs and note any in-flight attempt as censored, then import every complete prefix into new immutable parallel namespaces. Use eight train workers and two validation workers, each with four renderer threads and one Torch thread. This preserves the full 6,944/721 attempted-goal budgets and all previously observed failures. The remaining fixed-method outcomes must be inspected before policy training.

## Manipulation resource preflight while collecting

Use the now-stopped, checksum-verified training prefix only for a labelled resource diagnostic. Retain the manipulation acquisition defaults exactly: full four-layer width-256 ACT, horizon 20, eight differentiable Adam inner updates, four independent learners, batch four, 32 outer query records, scored checkpoints 1/4/8 and complete higher-order dependency. Change only device to CUDA and scope to one outer update without selection. Family assignment and fit-only normalisation retain seed 4101. This does not bypass completed-corpus checks for scientific training and saves no usable model checkpoint.

Run in an isolated monitored subprocess with a 32 GiB host-RSS limit, 300-second wall limit and 90% CUDA allocator limit on GPU 0. Record peak device memory separately from host RSS. Request and results belong in `runs/cube-20261023/manipulation-resource-check/`; censored/failed attempts remain there. This checks feasibility of the intended Stage 4 inner budget before committing to the full campaign.

## Migration outcome and resource measurement

The known original serial PIDs were deliberately interrupted after 433 training attempts (431 successes, two failures) and 432 validation successes. Both stopped. The next in-flight train/validation attempts are explicitly censored in `serial-migration-interruption.json` and the original directories' `interrupted.json`; no completed attempt was discarded. New train/validation collector PIDs are 3878445/3878509, with execution sessions 59513/37359. They use `stage1-train-parallel` and `stage1-val-id-parallel`, respectively, and verified the complete prefixes before continuing. Transient tool timeouts remain no reason to restart either.

The resource diagnostic completed successfully (process return code 0), in 91.15 seconds including startup. Full outer update execution was 77.29 seconds; peak sampled host RSS was 2,134.06 MiB and peak CUDA allocated/reserved memory 12,009.05/12,088 MiB. Objective 1.1572654 and gradient norm 0.00718244 were finite. The producer hash changed from `74aae008ff836de462b7fac96b6446763d110d991b9b2ed72419a0b59937cdea` to `485e17b9a1482a420401203f11843984a1954aefe852e47e5e422eda950d0e14`. Four independent learners each executed all eight differentiable Adam updates; no higher-order terms were detached. No policy checkpoint was saved. This supports one-step capacity for manipulation, not competence, symbolic defaults or a full-campaign runtime guarantee.

At a subsequent incomplete collection audit, train was 607/610 and validation 476/476. The new retained failure is seed 10000459, green 65 mm tetrahedron: all 16 candidate downward-yaw grasp poses failed precise IK before approach. This is additional evidence against universal feasibility. No scene was removed, no failure retried, and no running expert was changed. Inspect complete per-cell counts before deciding the corpus gate. Tilted grasp/lift alternatives remain untried possible future amendments.

## Concrete Stage 1 continuation

Add `scripts/run_cube_stage1.py` as an explicit campaign runner. It snapshots the queued source/configuration, binds collector PID/start-time identities, waits for both full terminal manifests, verifies every retained trajectory and checks all 16 shape-size cells in each split at the registered 90% expert threshold. It refuses a new job if source files changed while queued. Missing manifests after collector exit stop progression rather than trigger an automatic restart.

The next jobs retain `configs/manipulation/joint.yaml` defaults: seed 0, 10,000 updates, batch 32, four layers, horizon 20 and selection every 128 updates. Oracle and direct-exemplar controls use GPU 0/1 concurrently, followed by complete ID physical rollouts. Stop/report if either control is below 80%. Then train learned V=4,L=3 on GPU 0 and use the existing resident physical-intervention runner for identity/no-code on every declared ID goal. Require 80% correct-object lift/retention and a ten-point code gap. Goal-swap rows remain included. This is initial ID development; it does not replace five generator runs and ten independent final consumers. The runner launches no Stage 2 or sealed final test work.

All 167 integrated tests passed in 25.08 seconds, including gate rejection for missing/duplicate/malformed outcomes, missing expert cells, poor per-cell rates hidden by a high aggregate, inadequate learned competence and inadequate code dependence. Ruff and formatting passed for the runner/tests. `--validate-only` accepted the real queued plan and live process identities. Exact configuration is retained in `stage1-queue-validation.json`; the actual launch and PID will be appended below.

## Queue launched and current handover

Committed runner revision `668cba0` is now live as PID 3894486, execution session 84817. Its current status is `waiting_for_complete_collections`, recorded in `runs/cube-20261023/stage1-seed0/status.json`; stdout/stderr is `stage1-seed0-runner.log`. The frozen request, source snapshot/hash map and full resolved YAML configurations exist in that run directory. The original global `stage-status.json` still described the superseded v3 failure; its exact bytes were retained as `stage-status.initial-expert-failure.json`, and the current marker now points to the repaired calibration, live queue and resource evidence.

At launch confirmation, training had 654/658 successes and validation 488/488. New completed training attempts averaged 14.28/minute across eight workers; validation averaged 3.56/minute across two. Throughput is observed under shared-host load, not a runtime guarantee. The fourth retained training failure is seed 10000507 (yellow 65 mm tetrahedron), lift IK failure at step 128; it is not yet diagnosed beyond its recorded outcome. Counts remain incomplete; no physical corpus or learned-student gate has been declared passed from this audit. Full training and later stages remain pending behind the recorded checks. Do not restart a live collector or queue after a tool timeout.

## Isolated orientation-relaxation diagnostic while collection continues

The previous turn made concrete progress by committing and launching the verified Stage 1 queue. This continuation rechecked `/proc` for collector PIDs 3878445/3878509 and runner PID 3894486; all were live. The runner is waiting for complete collections, not stuck on a stale lock. No collector was restarted.

Motivation: the user's earlier grasp-feasibility request specifically allowed orientation variation. The retained tetrahedron grasp rejection at seed 10000459 provides a concrete case where interpolated orientation and downward-yaw search still fail. Probe contact IK at 16 yaws and radial tilts 0, ±5, ±10, ±15, ±20 and ±30 degrees without changing the live world. In this scene no downward candidate reached the pose; seven candidates reached it at −5 degrees and one at −10 degrees. No other tested angle reached it. Scratch-state equality was verified. The tilt axis is `cross(vertical, target_radial)`; projected gripper closing width is recalculated in the tilted orientation.

A separate diagnostic subclass then executed the full original 200-step approach/descent/closure/lift/retention schedule at −5 and −10 degrees, with original dynamics, contact checks and success criteria. Both succeeded. Full physical tests of the same angles also succeeded for all three known lift failures, seeds 10000107, 10000283 and 10000507. Their zero-tilt controls reproduced the original failures at steps 127/128/128; opposite-sign +5/+10-degree variants failed planning. Across the four known failed scenes, −5 degrees was 4/4 and −10 degrees 4/4, all with correct selection, bilateral contact and no wrong pickup. These are failure-selected development cases, not independent confirmation or a population gate. No RGB replay was performed for the alternative expert.

Evidence, exact exploratory source, hashes and all successful/failed outcomes are retained in `runs/cube-20261023/tilt-diagnosis/`, especially `summary.json`, `ik-summary.json`, `candidates.jsonl` and `lift-checks/`. The production expert and active data collection are unchanged; none of these diagnostic trials replaces or augments a scientific collection entry. The result identifies a concrete modest-tilt candidate if a further method amendment is needed. Applying it would require a separately frozen revision and confirmed collection protocol, not mixing versions into this run.

The subsequent live collection audit was 779/783 training successes and 519/519 validation successes. These remain partial counts. Complete per-cell corpus gates and all student/control gates are pending. No Stage 2–4 scientific run has started; the full-default Stage 4 resource diagnostic remains separate from scientific evidence.

## Verified collection wait and first retained validation failure

This continuation is a verified wait: `/proc` confirmed both collectors (3878445/3878509) and the queued runner (3894486) live before and after a 60-second wait, and both ledgers advanced. At the second audit train was 845/850 and validation 535/536; neither terminal manifest existed, and the runner correctly remained `waiting_for_complete_collections`.

New retained failures were seed 10000670 (green 35 mm octahedron, training, step 127) and seed 11000418 (green 35 mm cube, validation, step 128). Both recorded correct selection followed by `No precise reachable waypoint pose` during lift. No new failure mechanism has been established from those records alone. At a subsequent read, the lowest observed shape-size rates were 58/60 (96.7%) in training and 43/44 (97.7%) in validation. These are incomplete counts above the initial 90% threshold, not a completed gate or confidence-bound claim. Retain the original outcomes and continue the fixed full budgets; no retry, source change or stage promotion occurred.

## Further verified waits and a retained descent collision

Repeated process/ledger checks confirmed that PIDs 3878445/3878509 and runner 3894486 remained live and continued advancing; neither collection had a terminal manifest. No process was restarted or stage promoted. At the latest audit, train was 1,165/1,171 and validation 615/616. The new training failure at seed 10000937 (blue 45 mm sphere) stopped at step 94 before correct selection: `IK collision: robot/object contact: tip_left/object_4`. Its original downward approach candidate had passed the static precheck. This is a descent collision outcome, distinct from the previously retained lift IK failures; no further cause has been established. The lowest current training shape-size rate was 83/85 (97.6%), still above the empirical 90% threshold but based on an incomplete collection. Preserve the collision outcome and continue the unchanged full collection budget.

A later verified wait confirmed both collectors and the queue still live. Counts advanced to 1,203/1,210 training and 625/626 validation. Training seed 10000968 (blue 45 mm sphere) failed at step 98 before correct selection with `IK collision: robot/object contact: tip_left/object_1`. Together with seed 10000937, this shows that passing the static approach precheck does not guarantee a collision-free dynamically realised descent. The exact causes remain undiagnosed; neither guard nor method was changed, and no failed attempt was removed or retried.

## Validation collection complete and independently verified

Verified waits followed the existing live collector through its remaining attempts; no restart occurred. Validation PID 3878509 then exited, execution session 37359 reported return code 0, and its final manifest declared 721 attempts and 720 successes. The full run covers 560 scene families. A separate loader verification passed all complete identity, trajectory/checksum, metadata and retained-failure checks. The collection manifest SHA-256 is `c777d0d24d2e0daba52e0d4dfb359d0164126c7ac56c7eca47d10c7138fd89bf`; ledger SHA-256 is `ef01f12b0d1954dd2514115a907d44604c0ab90971424e0796684376ba482c56`.

All 16 shape-size cells pass the empirical 90% expert threshold. Fifteen cells have no failures; the 35 mm cube cell is 55/56 (98.2%). The original seed-11000418 lift IK failure and its trajectory remain present. Aggregate success is 720/721 (99.8613%). A descriptive whole-family bootstrap, retaining paired goals together, used 10,000 replicates with seed 221739332 and gave a 95% percentile interval of 99.5757–100%. This finite-corpus interval does not characterise unseen failure modes or prove universal feasibility. Complete audit evidence is `runs/cube-20261023/stage1-validation-verification.json`.

At the next live-state read, training was 1,617/1,624, PID 3878445 remained live and runner PID 3894486 correctly remained `waiting_for_complete_collections`. The queue no longer requires a live validation PID because its completed manifest exists; it still requires complete verified training data before any policy update. No scientific Stage 2–4 run has started. All 103 source/config files bound by the queued runner were also checked unchanged during this series of waits.

After validation completed, process checks confirmed the training collector (3878445) and queue (3894486) remained live. Training seed 10001323 (red 55 mm cube) recorded a lift IK failure at step 128 after correct selection: `No precise reachable waypoint pose`. It remains retained without retry. The lowest current shape-size rate at that audit was 57/58 (98.3%). A subsequent verified wait advanced training to 1,674/1,682, with no further failures; the queue still awaited the full training manifest. Completed validation remains independently verified at 720/721.


## CPU parallelism and redundant-render diagnostic

The user asked about faster simulators and explicitly requested trying CPU multithreading. The live collector already uses eight spawned processes, four Mesa rendering threads per process and one Torch thread. The host exposes 52 logical CPUs; before benchmarking its eight workers used roughly 20 CPU cores in aggregate. Expectation: more independent scene workers might increase throughput, while renderer thread overhead or duplicated work could limit scaling. No production process or queued scientific source was changed.

Run isolated diagnostics under `runs/cube-20261023/cpu-parallel-benchmark/`, retaining `benchmark.py`, `additional_workers.py`, original/candidate expert copies, hashed requests, every attempted outcome and episode, timing summaries and `verification.json`. All settings used the same first 24 declared training goals, original physics, real EGL/Mesa rendering and the current expert. One batch per setting ran sequentially alongside the continuing production collector. These are loaded-host measurements including process startup, not replicated steady-state estimates or a confidence interval. Results:

| Workers | Renderer threads per worker | Batch seconds | Goals/minute |
| --- | --- | --- | --- |
| 8 | 4 | 105.77 | 13.61 |
| 8 | 1 | 155.91 | 9.24 |
| 12 | 1 | 116.11 | 12.40 |
| 12 | 4 | 87.30 | 16.49 |

Twelve workers with four rendering threads gave 21.2% more throughput than eight/four in this diagnostic; reducing renderer threads was slower. Under eight/four, mean collection time was 32.09 seconds: 28.44 seconds rendering, 2.66 seconds IK and 0.37 seconds physics integration. Every saved episode file matched exactly across all four settings. The additional-worker script initially reported unequal outcome dictionaries because it compared JSON-loaded lists with in-memory tuples (category and scene fields). Retain that original result in `additional-summary.json`; independent persisted-record comparison and recomputed episode hashes in `verification.json` establish exact equality for all 24 outcomes. This was a diagnostic comparison-format error, not changed physical outcomes.

Source inspection found that `ScriptedGraspExpert.run` calls `world.observe()` before each recorded command, while `YAMEnvironment.step` also returns a freshly rendered observation that the expert discards. An isolated three-line candidate reuses that returned observation, with an initial observation after successful planning. Compare original/candidate on successful seed 10000000 and retained failed seeds 10000459 (initial planning), 10000937 (descent collision) and 10001323 (lift IK), with one worker and four rendering threads. All saved episode bytes and all four persisted outcomes match, including the absence of an episode for initial planning failure. The successful 200-step trial rendered 201 rather than 400 frames and took 12.66 rather than 22.84 seconds. Across the four cases, collection time excluding process startup decreased from 52.93 to 29.69 seconds (43.9%); full batches took 57.96/34.30 seconds. This limited development check is neither universal equivalence nor a deployed speedup.

No simulator replacement, physics change, scientific retry or data replacement occurred. MuJoCo Warp is a possible future batched GPU backend, but its documented unsupported `noslip` solver conflicts with the current ten noslip iterations. Isaac Sim's current hardware requirements explicitly exclude H100 without RT cores. Sources inspected: https://mujoco.readthedocs.io/en/3.7.0/mjwarp/ and https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html . Neither alternative was installed or benchmarked. Any backend change needs separate physical revalidation.

The existing eight-worker collector continues. Applying a worker-count change requires a controlled migration because the live process pool is fixed and partial-parallel resume is not implemented; adopting the observation-reuse candidate also changes a source file bound by the queued runner. Preserve all in-flight/out-of-order attempts and establish an audited migration before deploying either change. These remain measured candidates, not changes to the current frozen run. All 103 queued source/configuration hashes were independently rechecked unchanged after the diagnostics.

At the final audit, production training was 2,142/2,150; the same eight failures remain retained. Validation remains 720/721 and the Stage 1 policy queue still waits for the complete training corpus.


## Further verified wait and retained octahedron lift failure

After the CPU diagnostics, repeated live-process and advancing-ledger checks confirmed collector PID 3878445 and runner PID 3894486 continued normally; no restart or scientific-source change occurred. At 2,487 training attempts, the ninth retained failure appeared: seed 10002013, paired goal `83395042f0e052cef512c0b7:1`, green 35 mm octahedron. It recorded correct selection and bilateral contact, no wrong-object pickup, then `No precise reachable waypoint pose` at lift step 128. No additional causal diagnosis is established. The failed trajectory `stage1-train-parallel/failures/002486.npz` was independently checksum-verified against SHA-256 `6632811e8fb2c8a6b93df5411715f9872cef23e0f43efbe9973cbce48f3bc4ab`.

The lowest partial shape-size success rate at the subsequent inspection was 174/177 (98.3%), in the 35 mm octahedron cell. This is incomplete evidence above the registered empirical 90% threshold, not a completed corpus gate. Preserve the outcome and continue the full 6,944 training-goal budget without retry or omission. Validation remains complete at 720/721; the queue still waits for complete training data, and no student gate or Stage 2–4 scientific result exists.


## Continued collection and retained sphere lift failure

Verified waits advanced the unchanged collection beyond 3,000 attempts; collector PID 3878445 and queued runner PID 3894486 remained live, and all 103 queued source/configuration hashes were rechecked unchanged. At 3,018 attempts, the tenth retained failure was seed 10002433, record `db0c74ea90829f3d987e5f9e:0`, red 45 mm sphere. It recorded correct selection and bilateral contact, no wrong-object pickup, then `No precise reachable waypoint pose` at lift step 129. This is a lift-phase failure; no additional causal diagnosis is established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/003015.npz` matched `613a151aeff65e7b8de1e1329f101f0cbc8322c1a173a9e06608c031fb654594`.

The lowest partial shape-size rate at inspection was 212/215 (98.6%), for 35 mm octahedra, above the empirical 90% threshold but still incomplete. Preserve the sphere failure and continue the full declared collection without retry, omission or source change. Validation remains complete at 720/721. The Stage 1 runner still awaits the full training manifest; no student competence or Stage 2–4 scientific result exists.


## Halfway collection audit and retained small-sphere descent collision

Verified waits advanced the unchanged training collection past halfway. A brief throughput reduction prompted a process check: all eight worker PIDs remained live; host one-minute load was 37.82 and later 26.69, and the ledger continued advancing. No stopped worker or restart requirement was found. At 3,502 attempts, the eleventh retained failure was seed 10002817, record `ca3b250d6fa0e9e88ecd3c5b:0`, green 35 mm sphere. It stopped at descent step 95 before correct selection or bilateral contact with `IK collision: robot/object contact: tip_left/object_4`; no wrong-object pickup was recorded. This is another retained descent-collision outcome, not a diagnosed new cause. The static approach precheck does not guarantee collision-free dynamic descent.

Independently recomputed SHA-256 for `stage1-train-parallel/failures/003493.npz` matched `97b076379c672a85998dcc8d77ffe6eaa64bded5680c41eb7e0189036fc24f1a`. The lowest partial shape-size success rate at inspection was 249/252 (98.8%), for 35 mm octahedra. Preserve this failed trajectory and continue the complete 6,944-attempt budget without retries, omission or source change. The full corpus gate remains pending; validation remains 720/721 and the Stage 1 runner waits for complete training data. No student competence or Stage 2–4 scientific result exists.


## Retained 45 mm cube lift failure

A verified wait advanced training to 3,560 attempts with twelve retained failures while collector PID 3878445 and runner PID 3894486 remained live. The new failure was seed 10002864, record `f3687df49116a28b8d7268bd:0`, green 45 mm cube: correct selection and bilateral contact, no wrong-object pickup, then `No precise reachable waypoint pose` at lift step 128. No additional causal diagnosis is established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/003552.npz` matched `02a4402917769570e9e4025ff0054f6085631fa869d12da41653257bd72f09c5`.

The lowest partial shape-size rate at the subsequent inspection was 253/256 (98.8%), for 45 mm spheres. Preserve every failure and continue the unchanged full collection. These incomplete rates do not establish the final corpus gate or student competence. Validation remains complete at 720/721; the Stage 1 policy queue still waits for the full training manifest, and no Stage 2–4 scientific run has begun.


## Retained 55 mm sphere descent collision

Verified waits advanced training beyond 4,100 attempts; collector PID 3878445 and queued runner PID 3894486 remained live, and all 103 bound source/configuration hashes were rechecked unchanged. The thirteenth retained failure was seed 10003354, record `ae99864b9260178368ff9060:0`, red 55 mm sphere. It stopped at descent step 99 before correct selection or bilateral contact with `IK collision: robot/object contact: tip_left/object_4`; no wrong-object pickup was recorded. This is another recorded descent collision, with no additional causal diagnosis established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/004159.npz` matched `00929dcf81c80ee42c5288d48aef581b2b6f556fdcbd5d3c9561d645c1ed37bd`.

At the subsequent 4,176-attempt audit, the lowest partial shape-size success rate was 298/301 (99.0%), for 45 mm spheres. These incomplete counts remain above the empirical 90% threshold but do not establish the final corpus gate. Preserve all outcomes and continue the unchanged full 6,944-attempt collection without retry or omission. Validation remains complete at 720/721; Stage 1 training still awaits the complete training manifest, and no student competence or Stage 2–4 scientific result exists.


## Retained 45 mm octahedron lift failure

The next verified waits confirmed collector PID 3878445 and queued runner PID 3894486 remained live. Training seed 10003470, paired record `3f744494a71f0703c81c1993:1`, blue 45 mm octahedron, was the fourteenth retained failure. It recorded correct selection and bilateral contact, no wrong-object pickup, then `No precise reachable waypoint pose` at lift step 128. No additional causal diagnosis is established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/004304.npz` matched `f3790e8ac1e424c3385629cb6e2411450a3ae2facb95b590df8b46cebf92546f`.

At 4,321 attempts, the lowest partial shape-size success rate was 308/311 (99.0%), for 45 mm spheres. The final corpus gate remains pending. Retain every failure and continue the unchanged full collection without retry or omission. Validation remains complete at 720/721 and Stage 1 training still waits for the complete training manifest; no student competence or Stage 2–4 scientific result exists.


## Retained 65 mm sphere descent collision

On 23 October 2026, continued live-process and advancing-ledger checks found the fifteenth training failure: seed 10005364, record `1c73e466e81d1ce050b8edd5:0`, red 65 mm sphere. It stopped at descent step 96 before correct selection or bilateral contact with `IK collision: robot/object contact: tip_left/object_4`; no wrong-object pickup was recorded. This is another retained dynamic descent collision, with no additional causal diagnosis established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/006647.npz` matched `edd875a263914f88fc81d8df7cb7daae3b6a707ee384fb472a08a0b0bf97c76e`.

At 6,660 attempts, the lowest partial shape-size success rate was 474/477 (99.37%), for 35 mm octahedra. The purpose of this audit is to retain and assess failures against the registered per-cell gate; the expectation remains completion of the full declared 6,944-goal corpus before final verification. Preserve all outcomes and continue the unchanged collection without retry or omission. Collector PID 3878445 and queued runner PID 3894486 remained live; validation remains complete at 720/721. No student competence or Stage 2–4 scientific result exists. This observation changes neither the frozen v4 expert nor the existing dynamic-descent limitation documented in AGENTS.md.


## Second retained 65 mm sphere descent collision

On 23 October 2026, live collector PID 3878445 advanced beyond 6,790 attempts while queued runner PID 3894486 remained waiting for complete collections. The sixteenth training failure was seed 10005477, record `b6b93228e41e44608f2a5ff2:0`, yellow 65 mm sphere. It stopped at descent step 96 before correct selection or bilateral contact with `IK collision: robot/object contact: tip_left/object_0`; no wrong-object pickup was recorded. No additional causal diagnosis is established. Independently recomputed SHA-256 for `stage1-train-parallel/failures/006789.npz` matched `c9365e82ab9a885bb62a7942fb2b93f284953e9c0fcc50d5b99653f9bcfbf93d`.

This audit preserves failed outcomes and checks the registered per-cell criterion while awaiting the complete corpus. At 6,798 attempts, the lowest partial shape-size success rate was 482/485 (99.38%), for 35 mm octahedra; the final corpus gate remains pending. Continue all 6,944 declared attempts without retry, omission or source change. Validation remains complete at 720/721, with no student competence or Stage 2–4 scientific result. This is the already documented dynamic-descent limitation, not a new expert method or changed gate.


## Complete training corpus verified; control jobs launched

On 23 October 2026, the unchanged eight-worker/four-renderer-thread collection completed all 6,944 declared training goals across 5,600 scene families: 6,928 successes and 16 retained failures. Collector session 59513 returned exit code 0; PID 3878445 is terminal and must not be restarted. No final-test collection or scientific retry occurred. The purpose of this gate is to establish a complete, integrity-checked demonstration corpus before full-budget policy training.

Runner PID 3894486 transitioned from waiting to `verifying_complete_collections`, independently called `verify_collection` on both train and validation corpora, and wrote `stage1-seed0/expert-gates.json`. Inspection of the verifier confirms it checks the complete declared identity set, scene binding, trajectory checksums, outcome/category/family metadata, exact success/failure file sets and summary counts. All 16 shape-size cells passed the empirical 90% threshold in each corpus. The lowest training cell was 498/501 (99.40%), for 35 mm octahedra; validation remains 720/721 with minimum 55/56. All failures remain retained.

Training manifest SHA-256: `19f4db8547105a8d39c98755742ef0a86b789da5ba690e38efaef908478fb991`; ledger SHA-256: `a377fd770110a612c44d902a38120725e31090dbb9bef158810babe685027e36`. Audit `runs/cube-20261023/stage1-training-verification.json` records these identities, the runner verification evidence, collector exit, all failed seeds and cell counts. Aggregate success is 99.77%; a whole-family bootstrap gives descriptive 95% percentile bounds 99.65–99.87% (10,000 replicates, seed 221739333). This describes the observed corpus, not unseen failure modes or policy competence. All 103 queued source/configuration hashes were independently rechecked unchanged.

The runner launched full-budget seed-0 privileged-oracle and direct-exemplar control jobs as PIDs 23994 and 23995, with logs under `stage1-seed0/train-{privileged_oracle,direct_exemplar}.log`. Initial process inspection found both live during data loading; no completed optimiser update is claimed at this audit. The intended next checks remain full 10,000-update training, complete 721-goal ID control rollouts, then the learned-interface resident/code-use gates. Stage 2–4 scientific runs and student competence remain pending. Updated `stage-status.json`, AGENTS.md, RESULTS.md and verification documentation to reflect completed collection and launched control jobs.


## 23 October 2026: both controls trained; physical evaluations running

On 23 October 2026, both seed-0 control jobs completed all 10,000 updates and saved checkpoints. The runner reaped both training jobs successfully and launched concurrent full 721-goal ID evaluations (oracle PID 340628, direct-exemplar PID 340629). Selected updates are 10,000 and 6,528 respectively; selected action-L1 values are 0.029323 and 0.039497. These cloning metrics do not establish physical competence. Evaluation is incomplete; retain all failures and wait for the complete control gates before progression. Evidence: `runs/cube-20261023/stage1-control-training-verification.json`. All 103 bound source/configuration files still match; no scientific source changed.

The motivation is to establish actual closed-loop task performance after the full training budget; low cloning loss alone was never the student gate. The expected next outcome is a complete physical success count against the 80% threshold. Early partial evaluation counts at this audit were privileged_oracle 0/5, direct_exemplar 0/5; these are incomplete and not a final gate. The runner preserves all 721 declared trials per control and stops on a failed complete gate. Stage 2–4 remain unstarted.

The CPU parallelism request has already been implemented for collection using bounded spawned processes and Mesa rendering threads. The isolated 24-goal comparison measured 13.6 goals/minute at eight workers/four renderer threads and 16.5 at twelve/four, with exact outcome and episode checksums. Production collection finished with eight/four; the twelve-worker candidate and observation reuse remain undeployed. No live evaluation was restarted or source binding changed in this audit.

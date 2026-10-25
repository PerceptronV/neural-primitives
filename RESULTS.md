# Results

No scientific acquisition comparison has run. The evidence below concerns implementation and finite simulation feasibility.

| Gate | Evidence | Status |
| --- | --- | --- |
| G0 invariants and data | Current integrated suite: 167 tests passed in 25.08 seconds, including grasp-path, collection inheritance and stage-gate guards; historical evaluator, guard and wheel checks remain recorded. | Passed implementation verification |
| G1 symbolic competence/code use | Short diagnostic runs across NLI/NEO, hard/continuous and joint/reset/acquisition. | Not established; smoke accuracy is not competence |
| G1 physical expert, each shape/size | Original Linux v3 recheck retained one clutter failure. Repaired v4: 80/80 separated and 112/112 clutter on original seeds, then 80/80 and 112/112 on independent seeds. Complete ID-validation corpus: 720/721, all 16 shape-size cells above 90%. | Finite checks and validation collection pass; training collection and student competence pending |
| G1 manipulation student | Planned collection, one-update full ACT, four control routes and one exact meta-update executed; learned-policy diagnostic lift 0/1. | Not established |
| Acquisition comparison | No five-generator, ten-consumer confirmatory campaign. | Not run |
| Full-budget resource feasibility | Full-default manipulation outer update passed on H100: four learners × eight exact inner updates, 12,009 MiB CUDA peak, 2,134 MiB host RSS, 91 seconds including startup. Earlier symbolic width-128/128-step preflight remains censored above 4 GiB host RSS. | Manipulation one-update capacity verified; full campaign and symbolic defaults unvalidated |

The planned physical diagnostic retained 3/4 successful training attempts and 2/2 validation attempts, including its failed trajectory in the ledger. The real-data control checks used 400 inner-fit frames, 200 outer-query frames and 400 validation frames. Learned-exemplar, direct-exemplar, privileged-oracle and frozen-VQ controls each completed one policy update. The VQ representation used one fit-image update. The exact ACT meta-check used two fresh learners, one inner step and one outer update plus development selection. These small budgets test procedures; their scores cannot support the acquisition hypothesis.

All 6,000 released DeepCoder programs and 18,000 I/O pairs were replay-verified. Fresh full-budget DeepCoder generation remains unrun; source search cost can be substantial. Details and repaired defects are in [verification scope](docs/verification.md) and the [completion review](docs/audits/2026-10-22-completion-review.md). Dated logs preserve failed and abandoned attempts.

Future scientific results must report seeds, nested uncertainty, total resources including source/pretraining/selection cost, failures, deviations and links to complete cluster artefacts. No successful test suite constitutes evidence for the acquisition hypothesis.

## 23 October 2026: hardware verified; Stage 1 paused on expert failure

The cluster installation passed all 151 tests (24.31 seconds), actual MuJoCo EGL rendering and a full-default ACT CUDA optimiser update on each of two H100s. Graphics uses Mesa llvmpipe software rendering. Batch-one execution does not establish full higher-order budget feasibility.

At the previously logged seeds, the frozen separated expert succeeded 80/80. The clutter check succeeded 111/112; the 55 mm cube cell achieved 6/7, below the 90% per-cell threshold. Scene seed 922200 failed before motion with `No precise reachable downward grasp`. The historical 112/112 outcome was not reproduced; its cause is unresolved. No failed case was removed. Descriptive 95% Wilson intervals are 95.4–100% for separated aggregate, 95.1–99.8% for clutter aggregate and 48.7–97.4% for the failed cube cell; these are finite diagnostic checks, not scientific acquisition evidence.

Policy training and stages 2–4 have not started. The user-requested pause is in effect pending review of the failure. Complete outcomes and next steps are in [the dated log](logs/2026-10-23-hardware-and-cube-stages.md); machine-readable records are in cluster `runs/cube-20261023/stage-status.json`, with complete frozen-source trial ledgers in its sibling expert directories.

### Subsequent authorised repair and confirmation

The user authorised fixing grasp feasibility. Revision v4 interpolates wrist orientation and checks candidate approach/descent paths before execution. The failed cube scene now succeeds; independent replay of its 200 actuator commands exactly reproduces states/RGB and physical success. All 155 integrated tests pass.

The complete original-seed checks passed 80/80 separated and 112/112 clutter. Frozen independent confirmation also passed 80/80 and 112/112, with every cell successful and the same physics, sampler and success checks. Descriptive independent aggregate 95% Wilson intervals are 95.4–100% and 96.7–100%, respectively. This restores the finite expert gate, not universal scene feasibility or policy competence. See [the repair log](logs/2026-10-23-grasp-feasibility.md). Full Stage 1 train/validation demonstration collection is now authorised to resume against the complete predeclared scene manifest.

### Continuing Stage 1 and full-default manipulation resource check

Parallel collection reuses all 433 training and 432 validation serial-prefix attempts, including failures, with source/scene/checksum verification. Deliberately interrupted in-flight attempts remain censored at the original paths. At the continuation audit, training had 607/610 successful attempts and validation 476/476; these are incomplete collection counts, not a gate result. Two training failures occurred during lift at the reach boundary; seed 10000459 also rejected all candidate grasp poses. Finite calibration does not guarantee universal graspability.

The full-default manipulation resource check completed with finite meta-gradients and a changed producer hash. It saves no model for scientific use and does not change the pending student gate. A dedicated Stage 1 runner now verifies complete collections, trains full-budget controls and the learned interface, and stops on failed ID/code-dependence gates. All 167 integrated tests passed. See [the continuation log](logs/2026-10-23-stage1-continuation.md) for exact scope, resource records and live run locations.

### Completed Stage 1 validation expert collection

The full declared validation collection completed with 720/721 successful attempts across 560 scene families. Independent loader verification checked all record identities, retained success/failure trajectories and checksums. All 16 shape-size strata exceeded the empirical 90% gate; the minimum was 55/56 (98.2%) for 35 mm cubes. Seed 11000418 remains a retained lift IK failure. Aggregate success was 99.86%, with a descriptive whole-family bootstrap 95% percentile interval of 99.58–100% (10,000 replicates, seed 221739332); a single observed failure does not characterise unseen failure modes.

This completes only the validation expert collection check. Training collection and all student/control competence checks remain pending. Evidence: cluster `runs/cube-20261023/stage1-validation-verification.json` and [the continuation log](logs/2026-10-23-stage1-continuation.md).


### Completed Stage 1 training expert collection

The full training collection completed with 6,928/6,944 successes across 5,600 scene families; all 16 failed attempts remain retained. The queued runner independently verified both complete corpora before launching policy jobs. Every shape-size cell passed the empirical 90% expert threshold, with a minimum training rate of 498/501 (99.4%) for 35 mm octahedra. Aggregate success was 99.77%, with a descriptive whole-family bootstrap 95% percentile interval of 99.65–99.87% (10,000 replicates, seed 221739333). These finite collection outcomes do not establish universal feasibility or student competence.

Full-budget seed-0 oracle/direct controls completed 10,000 updates each. Their complete 721-goal physical ID evaluations are running; student gates remain pending. This is ID development, not the confirmatory acquisition comparison. Evidence: cluster `runs/cube-20261023/stage1-training-verification.json`, `stage1-seed0/expert-gates.json` and [the continuation log](logs/2026-10-23-stage1-continuation.md).


## 23 October 2026: original control competence gate failed

The original seed-0 physical control evaluations are complete and failed the 80% gate: oracle 7/721 successes (0.97%), direct-exemplar 0/721. Oracle recorded 26 wrong-object pickups and four grasp failures after correct selection; direct recorded four wrong-object pickups and zero correct-selection grasp failures. Every declared ID record appears exactly once and both evaluated checkpoint hashes match the saved training checkpoints. The original runner stopped at `task_controls`; no learned-interface training or Stage 2 was launched by it. Source evidence is `runs/cube-20261023/stage1-seed0/{control-gates.json,status.json}` and both `*-id/summary.json` files. Separate cached warm-start continuations remain live at 6,200/10,000 additional updates each; their physical competence is not measured.

## 23 October 2026: compact restart preflight, no competence result

The user's stop request ended both cached continuation jobs; their last recorded update was 7,500/10,000, with no completed continuation checkpoint. These are censored training runs, not new evaluated policies. The original 7/721 oracle and 0/721 direct-exemplar failures stand.

The revised compact CVAE-ACT/controller/training pipeline passed 185 implementation tests. A bounded 64-demonstration diagnostic (seed 221025, 50 updates of 128 examples, cache already warm) measured 5.238 s oracle and 4.178 s direct-exemplar training-loop time, with peak allocated CUDA memory 346.9 and 459.1 MiB. These are bounded throughput checks, not full-corpus runtime forecasts. Each diagnostic checkpoint completed one real 240-step MuJoCo ID rollout under the new controller and failed; both outcomes remain retained. No new student competence or acquisition result exists. See `logs/2026-10-23-compact-act-restart.md` for the predeclared full restart and evidence paths.

## 23 October 2026: compact control training completed, physical gate pending

Both recovered compact controls completed their predeclared 62,500 updates and 8,000,000 example visits, followed by end-only demonstration validation. Final action L1 is 0.0058473224 (oracle) and 0.0057447167 (direct exemplar). Both final checkpoints and package/configuration bindings were independently verified. These metrics use the new eight-command recipe and do not establish physical success or a same-protocol comparison with the historical horizon-20 model.

Complete 721-goal ID assessments are now running through four disjoint workers per control, with all assignments and live command identities verified. Initial observations were 0/16 successes per control and remain incomplete, concerning development evidence. All outcomes are retained; Stage 1 has not passed and stages 2–4 have not run. See `logs/2026-10-23-compact-act-restart.md` and `runs/cube-20261023/stage1-compact-cvae-v1-recovery1/control-training-and-evaluation-launch-verification.json`.

## 23 October 2026: separate object-selection corpus and training launch

The user-authorised additional experiment stays on main and preserves robotics.
Its6,400 real fixed-camera MuJoCo renders form16,800 four-way selection records:
11,200inner-fit,2,240outer-query,1,120ID-validation,1,120final-ID and1,120final-OOD.
Complete checksum/loader/source verification passed. Goal/candidate roles and
partitions have disjoint render identities; final test outcomes remain unevaluated.

The197-test integrated suite passed. The registered five-stage queue has started
its separate seed-0 ID pilot (campaign649571, pilot649627); oracle reported1,300 of
6,000 updates with finite training loss. No selection competence or acquisition
result follows from a dataset or launch. Evidence and seeds are recorded in
`logs/2026-10-23-object-selection.md` and `runs/object-selection-20261023-v1/`.

### Selection controls: finite ID competence established

Seed-0 oracle and direct-exemplar controls each completed6,000 updates and scored
**1,120/1,120** correct ID selections. Their no-code counterparts scored193/1,120
(17.23%) and136/1,120(12.14%), respectively. Both registered control gates pass.
These are development results for the new selection task only; the learned hard
interface and independent-consumer acquisition remain unestablished at this
observation. Complete evidence: `campaign/pilot/{oracle,direct}/training.json`
under the selection run namespace; final tests remain unevaluated.

### Selection learned interface: Stage 1 gate failed

The seed-0 hard \(V=4,L=3\) interface completed6,000 updates and scored
**625/1,120(55.80%)** on ID validation, retaining495 incorrect selections.
No-code scored240/1,120(21.43%): the34.38-point code-use gap passes, but the
80% competence gate fails. Development evidence shows only6 of64 possible codes
used across56 target categories. This is code underuse, not a demonstrated unique
cause of failure. Oracle/direct remain100% on this finite ID set.

The separately named v1 queue stopped at the failed gate. Continuous pilot,
full-budget exact-meta resource check and stages2–5 remain unrun; final tests
remain unevaluated. The development intervention report is diagnostic and is not
a completed Stage5 comparison. All checkpoints, costs, failures and stopped-state
records are retained under `runs/object-selection-20261023-v1/`.

## 23 October 2026: longer selection training failed; gradient diagnosis

The authorised extension completed30,000 total updates. ID validation fell from
625/1,120 (55.80%) to **447/1,120 (39.91%)**; all673 failures are retained. No-code
scored211/1,120 (18.84%). Six codes were occupied at the end. The continuation
restarted Adam because its predecessor lacked optimiser state, so this comparison
does not isolate duration from optimiser restart. Final tests remain unevaluated.

A checkpoint-only audit on eight paired training batches found all parameter
gradients present/finite and agreement with the analytical straight-through
formula. Code-logit gradient L2 was about9,388 times smaller at30,000 updates, with
94.04% of slots above99% softmax confidence. Producer-only restored-Adam steps
changed weights but no sampled codes or hard loss; consumer-only steps improved
all eight batch losses. Counterfactual symbol changes also exposed weak local
surrogate guidance. This supports ineffective late interface optimisation, not a
missing-gradient implementation bug. It is one development run, not a replicated
causal explanation or a validated fix. Details, limitations and retained artifacts:
`logs/2026-10-23-selection-gradient-diagnosis.md`. No new training or later stage
was launched by this diagnosis.

## 23 October 2026 — direct identity-gradient selection trial failed

Six fresh development runs compared softmax and identity backward estimators on the same deterministic hard channel, architecture, task loss and6,000-update Adam budget. Paired seeds0/1/2 share initial weights and minibatch order. ID-validation correct counts are244/639/255 for softmax and243/274/267 for identity, each out of1,120. Means:33.87% versus23.33%; seed ranges21.79–57.05% versus21.70–24.46%. All six fail competence; the mean paired difference−10.54points is exploratory with only three seeds.

Identity passes the gradient directly as intended, but final score margins grow to approximately1e11–1e13 with extreme probe-implied global clipping. Stronger score gradients did not improve competence. The default estimator remains softmax; no new corrective run or later stage is launched. Final tests remain sealed. CPU update equivalence does not imply bitwise CUDA equivalence: a real-data check differed, strict determinism rejected adaptive-average-pooling backward, and repeated identical-batch CUDA gradients differed at about1e-10. This does not uniquely explain the historical seed0 discrepancy. Complete outcomes, retained diagnostic failure and limitations: `logs/2026-10-23-selection-identity-ste.md`; artefacts: `runs/object-selection-20261023-identity-ste-v1/`.

## 24 October 2026 — warmup/cosine development pair

Two matched fresh seed0 runs used600 warmup updates to1e-3 then cosine decay to1e-4 at6,000, with unchanged hard messages/model/loss/Adam/batch128/clip1. Softmax reached881/1,120 ID (78.66%), no-code187/1,120 (16.70%),10 codes. Identity reached215/1,120 (19.20%), no-code168/1,120 (15.00%),4 codes. All239/905 failures are retained. Neither reaches80%; no later stage or final test opens. The softmax result is the strongest observed selection development result, but one seed and non-bitwise CUDA trajectories do not establish a replicated schedule effect.

Training loops took129.82s/122.12s; full subprocesses138.09s/131.08s. Both ran concurrently in138.31s. Softmax retains active score gradients and moderate median margin; identity still exhibits extreme score growth/clipping. Complete outcomes, timing scope, hashes and limitations: `logs/2026-10-24-selection-warmup-decay.md` and `runs/object-selection-20261024-warmup-decay-v1/summary.json`.

## 24 October 2026 — frozen scheduled-softmax errors

The seed0 checkpoint reproduces881/1,120 ID and scores10,859/13,440 (80.80%) on its complete training pool. Its239 ID failures comprise102 shape,96 size and41 colour errors.231 pick a distractor sharing the goal's producer code; this is an association, since the consumer uses independent visual features. Exhaustive frozen-consumer diagnostic coverage is984/1,120 over training-used codes and1,016/1,120 over all64; neither is an achievable policy result. Exceeding90% needs128 net additional correct picks. Joint fitting and code disambiguation are priorities; proposed longer schedules, annealed sampling and contrastive auxiliaries remain untried. No final tests or new training. Methods, retained failed audits and uncertainty: `logs/2026-10-24-softmax-failure-analysis.md`.

## 24 October 2026 — replicated longer schedules and conditional sampling

Nine fresh softmax development runs completed.6k schedule seeds0/1/2 score253/1081/617 out of1,120 (mean58.07%);12k652/901/851 (71.55%);12k with annealed hard Gumbel700/263/274 (36.82%). Longer schedules change the mean by+13.48points; sampling changes the12k mean by−34.73points, with two one-code collapses. Neither yields a reliable>90% recipe. The6k seed1 run reaches96.52% (39 errors:29 shape,10 size), demonstrating an individual>90% ID outcome using the current CNN/hard softmax interface. Preserve the broad variability, including a same-initialisation seed0 result differing from the historical78.66%; CUDA trajectories are not bitwise repeatable.

Sampling collapse is visible by updates1,000/2,000 while noise remains strong, before the9,000-step noise removal. Large logit margins and tiny deterministic-probe gradients support saturation as a remaining problem, without proving a unique cause. All outputs, failures, paired repairs/regressions, gradients and plots are retained. No final tests, new auxiliary objective or later stage launched. Full method, verification and limits: `logs/2026-10-24-selection-longer-exploration.md`.


## 24 October 2026 — normalised-score noise sweep completed

Nine fresh12k-update runs compared no noise, variance-matched Gumbel and Gaussian with shared per-slot score LayerNorm, warmup/cosine scheduling and hard softmax STE. ID-development counts for seeds0/1/2 (each out of1,120): no noise1113/1120/1078, Gumbel1119/1113/1001, Gaussian1120/1118/906. Means98.54%,96.22%,93.57%; ranges96.25–100%,89.38–99.91%,80.89–100%. Only no noise exceeds90% across all three seeds. All nine pass individual resident competence/code-gap checks, but no OOD or replacement-consumer result follows. Final tests remain sealed.

Noise delays learning in seed2; both noisy arms spend much of early training using one code before recovering. Bounded transformed scores prevent the earlier extreme softmax confidence, yet large raw logits and attenuated upstream gradients remain possible. The no-noise configuration is the preferred development candidate; three seeds and CUDA trajectory sensitivity limit broader causal claims. Full NEO VQ remains untried, and no later stage launched. Every outcome/failure and verified source/recovery/gradient artefact is retained. Full table, factor errors, runtime and NEO distinction: `logs/2026-10-24-selection-normalised-noise.md`; artefacts: `runs/object-selection-20261024-normalised-noise-v1/`.


## 24 October 2026 — normalisation without scheduling

Three fresh12k constant-Adam-LR0.001 runs retained fixed score LayerNorm, no noise, hard softmax STE and all other training settings. Final ID-validation counts1075/1103/1110 out of1,120 (95.98%/98.48%/99.11%, mean97.86%). Existing paired scheduled controls1113/1120/1078 average98.54%; paired differences−3.39/−1.52/+2.86points, mean−0.68. All three constant runs pass competence/code-use checks. Scheduling is not necessary for high ID accuracy with normalisation here; three seeds do not establish schedule equivalence or a consistent advantage.

Constant seed0 spends much of early training near chance with one code but recovers; final45/17/10 errors remain retained, predominantly shape. No final tests or replacement-consumer stages opened. Complete sources/corpus/initialisations/orders, validation/recovery states and75 gradient probes verified; controls remain immutable. Queue8min53.29s. Methods, error counts, uncertainty and standard PDF/CSV figures: `logs/2026-10-24-selection-normalised-constant.md`; artefacts: `runs/object-selection-20261024-normalised-constant-v1/`. No defaults or previous outcomes are replaced.


## 24 October 2026 — fixed normalised-score scale sweep

Nine fresh constant-LR0.001,12k trials compared post-LayerNorm score scales0.1/0.5/1, with unchanged hard softmax interface and no noise. ID-validation counts for seeds0/1/2 (out of1,120):0.1=1080/1016/1105,0.5=1119/1007/1119,1=1114/1032/1111. Means95.27%,96.58%,96.93%. Compared with1,0.1 loses1.67points on average and is lower on every seed;0.5 loses0.36points on average while winning slightly on seeds0/2. All individual80% resident/code-gap gates pass;0.5 seed1 scores89.91%.

Smaller scales produce the intended flatter surrogate probabilities, but do not consistently improve task accuracy. Seed1 is weakest across all scales with delayed learning and late fluctuations; every outcome remains retained. Default scale1 stays unchanged. Current scale1 differs from historical constant-rate runs despite paired initial states; CUDA bitwise replay is not guaranteed. Three seeds and development selection limit causal/general claims. No final tests or later stages opened. All9 runs and225 gradient probes verified. Full methods, failures, uncertainty and standard figures: `logs/2026-10-24-selection-score-scale.md`; namespace `runs/object-selection-20261024-score-scale-v1/`.


## 24 October 2026 — recipe selected; Stage 2 remains unrun

The user chose scale1 and the best observed schedule. `selected_resident_v1.json` explicitly adopts no-noise slot LayerNorm/softmax STE,12k steps,600 warmup to1e-3 and cosine final1e-4 (existing mean98.54% ID, range96.25–100%). No new outcome or final test is produced by this configuration choice. Development resident competence is established; Stage2 frozen-producer/fresh-consumer acquisition has not run. Continuous pilot, selection exact-meta resource preflight and the replicated campaign remain pending. The original failed pilot is preserved. See `logs/2026-10-24-selection-recipe-adoption.md` for the scheduling-runner limitation and remaining boundaries.


## 24 October 2026 — what one successful resident encodes

A frozen-source audit of the scheduled seed1 resident exactly reproduces100% ID validation. It uses17 codes across56 categories;50 categories have one code across all observed validation records, and95.71% of records match their category's modal code. Slots have weak individual factor alignment; full codes merge object categories. All228 pairs of ID categories differing in exactly one factor have disjoint observed validation-goal code supports. Shared-code categories differ in two or three properties and therefore are not direct target–negative alternatives in this task. This supports task-specific compression, not an injective or necessarily compositional object description. It is one selected development seed; no OOD or fresh-consumer result follows. Complete visual atlas, category map and source/hash evidence: `logs/2026-10-24-selection-code-atlas.md`, `runs/object-selection-20261024-code-atlas-v2/`.


Completed verification —24 October2026: the separate full-choice corpus is materialised at `runs/object-selection-20261024-full-choice-v1/dataset/`. Its manifest SHA256 is `bc6660033ac1b39315a33b6f5aa53b76d92686da32c76fcebe450aa14741823b`. Train-fit/outer-query/ID-validation counts are215040/2240/1344, with8960/280/168 distinct canonical labelled candidate sets respectively. Final partitions are declared at1344 ID and1152 OOD records, not evaluated. The production loader with `final=False` verifies the complete corpus and exposes only development records; actual batches have56 candidates of128×128 RGB. Every ID board includes all1540 unordered category pairs and every target goal view. The old corpus manifest and image hashes remain exactly unchanged; the new image bank is an independent byte-identical copy. All new source snapshots match current source. Full audit and its retained script are `runs/object-selection-20261024-full-choice-v1/{verification.json,verify.py}`.

All223 integrated tests passed in27.09s, including six new full-choice guards; Ruff and whitespace checks passed. A fresh separately named resident config retains the selected numerical recipe. This establishes dataset/implementation correctness only: no new training, resident accuracy, code vocabulary, OOD score or acquisition result exists. The original17-code atlas remains evidence about the old four-way task. Benchmark full-choice resource use next, before resident training; later stages and final model evaluations remain unopened.


Completed dataset and verification —24 October2026: `runs/object-selection-20261024-pair-cover-k7-v1/dataset/` is complete, with manifest SHA256 `203f8329b71c6a34457143e47aa871a6f66af8e33ab96fe561eeaa309517abc1`. Every record has7 candidates: one correct target and6 distractors. The train-fit greedy cover uses100 class blocks, covers all1540 ID pairs, and requires16800 records including all24 goal views. Twelve distinct candidate-view repetitions produce201600 records and8400 canonical labelled candidate sets, satisfying the8192-label requirement. The four other splits use one cover each: outer-query101 blocks/5656 records/707 labels; ID validation101/5656/707; test ID100/5600/700; test OOD45/992/124. All budgets are at least the complete-cover requirement and match actual generated counts. These are minima for the chosen greedy covers, not globally optimal covering numbers.

The independent retained audit groups records by actual ordered candidate image IDs rather than declared board IDs, verifies every allocated goal view for every included target, and witnesses all1540 target-class pairs in each ID split and28 held-out-target pairs in OOD. The corpus validator additionally checks all476 OOD target-involving pairs. The normal `final=False` loader exposes only development records; actual batches contain7 real128×128 RGB candidates. Both old corpus manifests and all three image banks retain expected hashes; the new bank is an independent byte-identical copy, and new source snapshots match current source. An actual generation request with sample budgets1/1/1/1/1 fails before destination creation with `test_id: sample budget 1 is below the 5600 records required for this complete greedy cover (including all goal views)`. This expected failure is recorded in `verification.json`, not discarded. Final examples are inspected only as declaration metadata; no final input enters a model.

All242 integrated tests passed in32.63s; all25 focused pair-cover/full-choice tests passed in7.36s. Ruff and whitespace checks passed. Audit/script: `runs/object-selection-20261024-pair-cover-k7-v1/{verification.json,verify.py}`. Candidate count is configurable, with tests at2/3/7/56 and rejection below2. No optimiser training, new accuracy/code-vocabulary outcome, final evaluation or later-stage experiment has run. The new resident config matches the selected numerical recipe exactly except its experiment and condition labels. Next work is resident resource verification/training if requested, retaining this source-bound corpus and all historical evidence.


Terminal results —24 October2026: all three12,000-update runs completed; supervisor1002421/session61544 exited0, including the later seed2 worker1007739. No training workers remain, and unrelated GPU jobs584643/587652 are unchanged. Source-bound queue elapsed536.53s (8min56.53s); optimiser-loop/probe/recovery times were246.77/255.52/261.68s for seeds0/1/2, with process times259.07/269.19/274.98s. The early6–7min estimate was conservative; measured training was4min7s–4min22s per seed.

Final ID validation (all5656 records): seed0=5163 correct (91.2836%), seed1=5172 (91.4427%), seed2=5104 (90.2405%); mean90.9889%, range90.2405–91.4427%. Each no-code evaluation is808/5656 (14.2857%, exactly1/7). All three individual80% resident/ten-point code-gap gates pass. These are three development seeds on the new seven-choice corpus, not an isolated comparison against the previous four-choice accuracy and not an acquisition or OOD finding. No final test or later scientific stage ran; no new tuning run follows automatically.

Checkpoint replay exactly reproduces every ordered ID prediction/target and verifies unchanged checkpoint/source/corpus hashes. All26 Adam states reach12k at final LR1e-4 with zero noise; the supervisor audits all75 finite gradient probes and configured score bounds. Standard titled/untitled PDF and data CSV figures are under the queue namespace. All244 integrated tests passed before launch; subsequent work only records/audits outputs.

The final code audit uses actual forward codes in the original128-record validation layout. Seeds0/1/2 use33/33/29 codes across56 classes, with84/89/78 unordered class pairs sharing at least one observed code. Single-code classes number33/29/38; no repeated goal image changes code between contexts. All observed forward messages equal exact one-hot values, and exact-one-hot consumer replay changes zero predictions, ruling out a floating-point soft-message explanation on these records. Grouping identical candidate inputs by message yields an unavoidable-error lower bound418/416/508 records for the observed fixed codes, against actual errors493/484/552. Thus at least1342/1529 (87.77%) of pooled errors are already forced by code collisions; this is a descriptive finite-validation bound, not a generalisation estimate. Perfect class separation remains unachieved despite >90% accuracy.

Complete audit: `runs/object-selection-20261024-pair-cover-resident-v1/terminal-verification.json`, retained `terminal_audit.py`, and per-seed `validation-code-audit.json` containing every code/category/record, shared pair and actual prediction. All outputs and failures are retained. Next scientific decisions should distinguish improving injectivity from fresh-consumer acquisition; this rerun authorises neither an extra optimisation recipe nor opening final tests.


Completed balanced corpus —24 October2026: all255 integrated tests passed in41.28s; Ruff and whitespace checks passed. Actual target counts are exactly equal in every split: train-fit209664 records (3744 per56 targets), outer-query/validation/test-ID5824 each (104 per56 targets), and test-OOD1024 (128 per8 targets). Each ID cover contains104 blocks; fit repeats12 times and supplies8736 canonical labels. OOD contains46 blocks and128 canonical labels. Selected restart indices in fit/outer/validation/test-ID/test-OOD order are13/8/10/7/9, adding7/5/3/6/1 balancing blocks respectively. All1540 ID pairs and476 OOD target-involving pairs remain covered, with every allowed target and allocated goal view present on the same actual candidate image/order context. Target-count spread is0, including after repeats. Pair-frequency equality is not guaranteed.

Independent audit `runs/object-selection-20261024-pair-cover-balanced-k7-v1/verification.json` verifies actual records, canonical labels, target-view witnesses, candidate shapes, balanced-search selection, insufficient-budget rejection, original corpus hashes and source snapshots. The first audit incorrectly treated every available OOD goal image as an allowed target; the copied bank contains all64 classes, whereas only8 are allowed targets. The retained failed assertion is in audit-first-failure.txt; the corrected audit uses allowed target roles and passes without changing the corpus. New manifest SHA256: ce788eb0f1eaa1a942e6810598379111049291d6c4ac3f8adcfbf851133df500. The original/frozen four-choice, full-choice and pair-cover corpora are unchanged. No new model accuracy is yet available. The user's subsequent message authorises one discrete and one continuous training run on separate GPUs; that comparison will receive its own prospective protocol and namespace.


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


Completed48000-total continuation —24 October2026: detached worker1159106 exited normally after24000 additional updates and end-only ID validation. The continuation took709.20s optimisation/probes/recovery and718.89s total process time (11min58.89s). No training process remains. Final ID validation5633/5824=96.7205%, versus5554/5824=95.3640% at24k:79 additional correct examples and1.3565percentage points gained. Observed ID messages increase47→49 out of64. The retained12k reference is5439/5824=93.3894%,42 codes. No-code remains832/5824=14.2857%; the resident competence/code-gap gate passes. Final fixed1120-record training probe is97.4107%, not full training accuracy.

The continuation-aware terminal audit verifies all5824 ordered actual validation targets and predictions, checkpoint/recovery/binding equality, reconstructed producer/consumer hashes, all26 Adam state steps at48000,49 finite segment gradient probes over cumulative24000–48000, constant LR1e-4, unchanged parent checkpoint/recovery hashes, and all current/snapshotted source hashes. The initial model hashes equal the completed24k parent. Evidence: `runs/object-selection-20261024-balanced-discrete-48k-continuation-v1/{terminal-verification.json,terminal_audit.py}` and complete learned-seed0 outputs. Latest integrated suite remains258 tests passed; only evidence/docs are updated after training. All earlier runs and failures remain retained.

No OOD inference has run for either the24k or48k checkpoint; earlier70.8008% discrete OOD accuracy still describes the12k model. Improved ID scores do not establish improved OOD. The exposed OOD split, single seed, fixed-final selection and inherited-cost accounting remain binding. No final test-ID, acquisition stage, further training or optimiser reset occurred during this status audit. Do not restart the completed continuation.


24 October2026 — longer discrete OOD:24k716/1024=69.9219%;48k733/1024=71.5820%, versus12k725/1024=70.8008%. All are frozen seed0 checkpoints on the same exposed balanced OOD split. ID gains did not translate into a comparable OOD increase. Complete outcomes and independent audit: runs/object-selection-20261024-longer-ood-v1/. The balanced-priority sampling comparison is registered separately and has not yet produced results.


Terminal sampling results —24 October2026: supervisor1248588/session25709 completed normally, both workers exited, and both fixed-final OOD evaluations completed. Whole queue elapsed241.65s. Each arm performed6240 additional updates from the same48k weights/Adam, reaching54240, with exactly786240 training queries and14040 per each56 targets. Initial parameters, diagnostic records and complete target-class sequence hashes match across arms. Both report25801959522304 counted supported-operator FLOPs including mining/probes; unsupported operators remain uncounted. All26 Adam states reach54240 and all14 segment gradient probes are finite.

Uniform grouped control: ID5664/5824=97.2527%,53 messages; OOD611/1024=59.6680%,5 messages. Priority mixture: ID5597/5824=96.1023%,52 messages; OOD670/1024=65.4297%,8 messages. Both ID no-code controls remain832/5824=14.2857%; OOD no-code scores208/1024=20.3125% uniform and216/1024=21.09375% priority. Relative to the48k parent (ID96.7205%, OOD71.5820%), uniform gains0.5323ID points but loses11.9141OOD points; priority loses0.6181ID points and6.1523OOD points. Priority beats the matched uniform OOD control by5.7617points but trails ID by1.1504points. Thus this single-seed priority trial does not improve absolute OOD performance or ID accuracy from its parent. It does not justify continuing the same recipe unchanged. Higher code counts alone do not imply useful generalisation.

Uniform training/setup/probe/recovery time221.92s, including5.19s mining; priority152.06s, including3.82s mining. These arms ran on different GPUs with unrelated workloads, so the timing difference does not establish a sampler speedup. The separate warmed feature-sharing microbenchmark was slower than repeated computation despite fewer counted FLOPs; no wall-time acceleration claim follows. The control shares grouped126-query batches and balanced class scheduling, which differ from the earlier random128-record baseline. Therefore deterioration relative to the48k parent cannot be assigned uniquely to extra updates, grouping or prioritisation; the within-trial uniform/priority comparison is the controlled contrast. All sampled losses and mining refreshes are retained.

Terminal audits verify complete ordered5824 ID records and actual targets for both interventions, checkpoint/recovery/binding equality, model hashes reconstructed from saved weights, exact per-target counts, matching class-sequence hashes, parent identities, full gradient/Adam state checks, and unchanged source snapshots. Independent OOD verification checks all1024 records/actual targets/class totals, hard messages and frozen checkpoint hashes. Evidence: runs/object-selection-20261024-balanced-hard-sampling-v1/{summary.json,terminal-verification.json,status.json,sampling-comparison.pdf,sampling-comparison.titled.pdf,sampling-comparison.csv}, per-arm reports/recoveries/trials and ood/{summary.json,verification.json,verify.py}. Plots use analysis.figures.save_figure. The earlier24k/48k OOD results remain independently audited under runs/object-selection-20261024-longer-ood-v1/.

No final test-ID, acquisition,64-code expected-loss objective, teacher distillation, further optimisation or automatic retry ran. These are single-seed results on an already exposed OOD split, with correlated views/boards; no cross-seed uncertainty claim is made. All261 integrated tests passed before the new runs and no source-bound code changed during them. Both the original48k model and all unsuccessful new outcomes remain retained. Next work requires a new method decision; no training is active in this queue.


## 24 October 2026 — completed four-slot capacity comparison

The fresh seed0 four-slot run completed all 24,000 updates and fixed-final ID/OOD evaluation. Training worker2020755 and postprocessor2024937 have exited; do not restart either. The unchanged three-slot24k reference scored ID5554/5824=95.3640% and OOD716/1024=69.9219%. Four slots score ID5810/5824=99.7596% and OOD728/1024=71.0938%: gains of4.3956 and1.1719 percentage points respectively. ID errors fall270→14, but OOD errors only308→296. Paired outcomes are270 corrected/14 regressed ID and171 corrected/159 regressed OOD. These are single-seed descriptive differences, not a cross-seed uncertainty estimate.

Four-slot ID code usage is63 distinct messages versus47 for the three-slot reference; the nominal channel grows64→256 messages (6→8 bits). Four-slot OOD uses7 messages across8 target classes, versus8 observed messages for three slots. Grouping the exact ordered candidate-image boards and actual hard messages yields a conservative current-representation error floor of137/1024 for four slots (100/1024 for three): each group can predict only one target, so count its records minus the largest target count. Extra capacity has not prevented held-out-category code collisions. OOD no-code scores224/1024=21.8750%; ID no-code remains832/5824=14.2857%. The no-code OOD distribution is not uniform random guessing, because only held-out classes are targets among mixed distractors.

All26 Adam states reach24000; final learning rate is1e-4; all49 gradient probes are finite. The final1120-record training probe is100%, not full-training accuracy. Training/probe/recovery time is832.20s; total worker process time843.26s (14min03.26s), versus622.61s for the older three-slot24k run. GPUs were shared with unrelated workloads, so the timing difference does not isolate slot-count overhead. Sampler seed and diagnostic identities match; changed parameter shapes prevent claiming fully matched initial weights. The data, uniform128-record sampling, task objective, normalisation and learning schedule remain matched.

The terminal audit verifies complete ordered5824 ID records and actual targets, checkpoint/recovery/source/corpus bindings, parameter equality, final optimiser state and all probes. Independently reconstructed producer/consumer hashes equal checkpoint metadata. OOD verification checks all1024 ordered records, actual targets, per-class totals, exact hard channel shape(1024,4,4), and unchanged checkpoint/source hashes. Checkpoint SHA256:70a7df283e5ea8115651808303adb7043605c11d48ee1c03dbda321c68be94fd. Evidence is runs/object-selection-20261024-balanced-discrete-slots4-24k-v1/{terminal-verification.json,comparison.json,completion.json}, learned-seed0 outputs, and ood/{summary.json,verification.json}. Standard titled/untitled comparison PDFs and data CSV were saved through analysis.figures.save_figure.

Retained reporting failure: after training and both audits succeeded, compare.py failed on an unnecessary pandas import (the package is absent). The original script, traceback and failed postprocess-status.json remain unchanged. Separate compare_v2.py uses the plotting helper's supported list-of-records input and completed successfully without installing dependencies, retraining or repeating inference. completion.json records this correction and successful final artefacts; the earlier failed postprocessor status is historical evidence, not an incomplete training job. The evaluator's generic authorisation string quotes the preceding OOD request; current four-slot authority is explicitly recorded in launch.json and the prospective protocol.

Conclusion: the extra slot substantially improves ID fitting at the matched24k budget, but gives only a small OOD gain; it does not exceed the retained three-slot48k OOD result71.5820%, whose training budget differs. No compression, extra seed, final test-ID inference or replacement-consumer acquisition was performed. Compression/distillation back to three slots remains untried; the present outcome alone does not establish its benefit. All original datasets, models and negative outcomes are preserved. No task-related training remains active. The latest integrated suite remains261 passed; this configuration-only experiment additionally passed the real-RGB four-slot gradient preflight and terminal/evaluation audits, with no training source change.


## 25 October 2026 — Stage 2 development acquisition complete

Source commit38c3113 launched consumer2000/PID2492195 onCUDA0 and consumer2001/PID2492196 onCUDA1; both exited normally after2048 updates. Actual initialisation seeds are380983376 and466286503. Launch/config/script hashes and commands are retained in runs/object-selection-20261025-stage2-slots4-v1/launch.json. The four-slot producer and parent checkpoint remained unchanged, with no producer gradients, throughout both acquisitions. Fresh decoders include entirely new visual CNNs, code projections, scoring layers and Adam state. Every acquisition used train-fit only; each saw262144 training-record draws and all8736 canonical fit examples by the final checkpoint.

Complete5824-record ID accuracies for consumers2000/2001: at128 updates85.8345%/81.9025%; at512,96.8407%/97.7335%; at1024,98.8496%/99.5192%; at2048,98.9698%/99.2102% (5764/5824 and5778/5824). Means are83.8685%,97.2871%,99.1844% and99.0900% respectively. Both first exceed95% at the measured410-update checkpoint; these are first observed crossings on a sparse grid, not exact learning thresholds. The second decoder's1024 score exceeds its final score; all outcomes are retained and no checkpoint is selected. The original co-trained resident was5810/5824=99.7596% after24000 joint updates; that different training history is a reference, not a matched learning-speed control.

All16 declared acquisition checkpoints per decoder retain complete record IDs, targets, predictions, correctness arrays and decoder weights. The11 requested nominal ages0%,10%,...,100% map to updates0,205,410,614,819,1024,1229,1434,1638,1843,2048. Snapshots contain model state and provenance, without optimiser recovery or a differentiable training graph. No stage-specific producer objective has been applied to them. Each acquisition engine measured35131737374720 supported-operator FLOPs including production/evaluation (unsupported operations uncounted); times34.70s and33.89s include learning/evaluation/snapshot callbacks. Whole worker times41.20s and40.26s include setup. Original joint-training costs remain separately inherited. Extra evaluation/snapshot costs are explicit, so this is not training-only throughput.

The independent audit checks all32 checkpoint trial arrays against the actual ordered5824 validation targets, every model-file hash, strict reconstruction of every saved decoder, independent initial/final hashes, finite model tensors, exact2048 update counts, producer identity, source snapshots, current source/config hashes, parent checkpoint SHA and corpus manifest/image hashes. All checks pass. Evidence: runs/object-selection-20261025-stage2-slots4-v1/{summary.json,audit.py,acquisition-curves.pdf,acquisition-curves.titled.pdf,acquisition-curves.csv} and consumer-{2000,2001}/{acquisition.json,evaluation-records.json,snapshot-ages.json,snapshot-hashes.json,decoder-step-*.pt,step-*-trials.npz}. Figures use analysis.figures.save_figure. Latest integrated suite:262 passed in41.16s; no bound training implementation changed during the jobs.

This completes the two-consumer Stage2 development baseline for the selected four-slot seed0 encoder, superseding earlier statements that no selection acquisition curves exist. It establishes rapid acquisition under this recipe and this producer, with limited decoder-seed variation. It does not compare against other producer-training methods, establish the reset benefit, replace the five-generator/ten-consumer final campaign, or measure fresh-decoder OOD accuracy. No OOD/test-ID inference, Stage3 optimisation, compression, continuous acquisition control, or multi-age gradient objective ran. Those remain untried. In particular, the user's snapshot-gradient idea is documented prospectively and its decoder checkpoints are now available; implementation/evaluation of that new objective remains separate from this frozen-producer baseline. No task-related training remains active. Stay on main and preserve all earlier experiments.

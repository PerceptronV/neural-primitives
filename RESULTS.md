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


## 25 October 2026 — ordinary Stage 3 completed; reset arm underperforms

Both authorised arms completed all16384 added joint updates (40384 cumulative producer task updates). Workers2903599/2903600 exited normally. Persistent selected its fixed final16384 checkpoint; reset's highest resident ID score also occurred at16384, selected solely among the16 age1024 checkpoints with earliest ties. All previous candidate models, failures and diagnostics remain retained. No multi-age decoder objective was used and no Stage4 run started.

Selected resident ID scores: persistent5821/5824=99.9485%, reset5451/5824=93.5955%; the pre-Stage3 four-slot resident was5810/5824=99.7596%. Both no-code controls score832/5824=14.2857%. Full-ID distinct code counts are60 persistent and45 reset, compared with63 before continuation. Both pass the original80% competence/ten-point code-gap development thresholds, but that does not establish a reset benefit.

Paired fresh-decoder acquisition means (labels2000/2001, same initialisation hashes and fit-order seed scheme as Stage2): at32 updates, original22.2098%, persistent25.6525%, reset32.6408%; at128,83.8685%/83.7311%/75.1631%; at512,97.2871%/96.7376%/93.4581%; at1024,99.1844%/98.4718%/93.6899%; at2048,99.0900%/99.3647%/94.9519%. Final individual correct counts are5807/5767 for persistent and5518/5542 for reset, each out of5824. Reset improves the first few measured updates, but falls below both references by128 and remains worse at the long endpoint. Its final acquisition mean trails the persistent control by4.4128 percentage points. Mean normalised trapezoidal accuracy area on the common linear-update checkpoint grid is0.938892 original,0.936559 persistent and0.892885 reset. This AUC excludes the baseline's additional age checkpoints to keep the integration grid matched; it is descriptive, not a selection objective.

The fixed224-record class-balanced probe shows substantial reset-induced code drift and lost distinctions. Reset probe codes fall59→22 at4096 before recovering to43 at16384; persistent ends with59. At the last4096-update interval,84.8214% of reset probe programs change versus12.9464% persistent, unchanged by the best single global alphabet-label alignment. Final probe cross-task pairs sharing a code are37 reset versus0 persistent. These are probe statistics, not full-corpus collision counts or a per-slot alignment. Code changes are not explained merely by global symbol renaming. All195 sampled encoder gradients per arm are finite and nonzero after clipping; gradients did not stall at those sampled points. The evidence is consistent with harmful code drift/collisions under this reset recipe, but does not isolate their causal contribution or prove all reset schedules fail.

A reproducibility limitation is retained: the two update0 frozen-producer diagnostics used identical producer hashes, consumer initial hashes, learner seeds and sampler scheme, yet512-step means differed across the GPU workers (95.3297% persistent worker,96.1453% reset worker). Bitwise training determinism was not enforced, and the source of the cross-worker trajectory difference was not isolated. Do not claim identical seeds guaranteed identical learned trajectories. Subsequent diagnostic checkpoints also use their declared step-dependent seeds. Primary final assessments are paired by initial weights/seed, with two learners only; there is no cross-generator uncertainty estimate. The reset arm's lower late competence also prevents interpreting its earliest gain as faster learning of an equally competent interface.

Costs per arm:2097152 added joint record draws spanning9464 canonical fit+outer examples;16 decoder lifetimes in reset, with15 internal replacements plus the initial fresh decoder. Persistent ordinary training/probes/diagnostics took444.28s, reset452.52s. These include five two-learner512-update diagnostic rounds (5120 additional diagnostic-consumer updates per arm), taking122.75s/119.33s respectively. Each selected encoder then received4096 assessment-consumer updates (two2048-step learners). Whole worker times were511.32s and519.48s (about8.5–8.7min). Inherited24000-update Stage1 costs are recorded separately. Supported-operator training/probe/diagnostic FLOPs are350402037403648 persistent and355145597452288 reset; the common84994112143360 diagnostic subset is already included, not an extra total. Reset has16 full resident selections versus one in persistent, so equal joint-update budgets are not equal total compute. Unsupported operators remain uncounted.

Independent audit passes: unchanged parent/corpus/source/config bindings; matched initial producers and task-order seeds; all17 complete resident selection trial sets and checkpoints; correct fixed-age/earliest-best selection; selected model reconstruction and exact identity/no-code counts; all92 acquisition checkpoint trial sets (60 diagnostic,32 selected-assessment), ordered5824 actual targets and model hashes; paired assessment initialisations; unchanged producer codes at each of15 replacement instants; and finite recorded encoder gradients. The full265-test suite passed before launch, and no bound source changed during training. Evidence: runs/object-selection-20261025-stage3-slots4-v1/{summary.json,verification.json,audit.py,acquisition-comparison.pdf,acquisition-comparison.titled.pdf,acquisition-comparison.csv,interface-evolution.pdf,interface-evolution.titled.pdf,interface-evolution.csv}, per-arm training/summary/request files, all resident checkpoints, selected-resident trials, selected-acquisition curves and producer-diagnostics. Figures use analysis.figures.save_figure.

Stage3's basic development comparison is complete and negative overall for this constant1e-3/1024-reset configuration. Keep the persistent and original producer baselines; do not automatically replace them with the reset model or launch Stage4. No OOD or final test-ID inference was performed, so resident/fresh-decoder OOD for these new models remains unmeasured. The user-cancelled multi-age snapshot objective remains inactive; existing Stage2 age snapshots are preserved only as historical artefacts. Full five-generator/ten-consumer confirmation, continuous acquisition, compression, lower encoder learning rates, different reset lifetimes and explicit meta-training remain untried follow-ups. No task-related training remains active.


## 25 October 2026 — Stage 4 completed; early gain with lower late accuracy

The authorised final-loss Stage 4 run completed all 128 outer updates and 16,384 differentiable inner decoder updates in runs/object-selection-20261025-stage4-final-loss-slots4-v1/meta-seed0. Worker 2932669 exited after terminal status complete. Select the predeclared final outer update 128; no validation-driven checkpoint selection, cached multi-age objective, or Stage 3 reset warm start was used. The original competent four-slot Stage 1 producer remains the parent. Preserve this negative overall result and every previous experiment on main; no task-related training remains active.

Mean fresh-decoder ID validation accuracy, over the same two assessment initialisations (labels 2000/2001) and all 5,824 ordered validation records:

| Producer | 32 updates | 128 updates | 512 updates | 2,048 updates |
| --- | ---: | ---: | ---: | ---: |
| Original Stage 2 baseline | 22.2098% | 83.8685% | 97.2871% | 99.0900% |
| Stage 3 persistent | 25.6525% | 83.7311% | 96.7376% | 99.3647% |
| Stage 3 reset | 32.6408% | 75.1631% | 93.4581% | 94.9519% |
| Stage 4 final-loss meta | 29.3183% | 75.1889% | 90.2473% | 95.2438% |

Stage 4's final individual scores are 5,533/5,824 (95.0034%) and 5,561/5,824 (95.4842%). Both no-code controls are 832/5,824 (14.2857%). It improves the 32-update mean by 7.1085 percentage points over the original producer, but loses 3.8462 points at 2,048 updates. The descriptive trapezoidal accuracy area over the common linear-update grid is 0.884580, versus baseline 0.938892, persistent 0.936559 and reset 0.892885. This recipe does not improve overall acquisition or demonstrate faster learning at matched late competence. Both assessed decoders pass the original finite ID competence/code-gap development thresholds; that gate alone is not an acquisition benefit.

Full-ID code usage falls from the original 63 distinct messages to 48, despite aggregate marginal token entropy remaining 1.9923 bits. Lower code diversity accompanies the accuracy loss; its causal contribution has not been isolated. Every one of the 128 recorded encoder meta-gradients is finite and nonzero, and every encoder update changes parameters. Recorded post-clipping global norms range from 0.025535 to 0.9999997. Mean outer loss over the first/last 16 iterations falls from 1.938585 to 1.919688, with different learners/query batches each iteration; this is a training diagnostic, not evidence of improved validation acquisition. Differentiation is full higher-order through the declared Adam unroll, but the discrete code still uses the approximate softmax straight-through gradient.

The meta objective trains each new decoder for 32 updates at batch 16 (512 example visits), whereas the common assessment uses batch 128 (4,096 visits by update 32). This declared training/assessment difference, and the short optimisation horizon, limit interpretation of the early score. Longer inner horizons, matching inner/assessment batch sizes, and a separately declared competence-preservation objective are plausible untried follow-ups, not established remedies. The user-excluded multi-age snapshot objective remains inactive. Do not automatically launch these follow-ups or Stage 5.

Costs: 1,080.77 seconds (18.01 minutes) for meta-training, 262,144 inner example visits, and 122,942,918,754,304 supported-operation FLOPs including outer backward. Final acquisition takes 30.93/30.00 seconds and 32,863,552,339,968 supported-operation FLOPs per decoder, each with 2,048 updates and 262,144 visits covering all 8,736 canonical fit examples. Whole worker time is 1,146.72 seconds (19.11 minutes), including loading, training, assessment and controls. The separate no-optimiser preflight took 20.53 seconds; inherited original training remains 24,000 joint updates, 3,072,000 visits, 832.20 seconds and 393,929,704,538,112 supported-operation FLOPs. Stage 3 used eight times as many added task-example visits; these comparisons are not compute matched, and supported-operation FLOPs exclude unsupported operators.

All 266 integrated tests passed before launch. Terminal audit runs/object-selection-20261025-stage4-final-loss-slots4-v1/audit.py exited successfully: source/config/parent/corpus hashes, all 128 exact meta-iteration records, 512 distinct declared learner seeds, finite gradients/updates, producer-only final checkpoint, paired assessment initialisations, unchanged producer during assessment, and all 16 acquisition plus four identity/no-code ordered trial sets agree. Evidence is root verification.json and summary.json, worker training.json/summary.json, and all retained per-record arrays. acquisition-comparison and meta-training figures each have plain/titled PDFs and data CSV through analysis.figures.save_figure. Only one producer seed and two assessment decoders were tested; earlier cross-GPU trajectory variability remains a limitation. No new OOD or test-ID inference was performed, and no Stage 5 campaign was launched. This supersedes the earlier active-run status without rewriting it.


## 25 October 2026 — 128-step Stage 4 completed; longer horizon does not restore late competence

The authorised run in runs/object-selection-20261025-stage4-final-loss-h128-slots4-v1/meta-seed0 completed all 128 outer updates, 65,536 inner decoder updates and 1,048,576 inner example visits. Terminal status is complete; no OOM, restart or numerical failure occurred. Training took 4,426.25 seconds, and the whole worker took 4,501.36 seconds (75.02 minutes). The preflight measured 20.91 GiB peak CUDA allocation; this is the preflight peak, not a continuously measured full-run peak. The earlier 32-step experiment and all prior evidence remain preserved. No task-related training remains active.

Mean ID validation accuracy across the two paired assessment decoders, each trained from a new random initialisation with the encoder frozen:

| Producer | 32 assessment updates | 128 assessment updates | 512 assessment updates | 2,048 assessment updates |
| --- | ---: | ---: | ---: | ---: |
| Original Stage 2 baseline | 22.2098% | 83.8685% | 97.2871% | 99.0900% |
| Stage 4 inner horizon 32 | 29.3183% | 75.1889% | 90.2473% | 95.2438% |
| Stage 4 inner horizon 128 | 24.2102% | 79.8077% | 90.0240% | 95.1751% |

Fresh decoder means independently initialised and then trained, not evaluated only at random initialisation. Both assessment decoders receive all 2,048 Adam updates, batch 128, on train-fit. The initial mean is 14.5175%; final individual scores are 5,563/5,824 (95.5185%) and 5,523/5,824 (94.8317%). These are fixed-budget results, not a measured asymptotic learning ceiling. Both final no-code controls are 832/5,824 (14.2857%). No OOD or test-ID inference was performed.

The longer horizon improves mean accuracy at assessment update 128 by 4.6188 percentage points relative to the 32-step meta run, but is worse at update 32 and essentially unchanged at update 2,048 (minus 0.0687 points, with only two decoders). Descriptive common-grid linear-update AUC is 0.888294 versus 0.884580 for the shorter horizon and 0.938892 for the original producer. It does not establish an overall acquisition improvement over the original interface or restore its late competence. Full-ID distinct codes increase from the shorter horizon's 48 to 61 (original 63); more distinct observed codes alone does not ensure useful or stable category distinctions. Marginal token entropy is 1.9948 bits. No causal explanation is established.

All 128 recorded encoder gradients are finite/nonzero and all updates change parameters. Every post-clipping norm is approximately 1 (range 0.99999985–1.00000011), showing clipping is active throughout. Mean outer loss over first/last 16 iterations is 1.114339/1.050377 with changing learners/query batches; this does not establish validation benefit. The preflight unclipped norm was 431.374. Smaller producer steps, matching the inner/assessment batch recipe, assessing longer decoder training, and explicit competence preservation remain untried hypotheses. Do not automatically launch them, the cancelled multi-age objective, or Stage 5.

Supported-operation meta-training FLOPs are 474,561,925,611,520, about 3.86 times the 32-step run, with four times its inner example visits; this is not a compute-matched comparison. Final acquisition adds 4,096 decoder updates, 69.88 seconds and 65,727,104,679,936 supported-operation FLOPs in total. Separate preflight and inherited Stage 1 costs remain recorded in the request and earlier log. Unsupported operators are uncounted.

Terminal audit passed: source/config/parent/corpus hashes, all 128 iteration records and 512 distinct declared learner seeds, all four-by-128 exact unroll counts, finite gradients/nonzero encoder updates, final producer-only checkpoint, frozen assessment producer and paired initialisation hashes. All 16 acquisition checkpoint arrays and four final identity/no-code trial sets match the complete ordered 5,824 validation targets. Evidence: runs/object-selection-20261025-stage4-final-loss-h128-slots4-v1/{audit.py,verification.json,summary.json}, worker training.json/summary.json and retained arrays. Acquisition-comparison and meta-training figures each have plain/titled PDFs and data CSV produced through analysis.figures.save_figure. The configuration-only trial used unchanged scientific code; its focused Stage 4 test passed, and the preceding full suite had 266 passing tests. This remains one producer seed and two decoders with known cross-worker non-bitwise training variability; no confirmatory acquisition or OOD benefit is established. This terminal entry supersedes earlier active-run status without rewriting history.


## 25 October 2026 — continuous Stage 4 completed; no clear meta-learning gain

The source-bound continuous queue completed normally: parent worker 3647006 trained all 24,000 updates, resource worker 3662302 passed, meta worker 3665021 completed 128 outer updates and both before/after acquisition evaluations, and supervisor 3646885 reached complete. No OOM, numerical failure or restart occurred. Evidence remains under runs/object-selection-20261025-stage4-continuous-h128-d16-v1. This queue has no remaining training; do not restart it or overwrite earlier experiments.

The continuous resident parent scored 5,824/5,824 ID validation (100%) and its no-code control 832/5,824 (14.2857%). Parent training took 431.42 seconds, with 442.23 seconds for its worker excluding imports. The full four-by-128 preflight took 46.76 seconds including monitoring, used 20.9046 GiB peak CUDA allocation and 2,149.69 MiB sampled host RSS, and produced finite nonzero encoder gradients (unclipped global norm 18.924925) with unchanged producer weights. These are preflight peaks, not continuous full-run peak measurements.

Mean ID validation accuracy across two paired decoders, newly initialised and then trained with each frozen producer:

| Producer | 32 decoder updates | 128 decoder updates | 512 decoder updates | 2,048 decoder updates |
| --- | ---: | ---: | ---: | ---: |
| Continuous before meta-training | 61.5642% | 91.6896% | 98.1542% | 99.2531% |
| Continuous after meta-training | 62.2253% | 90.0584% | 97.0553% | 99.4248% |
| Discrete before meta-training | 22.2098% | 83.8685% | 97.2871% | 99.0900% |
| Discrete after 128-step meta-training | 24.2102% | 79.8077% | 90.0240% | 95.1751% |

The continuous final mean increases by 0.1717 percentage points, but the curves cross: meta-training is worse at 128 and 512 assessment updates. Descriptive normalised trapezoidal accuracy area on the common linear-update grid decreases slightly from 0.961494 to 0.960229 (discrete original 0.938892; discrete 128-step meta 0.888294). There is no clear overall acquisition benefit from this continuous meta-training recipe. Much of the continuous advantage already exists before meta-training. This compares raw continuous latents to normalised/quantised discrete ones, with different information capacity and no isolated quantisation-only causal claim.

Continuous baseline final individual scores are 5,818/5,824 (99.8970%) and 5,743/5,824 (98.6092%). After meta-training they are 5,802/5,824 (99.6223%) and 5,779/5,824 (99.2273%): one paired decoder worsens, the other improves. Both final no-code controls score 832/5,824 (14.2857%). The continuous channel correctly reports code_usage=null; no discrete message count applies. These are 2,048-update trained-decoder results, not random-initialisation performance or an asymptotic ceiling. Single producer seed/two decoders cannot establish a robust small improvement; earlier non-bitwise trajectory variability remains relevant. No new OOD or test-ID inference was performed.

All 128 meta-gradient records are finite/nonzero and every encoder update changes parameters. Post-clipping global norms range from 0.99999952 to 1.00000009; 128/128 are approximately at clip 1. First/last 16-iteration mean outer loss is 0.405994/0.421670 with changing learners and queries; no training-loss improvement is established by those windows. Removing the discrete gradient surrogate did not by itself produce a clear acquisition benefit in this trial. Additional producer seeds, lower producer learning rates, matching inner/assessment batch sizes, longer decoder assessment and alternative competence-preserving objectives remain untried, not established fixes. Do not automatically launch them or Stage5.

Meta-training took 4,322.02 seconds (72.03 minutes), with 65,536 inner decoder updates, 1,048,576 inner example visits and 474,561,925,611,520 supported-operation FLOPs. Baseline assessment cost 57.74 seconds and final assessment 64.37 seconds, each with 4,096 decoder updates, 524,288 visits and 65,727,104,679,936 supported-operation FLOPs. Whole meta worker time was 4,451.62 seconds; entire queue took approximately 82.6 minutes including parent/preflight/assessments. Parent costs remain separate: 3,072,000 joint visits and 391,647,651,889,152 supported-operation FLOPs. Unsupported operations remain uncounted. Inner batch16 versus assessment batch128 is unchanged from discrete; these are matched nominal meta budgets, not a claim of identical total wall cost.

Terminal audit exited successfully. It verifies queue and worker source/config/corpus/parent bindings, competent resident controls, all 128 exact meta-iteration records and 512 learner seeds, finite encoder updates, continuous producer-only checkpoint, unchanged producers during all assessments, and paired initial consumer hashes. All 32 before/after acquisition checkpoint trial sets plus two resident and four final identity/no-code trial sets agree with the complete ordered 5,824 validation targets. Evidence: root audit.py, verification.json and comparison-summary.json; the supervisor's original summary.json is preserved. Acquisition-comparison and meta-training figures each have plain/titled PDFs and CSV via analysis.figures.save_figure. All 267 integrated tests passed before launch; no bound scientific source changed. This terminal entry supersedes earlier active-queue status without rewriting it.


## 25 October 2026 — frozen Stage 4 OOD results complete

The explicitly authorised evaluation completed all eight frozen encoder/decoder pairs on all 1,024 test_ood records (128 per held-out category). Every decoder was already trained for 2,048 train-fit updates; no OOD adaptation, optimisation or checkpoint selection occurred. Root runs/object-selection-20261025-stage4-ood-v1 contains request/config/checkpoint/source bindings, ordered record IDs, all per-decoder identity/no-code/channel arrays, category counts, reports, summary.json and verification.json. No test-ID inference occurred. Earlier unevaluated statements remain history and are superseded only for these eight declared pairs.

| Interface | Decoder 2000 | Decoder 2001 | Mean OOD accuracy |
| --- | ---: | ---: | ---: |
| Continuous before meta | 987/1,024 (96.3867%) | 980/1,024 (95.7031%) | 96.0449% |
| Continuous after 128-step meta | 959/1,024 (93.6523%) | 899/1,024 (87.7930%) | 90.7227% |
| Discrete before meta | 485/1,024 (47.3633%) | 485/1,024 (47.3633%) | 47.3633% |
| Discrete after 128-step meta | 505/1,024 (49.3164%) | 566/1,024 (55.2734%) | 52.2949% |

Continuous meta-training reduces mean OOD accuracy by 5.3223 percentage points, with both paired decoders worse (minus 2.7344 and 7.9102 points). This contrasts with its small mean ID final gain. Discrete meta-training improves mean OOD by 4.9316 points, with both decoder scores higher, but remains substantially below continuous and had reduced ID competence. These are one producer seed/two trained decoders, not a replicated causal or statistical confirmation. The continuous baseline is strongest among these frozen pairs. Raw continuous versus normalised/quantised discrete differs in both normalisation and channel capacity; do not isolate a quantisation mechanism from this comparison.

Largest continuous category-level decline is yellow 55mm cubes (c2s2h2), mean 90.2344% before versus 66.7969% after meta-training. Yellow 55mm octahedra fall 100% to 97.6563%; yellow 65mm octahedra 96.8750% to 90.6250%; green 55mm octahedra 92.5781% to 84.3750%; green 65mm octahedra 88.6719% to 86.3281%. Yellow 65mm cubes and both green cube sizes remain 100% in this finite OOD set. All class-level outcomes remain saved; no failures were removed.

No-code counts, decoder2000/2001 respectively: continuous before 24/24, continuous after 32/80, discrete before 176/272, discrete after 184/224, each out of1,024. These are observed controls and must not be replaced by the 1/7 uniform-random expectation: a trained decoder without its code need not choose objects uniformly on the OOD subset. Mean no-code accuracies are 2.3438%, 5.4688%, 21.8750% and 19.9219% respectively. These results use independently trained replacement decoders and are not directly interchangeable with earlier resident-decoder OOD figures (e.g. the original four-slot resident 71.0938% or older 12-value continuous resident 92.1875%).

Evaluation and figure production completed without error; the recorded evaluation window was 7.79 seconds excluding setup/provenance checks. Ruff/whitespace checks passed. An independent array audit verified all 16 ordered identity/no-code prediction arrays, exact target agreement, finite channel values, individual/mean accuracies, class totals, and unchanged checkpoint/source hashes. The existing 267-test full-suite pass remains the latest integrated run; no model/training source changed for this read-only evaluation. Figures are ood-comparison.pdf, ood-comparison.titled.pdf and ood-comparison.csv via analysis.figures.save_figure. Ranges across two decoders are descriptive, not confidence intervals. OOD was already exposed during prior development and is now further exposed by these comparisons; subsequent tuning is exploratory. No new training or Stage5 run was launched. Potential next investigations include producer drift and why the continuous yellow-small-cube decision worsened, but neither mechanism is established and no follow-up is automatically authorised.


## 26 October 2026 — longer Stage 2 decoders complete; small mixed OOD change

Both original-encoder Stage2 diagnostic workers (1549739/1549740) completed all8,192 decoder updates normally. The original four-slot discrete producer stayed frozen with unchanged hash; no producer/meta update occurred. Namespace runs/object-selection-20261026-stage2-slots4-8192-v1. The user's corrected priority is OOD accuracy, superseding the brief ID-perfection selection.

Final ID scores are5,800/5,824=99.5879% and5,805/5,824=99.6738%, mean99.6308%. In these same trajectories, update2,048 meanID is99.3647%, versus historical2,048 mean99.0900%. Initial producer/decoder states and sampler namespaces match the historical baseline, but realised trajectories are not bitwise identical; preserve this known reproducibility limitation rather than treating the difference as a budget effect.

Frozen OOD outcomes, all1,024 records per decoder:

| Assessment | Decoder2000 | Decoder2001 | Mean |
| --- | ---: | ---: | ---: |
| Historical replacement decoders,2,048 updates | 485 (47.3633%) | 485 (47.3633%) | 47.3633% |
| New trajectories at2,048 updates | 540 (52.7344%) | 550 (53.7109%) | 53.2227% |
| Same new trajectories at8,192 updates | 577 (56.3477%) | 537 (52.4414%) | 54.3945% |

The within-trajectory mean OOD gain from2,048 to8,192 is only1.1719 percentage points: decoder2000 gains3.6133 points, decoder2001 loses1.2695. The larger7.0313-point contrast with the historical47.3633% is confounded by realised trajectory variation and must not be described as the causal effect of fourfold training. Longer decoder training improves lateID but does not restore the original resident decoder's728/1,024=71.0938% OOD, nor establish a robust replacement-decoder OOD gain. The resident and replacement scores share a frozen producer but evaluate different trained decoders. A fixed budget is not an asymptotic ceiling, and these observations do not prove the representation alone is responsible.

No-code OOD counts at2,048 are208/248, and at8,192 are336/344 (decoder2000/2001), all out of1,024. These are retained observed controls, not the uniform-random1/7 expectation. All failures and per-category reports remain saved. Neither intermediateID nor OOD selected the endpoint. No test-ID inference occurred.

Each decoder used1,048,576 inner-fit record visits covering all8,736 canonical fit examples, versus262,144 visits for the historical2,048 budget. Training/evaluation costs were122.43/121.14 seconds and127,484,885,549,056 supported-operation FLOPs per decoder; worker times129.46/127.52 seconds. Inherited24,000-update producer training remains separate. The additional within-run2,048 OOD control was registered after observingID trajectory differences and before its OOD inference; it is a diagnostic control, not a new selection rule.

Terminal audit passed all36 complete ID trial sets and decoder-snapshot hashes, all eight OOD identity/no-code arrays across the two ages, actual ordered targets, initialisation pairing, frozen producer and unchanged parent/source hashes. Evidence: root audit.py, verification.json, summary.json; consumer acquisition.json/snapshots; ood and ood-at2048 request/report/summary files. OOD figures for both ages have plain/titled PDFs and CSV via analysis.figures.save_figure. Ruff/whitespace checks passed; no training/model code changed, and the latest full integrated suite remains267 passing tests. The OOD evaluator's only extension is an explicit expected decoder age with backward-compatible2,048 default. All requested diagnostic work is complete; no task-related training remains active. OOD/code-consistency diagnosis and separately labelled decoder schedules are potential next experiments, not established fixes; no further meta-learning is planned under the user's current direction.


## 26 October 2026 — exact shape-colour-size oracle completed; high OOD competence

Both requested oracle decoder controls completed all8,192 updates normally (workers1562122/1562124 onCUDA0/1). The fixed parameter-free language is exactly three one-hot slots in shape/colour/size order, using true goal factors; candidate inputs remain RGB only. Every evaluated code was independently checked against corpus factors reordered[2,0,1]. No learned encoder, producer update, meta-learning, candidate-label supervision or OOD adaptation occurred. All earlier learned/discrete/continuous experiments remain retained on main. Namespace runs/object-selection-20261026-stage2-shape-colour-size-oracle-v1; no training remains active for this control.

| Decoder training updates | Oracle ID mean | Oracle OOD mean | Learned discrete replacement OOD mean |
| --- | ---: | ---: | ---: |
| 2,048 | 98.9011% | 85.9375% | 53.2227% |
| 8,192 | 100.0000% | 97.6563% | 54.3945% |

Learned-discrete comparators are the two fixed ages from the latest same-trajectory Stage2 budget diagnostic, not the historical47.3633% run. Oracle improves meanOOD over those controls by32.7148 percentage points at2,048 and43.2617 points at8,192. This is a privileged perfect-factor diagnostic, with the declared smaller12-value input projection versus16 for the learned four-slot interface; parameter count is65,345 versus65,601. Seeds/sampler namespaces are matched, but complete initial weights are not identical because projection shapes differ. Do not label it a pure quantisation-only intervention.

Individual oracle outcomes (decoder2000/2001): at2,048, ID5,728/5,824=98.3516% and5,792/5,824=99.4505%; OOD864/1,024=84.3750% and896/1,024=87.5000%. At8,192, both ID5,824/5,824=100%; OOD976/1,024=95.3125% and1,024/1,024=100%. Both seeds improveOOD with additional training under the exact factor language. No-code ID is832/5,824 for both decoders at both ages. No-code OOD is200/1,024 for both at2,048 and144/1,024 versus128/1,024 at8,192. All records/failures remain retained; no checkpoint was selected fromID orOOD outcomes.

The48 remaining finalOOD failures all belong to decoder2000:24 yellow55mm octahedra,8 yellow65mm cubes,8 green65mm cubes and8 green65mm octahedra. Its other four categories are128/128; decoder2001 is128/128 in all eight categories. These are finite1,024-record results with two independently trained decoders;100% for one decoder is not a universal guarantee.

Interpretation: the existing candidate-image CNN/MLP decoder family can generalise very well to the held-out combinations when given an exact disentangled goal description. Poor learned-discrete OOD is therefore not an unavoidable capacity ceiling of this decoder family. This strengthens the case to investigate the learned goal encoder, code information/content and code-to-decoder compatibility. It does not isolate goal-image perception errors from code organisation, remove the supervision advantage of the oracle, or prove decoder training never contributes (one oracle decoder retains48 errors). No additional learning intervention is launched automatically. Candidate follow-ups are diagnosis of learned factor information/consistency and a separately labelled learned prediction of the oracle factor code; the latter would be supervised, not an unsupervised language-discovery result.

Costs: each decoder trained on1,048,576 fit record visits covering all8,736 canonical fit examples. Acquisition/evaluation took108.99/108.59 seconds with120,489,344,385,024 supported-operation FLOPs per decoder. Whole worker times including finalID/OOD controls were120.55/120.25 seconds. Oracle has zero trainable parameters, no inherited encoder-training budget, but privileged semantic supervision must be acknowledged. Unsupported operations remain uncounted. Full269-test suite passed before launch in46.98s; no existing model/data/training source changed.

Terminal audit passed all36 complete ID trial sets and decoder snapshots,16 final ID/OOD identity/no-code prediction sets, exact per-record shape-colour-size codes, counts/category totals, independently reconstructed consumer hashes, initialisation seeds, unchanged zero-parameter oracle and source/config/corpus bindings. Evidence: root audit.py, verification.json, summary.json, per-consumer acquisition/summary files, all snapshots and controls-{2048,8192}/{val_id,test_ood}. OOD comparison figures are plain/titled PDFs with CSV via analysis.figures.save_figure. Final test-ID remains unevaluated. OOD has been exposed throughout development, so this is diagnostic development evidence rather than confirmatory held-out inference. The requested control is complete; no Stage3/4/5 or further training was launched.


## 26 October 2026 — continuous8,192-step decoder comparison complete

The requested continuous decoder-budget comparison completed normally: workers1568072/1568073 trained8,192 updates with the original pre-meta continuous16-value producer frozen. Both fixed2,048/8,192 OOD evaluations and the terminal audit passed. No encoder update, meta-learning or OOD adaptation occurred. Namespace runs/object-selection-20261026-stage2-continuous-d16-8192-v1. This task has no remaining training; preserve all prior runs.

| Frozen interface | Mean OOD at2,048 updates | Mean OOD at8,192 updates | Mean ID at8,192 |
| --- | ---: | ---: | ---: |
| Continuous, new same trajectories | 94.3848% | 97.3633% | 99.8970% |
| Exact shape/colour/size oracle | 85.9375% | 97.6563% | 100.0000% |
| Learned four-slot discrete, longer-run trajectories | 53.2227% | 54.3945% | 99.6308% |

Continuous individualOOD scores (decoder2000/2001) are1,002/1,024=97.8516% and931/1,024=90.9180% at2,048;979/1,024=95.6055% and1,015/1,024=99.1211% at8,192. The mean increases2.9785 percentage points with additional training, but one decoder worsens2.2461 points while the other improves8.2031. Continuous finalID scores are5,813/5,824=99.8111% and5,823/5,824=99.9828%. No-code OOD counts are24/24 at2,048 and24/40 at8,192, each out of1,024. Retain all outcomes; fixed final ages were not selected by performance.

At8,192, continuous meanOOD is0.2930 percentage points below the oracle's97.6563%, with continuous individual95.6055%/99.1211% versus oracle95.3125%/100%. It did not score higher in this finite comparison, but two-seed ranges overlap strongly and these results do not establish a robust ranking. Both are far above learned-discrete54.3945%. Oracle has privileged factor labels and a12-input projection; continuous learns16 raw latent values and inherits24,000 producer-training updates, so their supervision/capacity/cost are not identical.

The new continuous2,048 mean94.3848% differs from the historical before-meta96.0449% despite verified matching initial producer/decoder hashes and seed/sampler namespaces. Bitwise training was not enforced and the source of realised trajectory variation remains unisolated. Use the within-run2,048/8,192 comparison for the longer-training diagnostic rather than attributing cross-run differences solely to budget. This variability also limits confidence in sub-percentage mean differences between interfaces.

Oracle error explanation remains bounded by evidence: decoder2001 already reached100% OOD; decoder2000's48 errors are six distinct board/goal-category decisions repeated across eight goal views, each with the exact same correct oracle factor code. Retained predictions show24 size+shape mismatches,8 colour-only,8 shape-only and8 colour+size. A perfect message does not make the candidate-image CNN and joint scorer exact; the remaining failure is downstream in image/code matching. These observations do not separate visual recognition from scoring or establish the unique training cause. Learned initialisation/trajectory dependence is supported by the different seed outcomes, not a proof that simply extending every run reaches100%. Evidence: runs/object-selection-20261026-stage2-shape-colour-size-oracle-v1/error-diagnosis-20261026.json.

Costs per new continuous decoder:8,192 updates,1,048,576 train-fit visits covering8,736 canonical fit examples,65,601 parameters, and127,484,885,549,056 supported-operation FLOPs. Acquisition/evaluation times116.39/116.54 seconds; worker times123.72/123.64 seconds. Original24,000-update continuous producer costs remain inherited and separate. OOD inference costs are recorded in each evaluation summary; unsupported FLOPs remain uncounted. The new frozen-continuous acquisition regression passed in3.87s; Ruff/whitespace checks pass. Latest full integrated run remains269 passing tests from the oracle implementation; no claim of a newly run270-test suite is made. No existing model/training source changed.

Audit passed all36 ID trial sets and snapshot hashes, all eight OOD identity/no-code arrays across both ages, exact targets/means/counts, actual initialisation pairing and unchanged source/parent/producer bindings. Evidence: root audit.py, verification.json, summary.json, per-consumer acquisition/checkpoints and ood-at2048/ood evaluation artefacts. three-interface-comparison and both OOD evaluations have plain/titled PDFs and data CSV via analysis.figures.save_figure. All older evidence remains preserved; no test-ID inference or further experiment was launched. This is development evidence on a previously exposed OOD partition, not confirmatory cross-generator inference.


## 26 October 2026 — ten-seed oracle/continuous replication complete

All sixteen additional decoder runs completed normally, giving ten seeds (2000–2009) per condition with the four prior runs retained unchanged. Supervisor PID 1589770 and both lanes reached complete; no failed, censored, omitted or replacement seeds. Each decoder trained for 8,192 updates with the fixed oracle or frozen original pre-meta continuous producer. No producer optimisation, meta-learning, OOD adaptation or test-ID inference occurred.

| Interface | Mean OOD at 2,048 | Mean OOD at 8,192 | Sample SD at 8,192 | Final OOD range | Perfect decoders | Mean final ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| oracle | 90.7812% | 96.8750% | 2.4978 pp | 91.4062–100.0000% | 1/10 | 100.0000% |
| continuous | 94.4824% | 97.5293% | 1.5122 pp | 95.2148–99.6094% | 0/10 | 99.9262% |

All per-seed OOD counts below have denominator 1,024; columns are fixed ages 2,048 / 8,192. These are complete retained trajectories, with no best-checkpoint selection.

| Decoder seed | Oracle correct | Continuous correct |
| --- | ---: | ---: |
| 2000 | 864 / 976 | 1002 / 979 |
| 2001 | 896 / 1024 | 931 / 1015 |
| 2002 | 864 / 936 | 904 / 981 |
| 2003 | 880 / 1008 | 992 / 1020 |
| 2004 | 944 / 1000 | 919 / 1008 |
| 2005 | 1016 / 976 | 1003 / 975 |
| 2006 | 952 / 984 | 1003 / 1004 |
| 2007 | 952 / 992 | 1000 / 997 |
| 2008 | 984 / 1016 | 971 / 1003 |
| 2009 | 944 / 1008 | 950 / 1005 |

Longer training improves oracle mean OOD by 6.0938 percentage points and continuous by 3.0469 points. Nine oracle seeds improve and one worsens; seven continuous seeds improve and three worsen. Even an exact factor message does not guarantee monotonic OOD improvement or a perfect learned image/scoring decoder. All ten oracle decoders achieve 100% ID at the final age, but only one reaches 100% on this finite OOD set.

Continuous has a 0.6543-point higher final mean and lower observed seed variability in this sweep. This modest gap does not establish general superiority: the sample varies decoder seeds only, conditional on one continuous encoder and one already exposed OOD corpus. Oracle receives privileged factors and has a 12-input projection (65,345 parameters), versus 16 continuous values (65,601 parameters) and inherited encoder-training costs. The results support high OOD competence for both interfaces under this decoder recipe, while neither achieves reliable 100% across seeds. They do not isolate the cause of the much poorer learned-discrete interface or validate a new meta-learning method.

Terminal audit passed all 360 complete ordered ID trial sets and snapshot hashes, 120 ID/OOD identity/no-code prediction arrays, distinct initial decoder hashes within each condition, exact oracle codes, actual seed labels and unchanged source/config/corpus/producer bindings. All twenty declared acquisitions and both fixed OOD ages are present. The queue stopped normally after aggregation. Latest full integrated check: 271 tests passed in 46.91s; no bound scientific source changed during the queue.

Additional costs: sixteen new decoders, 131,072 optimiser updates and 16,777,216 train-fit record visits. Each saw all 8,736 canonical fit examples. Historical four-decoder costs remain separate, as do the continuous parent's 24,000 training updates; oracle uses semantic supervision rather than encoder training. The complete two-GPU queue took 23.89 minutes, including process startup, data verification/loading, ID/OOD evaluations and terminal audit. Supported-operation FLOPs per new decoder were 120,489,344,385,024 for oracle and 127,484,885,549,056 for continuous; unsupported operations remain uncounted.
New oracle acquisition/evaluation worker time: mean 157.53s, range 124.81–174.95s; additional post-training controls/startup are included in the queue wall time.
New continuous acquisition/evaluation worker time: mean 144.80s, range 128.84–161.86s; additional post-training controls/startup are included in the queue wall time.

Evidence: runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1/{request.json,status.json,summary.json,verification.json}, each consumer acquisition/checkpoints/evaluation arrays and per-command logs. seed-comparison.pdf, seed-comparison.titled.pdf and seed-comparison.csv were generated through analysis.figures.save_figure. The ten-seed comparison includes two retained historical seeds per condition; a future agent must not rerun those selectively. The requested replication is complete; no further training or architectural intervention has been launched.


## 26 October 2026 — four-slot disentanglement analysis complete

The original pre-meta four-slot producer was analysed without weight updates. Unique goal sample sizes are1,344 train-fit,448 ID (56×8) and64 OOD (8×8). The balanced all64-category association table uses512 images, with eight views/category; this prevents repeated candidate boards from inflating the goal-code sample. No test-ID model inference occurred. Checkpoint/source/corpus identities and unchanged producer hashes passed.

The learned representation is strongly distributed/mixed across slots rather than aligned as one factor per slot. On the balanced64-category grid, the fraction of each factor's entropy explained by a single slot (normalised mutual information, not classification accuracy) is:

| Slot | Colour | Size | Shape |
| --- | ---: | ---: | ---: |
| 1 | 7.60% | 23.11% | 8.35% |
| 2 | 31.07% | 5.83% | 4.36% |
| 3 | 18.13% | 15.21% | 5.43% |
| 4 | 12.65% | 19.31% | 5.58% |

A perfectly aligned oracle would have one100% entry for each factor and zero dependence on unrelated factors in this balanced factorial grid. The ID-only table agrees qualitatively: best single-slot fractions are30.41% colour,24.65% size,7.41% shape. Thus the mixing is not exclusively caused by adding OOD categories. Full hard messages can still be informative even though individual slots are poorly aligned.

Comparing category-modal codes for pairs differing in exactly one factor (96 pairs/factor across64 categories), colour changes2.6563 slots on average, size2.4583 and shape2.3333. These are descriptive category comparisons, not nuisance-matched causal interventions. ID category modal agreement is95.0893%, with46/56 categories using exactly one code across all eight views; OOD agreement is90.625%, with4/8 single-code categories. Across the balanced64 categories,50 have one code and modal agreement is94.5313%. Therefore viewpoint instability is present but does not explain away the pervasive cross-factor mixing.

Fit-only probes distinguish recoverability from factor alignment. A whole-code lookup fitted to train-fit goals recovers ID colour/size/shape at99.7768%/97.0982%/99.5536% (99.7768% code coverage). A fixed ridge linear probe of concatenated one-hot slots reaches only77.6786%/61.1607%/56.9196%, and17.8571% for all three factors jointly. On OOD its accuracies are3.125%/75%/26.5625%, with0% jointly. No OOD labels fitted either probe. The full-code lookup covers51.5625% of OOD images; counting unknown codes as errors its colour/size/shape accuracies are3.125%/14.0625%/12.5%. Low probe scores are diagnostics, not proof that arbitrary nonlinear recovery is impossible. Within OOD alone colour is recoverable from the code, so the poor transfer of the ID-fitted colour mapping shows changed code semantics across combinations rather than total loss of all colour information.

There is nevertheless actual information loss: OOD uses only7 messages over8 categories. Using all observed OOD labels posthoc, the best message-only category classifier can recover at most62.5% of the64 goal images; factor-specific empirical ceilings are100% colour,87.5% size and70.3125% shape. These are descriptive finite-set upper bounds, not trained/held-out accuracy. The real selection decoder also sees candidate boards, so62.5% is not its selection ceiling. Grouping identical ordered candidate-image boards and identical messages gives137 unavoidable conflicting-target errors out of1,024 OOD records, a selection ceiling of86.6211% for any deterministic decoder using these fixed inputs. ID has12 unavoidable conflicts out of5,824 (ceiling99.7940%). This independently reproduces the earlier137-error floor. It does not explain all the observed54.3945% replacement-decoder accuracy: decoding/generalisation still contributes additional error.

Concrete aliases: green65mm cubes and green65mm octahedra both produce0010 in8/8 OOD views; that code is also used by ID blue55mm spheres. Yellow55mm cubes produce0301 in8/8 views; yellow55mm and65mm octahedra use0301 in6/8 and7/8. Yellow65mm cubes predominantly use0302, also observed for ID red65mm cubes. Such collisions and changes in factor meaning make the learned language unlike the exact shape/colour/size oracle. The result supports investigating how the encoder learns a compositional message, rather than treating all OOD errors as inadequate decoder training. Eight slots may help capacity but do not by themselves enforce factor alignment.

Evidence: runs/object-selection-20261026-disentanglement-slots4-v1/{summary.json,request.json,status.json}, unique-image code arrays and train-fit probe weights/predictions. Local class-code-grid.html includes all64 combinations, every observed code, per-view counts and OOD shading; no upload. slot-factor-information.pdf/.titled.pdf/.csv were generated via analysis.figures.save_figure, with a PNG preview. The two synthetic regression tests passed in1.10s. The eight-slot training queue remains active; this completed analysis does not establish its outcome.


## 26 October 2026 — eight-slot experiment and comparative disentanglement complete

Supervisor1707429 completed normally; the fresh eight-slot seed0 producer/consumer reached24,000 joint updates, resident ID/OOD evaluation completed, both frozen-producer replacement decoders completed8,192 updates, and fixed2,048/8,192 OOD evaluations completed. No task-related training remains active. Preserve all earlier models and outcomes; no further training/compression/meta-learning has launched. Namespace runs/object-selection-20261026-balanced-discrete-slots8-24k-v1. Checkpoint SHA2562ab33e4ac0d1a54e088b993c76263a58b20ebc70197c757f68724fe9edfb24f0; producer hash98294748b84029745a851db6d1dcf49e622d901cbf08009634e9f59d43642287.

| Metric | Four slots | Eight slots |
| --- | ---: | ---: |
| Resident ID | 99.7596% | 100% |
| Resident OOD | 71.0938% | 81.7383% |
| Mean replacement ID at8,192 | 99.6308% | 99.8111% |
| Mean replacement OOD at2,048 | 53.2227% | 63.2813% |
| Mean replacement OOD at8,192 | 54.3945% | 71.5332% |

Resident eight-slot OOD is837/1,024, a10.6445-point gain over728/1,024. Eight-slot replacement decoder2000/2001 OOD counts are636/660 at2,048 and693/772 at8,192, each out of1,024; final individual67.6758% and75.3906%. Mean replacement OOD improves17.1387 points over the retained matched four-slot trajectories. Final ID is5,814/5,824 and5,812/5,824. Both new decoder trajectories improve OOD with additional training. Resident no-code ID/OOD is832/5,824 and128/1,024; replacement no-code OOD counts are16/32 at2,048 and40/56 at8,192. All cases and fixed checkpoints remain retained. These are one encoder seed and two decoder seeds, not cross-generator evidence; parameter shapes/initial weights differ. The32-value eight-slot consumer has66,625 parameters versus65,601 for four slots. The eight-slot result remains well below the previously measured continuous97.5293% ten-decoder mean, whose sample size and input dimension differ.

Eight-slot semantic analysis completed with the same frozen-model protocol and exactly the same unique goal images. ID uses68 observed messages (four slots63) and OOD17 (four slots7). Within the observed OOD partition, no message is shared by different object categories: message-only empirical category recovery ceiling is100% versus62.5% for four slots. No identical-board/code conflicting-target groups remain on ID or OOD, versus12/137 conflicting records for four slots. The old86.6211% OOD ceiling therefore no longer applies to this eight-slot representation. Absence of observed collisions does not guarantee the decoder will learn an accurate mapping or establish universal separability.

The eight-slot language is still not factor-aligned. On the balanced64-category grid, the best individual-slot normalised information is37.31% for colour (slot5),19.36% for size (slot7),16.64% for shape (slot4), rather than100% oracle alignment. A one-factor category-modal change alters5.4271/8 slots for colour,4.3438/8 for size,4.2604/8 for shape. Absolute Hamming counts must not be compared without accounting for the doubled slot count. ID view/modal consistency is94.6429% (46/56 single-code categories), but OOD consistency falls to75% (2/8 single-code categories), versus90.625% for four slots. More messages reflect both improved category separation and extra view dependence.

ID-fit linear factor-probe accuracies for the eight-slot message are88.3929% colour,81.6964% size,78.3482% shape on ID, and50%/26.5625%/20.3125% on OOD. Joint factor accuracy is55.3571% ID and0% OOD. No OOD labels fitted the probes. A full-message fit lookup has35.9375% OOD coverage, with unseen messages counted as errors. The balanced combined64-category message-only recovery ceiling is95.3125%, despite100% within ID alone and within OOD alone: some codes alias between ID and OOD categories. Thus more capacity preserves more goal distinctions, but semantic relationships learned on ID still do not transfer cleanly. Probe failures alone do not rule out arbitrary nonlinear factor recovery, and the observations do not isolate a unique cause of the remaining decoder error.

Interpretation: eight slots substantially improve both resident and replacement OOD and remove the measured within-OOD information-loss obstacle. They do not discover a clean shape/colour/size language. Original four-slot mixing/collisions and new eight-slot ID/OOD semantic shifts support investigating compositional training rather than assuming capacity alone solves generalisation. No additional intervention is authorised/launched by this finding. The conditional comparisons remain exploratory on the repeatedly exposed OOD set; no test-ID inference occurred.

Independent terminal audit passed: all26 Adam states at24,000, exact checkpoint/recovery parameter equality and finite values, final LR1e-4, unchanged source/corpus binding, complete ordered resident and replacement OOD identity/no-code targets/predictions, all36 acquisition snapshots, and exact agreement between independent CPU unique-image analysis and every GPU OOD message across resident and four decoder evaluations. Twelve complete control arrays were checked in addition to the36 acquisition snapshots. Latest integrated suite:273 tests passed in47.22s. No bound scientific source changed during the queue.

Costs: joint training made3,072,000 record visits across9,464 canonical fit+outer examples in508.12s (whole worker518.15s), with393,968,519,675,904 supported-operation FLOPs. Each new decoder made1,048,576 fit visits across8,736 canonical examples and127,491,757,391,872 supported FLOPs; acquisition/evaluation times137.80/215.97s (whole workers144.69/223.25s). Queue wall time13.12 minutes. GPUs had unrelated workloads, so timing differences are not a controlled speed comparison. Inherited producer costs remain separate from decoder costs; unsupported operations remain uncounted.

Evidence: experiment root summary.json, comparison.json, terminal-verification.json, audit.py, source bindings, recovery/checkpoints and all retained prediction arrays. capacity-comparison.pdf/.titled.pdf/.csv use analysis.figures.save_figure. Analysis roots runs/object-selection-20261026-disentanglement-slots{4,8}-v1 contain per-image codes, train-fit probe weights/predictions, summaries, standard association PDFs/CSV/PNG and local class-code-grid.html for all64 combinations. No uploads. The requested disentanglement investigation and eight-slot experiment are both complete.


## 26 October 2026 — eight-slot alphabet-eight experiment complete

Supervisor2338163 completed all stages normally: joint worker2338230 trained24,000 updates, both replacement decoders trained8,192 updates, fixed OOD evaluations completed and the same frozen-model disentanglement analysis completed. No failed/censored/replaced runs or omitted cases. All task-related workers have finished; do not restart. The superseded16-slot suggestion was never launched. Namespace runs/object-selection-20261026-balanced-discrete-slots8-alphabet8-24k-v1. Checkpoint SHA25642fb4c2fa34b997a8f53880ee48575876e1c7ebc937b12f0e0c2454c9a72dca2.

| Metric, eight slots in both models | Alphabet4 | Alphabet8 |
| --- | ---: | ---: |
| Jointly trained decoder ID | 100% | 100% |
| Jointly trained decoder OOD | 81.7383% | 76.2695% |
| Mean replacement ID at8,192 | 99.8111% | 99.9571% |
| Mean replacement OOD at2,048 | 63.2813% | 65.6738% |
| Mean replacement OOD at8,192 | 71.5332% | 66.7969% |

The larger alphabet reduces resident OOD by5.4688 percentage points and final replacement mean by4.7363 points in this single-encoder comparison. Resident OOD is781/1,024 versus837/1,024. Replacement decoder2000/2001 at2,048 score665/680 correct; at8,192 score722/646, each out of1,024 (70.5078%/63.0859%). One improves with additional training and one worsens; retain both fixed ages. Mean within-run OOD gain from2,048 to8,192 is1.1230 points. Against the same labels under alphabet4, decoder2000 improves2.8320 points while2001 worsens12.3047 points. This is mixed seed behaviour, not evidence that a larger alphabet universally hurts. Final ID counts are5,821/5,824 and5,822/5,824. Resident no-code ID/OOD counts832/5,824 and64/1,024; replacement no-code OOD56/72 at2,048 and56/48 at8,192. No endpoint was selected by ID/OOD performance.

The added capacity does not solve semantic transfer. ID codes increase68→86; OOD codes17→20. OOD category-modal view agreement drops75%→62.5%, indicating greater observed view dependence. The message-only empirical OOD category-recovery ceiling is98.4375% versus100%; two identical-board/code conflicting-target records remain out of1,024, giving a99.8047% empirical selection ceiling. Thus collisions cannot account for most of the observed33.2031% mean replacement error. The combined64-category message-only ceiling rises95.3125%→96.2891%, but ID/OOD semantic aliases remain.

Factor probes were fitted only to train-fit unique goal images with unchanged fixed ridge1e-3. Alphabet8 ID factor accuracy is99.5536% colour,87.7232% size,95.7589% shape, and85.0446% for all factors jointly (alphabet4 joint55.3571%). OOD accuracy is75% colour,10.9375% size,26.5625% shape, and0% jointly; alphabet4 also had0% joint. This illustrates that easier factor recovery on ID does not guarantee semantic transfer. Individual-slot normalised information on the balanced64-category grid reaches44.19% colour,22.98% size,23.37% shape at the best slots, versus37.31%/19.36%/16.64% for alphabet4; these are entropy fractions, not classification rates or a single disentanglement score. Category-modal changes in one factor alter6.375/8 symbols for colour,5.25/8 for size and5.1354/8 for shape. The code remains distributed, without clean factor-specific slots. Probe failures alone do not prove arbitrary nonlinear decoding impossible, and these diagnostics do not isolate the cause of the performance drop.

Interpretation: the tested8×8 configuration offers no final OOD improvement over8×4 despite more capacity and slightly better replacement ID. Preserve8×4 as the stronger observed discrete baseline; do not automatically extend, select or replace this negative outcome. One encoder seed and two decoder seeds, changed head/projection shapes and an exposed OOD corpus limit inference. The continuous97.5293% ten-decoder mean remains a separate fixed-encoder comparison, not an identical-dimensional/seed-count control. No further experiment, compression or meta-learning has been launched; no test-ID inference occurred.

Audit passed all26 Adam states at24,000, exact checkpoint/recovery parameter equality and finite values, final LR1e-4, unchanged source/config/corpus and producer bindings,36 complete replacement ID trial/snapshot sets and12 resident/replacement identity/no-code control arrays. Independently encoded CPU goal messages match every GPU OOD hard message, all with shape(1,024,8,8), across resident and four decoder evaluations. The full274-test suite passed in47.19s before launch; no bound source changed during the run.

Costs: producer/consumer parameters52,096/68,673; alphabet4 consumer66,625. Joint training used3,072,000 visits over9,464 canonical fit+outer examples,456.43s training/probe/recovery time,394,046,149,951,488 supported-operation FLOPs. Each decoder used1,048,576 train-fit visits over8,736 canonical examples and127,505,501,077,504 supported FLOPs; acquisition/evaluation times135.65/121.19s (whole workers142.87/128.10s). Full queue including evaluations and semantic analysis took11.10 minutes. Unrelated GPU workloads make this an uncontrolled speed comparison. Encoder costs remain inherited separately; unsupported FLOPs are uncounted.

Evidence: root summary.json, comparison.json, terminal-verification.json, audit.py and compare.py; per-consumer acquisition/checkpoints and all prediction arrays; disentanglement/summary.json, unique-image codes and fit-only probe weights/predictions. alphabet-comparison and slot-factor-information figures have plain/titled PDFs and data CSV through analysis.figures.save_figure. The local disentanglement/class-code-grid.html shows all64 combinations with symbols0–7; no upload. The requested experiment is complete and all historical outputs remain preserved on main.


## 26 October 2026 — eight binary slots complete

Supervisor2357986 and joint worker2358035 completed normally, followed by both8,192-update replacement decoders, fixed2,048/8,192 OOD evaluations and binary-pair analysis. No failed/censored/replaced jobs, omitted cases or performance-selected checkpoints. All task-related jobs have finished. Namespace runs/object-selection-20261026-balanced-discrete-slots8-alphabet2-24k-v1; checkpoint SHA256efd6e44d9872735f06f44dde07eb9c99ddc86f42cec300118ed4fcafcb33d100. Earlier experiments remain preserved; no further training was launched.

| Interface | Nominal bits | Resident ID | Resident OOD | Mean replacement OOD at8,192 |
| --- | ---: | ---: | ---: | ---: |
| 4×4 | 8 | 99.7596% | 71.0938% | 54.3945% |
| 8×2 | 8 | 95.3468% | 72.2656% | 69.6289% |
| 8×4 | 16 | 100% | 81.7383% | 71.5332% |
| 8×8 | 24 | 100% | 76.2695% | 66.7969% |

Binary resident scores5,553/5,824 ID and740/1,024 OOD. Replacement decoder2000/2001 scores693/528 OOD at2,048 (mean59.6191%) and752/674 at8,192 (73.4375%/65.8203%, mean69.6289%). Both improve with additional training; mean within-run gain10.0098 points. Final replacement ID is5,569/5,824 and5,544/5,824, mean95.4069%. Resident no-code ID/OOD is832/5,824 and136/1,024; replacement no-code OOD152/112 at2,048 and192/144 at8,192. All counts and failures remain retained.

Binary replacement OOD improves15.2344 percentage points over4×4 with exactly the same initial producer/resident parameters, order seed, diagnostic records and initial replacement-consumer parameter hashes/seeds. Parameter counts48,976/65,601 and nominal capacity256 messages also match4×4. The interventions are logit grouping, normalisation dimensions and resulting learned representations; realised optimisation can also vary. Binary mean is1.9043 points below8×4 and2.8320 points above8×8. These small two-decoder comparisons do not establish a robust ranking; one encoder seed per configuration and exposed OOD remain major limits. Binary is a competitive compact result, with substantially poorer ID fitting and retained information loss.

ID uses52 observed codes and OOD7. ID category-modal agreement87.7232%, with34/56 categories using one code over eight views; OOD modal agreement79.6875%. Message-only posthoc category-recovery ceilings are72.7679% ID,65.625% OOD and65.2344% over the balanced64-category grid. These are not selection accuracies because the decoder also sees candidate boards. Identical ordered board/code conflicts force at least197/5,824 ID errors (selection ceiling96.6174%) and121/1,024 OOD errors (ceiling88.1836%). Thus the lower ID fit partly reflects actual representation collisions; longer decoder training alone cannot remove those fixed-input conflicts.

Binary disentanglement is assessed using disjoint bit pairs rather than expecting one bit to encode four values. Best posthoc pairs on the balanced64-category grid are colour slots6/8 (27.9607% of factor entropy), size4/5 (21.9643%), shape1/2 (11.8493%). A perfectly aligned two-bit-per-factor oracle would reach100% each. These are descriptive selections using all64 labels, not held-out probe results. Separately, pairs selected only on train-fit are colour2/6, size4/7, shape5/8; their fixed majority mappings score62.0536%/43.3036%/44.8661% on ID and50%/25%/0% on OOD. Joint factor accuracy9.1518% ID,0% OOD. There is no clean shape/colour/size pair decomposition.

A fit-only linear probe of the entire binary message scores73.6607% colour,53.125% size,46.2054% shape on ID (14.5089% jointly), and64.0625%/31.25%/9.375% on OOD (0% jointly). Factor labels remain analysis-only; no task-model weights changed. Probe failures do not rule out arbitrary nonlinear factor recovery. The higher OOD selection score relative to4×4 is not evidence that binary slots became disentangled.

Posthoc inspection of the49 retained fixed training probes was prompted by binary ID underfitting. All gradients were finite and nonzero learning occurred, but48/49 binary probes would trigger global clipping versus16/49 for4×4 and15/49 for8×4. Median binary clip scale0.1891 versus1.0 for4×4; median unclipped parameter-gradient norm5.2880 versus0.6578; median raw-logit gradient norm3.7874 versus0.03479. Final binary training-probe accuracy96.875% and17.9688% of probe codes changed from the preceding probe, versus99.9107%/8.5938% for4×4. These are selected diagnostic batches, not an every-step census. Evidence: gradient-comparison.json binds every source history path/hash. Binary two-score LayerNorm conditioning is a plausible optimisation issue, not an established causal explanation; removing it, increasing epsilon or changing LR remain untried hypotheses. No such follow-up is launched or silently mixed into this run.

Independent audit passed all26 Adam states at24,000, exact checkpoint/recovery equality and finite values, final LR1e-4, unchanged source/config/corpus and producer bindings,36 complete ID acquisition trial/snapshot sets and12 resident/replacement control arrays. Independent CPU unique-image codes exactly match all GPU OOD messages with shape(1,024,8,2). The original4×4 initial-verification record matches exactly, and both replacement initial hashes/seeds match their4×4 counterparts. Full275-test suite passed in47.02s before launch, including binary-pair alignment/held-out probe guards. No test-ID inference, OOD adaptation or meta-learning occurred.

Costs: joint training3,072,000 record visits over9,464 canonical fit+outer examples,457.18s training/probe/recovery (whole worker467.79s),393,929,704,538,112 supported FLOPs. Each replacement decoder1,048,576 visits over8,736 canonical fit examples,127,484,885,549,056 supported FLOPs, with136.81/122.36s acquisition/evaluation. Full queue11.16 minutes. Unrelated workloads preclude a controlled runtime comparison. Encoder costs remain inherited separately and unsupported FLOPs uncounted.

Evidence: root summary.json, comparison.json, terminal-verification.json, audit.py, compare.py, gradient-comparison.json and retained predictions/checkpoints. binary-comparison and slot-factor-information have plain/titled PDFs and CSV via analysis.figures.save_figure. disentanglement/ contains unique-image codes, fit-only probe weights/predictions, explicit bit-pair associations/mappings and a local64-category class-code-grid.html. No uploads. The requested binary experiment and analysis are complete.


## 26 October 2026 — sixteen binary slots complete

The requested16×2 experiment completed normally: supervisor2380897, joint worker2381008 and replacement workers2389765/2389767 finished all declared stages. No failed/censored/replaced training jobs, omitted cases or selected intermediate endpoints. Namespace runs/object-selection-20261026-balanced-discrete-slots16-alphabet2-24k-v1; checkpoint SHA256925789ccff0648d3555e5823697e24300b1963f2db2ceeb38679a5f9f54ea414. Earlier runs remain preserved on main. Historical statements that16 slots were unlaunched are superseded by this dated experiment.

| Interface | Nominal bits | Resident ID | Resident OOD | Mean replacement OOD at8,192 |
| --- | ---: | ---: | ---: | ---: |
| 8×2 | 8 | 95.3468% | 72.2656% | 69.6289% |
| 16×2 | 16 | 97.0467% | 59.5703% | 59.0332% |
| 8×4 | 16 | 100% | 81.7383% | 71.5332% |

Resident16×2 scores5,652/5,824 ID and610/1,024 OOD. Replacement decoder2000/2001 OOD scores615/557 at2,048 (mean57.2266%) and612/597 at8,192 (59.7656%/58.3008%, mean59.0332%). More decoder training helps the mean by1.8066 points, but seed2000 falls3 records; retain both. Final replacement ID counts5,676/5,824 and5,670/5,824, mean97.4073%. Resident no-code ID/OOD counts832/48; replacement no-code OOD176/88 at2,048 and88/112 at8,192.

Doubling binary slots improves resident ID1.6999 points but reduces resident OOD12.6953 points and replacement OOD10.5957 points. Against equal-capacity8×4,16×2 is lower by22.1680 resident and12.5000 replacement OOD points. Actual initial-verification records exactly match8×4 (producer/consumer hashes, order seed and diagnostic identities); both replacement initial hashes/actual seeds also match. Thus equal16bit capacity, flattened32 values and initial parameters do not yield equal learning under different slot grouping/normalisation. One encoder seed/two decoder seeds and exposed OOD limit generalisation; this is a retained negative development result, not proof that longer binary messages always hurt.

ID uses63 codes, OOD13. ID modal view agreement90.625% with38/56 single-code categories; OOD71.875%. Message-only category-recovery ceilings are87.7232% ID,60.9375% OOD and78.5156% over balanced64 categories; these are not board-conditioned selection accuracies. Identical ordered board/code conflicts force132/5,824 ID errors (selection ceiling97.7335%) and162/1,024 OOD errors (84.1797%). Compared8×2, ID conflicts fall197→132 but OOD conflicts increase121→162 despite more observed OOD codes. Thus representation loss worsens on OOD and cannot be repaired by decoder-only training, but does not account for every decoder error.

Posthoc best disjoint bit pairs over balanced64 categories explain54.8214% colour entropy (slots1/12),18.5744% size (4/15),15.9650% shape (7/8). All120 pairs were considered; these are descriptive label-assisted assignments, not held-out probe scores. Separately fit-only selected pairs6/12,2/4,7/8 achieve OOD factor accuracy4.6875% colour,15.625% size,0% shape and0% jointly. A fit-only linear probe of the full message gives ID93.5268% colour,65.1786% size,66.2946% shape,42.1875% jointly; OOD53.125%/6.25%/6.25%,0% jointly. There is no clean transferable factor decomposition. Labels remain analysis-only and linear/pair probe failures do not rule out arbitrary nonlinear decoding.

All49 retained gradient probes are finite.47/49 require clipping, median clip scale0.181895 and unclipped parameter norm5.49769; median raw-logit norm3.17128. Final training-probe accuracy97.6786%, with25.7813% of probe codes changed since the preceding probe. Binary8×2 had48/49 clipped, median scale0.189107;8×4 had15/49 and median1.0. Frequent clipping is an observation, not proof it causes the OOD deficit; the interim description as an optimisation issue refers to the previously hypothesised conditioning problem, which remains untested. Removing binary LayerNorm, changing epsilon or LR remain untried hypotheses. No follow-up was launched.

Audit passed:26 Adam states at24,000, exact finite checkpoint/recovery parameters, final LR1e-4, unchanged source/config/corpus and frozen-producer bindings,36 complete ID acquisition snapshots and12 resident/replacement control arrays. Independent CPU codes match every GPU OOD message with shape(1,024,16,2). Initial states/samplers and replacement initialisations match8×4. Full275-test suite passed in47.24s before launch; scientific source unchanged. No test-ID inference, OOD adaptation or meta-learning.

Costs: producer/consumer50,016/66,625 parameters. Joint3,072,000 visits over9,464 canonical examples;659.26s training/probe/recovery,670.04s whole worker,393,968,519,675,904 supported FLOPs. Each decoder1,048,576 visits over8,736 canonical examples,127,491,757,391,872 supported FLOPs; acquisition/evaluation135.63/168.03s. Full queue15.11minutes. Unrelated GPU workloads preclude controlled runtime claims; inherited encoder costs remain separate, unsupported operations uncounted.

Evidence: root summary.json, comparison.json, terminal-verification.json, audit.py, compare.py, gradient-comparison.json and compare_gradients.py; all prediction arrays and snapshots retained. binary-length-comparison and slot-factor-information have plain/titled PDFs and CSV through analysis.figures.save_figure. disentanglement/class-code-grid.html remains local and displays all64 combinations. No upload. The requested16×2 experiment is complete;8×4 remains the strongest observed replacement-OOD result among these discrete configurations.


## 26 October 2026 — joint-decoder grid complete

Supervisor2404564 completed all three requested cells and fixed-final resident ID/OOD evaluation. Workers16×8/16×4/4×8 were2404639/2404617/2412683; all completed24,000 updates. No training/evaluation failures, omitted records, replaced runs or performance-selected checkpoints.4×2 was explicitly excluded by the user:16 messages cannot distinguish64 categories under full pair coverage. It is not a measured failure. Namespace runs/object-selection-20261026-joint-grid-missing-v1; all earlier experiments remain preserved on main.

Each cell below is joint-decoder ID / OOD accuracy, one encoder/resident seed0 and24,000 updates:

| Slots / Alphabet | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| 4 | Excluded: insufficient capacity | 99.7596% / 71.0938% | 100% / 59.2773% |
| 8 | 95.3468% / 72.2656% | 100% / 81.7383% | 100% / 76.2695% |
| 16 | 97.0467% / 59.5703% | 100% / 70.8008% | 100% / 92.5781% |

New cells4×8,16×4,16×8 each score5,824/5,824 ID; OOD counts607/1,024,725/1,024,948/1,024 respectively. New no-code ID counts832 each and OOD192/56/24 respectively.16×8 is the strongest observed jointly trained discrete decoder,10.8398 percentage points above8×4. It does not establish improved replacement-decoder acquisition: no replacement decoders were trained for these three cells. Earlier8×4 remains the strongest observed replacement-decoder result. No meta-learning, test-ID inference, OOD adaptation or selected intermediate endpoint. One encoder seed and repeatedly exposed OOD limit the ranking; the grid is developmental, not confirmatory.

The16×8 OOD per-category correct counts, each out of128, are128,128,128,126,128,116,109,85 in ordered categories c2s2h2,c2s2h3,c2s3h2,c2s3h3,c3s2h2,c3s2h3,c3s3h2,c3s3h3. All76 failures remain retained. The high average does not mean every category transfers equally. Larger capacity is not uniformly better:4×8 and16×4 underperform8×4 despite perfect ID scores.

All147 fixed gradient diagnostics (49/run) have finite gradients; final fixed training accuracy is100% for all three. Final fixed gradient-batch cross-entropies4×8=2.63465e-5,16×4=2.80503e-6,16×8=1.43917e-5. Clipping occurs in16/49,17/49,14/49 diagnostics respectively. These are fixed training batches, not fitted probing models. The user explicitly corrected the ambiguous phrase training probes: call them fixed training-batch diagnostics in user-facing explanations. Historical keys training_probe_accuracy/gradient_diagnostic and class GradientProbe remain unchanged for compatibility/source binding; separately fitted factor probes in disentanglement analysis are actual probing models.

Verification:275 integrated tests passed in46.89s before launch; Ruff and whitespace checks passed. Queue audit verifies26 Adam states per model at24,000, final LR1e-4, exact finite checkpoint/recovery values, unchanged source/config/corpus, correct dimensions and all12 complete ID/OOD identity/no-code arrays with ordered record identities. Independent terminal checks reproduce report counts, verify every copied source hash and all49 finite diagnostics/run. Actual4×8 initial records exactly match8×4, and16×4 exactly match8×8, including producer/consumer hashes, sampler and diagnostic identities. Training/model/data source remained unchanged.

Checkpoint SHA256s:4×8 dace1987ffe8806a42c4f27862926e72362af23e90d02ca2a96eda072110842e;16×4 05502ee92af24397a19b3153fe0fdfcdcade717f61129325f65c3fc6bb202f97;16×8 e233f9b5cfe5058e48976beffb3545f8d60bf7fb8b6dcd10ecb4bdf0ed68af9d. Root summary.json and terminal-verification.json retain detailed costs/counts/hashes. Each run made3,072,000 visits over9,464 canonical fit+outer examples. Training/probe/recovery times4×8=506.31s,16×4=625.61s,16×8=496.95s; whole workers516.69/636.43/506.86s. Full two-GPU queue17.53minutes. Shared unrelated GPU work precludes controlled runtime comparisons. Supported FLOPs and inherited costs remain explicit; unsupported operations uncounted.

The complete grid is grid.json with prior-comparison and new-summary hashes, plus joint-decoder-grid.pdf/.titled.pdf/.csv/.png generated via analysis.figures.save_figure and local report_grid.py. First figure export failed because new rows included a checkpoint column absent from old rows; failed export/script retained under failed-first-grid-export. Uniform CSV fields corrected the export without model/data changes. Visual check prompted wrapping excluded-cell text and extending the colourbar to100%. All figures are local; no uploads. No further training has been launched.


## 26 October 2026 —32×16 joint-decoder experiment complete

Supervisor2430538 and worker2430751 completed24,000 updates, fixed-final ID/OOD evaluation and all audits normally. Namespace runs/object-selection-20261026-joint-slots32-alphabet16-v1; checkpoint SHA256b40bc9a7e207d7bff8ad028fd83a3fac3e422e6adabca8a33e9b8ab4cff792fc. No failed/censored/replaced jobs, omitted examples or selected intermediate checkpoint. All prior experiments remain preserved on main.

| Joint decoder | ID | OOD |
| --- | ---: | ---: |
| 16×8 | 100% (5,824/5,824) | 92.5781% (948/1,024) |
| 32×16 | 100% (5,824/5,824) | 88.3789% (905/1,024) |

The larger interface is4.1992 percentage points lower on OOD (43 additional errors) in this seed.16×8 remains the strongest observed joint-decoder discrete baseline. Both slot count and alphabet changed, alongside head/projection shapes and nominal48→128bits; this cannot isolate either factor or establish a universal effect of capacity. One encoder/resident seed per configuration and previously exposed OOD limit inference. No replacement decoders were trained for32×16; do not compare its joint score as a fresh-decoder acquisition result. No meta-learning, OOD adaptation or test-ID inference.

32×16 retains all119 OOD errors. Per-category correct counts, each out of128, are112,128,120,107,128,110,89,111 for c2s2h2,c2s2h3,c2s3h2,c2s3h3,c3s2h2,c3s2h3,c3s3h2,c3s3h3. Some categories improve relative to16×8 while others worsen. No-code ID/OOD counts832/5,824 and8/1,024 are retained controls, not theoretical chance estimates.

All49 fixed training-batch gradient diagnostics were finite. Final diagnostic cross-entropy4.71127e-6, fixed training accuracy100%, code changes from prior diagnostic14.8438%.33/49 diagnostics imply clipping, median clip scale0.398042 (16×8 had14/49); this observation does not establish the cause of poorer OOD. These diagnostics are fixed training batches, not separately fitted probing models. No factor probes/disentanglement analysis or causal normalisation ablation was run for this request.

Audit passed26 Adam states at24,000, final LR1e-4, exact finite checkpoint/recovery equality, unchanged source/config/corpus and copied source snapshots, all4 complete ordered identity/no-code ID/OOD trial arrays and hard message shape(1,024,32,16). Independent report reproduces final counts and all49 finite diagnostics, confirms actual initial hashes match preflight, and verifies sampler/diagnostic identities match16×8. Complete model initial parameters differ because dimensions changed.275 integrated tests passed in48.53s before launch; Ruff/whitespace checks pass. No bound source changed during execution.

Costs:81,216 producer/97,345 consumer parameters,3,072,000 record visits over9,464 canonical fit+outer examples;503.65s training/diagnostic/recovery,513.92s whole worker,8.89minutes full queue. Supported-operation FLOPs395,132,973,809,664; unsupported operations uncounted. Fresh training has zero inherited updates. Unrelated GPU workloads mean timings are not a controlled speed benchmark.

Evidence: root summary.json, comparison.json, report.py, source bindings, checkpoint/recovery and full prediction arrays. comparison.json binds the reference16×8 summary, new summary and reporting script hashes, with counts, gradient diagnostics, costs and class results. capacity-comparison.pdf/.titled.pdf/.csv use analysis.figures.save_figure. All artifacts are local; no uploads. The requested32×16 experiment is complete, no further training launched.


## 26 October 2026 — both2,000-step OOD curves complete

Supervisor2448880 completed both24,000-update reruns and evaluations of12 archived checkpoints per model. Training workers32×16=2448966 and16×8=2448990 finished normally. Namespace runs/object-selection-20261026-ood-learning-curves-v1. All24 recovery snapshots,48 complete ID/OOD trial files and96 identity/no-code control arrays are retained. No failed/censored/replaced model runs, omitted records or early stopping. The requested32×{2,4,8,32} sweep remains on hold and unlaunched.

Both fresh runs share original initial weights, sampler/diagnostic identities and training settings, but neither exactly reproduces original final parameters or OOD predictions. Tiny convolution-weight gradient-norm differences were observed before the first update, followed by diverging trajectories. The exact GPU/backend cause is unconfirmed; do not present GPU reduction nondeterminism as proven. Original results remain16×8=92.5781% and32×16=88.3789% OOD; these reruns finish91.3086% and85.0586% respectively. Because original intermediate weights were not retained, these curves cannot retrospectively establish where either original peaked. Snapshot copying is CPU-tested as non-interfering; same seed does not guarantee bitwise GPU replay.

Joint-decoder validation curves, full5,824 ID and1,024 OOD records at every age:

| Updates | 16×8 ID | 16×8 OOD | 32×16 ID | 32×16 OOD |
| --- | ---: | ---: | ---: | ---: |
| 2,000 | 87.6889% | 82.1289% | 90.9856% | 82.3242% |
| 4,000 | 95.4499% | 77.0508% | 95.3812% | 68.4570% |
| 6,000 | 97.9396% | 72.6562% | 99.4162% | 82.9102% |
| 8,000 | 98.7637% | 88.6719% | 99.5192% | 74.9023% |
| 10,000 | 99.9828% | 82.8125% | 100.0000% | 88.3789% |
| 12,000 | 99.4162% | 73.0469% | 99.9828% | 80.6641% |
| 14,000 | 99.7596% | 72.4609% | 99.9657% | 79.0039% |
| 16,000 | 100.0000% | 90.0391% | 99.5364% | 88.4766% |
| 18,000 | 99.9485% | 83.9844% | 100.0000% | 87.9883% |
| 20,000 | 100.0000% | 84.7656% | 100.0000% | 86.7188% |
| 22,000 | 100.0000% | 90.1367% | 100.0000% | 84.9609% |
| 24,000 | 100.0000% | 91.3086% | 100.0000% | 85.0586% |

For the32×16 rerun, the highest measured OOD accuracy is906/1,024=88.4766% at16,000 updates versus871/1,024=85.0586% at24,000: a3.4180-point decline while ID rises99.5364%→100%.87 records correct at the peak become wrong and52 wrong become correct, net35 extra errors. OOD cross-entropy rises0.94930→1.50581 across that interval. This supports late OOD deterioration/overfitting in this rerun, although accuracy is not monotonic and no cross-seed causal claim follows. Minimum OOD cross-entropy is0.46959 at2,000, where accuracy is82.3242%; minimum loss and maximum accuracy are different endpoints.

For16×8, maximum measured OOD accuracy is935/1,024=91.3086% at the final24,000 updates, so this rerun provides no accuracy-based reason to stop earlier among the measured ages. OOD cross-entropy is lowest0.33270 at2,000 and ends0.45433; its large middle-training fluctuations and late loss increases show that improved classification accuracy does not imply monotonically improved predictive probabilities. Both models finish100% ID. These descriptive peaks are not selected/replaced checkpoints; the fixed24,000 endpoint remains primary for this diagnostic. No OOD gradients, adaptation, test-ID inference, replacement decoders or meta-learning.

Verification:277 integrated tests passed in48.29s before launch. New guards establish CPU parameter/optimiser/sampler/RNG equality with archival retention, correct distinct ages, invalid interval rejection, complete evaluation trials/no parameter mutation and sealed test-ID rejection. Production evaluation verifies every snapshot's binding/config/source hashes, Adam step and scheduled LR, finite parameters/scores, hard messages and no parameter mutation. Final snapshot parameters equal the ordinary final checkpoint; final ID predictions match that run's original end-only evaluation. Independent audit verifies all24 snapshot hashes and all96 control arrays against ordered declared targets, stored predictions and per-record cross-entropies; all source snapshots remain unchanged. Evidence: terminal-verification.json and audit_curves.py.

Costs: each model uses3,072,000 training visits across9,464 canonical examples and fresh optimiser state. Training/diagnostic/recovery times32×16=503.58s,16×8=634.67s; whole workers513.87/645.04s. Archived-checkpoint evaluation35.77/41.78s. Full parallel queue11.77minutes. Supported training FLOPs395,132,973,809,664 and394,201,410,502,656 respectively; unsupported operations and separate evaluation overhead are not silently included. Unrelated GPU workloads limit timing comparisons.

Evidence: root summary.json, terminal-verification.json, replay-difference-diagnostic.json, sources and child logs; per-model curve.json/summary.json, ordered record sidecars and step-age split trials contain every accuracy/loss/control result and snapshot hash. learning-curves.pdf/.titled.pdf/.csv/.png were generated via save_figure and visually checked; all artifacts remain local. No uploads. This request is complete and no further training has launched. Future interpretation should keep original runs and reruns separate, avoid assuming same-seed GPU reproducibility, and establish repeatability before treating small capacity rankings as robust.


## 26 October 2026 — remaining joint grid complete

Supervisor 2468063 completed all ten authorised new cells normally in `runs/object-selection-20261026-complete-grid-v1`; every training/evaluation child and the supervisor have exited. Each fresh seed-0 model completed 24,000 joint updates and evaluations at all twelve 2,000-update ages. There were no failed, censored or replacement runs. The complete grid now contains 19 cells; 4×2 remains excluded at the user's request because its 16 messages cannot distinguish all 64 goals. The nine original endpoints are preserved; the separate 16×8 and 32×16 curve reruns do not overwrite them. Stay on main.

Every grid entry below is **ID / OOD with the jointly trained decoder at the fixed 24,000-update endpoint**. ID has 5,824 records and OOD has 1,024. No checkpoint was selected by OOD, and there were no OOD updates, test-ID inference, replacement-decoder training or meta-learning.

| Slots / alphabet | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Excluded | 99.76% / 71.09% | 100.00% / 59.28% | 100.00% / 72.75% | 97.87% / 66.21% |
| 8 | 95.35% / 72.27% | 100.00% / 81.74% | 100.00% / 76.27% | 99.90% / 83.01% | 99.95% / 78.32% |
| 16 | 97.05% / 59.57% | 100.00% / 70.80% | 100.00% / 92.58% | 100.00% / 88.38% | 100.00% / 70.41% |
| 32 | 100.00% / 78.22% | 99.73% / 77.34% | 100.00% / 76.76% | 100.00% / 88.38% | 100.00% / 90.14% |

The original 16×8 remains the highest final OOD result at 948/1,024 = 92.5781%. The strongest addition is 32×32 at 923/1,024 = 90.1367%, with 100% ID. Increasing either interface dimension does not produce monotonic OOD improvement in these observed runs. Each configuration has only one original seed-0 run, and earlier same-seed GPU reruns were not bitwise reproducible. Between-run uncertainty is unestimated; these are exposed development results and cannot establish a robust capacity ranking or causal explanation.

The retained curves reveal late deterioration that the final grid hides. For 32×4, OOD falls from 948/1,024 = 92.5781% at 12,000 to 792/1,024 = 77.3438% at 24,000 (15.2344 points), while ID rises from 97.9396% to 99.7253%. There are 175 correct-to-wrong and 19 wrong-to-correct transitions, net 156 additional errors; OOD cross-entropy rises 0.281770 → 2.329179. This is evidence of late OOD deterioration in this run, not a cross-seed mechanism claim. For 32×32 the measured peak is 943/1,024 = 92.0898% at 18,000, followed by 90.1367% at 24,000 (20 additional errors). For 16×16 the peak is 91.9922% at 14,000, followed by 88.3789%. These posthoc peaks are diagnostic only and do not replace fixed endpoints.

| New cell | Final ID correct / 5,824 | Final OOD correct / 1,024 | Highest measured OOD | Update | Final OOD CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4×16 | 5,824 | 745 | 74.6094% | 8,000 | 1.961239 |
| 4×32 | 5,700 | 678 | 70.9961% | 16,000 | 1.277806 |
| 8×16 | 5,818 | 850 | 83.0078% | 24,000 | 1.165057 |
| 8×32 | 5,821 | 802 | 86.1328% | 10,000 | 0.927183 |
| 16×16 | 5,824 | 905 | 91.9922% | 14,000 | 0.970263 |
| 16×32 | 5,824 | 721 | 76.2695% | 10,000 | 3.174306 |
| 32×2 | 5,824 | 801 | 81.0547% | 12,000 | 2.406444 |
| 32×4 | 5,808 | 792 | 92.5781% | 12,000 | 2.329179 |
| 32×8 | 5,824 | 786 | 82.0312% | 10,000 | 2.095936 |
| 32×32 | 5,824 | 923 | 92.0898% | 18,000 | 0.537448 |

Verification: 278 integrated tests passed in 47.68 s before launch; Ruff and whitespace checks passed. All ten real-RGB CUDA preflights produced valid hard messages and finite nonzero producer-head gradients. The new test exercises first-run archived evaluation without a historical reference and rejects a corrupted copied source. Bound model/data/training source was unchanged throughout the queue. The production evaluator checks source/config/corpus bindings, saved Adam ages and scheduled learning rates, finite values, hard messages, no parameter mutation and final-checkpoint/final-ID agreement.

The independent `report_grid.py` audit passed all 120 snapshot hashes, 240 complete split trial files and 480 identity/no-code control arrays against the declared ordered record identities, exact targets, predictions, correctness and cross-entropies. All ten source snapshots match, final recovery files match their 24,000-update archives, and all 490 fixed training-batch gradient diagnostics are finite. `terminal-verification.json` records exited processes and peak-to-final transitions. The 19-cell set exactly matches the requested grid minus 4×2. No records or failures were omitted.

Costs: the complete two-GPU queue took 56.13 minutes. Each model used 3,072,000 training record visits over 9,464 canonical fit+outer examples, fresh Adam and zero inherited updates; the ten new models total 240,000 updates and 30,720,000 visits. Whole-worker times range 511.37–627.25 s; checkpoint evaluation adds 34.43–41.35 s per model. Supported-operation training FLOPs total 3,945,740,358,254,592; unsupported operations and separate evaluation overhead are not included. Shared unrelated GPU workloads preclude a controlled speed comparison.

Evidence: root `summary.json`, `completed-cells.json`, `grid.json`, `terminal-verification.json`, source bindings and child logs; per-cell checkpoints, recoveries, `training-code-usage.json`, curve summaries and ordered trial arrays. `complete-grid.pdf`, `complete-grid.titled.pdf`, `complete-grid.csv` and `complete-grid.png`, plus `new-cell-curves.pdf`, `new-cell-curves.titled.pdf` and `new-cell-curves.csv`, were exported through `analysis.figures.save_figure`. The PNG grid was visually checked. All artifacts remain local; no uploads. Original endpoints remain separately bound by their report hashes. No further training has launched.


## 26 October 2026 — 32×64 joint-decoder extension complete

Supervisor 2508566, training child 2508637 and curve evaluator 2513866 completed and exited normally. The model reached all 24,000 updates with its twelve archived checkpoints evaluated. Namespace `runs/object-selection-20261026-joint-slots32-alphabet64-v1`; source launch commit ceb130f. No model failure, restart, censoring or omitted trial occurred. The earlier grid and reruns remain unchanged on main. No further training is queued.

| Joint decoder | Final ID | Final OOD |
| --- | ---: | ---: |
| 16×8, original | 100% (5,824/5,824) | 92.5781% (948/1,024) |
| 32×32, original | 100% (5,824/5,824) | 90.1367% (923/1,024) |
| 32×64, new | 100% (5,824/5,824) | 84.9609% (870/1,024) |

The new run is 5.1758 percentage points below 32×32 and 7.6172 points below the original 16×8 at the fixed endpoint. Doubling the 32-slot alphabet did not improve OOD in this seed. One original seed per configuration, exposed development OOD and previously observed non-bitwise GPU replay prevent a robust capacity or causal claim. Between-run uncertainty is unestimated; no additional seed was launched. No OOD updates, sealed test-ID inference, replacement-decoder training or meta-learning occurred.

Highest measured 32×64 OOD is 894/1,024 = 87.3047% at 14,000 updates, versus 84.9609% at the final endpoint: 2.3438 points lower, with 63 correct-to-wrong and 39 wrong-to-correct transitions (net 24 additional errors). ID rises from 98.9526% to 100% across that interval, while OOD cross-entropy rises 0.531485 → 1.014979. OOD accuracy recovers after a later dip, so deterioration is not monotonic. Minimum OOD cross-entropy is 0.390253 at 4,000, where accuracy is 81.0547%. The posthoc peak is diagnostic only; it does not replace the fixed 24,000-update endpoint. Even its peak is below 32×32's fixed endpoint in these runs.

| Updates | ID accuracy | OOD accuracy | OOD cross-entropy |
| --- | ---: | ---: | ---: |
| 2,000 | 83.1559% | 69.6289% | 0.741986 |
| 4,000 | 91.8956% | 81.0547% | 0.390253 |
| 6,000 | 94.0762% | 76.0742% | 0.475896 |
| 8,000 | 97.2012% | 82.4219% | 0.434100 |
| 10,000 | 98.3173% | 82.9102% | 0.808370 |
| 12,000 | 99.9657% | 82.3242% | 1.067617 |
| 14,000 | 98.9526% | 87.3047% | 0.531485 |
| 16,000 | 99.9141% | 82.6172% | 0.983149 |
| 18,000 | 100.0000% | 79.5898% | 1.384623 |
| 20,000 | 99.9141% | 79.7852% | 1.638403 |
| 22,000 | 99.9485% | 82.0312% | 1.147546 |
| 24,000 | 100.0000% | 84.9609% | 1.014979 |

Verification: after the retained initial import-path collection failure, the corrected integrated command passed all 278 tests in 48.05 s; Ruff and whitespace checks passed. Real-RGB CUDA preflight verified hard (128, 32, 64) messages and finite nonzero gradients with no optimiser updates. Actual initial producer/consumer hashes exactly match preflight. The config differs from 32×32 only in alphabet and descriptive fields; scientific model/data/training code was unchanged.

Production evaluation checks source/config/corpus bindings, saved Adam ages/LR, finite values, hard messages, no parameter mutation and exact final-checkpoint/final-ID agreement. Independent `report.py` passes all twelve snapshot hashes, 24 full split trial files and 48 identity/no-code control arrays against declared ordered identities, targets, predictions and cross-entropies. All 49 fixed training-batch gradient diagnostics are finite. Final recovery and 24,000-update archive hashes agree; copied sources match their bindings. Every experiment process exited normally. The initial bare `uv run pytest -q` collection failure remains in the chronology; use `PYTHONPATH=.` for this repository's integrated selection suite.

Costs: 24,000 fresh Adam updates, 3,072,000 record visits over 9,464 canonical fit+outer examples, and zero inherited updates. Training/diagnostics/recovery took 502.68 s; the whole training worker took 512.88 s and checkpoint evaluation 36.27 s. Full queue time was 9.43 minutes. Producer/consumer counts are 181,056/195,649 parameters. Supported-operation training FLOPs are 398,859,227,037,696; unsupported operations and separate evaluation overhead are not included. Unrelated shared GPU workloads mean timings are not controlled speed comparisons.

Evidence: root `request.json`, `summary.json`, `comparison.json`, `report.py`, launch JSON/source snapshots and process logs; the child retains checkpoint, recoveries, initial verification and gradient diagnostics. The curve directory retains all target/code/prediction/loss arrays, ordered record identities and summary hashes. `comparison.pdf`, `comparison.titled.pdf`, `comparison.csv` and `comparison.png` were generated through `analysis.figures.save_figure`; the PNG was visually inspected. All artifacts remain local. No uploads or further experiments.


## 27 October 2026 — continuous latent geometry complete

The best recorded learned interface uses the frozen pre-meta 16-value continuous producer (seed 0, 24,000 original joint updates), shared by all ten replacement decoders. Decoder seed 2003 at 8,192 updates scores 1,020/1,024 = 99.6094% OOD; the ten-decoder mean is 97.5293%. These are trained replacement-decoder scores, not the jointly trained decoder's score. The producer checkpoint remains `runs/object-selection-20261025-stage4-continuous-h128-d16-v1/resident-seed0/checkpoint.pt`, SHA256 57db236779571e8681ff6d933bd61ac9863e0481b95850b19db0b23f84a89bb7. No task-model weights changed.

Primary analysis completed in `runs/object-selection-20261026-continuous-latent-geometry-v2`; the failed v1 JSON export remains retained. All eleven NPZ outputs from v1 and v2 are array-for-array identical. The explicitly posthoc centroid/conditional-size controls completed in `runs/object-selection-20261026-continuous-latent-geometry-controls-v1`. All analysis processes exited, no training is active, and prior experiments remain unchanged on main.

The representation has useful but context-dependent structure, not a clean global factor decomposition. On the balanced 64-category evaluation grid, mean cosine alignment with ID-training-derived colour-transition vectors is 0.7662 overall and 0.9180 for pairs touching OOD; all 96 colour-pair cosines are positive. Colour is categorical: these are six separately directed transitions, not an ordinal colour axis. Vector lengths depend strongly on the other factors: the red→blue difference ranges from 20.98 to 253.14 in raw latent units across size/shape contexts. Orientation consistency does not establish a fixed translation.

For equal +10 mm size increments, alignment with one shared ID-derived vector is only 0.3819 overall (0.5021 on OOD-touching pairs). Conditioning the training-derived size direction on colour raises alignment to 0.8387 overall and 0.9437 on OOD-touching pairs. Red/yellow size directions have cosine 0.997175; blue/green 0.997661; red/blue -0.557847, with other cross-group cosines between -0.553 and -0.541. Thus the same increase in physical size follows substantially different directions depending on colour. Stronger conditional alignment is evidence of structured entanglement, not independent global size/colour axes.

Context-bootstrap 95% descriptive intervals (2,000 draws, seed 2601026) are colour overall [0.6561, 0.8625], shared size overall [0.2872, 0.4800], colour-conditioned size overall [0.7856, 0.8886], and colour-conditioned OOD-touching size [0.9240, 0.9614]. Overall size uses 16 colour/shape contexts and 48 adjacent transitions; OOD-touching size uses only four contexts/eight transitions. These intervals describe this finite context set, not uncertainty across independently trained encoders.

Linear probes were fitted only to 1,344 unique train-fit goal images (fixed ridge 1e-3; input means/scales from fit only), then assessed on 448 ID and 64 OOD images. OOD has eight categories × eight views; repeated boards do not inflate the probe sample.

| Factor | ID linear accuracy | OOD linear accuracy |
| --- | ---: | ---: |
| Colour | 98.4375% | 96.8750% |
| Size | 75.2232% | 46.8750% |
| Shape | 77.2321% | 31.2500% |
| All three jointly | 57.3661% | 18.7500% |

Scalar-size regression has ID MAE 4.4933 mm and R² 0.7445, versus OOD MAE 8.2787 mm and R² -2.3495. OOD sizes are only 55/65 mm, so its R² denominator is much narrower. These linear-probe failures do not prove loss of factor information or impossibility of nonlinear recovery. High selection accuracy can coexist with poor independent factor readout because the learned nonlinear consumer also sees the candidate objects.

The balanced evaluation category-centroid factorial decomposition attributes 46.6111% of raw latent variance to colour alone, 3.4719% to size alone and 1.0038% to shape alone: 51.0868% total additive main effects. Interactions account for 48.9132% (colour×shape 29.4603%, colour×size 13.0036%, size×shape 0.7073%, three-way 5.7420%). This is an orthogonal descriptive variance partition, not a causal decomposition. The best single raw coordinate has at most 76.7861% colour main-effect variance, 21.4746% size or 12.1611% shape. There is no clean coordinate dedicated to size or shape. A train-ID-fitted additive model predicts held-out ID/OOD centroids with pooled R² 0.5002/0.6484. Within-category image variation is only 0.3446% of total ID variance and 0.4631% of total OOD variance, although the denominator is dominated by between-category colour variation.

Frozen-decoder latent arithmetic corroborates the geometric limitation. Each edit starts from a train-fit ID source-category centroid, adds an ID-fitted factor vector and asks the best frozen decoder to pick the intended OOD target on its original seven-candidate board. Each factor has 2,048 edits (two ID source categories for each of 1,024 boards); these are repeated boards, not 2,048 independent OOD categories. Source colour labels choose the conditional direction only for analysis; this is not a newly trained or improved task model.

| Frozen decoder input | Correct / cases | Target selection |
| --- | ---: | ---: |
| Actual OOD target-image code | 1,020 / 1,024 | 99.6094% |
| Actual OOD target-category centroid, posthoc control | 1,024 / 1,024 | 100% |
| Unedited source, colour-change cases | 704 / 2,048 | 34.3750% |
| Global colour-transition edit | 888 / 2,048 | 43.3594% |
| Unedited source, size-change cases | 408 / 2,048 | 19.9219% |
| Single global +10 mm size vector, scaled by increment | 760 / 2,048 | 37.1094% |
| Global transition-specific size vector | 832 / 2,048 | 40.6250% |
| Colour-conditioned common size step, posthoc | 1,552 / 2,048 | 75.7813% |
| Colour-conditioned size transition, posthoc | 1,560 / 2,048 | 76.1719% |

The perfect true-centroid control rules out view averaging alone as the explanation for poor global edits on these boards. Colour-conditioned edits improve materially but remain below real-goal performance, consistent with additional shape/magnitude/context dependence. The controls use labels to define interventions, not to optimise task-model weights. They do not establish that every conditional vector edit stays on the learned manifold or causally explain all selection errors.

Verification and provenance: primary integrated suite passed 284 tests in 48.21 s before analysis. Seven focused tests passed after the serialization fix, and all eight focused geometry/export/conditional tests passed in 1.07 s after the posthoc addition. Ruff and whitespace checks passed. No claim is made of a newly run 286-test integrated suite. Synthetic checks cover additive and rotated additive geometry, interactions, ID-only direction estimation, strict JSON export, colour-dependent size rotation and sealed test-ID rejection. Historical model/data definitions match exactly; the only allowed historical difference is optional checkpoint retention in continue_training.py, which the analysis does not execute. All current bound sources, frozen checkpoints and corpus hashes remain unchanged.

Independent audit `v2/audit_and_plot.py` and `verification.json` verify all declared unique goal images, exact metadata labels, disjoint train/ID/OOD image IDs, no test-ID inference, complete real/edited predictions and targets, two source edits per OOD board, finite edited codes, source categories restricted to train-fit, the factorial variance partition and exited processes. The real-target control independently reproduces the best decoder's 1,020 successes. Every v1 NPZ is identical to v2, so correcting the export did not select or replace scientific outcomes. No failed/censored case was removed.

Primary completed analysis reports 9.74 s excluding final figure generation. The initial failed-export attempt repeated the same inference once. Across both raw attempts and the posthoc controls, there were 3,712 unique-goal encoder forwards counted with repetition and 27,648 candidate-board decoder evaluations; no task optimiser updates. These are diagnostic costs, separate from inherited producer/decoder training; no FLOP estimate was made.

Evidence: v2 `summary.json`, `request.json`, `verification.json`, `analysis_source.py`, `audit_and_plot.py`, unique-image latent/probe arrays, fit-only weights/directions and complete real/edit trial arrays; control namespace contains its separate amendment-bound source, summary, vectors and trial arrays. `latent-directions`, `coordinate-factor-variance` and `size-colour-controls` each have plain/titled PDFs, CSV and PNG via analysis.figures.save_figure. All previews were visually checked and artifacts remain local; no uploads. Results use one encoder and an OOD-selected best decoder on an already exposed corpus. Rendered views across classes are not nuisance-matched counterfactuals; raw Euclidean geometry is not invariant to arbitrary affine latent reparameterisations. Further normalisation, nonlinear factor probes, matched counterfactual rendering or training interventions remain untried and were not launched.


## 27 October 2026 — independent continuous encoders complete

The user-requested replication is complete: five independently initialised raw16-value continuous encoders (seeds1–5), each trained jointly for24,000 updates, followed by two wholly fresh8,192-update replacement decoders per encoder (labels2000/2001). All five joint models score5,824/5,824 ID validation successes. All ten replacement decoders, complete OOD evaluations, unique-image geometry/probes and frozen latent-edit controls completed. No run failed, restarted, was omitted, or was selected using OOD. No meta-learning or test-ID inference. Earlier experiments remain intact on main. The two-GPU queue took37.34minutes from launch to completion; the independent audit finished afterwards. All tracked processes exited and both GPUs are idle.

The specific colour-dependent size geometry reproduces in all five new encoders. Red/yellow size-direction cosine ranges0.9921–0.9982 (mean0.9956), and blue/green0.8182–0.9946 (mean0.9574). All20 cross-group pair cosines are negative, ranging−0.8979 to−0.4580. These are cosines between training-ID-derived, colour-conditioned +10mm size vectors, so their agreement is invariant to an orthogonal rotation of an encoder's latent coordinates. Raw coordinate identities need not match across seeds. This is repeated structured entanglement: a size increase follows different directions depending on colour. It is not evidence of independent global factor axes or a causal explanation of why the grouping arises.

| Encoder | Decoder2000 OOD | Decoder2001 OOD | Mean OOD | Global size cosine | Within-colour size cosine | Interaction variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 86.1328% | 92.3828% | 89.2578% | 0.1472 | 0.9127 | 41.0800% |
| 2 | 83.2031% | 84.3750% | 83.7891% | 0.3467 | 0.8427 | 35.4790% |
| 3 | 85.2539% | 93.8477% | 89.5508% | 0.3206 | 0.8531 | 38.0303% |
| 4 | 85.8398% | 88.9648% | 87.4023% | 0.4042 | 0.8508 | 37.5888% |
| 5 | 92.5781% | 95.6055% | 94.0918% | 0.2309 | 0.8659 | 29.8152% |

Across the five new encoder means, replacement-decoder OOD is88.8184%, sampleSD3.7362percentage points, range83.7891–94.0918%. Individual decoder outcomes range83.2031–95.6055%. These are replacement-decoder OOD results, not joint-decoder OOD; the new joint decoders were evaluated on ID only. The historical encoder0 has97.5293% mean across ten replacement decoders and99.6094% best decoder. Its strong OOD score did not replicate in these five new encoders. Different decoder-seed namespaces accompany each new generator seed, and the historical/new decoder counts differ; do not infer a precise causal contribution or population-level performance from this small development sample.

Across new encoders, colour-transition alignment averages0.8977 (sampleSD0.0219; range0.8780–0.9260); shape-transition alignment0.3991 (SD0.1361; range0.2061–0.5436). Global adjacent-size alignment averages0.2899 (SD0.1013; range0.1472–0.4042). Conditioning on colour raises it to0.8650 (SD0.0279; range0.8427–0.9127), and to0.9519 (SD0.0213; range0.9187–0.9760) for pairs touching held-out combinations. The64-category factorial decomposition attributes29.8152–41.0800% of raw latent variance to interactions (mean36.3987%, SD4.1887points). Direction consistency, single-coordinate purity and additive factor independence are distinct properties; these encoders retain substantial interactions.

All fit-only probes use1,344 unique training goal images, with448 ID and64 OOD images for evaluation; the latter cover eight categories with eight views each. OOD linear-factor accuracies (colour/size/shape) are100/32.8125/26.5625% for seed1,92.1875/28.125/45.3125% for seed2,100/48.4375/15.625% for seed3,100/42.1875/12.5% for seed4, and89.0625/31.25/3.125% for seed5. Poor linear readout does not prove missing information: the nonlinear selection decoder also sees candidate images. Colour has consistently stronger global direction organisation than size or shape.

Frozen decoder2000 latent edits use predeclared seeds, never a selected best decoder. Global transition-specific size edits average37.7344% intended-target selection; colour-conditioned transition edits71.4844%, improving in every new encoder. Per-seed global→conditional results are38.2813→66.4063%,24.6094→63.6719%,32.4219→68.3594%,51.1719→76.1719%, and42.1875→82.8125%. Each uses2,048 edits on1,024 original seven-candidate OOD boards (two ID source categories per target); repeated boards are not independent OOD categories. Target-centroid controls score88.2813%,84.3750%,85.1563%,87.5%,95.3125%. Conditional edits improve consistently but remain below real-target competence. Colour labels choose vectors only in this frozen diagnostic; they are not additional learned-system inputs.

The grouping/conditional alignment was proposed from seed0 then evaluated prospectively on seeds1–5. The reused controls helper retains the historical literal posthoc:true; comparison-v1/summary.json explicitly corrects that metadata for the new seeds. Seed0 remains a historical reference and is excluded from new-seed aggregate statistics. Its edit plot uses OOD-selected decoder2003, whereas the new plots use predeclared2000. The historical mean uses ten decoders; each new mean uses two. All OOD results concern an already exposed development corpus, not a sealed confirmatory test. Five encoder seeds and two decoders each give limited uncertainty; context bootstrap intervals are not encoder-seed intervals. Category views are not nuisance-matched counterfactuals, and raw Euclidean geometry/variance need not survive arbitrary nonorthogonal reparameterisation.

Costs:120,000 fresh joint updates plus81,920 replacement-decoder updates;25,845,760 training record visits. Summed joint/decoder worker time is3,466.61seconds, distinct from parallel wall time and excluding separate OOD/geometry/audit work. No inherited encoder weights or task-optimiser updates in frozen analysis. Supported-operation FLOP accounting remains in each training/acquisition record; no new all-operation FLOP claim.

Verification: the prelaunch integrated suite passed287 tests in48.72s. Real-data generalisation smokes exactly reproduced historical latent/probe/edit NPZ arrays. The final report audits every declared initial/final producer hash (all distinct), all ten decoder initialisations/namespaces, completed budgets and costs, every retained decoder snapshot/hash/ordered ID outcome, full ordered OOD targets/predictions, exact unique-image IDs/factors, finite latent arrays, no test-ID inference, unchanged source/corpus/checkpoint bindings, exact geometry recomputation, train-only probe refitting and conditional-direction reconstruction, and all edited/centroid accuracy counts. completion-audit.json verifies all five seeds, the repeated grouping and every per-seed conditional improvement, all figure files, source snapshots and exited tracked processes. These checks establish the reported finite outcomes; they do not establish a universal factorisation result.

Figure inspection found cramped heatmap spacing. Only subplot layout was changed after the queue/audit completed; original comparison-v1 outputs remain preserved, and comparison-figures-v2 contains the improved local figures with identical labelled CSV data. The first completion audit incorrectly demanded identical CSV bytes; JSON-sorted column order changed the regenerated geometry CSV header. Both ordered labelled-row tables are exactly identical. The failed check is retained as completion-audit-attempt1.json; completion-audit.json uses the appropriate labelled-content comparison. No scientific data, metric or outcome changed. Final lint/whitespace checks pass. Both figures were visually inspected; no uploads.

Evidence: runs/object-selection-20261027-continuous-encoder-seeds1-5-v1/{request.json,summary.json,completed-encoders.json,completion-audit.json}, each encoder's immutable joint/acquisition/OOD/geometry/control directories, comparison-v1/{summary.json,verification.json,report_source.py}, and comparison-figures-v2/{request.json,report_source.py,size-directions-by-seed.*,geometry-across-seeds.*}. Every figure has plain/titled PDFs, CSV and PNG through save_figure. SummarySHA2560055b475c689636d4ec27fe46cb40ae0071930dab7ba65251f22a5cf798f727a; verificationSHA256b481544d4935f357ad3b080b20f59ce3a838810836e97d8caad3c9760a733351. No further training is queued.

Untried follow-ups include nuisance-matched rendered counterfactuals, testing whether the repeated colour grouping follows low-level RGB statistics, whitened/alternative-metric geometry, nonlinear factor probes and targeted factorisation training. These remain hypotheses and were not launched.


## 27 October 2026 — best discrete code atlas complete

The original seed-0 16×8 discrete model is the best fixed-24,000-update endpoint among all 20 explored architectures, with its jointly trained decoder scoring ID 5,824/5,824 (100%) and OOD 948/1,024 (92.578125%). A 32×4 intermediate 12,000-update checkpoint ties the OOD score; selection is exploratory on exposed OOD data, not a multi-seed architecture superiority claim. The original checkpoint SHA256 is e233f9b5cfe5058e48976beffb3545f8d60bf7fb8b6dcd10ecb4bdf0ed68af9d. All 76 OOD errors remain included.

Local deliverable: runs/object-selection-20261027-best-discrete-code-atlas-v1/atlas/index.html. It contains all 64 classes (56 ID, 8 OOD), all 512 real goal thumbnails, actual view-specific 16-symbol codes, class selection rates and modal/variant counts. Users can filter ID/OOD, search, highlight slots, click all eight views and download the embedded JSON. No upload or external requests. The builder is scripts/build_best_discrete_atlas.py with scripts/selection_discrete_atlas.html; it verifies ranking, source/checkpoint/corpus bindings and exact original OOD channel outputs before exporting. Existing experiments remain unchanged.

Measurements use the actual interface: raw continuous16 values from SelectionProducer.head before SelectionConsumer.goal for the earlier continuous work; hard emitted16×8 categorical messages before that decoder MLP here. Canonical one-hot coordinates support discrete geometry; numeric symbol IDs are never ordinal. Entanglement can preserve information, and the nonlinear decoder compares codes with candidate images; held-out combinations of familiar factors do not logically require globally independent factor coordinates. This is a capability explanation, not a uniquely established causal mechanism.

The discrete language is distributed and context-dependent. Across 96 category pairs per factor, modal codes change 11.21875/16 slots for colour, 8.083333 for size and 8.354167 for shape. The best single slot reveals 52.2054% of colour entropy (slot8), 28.4201% of size entropy (slot9) and 26.0955% of shape entropy (slot8); no clean single-factor slot was found. In the balanced64-class canonical-one-hot centroid decomposition, main effects explain46.2511% and interactions53.7489% of variance. These numbers describe this coordinate system and finite rendered views, not arbitrary reparameterisation-invariant disentanglement or nuisance-matched causal effects.

Fixed-ridge linear probes fitted only on1,344 train-fit unique goal images score ID colour100%, size97.9911%, shape98.8839%; OOD colour46.875%, size31.25%, shape6.25%. All-three correctness is97.7679% ID and0% OOD. Probe predictions remain four-way per factor even where OOD contains only two levels. The poor transfer indicates failure of this fitted linear factor readout, not proof that nonlinear factor information is absent. No task weights were updated or OOD probe parameters fitted.

ID448 views use103 unique messages; OOD64 views use20. Only20/56 ID classes and1/8 OOD classes have one code across all eight views; modal agreement is79.6875% and65.625%. No code aliases two categories within either split. Two codes are shared across ID/OOD, yielding121 unique messages overall and a98.6328% empirical category-recovery ceiling across the combined balanced grid. The empirical identical-board/code ceiling is100% in each evaluated split; it is not a universal guarantee. The hardest class is green65mm octahedron85/128 (66.40625%); yellow classes total510/512 versus green438/512.

Verification: 12 focused tests passed in1.20s before analysis; all287 integrated tests subsequently passed in48.92s. Ruff and whitespace checks passed. completion_audit.py verifies checkpoint/current and historical source hashes, split/image identities and labels, re-fits train-only probes, reproduces saved predictions and independently recomputes modal factor changes. Browser audit checks all512 thumbnail/code interactions against saved arrays,64 cards/56 ID/8 OOD, filters/search/slot highlighting/reset/JSON download, loaded images, desktop/mobile overflow, zero JavaScript errors and no external requests. OOD screenshot and mutual-information figure were visually inspected. The MI figure has plain/titled PDFs, CSV and PNG via save_figure.

Two initial browser audits failed because Playwright's string option selection chose label7/value6 when the check expected value7. An isolated diagnostic reproduced this even with its value keyword; the corrected audit uses unambiguous index8 and passes. Both failed scripts/records remain in atlas; HTML did not change. Ruff initially found an unused itertools import in the builder; it was removed after export. The exact executed builder copy/hash is retained, and completion audit confirms that this import removal is the only source difference. No failed scientific run was discarded.

The frozen analysis inferred1,856 unique goal images (1,344 fit,448 ID,64 OOD); atlas construction reused those arrays and original full-board predictions. Zero task optimiser updates, no sealed test-ID inference, no new training or decoder evaluation. Historical continue_training.py is the only allowed source-file mismatch for inference (later optional checkpoint retention, unused in this analysis); saved sources are all verified and current source hashes recorded and rechecked. Evidence: analysis/{request,summary,status}.json, per-image codes/probes, fit-only weights, atlas/{request,analysis-extension,browser-verification}.json and completion-audit.json. Artifact HTML SHA256391e24f5057fed482db6290a8380e69df013e0eb08f03ff4ed59b19e12173dbb.

Untried follow-ups: nonlinear factor readouts, nuisance-matched counterfactual renders, testing the representation after the decoder code MLP, and factorisation-promoting training interventions. These were not launched. No further job is queued by this task.


## 27 October 2026 — cycle consistency complete: both from-scratch variants collapse

All three fresh seed0 16×8 runs completed the predeclared24,000 updates with the same initial producer/consumer weights, training record order, Adam/clip and warmup/cosine schedule. The cycle weight was0.1 on mean-slot cross-entropy, with detached hard goal targets and shared candidate encoding. Expected mode differentiates through decoder candidate probabilities; correct mode uses the existing supervised target index. Complete ID and OOD evaluations, unique-goal analyses and candidate-code audits are retained under runs/object-selection-20261027-cycle-consistency.

| Condition | ID correct /5,824 | ID accuracy | OOD correct /1,024 | OOD accuracy |
| --- | ---: | ---: | ---: | ---: |
| Matched task-only baseline |5,823|99.9828%|760|74.21875%|
| Decoder-weighted expected cycle |832|14.2857%|80|7.8125%|
| Correct-candidate consistency |832|14.2857%|144|14.0625%|

Both cycle variants collapse to one16-token message across all evaluated ID/OOD goal and candidate images. Collapse first appears at update500 in the training diagnostic and persists through24k. Every correct-candidate token and whole message agrees with the goal, but every distractor does too. Modal agreement100% and one observed code per category therefore do not indicate a useful language. ID is exactly chance for seven candidates; OOD rates differ from uniform guessing because the trained constant-code decoder can still have candidate-image biases. ID no-code controls are832/5,824 for both; OOD no-code expected48/1,024 and correct144/1,024. The task-only baseline retains96 ID messages,22 OOD and113 overall, with no ID distractor collisions and3.125% OOD any-distractor collisions.

Baseline goal-view modal agreement is82.8125% ID and62.5% OOD, versus100% for the collapsed runs. Baseline target-token agreement is98.0962% ID and93.5608% OOD; full target-message agreement72.4245% and47.5586%. These controls make the failure explicit: maximising positive agreement can remove distinctions needed for selection. The failure is specific to this from-scratch, fixed-weight recipe; it does not rule out a late auxiliary objective or a method that preserves distinctiveness.

The initial weighted auxiliary encoder gradient was roughly5,674× (expected) and5,671× (correct) the task encoder gradient on the same fixed128-record training batch. The task gradient norm was5.4581e-5 and weighted cycle norms0.309689/0.309544. Thus0.1 weighting did not make the initial auxiliary gradient small. Collapsed task CE is approximately log7=1.94591 and mean-token cycle CE approaches0.292924, the ideal minimum for scale1 per-slot zero-mean/unit-variance eight-way logits. This gradient imbalance supports an optimisation explanation but no causal gradient-weight intervention was run. The previously documented pooled-symbol entropy caveat remains important: different constant symbols across slots do not carry information about the image.

Reproducibility limitation: the matched task-only OOD74.21875% is18.359375points below historical original16×8's92.578125%. Initial weight hashes, sampler seed, complete final sampler order/offset/RNG/dimensions, visited examples and all declared optimisation/architecture fields match the historical run. Initial loss, accuracy and score gradients agree; global gradient norm differs only at about5e-12. The reason the numerical training trajectories diverged has not been established. Do not silently replace the matched control with the higher historical result, claim exact reproducibility, or present this as a seed-robust architecture result. baseline-reproducibility-audit.json records the comparison; historical checkpoint bytes are unchanged.

Paired OOD mean differences against the fresh baseline are −66.40625points expected and −60.15625points correct. A fixed-seed5,000-replicate bootstrap over the eight observed OOD categories gives95% percentile intervals[−80.2734,−52.4414] and[−77.5391,−42.0874]points. These describe category resampling within this exposed corpus, not independent training-seed uncertainty. Only one initialisation was tested per condition, and all original/failed outcomes are retained.

Verification: five new gradient/objective tests passed1.70s; all292 integrated tests passed48.39s before production; both eight-update real-data smokes completed with finite gradients and their noncompetent outcomes retained. Full report audits all24k Adam states, exact checkpoint/recovery tensors, current and frozen source/corpus hashes, every ordered ID/OOD prediction including failures, code arrays and finite task/auxiliary gradient traces. Separate completion_audit.py checks every target/selected candidate code against declared image identities and original predictions, confirms single-message collapse across all evaluated images, verifies all figure outputs and unchanged historical checkpoint. Both source and final sampler audits pass. Figure comparison.png was visually inspected; comparison.pdf/.titled.pdf/.csv/.png use save_figure. No source-bound code changed while workers ran.

Costs:72,000 production updates,9,216,000 record visits, and1,572,211,071,713,280 supported-operation FLOPs (unsupported operators omitted). Training/diagnostic/recovery seconds expected588.72, correct591.54, baseline451.43; parallel queue plus evaluation/analysis/audit completed in1,131.35s (18.86minutes). Two eight-update smoke runs are additional diagnostic costs, not included in these production totals. Unique-goal analyses perform1,856 encoder forwards per condition and the candidate audit encodes448 ID plus512 OOD candidate images per condition, with no optimiser updates. All tracked workers, evaluator, analyses and report have exited; GPUs are idle. No further training is queued.

Evidence: root request/status, initial-verification/training/recovery/checkpoints and complete validation trials per condition; resident-ood complete trials; code-analysis per-image messages/probes/figures; comparison summary, candidate-code arrays and verification; early-collapse-diagnostic.json, baseline-reproducibility-audit.json and completion-audit.json. Comparison summary SHA2566e7e7ac2fb1151ec214a26468e6f5da80fa12df6fa762d22f09294e9f1d4133d. Existing atlas and prior experiments were not changed. No uploads, meta-learning, replacement-decoder runs or test-ID inference.

Untried next experiments: turn on consistency after a discriminative interface has formed (warm-start the saved good model or delay the auxiliary term), select its scale using training-only gradient magnitudes rather than loss values, and consider an explicit negative/distinctiveness term. The next most informative comparison is a matched task-only versus cycle continuation from the same pretrained checkpoint. A deterministic numerical reproducibility diagnostic is also warranted before precise architecture rankings. None of these follow-ups was launched or substituted for the failed conditions.


## 27 October 2026 — pretrained cycle continuation complete

All three inherited continuations completed6,000 new updates, reaching30,000 total from the same verified original16×8 checkpoint. Original producer/consumer, Adam moments/age and sampler/RNG were inherited exactly. The learning rate warmed to1e-4 over300 updates and decayed to1e-5; the common cycle maximum0.00031585894971274434 ramped from zero on update1 to full weight on update1000. This weight was calibrated only on512 training records to limit initial RMS auxiliary encoder gradient to25% of the task gradient. Neither auxiliary condition collapsed.

| Condition | ID correct /5,824 | ID accuracy | OOD correct /1,024 | OOD accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original24k parent, unchanged |5,824|100%|948|92.578125%|
| Task-only continuation |5,823|99.9828%|926|90.4296875%|
| Expected-cycle continuation |5,823|99.9828%|931|90.91796875%|
| Correct-candidate continuation |5,823|99.9828%|927|90.52734375%|

Expected cycle gains five OOD boards over the matched continuation (+0.48828125points); correct-candidate gains one (+0.09765625points). Fixed-seed5,000-resample paired category-bootstrap95% percentile intervals are[-1.46484,3.32031] and[-1.17432,1.85547]points. Both include zero. These intervals resample only the eight observed OOD categories and do not capture training-seed uncertainty. This one-seed exposed-OOD experiment gives no convincing accuracy improvement and does not exceed the unchanged parent. Relative to the parent, task-only gains3/loses25 boards (net−22), expected gains26/loses43 (net−17), and correct gains11/loses32 (net−21). Retain the parent as the best measured discrete model; do not overwrite it or the stable atlas.

Code consistency does improve. OOD full-message goal/correct-candidate agreement is47.4609% baseline,59.0820% expected and56.8359% correct. Corresponding token agreement is94.4946/95.1416/95.0073%. Goal-view modal agreement on the64 unique OOD goal images is62.5/73.4375/68.75%. All three have zero OOD full-message distractor collisions on evaluated boards. Balanced64-class message counts are130/107/121, with OOD counts23/21/22; this is not constant-code collapse. ID target-message agreement is68.4066/79.0179/76.0817%. ID has one distractor-code collision in baseline and expected, none in correct; all three still have one retained ID selection error. Consistency gains alone do not establish improved disentanglement or held-combination performance.

Validation/provenance:8 focused tests passed2.53s and all295 integrated tests47.05s before production. New ramp/calibration/inherited-state guards passed; real eight-update smokes on both GPUs retained100% ID and Adam age24008. Parent OOD re-evaluation exactly reproduced every old target, prediction/correctness array and hard code before launch. All production initial model hashes match the parent. Completion audit independently replays6,000 sampler steps from the exact parent order/offset/RNG and matches every condition's final state; all Adam ages are30,000, every recorded ramp weight matches the declared formula, source/recovery/checkpoint bindings and all ordered ID/OOD outcomes/code arrays pass. Task/auxiliary gradients remain finite. The source-bound queue, evaluation, unique-goal analyses and report all completed; tracked processes exited and GPUs are idle. No further job is queued.

Costs:18,000 new production updates and2,304,000 record visits;393,052,767,928,320 supported-operation FLOPs (unsupported operators omitted). Training/diagnostic/recovery time baseline110.995s, expected144.171s, correct145.220s. Full parallel queue plus evaluations/analyses/audit took341.763s (5.70minutes). The shared parent24,000 updates and its recorded cost remain explicit inheritance, not three newly run budgets. Calibration has zero optimiser updates; two8-update smokes are separate diagnostic costs. No test-ID inference, meta-learning, fresh replacement decoders or uploads.

Evidence: runs/object-selection-20261027-warm-cycle-preflight/{calibration,expected,correct,parent-ood,smoke-verification.json,parent-ood-reproduction.json}; production runs/object-selection-20261027-warm-cycle/{request.json,status.json,expected,correct,baseline,resident-ood,code-analysis,comparison,completion-audit.json}. Every branch retains recovery, config/source bindings, losses/gradients, complete prediction arrays and costs. Comparison summarySHA256d4ac61545109f7627f6834b23ffc39a0744f74fd80b96fbbf43ff0b8207cb8f0. comparison.pdf/.titled.pdf/.csv/.png were exported through save_figure and the PNG visually inspected. Earlier failed from-scratch experiments and historical numerical-reproducibility caveat remain preserved.

Interpretation: pretrained initialisation plus calibrated/ramped pressure avoids the demonstrated collapse and improves view/candidate agreement, but this joint intervention does not isolate which component prevented collapse. Extra training reduces OOD accuracy in every tested continuation; this observation alone does not prove its mechanism. No architecture superiority or robust cycle benefit is established. Untried ideas include multiple-seed continuation replication, separating pretrained-start versus ramp/weight effects, negative/distinctiveness objectives and gradient-balanced online weighting; none was launched. Stronger cycle weights or longer training should be separate prospective conditions, not silent amendments to these completed runs.


## 28 October 2026 — loss-calibrated cycle ramp complete

Both original16×8 seed0 warm continuations finished6,000 new updates (30,000 total) from the unchanged24k checkpoint, with joint decoder and exact inherited Adam/sampler/RNG. The expected-cycle coefficient increases from4.815504947659894e-8 to4.815504947659894e-6 across all6,000 updates. Maximum was fixed before training as0.5 times the ratio of task/cycle mean losses on2,048 disjoint training records; no clipping, online rescaling or OOD selection. Matched task-only continuation shares all other declared settings. Source commit6b2bfde; namespace runs/object-selection-20261028-loss-calibrated-cycle, separate -preflight namespace. Supervisor1054637, expected1054823 and baseline1054809 have exited; both GPUs idle and nothing further queued.

| Condition | ID correct /5,824 | ID accuracy | OOD correct /1,024 | OOD accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original24k parent |5,824|100%|948|92.578125%|
| Matched task-only continuation |5,823|99.9828%|915|89.35546875%|
| Positive gradual expected-cycle ramp |5,824|100%|922|90.0390625%|

The cycle run gains7 OOD boards over continuation (+0.68359375points), but the5,000-resample paired eight-category bootstrap95% interval[-1.46484375,+2.9296875]points includes zero. This is category uncertainty for one training seed, not seed uncertainty. Both continuations regress versus the original: baseline gains6/loses39, cycle gains6/loses32. Preserve original model and atlas as best; no replacement. The new task-only endpoint89.3555% differs from the previous matched warm continuation90.4297%, despite the same inherited state, schedule and replayed sampler. Numerical trajectory reproducibility remains unresolved; do not attribute this variation to a proven mechanism or compare unmatched runs as causal evidence.

No collapse: balanced64-class unique messages are138 baseline/136 cycle, OOD23/24. OOD full-message goal/correct-candidate agreement is61.328125% baseline versus54.78515625% cycle, token agreement95.19043/95.00732%, and unique-goal modal agreement71.875/65.625%. Thus this weaker loss-calibrated ramp does not demonstrate improved OOD consistency either. OOD distractor-code collisions are0 baseline and2/1,024 cycle (0.1953125%); retain them. ID target full-code agreement66.6552/67.3764%, with1/5,824 baseline distractor collision versus0 cycle. Both OOD no-code controls16/1,024=1.5625%. These are joint-decoder outcomes; no fresh-decoder or meta-learning result.

Every one of6,000 weights/components was saved and independently checked against the declared fixed ramp. Final500 updates have mean task CE2.3360771746183675e-6, mean cycle CE0.5980458332300186 and weighted cycle mean2.761316180627801e-6: ratio of means1.182031231942884. The fixed calibration target0.5 does not hold after task loss decreases. Whole-run ratio of mean contributions is0.0137846; early task-loss transients dominate this aggregate (first/second500-update mean task losses0.00054309/0.00068043). All individual batch task losses are positive; observed cycle/task batch ratios range2.01e-6 to33.2885. No ratios were capped or used to adapt training. Loss-scale matching does not match gradient influence: calibrated maximum auxiliary encoder RMS gradient at parent is0.125353% of task RMS. Auxiliary mean CE remains around0.598, so this run gives little evidence of stronger consistency learning. Stronger gradient influence, stabilising continuation learning rate, full-ramp replication across seeds and training from scratch with a delayed ramp remain untried; none was automatically launched.

Verification:297 integrated tests49.96s; focused cycle tests10 passed2.68s and final warm tests5 passed1.22s. Two8-update real CUDA smokes match parent hashes/sampler replay/Adam24008 and both retain100% ID. Production audit verifies all ordered ID/OOD outcomes and candidate/goal code arrays, checkpoints/recovery/source/corpus bindings, finite diagnostic gradients, Adam30000 and independent6,000-step sampler replay. All6,000 ramp weights and weighted-loss calculations pass. Original checkpoint hash remains e233f9b5cfe5058e48976beffb3545f8d60bf7fb8b6dcd10ecb4bdf0ed68af9d. Comparison summarySHA2563fca108795601a8d6b5dbcef5ebe59168ace87ba43e9db2ee3053c21cccf751f. completion_audit.py is retained with its hash in completion-audit.json. comparison/verification.json and -preflight/verification.json pass. Comparison and loss-ramp figures use save_figure (plain/titled PDFs and CSVs), with PNGs visually inspected. No test-ID inference or uploads.

Costs:12,000 new production updates,1,536,000 record visits and282,286,016,987,136 supported-operation FLOPs. Training/diagnostic/recovery elapsed111.6066s baseline and144.3273s cycle. Full two-GPU queue including ID/OOD, code analysis and comparison took204.7585s (3.41minutes); independent final audit is additional. Parent24k shared inheritance, calibration zero updates and two8-update smokes are separately accounted. Full failed cases are retained.


## 28 October 2026 — fresh 16×8 clipped-cycle pair completed

This completion supersedes the live/queued status above. Both branches in `runs/object-selection-20261028-fresh-gradual-cycle16x8-gradclip` completed all 24,000 updates from identical random encoder/decoder weights, fresh Adam and a fresh sampler (seed 0). The supervisor and both workers have exited; no further run or grid is launched. The stopped warm grid and unclipped fresh prefixes remain stopped and retained.

| Joint-decoder endpoint | ID correct / 5,824 | OOD correct / 1,024 |
| --- | --- | --- |
| Fresh task-only baseline | 5,822 (99.9657%) | 874 (85.3516%) |
| Fresh gradual cycle, separate gradient clipping | 5,416 (92.9945%) | 604 (58.9844%) |

The clipped-cycle OOD difference is −26.3672 percentage points. The paired 5,000-resample percentile interval over the eight observed OOD categories is [−46.4893, −7.8125] points; this is not training-seed uncertainty. The historical 92.5781% model is a separate run, not the matched baseline. Neither result is confirmatory evidence across seeds.

Cycle consistency improved while discrimination deteriorated. Full goal/correct-candidate code agreement rose from 78.2624% to 100% ID and from 69.5313% to 91.4063% OOD. However, any distractor/goal full-code collision rose from 0% to 13.1868% ID and from 12.5% to 34.7656% OOD. The cycle model assigns exactly one observed code per ID category, but only 38 distinct codes across 56 categories; baseline has 98 view-dependent codes with no ID cross-category collisions. Across the balanced 512 goal views of all 64 categories, cycle uses 39 codes versus baseline 106, with category-recovery ceilings 60.9375% versus 92.3828%. These are descriptive code-only ceilings, not board-selection ceilings. The observed failure is partial category merging rather than a single constant message. Consistency alone does not require distinct objects to have distinct codes.

Independent `completion_audit.py` and `completion-verification.json` reconstruct initial model hashes, match calibration hashes, replay all 24,000 fresh sampler steps per branch, verify saved Adam age 24,000 and finite checkpoint/recovery equality, and check all 48,000 module/batch clipping bounds plus the entire scalar ramp. Encoder cycle gradients were clipped on 4,575/24,000 updates (19.0625%); decoder cycle gradients never exceeded the bound. The bound applies before the existing combined global clip and Adam. No scalar-loss clipping occurred: weighted-cycle/task ratio of mean losses rose from 0.008122 over the first 500 updates to 2.393229 over the last 500 despite the initial calibration target 0.5 at maximum weight. All report gradient diagnostics are finite; automated full-trial/source/corpus verification passes. Comparison SHA256: `2f9a16e016daaa53d464ab9972f563799f658cdbab16d35508f9b1f58aa298f8`.

The two-GPU queue took 896.42 seconds (14.94 minutes), including evaluation/reporting. Task-only training/diagnostics/recovery took 453.78 seconds; cycle took 832.56 seconds. Production cost: 48,000 new updates, 6,144,000 record visits and 1,368,023,574,380,544 supported-operator FLOPs; inherited training cost is zero. Calibration and preflight costs remain separately recorded above. Existing comparison figures use `analysis.figures.save_figure` (two PDFs and CSV); PNG inspected. Prelaunch 305 tests and subsequent three clipping tests remain the applicable checks; this completion audit changes no training source.

Untried next idea: explicitly separate goal codes from distractor codes (a contrastive term) or reduce/delay auxiliary pressure further. The motivation is the measured category merging; neither intervention is implemented or launched. Keep the original best-model atlas unchanged and local. No test-ID inference or upload.


## 28 October 2026 — constant contrastive-cycle pair complete

Both fresh seed-0 16×8 branches in `runs/object-selection-20261028-fresh-contrastive-cycle16x8` completed all 24,000 updates and full joint-decoder ID/OOD evaluation. This supersedes the queued/live statements above. Supervisor 1787745 and workers 1788213/1788215 have exited. No new run is launched; the older stopped queues remain stopped.

| Joint-decoder endpoint | ID correct / 5,824 | OOD correct / 1,024 |
| --- | --- | --- |
| Matched task-only | 5,817 (99.8798%) | 912 (89.0625%) |
| Constant cycle + contrastive | 5,816 (99.8626%) | 730 (71.2891%) |

The OOD difference is −17.7734 percentage points (182 fewer correct). Paired bootstrap over eight observed categories gives a 95% percentile interval [−36.4307, −0.9766] points; this is not training-seed uncertainty. Both are single-seed development runs. The earlier constant/ramped recipes and their separate baselines are not matched controls for isolating the negative term: this experiment also changes the scalar schedule/weights. Repeated task-only trajectories have different endpoints despite matching initial parameters and sampler; numerical reproducibility remains unresolved, so do not claim seed replication or compare against the historical best as if matched.

Negatives plus the constant recipe substantially reduce the earlier observed merging, but do not solve OOD generalisation. Cycle goal/correct full-code agreement is 100% ID and 69.2383% OOD, versus task-only 81.9025% and 47.3633%. Any distractor/goal full-code collision is 0.2747% ID and 5.3711% OOD, versus baseline 0% and 2.6367%. The cycle model has exactly one observed code per ID category, but only 55 distinct codes for 56 categories: one pair still aliases. Baseline has 83 view-dependent codes and no ID cross-category collision. Across all 512 goal views of 64 categories, cycle uses 61 codes and has a descriptive code-only category-recovery ceiling 90.4297%, versus baseline 97 codes/95.8984%. These are not board-selection ceilings. Relative to the preceding cycle-only ramp run's 38 ID codes and 34.7656% OOD distractor collisions, collapse is much reduced, yet OOD remains below the contemporaneous task-only baseline. More consistency is not sufficient for better selection.

Independent `completion-verification.json` passes initial random-model reconstruction, zero inherited cost, all 24,000 sampler steps and Adam age per branch, checkpoint/recovery agreement, all 48,000 module clipping bounds and both scalar coefficients exactly 0.1 throughout. Encoder auxiliary clipping applied on 11,878 updates (49.4917%); decoder clipping on zero. Final 500-batch mean task CE is 0.00476871, expected positive token CE 0.302497 and contrastive CE 0.0368553. Mean weighted auxiliary is 0.0339353; gradient clipping is distinct from scalar-loss capping. Automated complete-array/source/corpus checks and all gradient diagnostics pass. Comparison SHA256 `8d6964641af4d76944136214ac3cda606c0bf95972b2bf538076d73cd745ab08`; audit script SHA256 `c21a970eabeeb9070f5010579ad75afa06fda98f6ae36113e037b670455edabd`.

Queue duration 918.76 seconds (15.31 minutes), including evaluation/report. Task-only training/diagnostics/recovery 463.42 seconds; contrastive 854.96 seconds. Production cost 48,000 updates, 6,144,000 record visits, 1,368,023,574,380,544 supported-operator FLOPs; no inherited updates. The 16 preflight updates are additional and separately recorded. Figures exported through save_figure (two PDFs plus CSV); PNG inspected. All 307 prelaunch tests remain applicable; no training source changed for this completion audit. The original best atlas remains unchanged/local; no upload or test-ID inference.

Untried next diagnostic: compare candidate code distances with decoder scores on OOD errors to separate representation mismatch from decoder errors; then consider a contrastive-only ablation without the positive confidence-sharpening term. Neither is launched. A constant positive-plus-negative loss avoids broad collapse here with clipping retained, but the experiment does not establish that ramping or clipping is unnecessary.


## 28 October 2026 — halfway schedule completed

The fresh 16×8 seed-0 pair in `runs/object-selection-20261028-halfway-contrastive-cycle16x8` completed all 24,000 updates, full joint-decoder ID/OOD evaluation and code analysis. This supersedes the live/pending status above. Supervisor 2757157 and workers 2757470/2757434 have exited; no further experiment is launched.

| Joint-decoder endpoint | ID correct / 5,824 | OOD correct / 1,024 |
| --- | --- | --- |
| Matched task-only | 5,816 (99.8626%) | 823 (80.3711%) |
| Auxiliary losses switched on after 12,000 updates | 5,824 (100%) | 825 (80.5664%) |

The delayed branch gains only two OOD boards (+0.1953 percentage points). The paired 5,000-resample bootstrap interval across the eight observed OOD categories is [−13.4766, +14.1626] points, not training-seed uncertainty. This single-seed comparison establishes no clear OOD advantage. Its raw OOD endpoint exceeds the preceding constant-from-start 71.2891%, but those runs had different baseline outcomes and numerical trajectories; do not attribute that cross-run change solely to the schedule. The present baseline is 80.3711%, not the earlier 89.0625% or historical best.

Delayed-cycle ID goal/correct full-code agreement is 98.2143%, versus task-only 83.7569%. ID distractor collisions are zero versus one board (0.01717%); all 56 ID categories are distinguishable in the observed goal codes, with 58 distinct messages and 54 categories using one message each. However, OOD target full-code agreement is 60.0586% versus baseline 66.4063%, and OOD distractor collisions are 6.6406% versus 2.4414%. Across 512 goal views of all 64 categories, delayed uses 72 codes with descriptive code-only category recovery ceiling 96.0938%; baseline uses 94 codes with ceiling 95.3125%. These are not candidate-board accuracy ceilings. ID consistency improved without a corresponding demonstrated OOD gain.

Independent completion audit verifies fresh initial hashes, zero inherited training, sampler replay and Adam age 24,000 per branch, midpoint recoveries with Adam age 12,000, all 12,000 inactive rows with zero coefficients/uncomputed auxiliary fields, exact activation at update 12,001, and both coefficients 0.1 thereafter. All 24,000 active module/batch clipping bounds pass. Encoder auxiliary clipping is active on 11,294/12,000 active updates (94.1167%); decoder clipping on zero. The first active 500-batch means are task CE 0.0106351, positive CE 0.472718 and contrastive CE 0.0590426; the last 500 means are task CE 0.00000104745, positive CE 0.362722 and contrastive CE 0.0204645. Mean weighted auxiliary at the end is 0.0383186. The relative gradient cap becomes restrictive as task gradients shrink; this is an observed update constraint, not proof of why OOD is unchanged. Midpoint parameters between GPUs are not identical, as already observed during smoke, despite matched initial hashes and sampler; preserve this numerical-reproducibility limitation.

Automated complete-trial/source/corpus verification and finite-gradient checks pass. Comparison SHA256 `d713dfce138ddaa0c08c4d18a4a6d207806cb0c0d02db6aef3dc2bedfe7a93f0`; independent audit script SHA256 `f3bff0d2376b19f112a6e0ed23b1d862283d154b1836e7d36d00f1298ac0f6a9`. Evidence: run `completion-verification.json`, `comparison/summary.json`, `expected/cycle-batch-history.json` and archived midpoint recoveries. Queue duration 771.75 seconds (12.86 minutes), including evaluation/report; delayed training/diagnostics/recovery 707.40 seconds, baseline 459.61 seconds. Production cost 48,000 new updates, 6,144,000 record visits and 1,078,601,715,941,376 supported-operator FLOPs; zero inherited updates. Sixteen preflight updates remain separate. The save_figure outputs (two PDFs/CSV) are retained and PNG inspected. Prelaunch 308 tests remain applicable; no training source changed in this completion audit.

Untried follow-up: fork both continuation arms from the exact same saved midpoint, including Adam and sampler, to better isolate the auxiliary intervention from the divergent task-only prefixes; inspect late gradient-cap scales before changing clipping. Neither follow-up is launched. All older failures/stopped queues and the original local atlas remain intact. No test-ID inference or upload.


## 28 October 2026 — full-way 3×4 completed

Both fresh seed-0 branches in `runs/object-selection-20261028-fresh-contrastive-cycle3x4` completed 24,000 updates, full joint-decoder ID/OOD evaluation and code analysis. This supersedes prior live status. Supervisor 2952951 and workers 2953113/2953111 exited; no new run is launched.

| Joint-decoder endpoint | ID correct / 5,824 | OOD correct / 1,024 |
| --- | --- | --- |
| Matched 3×4 task-only | 5,604 (96.2225%) | 369 (36.0352%) |
| 3×4 full-way cycle + contrastive | 4,642 (79.7047%) | 609 (59.4727%) |

The auxiliary branch gains 240 OOD boards (+23.4375 percentage points) but loses 962 ID boards (−16.5179 points), failing the declared 80% ID competence threshold. The paired 5,000-resample bootstrap interval over eight observed OOD categories is [−9.375, +52.9297] points; it includes zero and is not training-seed uncertainty. Treat this as a single-seed exploratory trade-off, not a confirmed generalisation improvement. Prior 16×8 baselines are not this run's matched control.

The nominal 64-code capacity is not utilised: only 20 observed codes across 512 goal views of all 64 categories with auxiliaries, versus baseline 51. The 56 ID categories use 20 versus 50 codes, with descriptive code-only category-recovery ceilings 35.2679% versus 77.2321%; these are not candidate-board accuracy ceilings. Full goal/correct-candidate agreement improves to 93.4753% ID and 86.3281% OOD (baseline 81.7651%/67.7734%), but any distractor/goal full-code collision is 35.1820% ID and 36.3281% OOD (baseline 4.2067%/21.4844%). The model again trades discrimination for consistency; the negative term does not ensure distinct hard argmax codes. Across all64, code-only recovery ceilings are 30.8594% auxiliary versus 70.3125% baseline. Both OOD and ID results retain every declared board.

Independent completion audit verifies the reconstructed fresh 3×4 initial hashes, zero inherited cost, all 24,000 sampler steps and Adam age per branch, finite checkpoint/recovery equality, both coefficients 0.1 from update one and all 48,000 module/batch gradient bounds. Encoder auxiliary clipping applied on 3,593 updates (14.9708%); decoder on none. Automated source/corpus/full-array and finite-gradient checks pass. Comparison SHA256 `5d971eb9c00a2ffbd90c7979e50e62425bcede4ac3fdcee9e5ae2cad916cc4da`; audit script SHA256 `c21a970eabeeb9070f5010579ad75afa06fda98f6ae36113e037b670455edabd`. Evidence is the run's `completion-verification.json`, `comparison/summary.json`, and `expected/cycle-batch-history.json`.

Queue duration 921.77 seconds (15.36 minutes), including evaluation/report; task-only training/diagnostics/recovery 460.45 seconds, auxiliary 857.88 seconds. Production cost: 48,000 new updates, 6,144,000 record visits and 1,366,317,965,377,536 supported-operator FLOPs, zero inherited updates. Sixteen smoke updates remain separately counted. Existing save_figure exports (two PDFs/CSV) retained and PNG inspected. Prelaunch 310 tests remain applicable; no scientific source changed in this completion audit. Numerical trajectory variability remains an acknowledged limitation.

Untried next diagnostic: inspect how much the contrastive ranking exploits soft-score differences among objects with identical hard codes, and separate the negative term from positive confidence sharpening. Neither diagnostic nor another training run is launched. Keep all older failures, stopped queues and the original local atlas unchanged; no final test-ID inference or upload.


## 29 October 2026 — full fresh ramped grid completed

The earlier live status is superseded. All 63 matched pairs (126 models, 21 architectures, seeds 0/1/2) completed 24,000 updates per model with zero execution/audit failures. Root status is complete with no active campaign jobs. Wall time 44,782.42 seconds (12.44 hours). Production cost is 3,024,000 optimiser updates and 387,072,000 record visits, with zero inherited updates; the 64 preflight updates remain separate. Poor/collapsed scientific outcomes remain in all aggregates.

Independent final readback checks every pair audit seed/update count and comparison SHA, zero inherited updates, exact saved split metrics, all 21 complete three-seed memberships, and all means/sample SDs/paired differences. Evidence: `runs/object-selection-20261029-best-ramped-code-conflicts/summary.json` (campaign_completion_verification); final grid SHA256 `65361056bda4fc338861413726d629dec81405c5bffbd351feb5473b1bb6b8a1`. This verifies saved audit bindings and aggregation; it does not repeat optimiser replay already performed by each pair audit.

Best three-seed mean OOD is task-only 32×64: 88.9974% (sample SD 6.3019 percentage points). Best auxiliary mean is 32×16: 85.3190% (SD 4.2346), versus its task-only 85.1888% (SD 3.0451). The auxiliaries improve the mean in 6/21 cells and lower it in 15/21. The strongest observed positive mean difference is 8×8: 77.8320% versus 71.1589%, +6.6732 points, positive in all three seeds. More independent seeds for this cell are an untried follow-up, not a launched experiment or a confirmed superiority result.

Best individual OOD endpoint in this sweep is ramped 16×8 seed 2: 969/1,024 (94.6289%) OOD and 5,816/5,824 (99.8626%) ID. Its other seeds reach 66.8945% and 78.2227% OOD, so the selected result is not consistently replicated. Best individual task-only endpoint is 16×32 seed 1: 966/1,024 (94.3359%). All these OOD results are exposed development comparisons, not a new held-out confirmation. The local grid remains `runs/object-selection-20261028-fresh-ramped-contrastive-grid/index.html`. No further training was launched.

| Slots × alphabet | Task-only OOD mean ± sample SD (%) | Ramped OOD mean ± sample SD (%) |
| --- | --- | --- |
| 3×4 | 60.06 ± 16.94 | 62.50 ± 6.45 |
| 4×4 | 65.43 ± 5.73 | 61.39 ± 13.62 |
| 4×8 | 71.00 ± 8.50 | 70.28 ± 3.63 |
| 4×16 | 64.68 ± 3.91 | 68.20 ± 10.01 |
| 4×32 | 68.72 ± 7.41 | 56.09 ± 20.90 |
| 8×2 | 63.74 ± 8.12 | 47.14 ± 28.68 |
| 8×4 | 70.77 ± 17.88 | 72.79 ± 13.26 |
| 8×8 | 71.16 ± 3.27 | 77.83 ± 1.22 |
| 8×16 | 72.69 ± 4.21 | 66.76 ± 9.53 |
| 8×32 | 76.76 ± 6.04 | 64.23 ± 17.04 |
| 16×2 | 62.24 ± 7.20 | 64.65 ± 8.69 |
| 16×4 | 76.89 ± 10.73 | 75.85 ± 1.62 |
| 16×8 | 84.77 ± 3.12 | 79.92 ± 13.94 |
| 16×16 | 83.82 ± 5.80 | 77.51 ± 4.78 |
| 16×32 | 87.83 ± 6.31 | 76.66 ± 3.45 |
| 32×2 | 73.37 ± 7.07 | 59.24 ± 39.16 |
| 32×4 | 84.44 ± 7.75 | 82.75 ± 4.25 |
| 32×8 | 87.53 ± 4.45 | 79.75 ± 10.32 |
| 32×16 | 85.19 ± 3.05 | 85.32 ± 4.23 |
| 32×32 | 84.90 ± 4.12 | 79.26 ± 5.27 |
| 32×64 | 89.00 ± 6.30 | 85.16 ± 2.99 |


## 29 October 2026 — code conflicts in the winning ramped run

User request: take the best run and identify its code conflicts. Inspect the fixed 24,000-update 16×8 seed-2 ramped endpoint, checkpoint SHA256 `d8744f571fbf36dc1d192bcc40de2bb77a4100634adbe844c0744c35668d58f0`. Motivation: distinguish missing information in the encoder from decoder selection errors. No directional result was assumed. This is analysis of an OOD-selected development winner, not a new independent test.

The 512 distinct goal images (64 categories, eight views each) use 57 codes; nine codes are shared by multiple categories. The 56 ID categories each use one code but only 55 distinct codes. Across all64, 61 categories have one code and three vary across views. The table lists exact full-message collisions, not merely matching individual symbols; each count is out of eight observed goal views.

| Shared message | Categories and observed view counts |
| --- | --- |
| `5 0 5 1 1 6 5 4 3 4 3 5 5 7 5 2` | red 35 mm sphere (ID, 8/8); yellow 55 mm octahedron (OOD, 1/8) |
| `5 6 5 1 1 6 4 4 1 4 5 5 5 7 5 2` | red 55 mm cube (ID, 8/8); yellow 65 mm octahedron (OOD, 8/8) |
| `5 0 5 1 1 6 5 4 1 4 5 5 5 7 5 2` | red 55 mm octahedron (ID, 8/8); yellow 55 mm cube (OOD, 8/8) |
| `3 6 5 1 1 7 4 4 1 4 5 5 5 7 5 2` | red 65 mm octahedron (ID, 8/8); yellow 65 mm cube (OOD, 6/8) |
| `6 7 5 1 5 5 7 5 6 7 0 1 7 3 7 1` | blue 65 mm cube (ID, 8/8); blue 65 mm octahedron (ID, 8/8) |
| `3 6 5 1 1 7 4 4 1 4 5 6 5 7 5 2` | yellow 55 mm sphere (ID, 8/8); yellow 65 mm cube (OOD, 2/8) |
| `6 3 6 4 5 5 7 5 6 7 6 1 4 3 7 1` | green 35 mm sphere (ID, 8/8); green 55 mm octahedron (OOD, 6/8) |
| `6 3 6 4 5 5 7 5 6 7 0 1 7 3 7 1` | green 45 mm sphere (ID, 8/8); green 65 mm cube (OOD, 8/8); green 65 mm octahedron (OOD, 8/8) |
| `6 3 6 4 5 5 7 5 6 7 6 1 7 3 7 1` | green 55 mm cube (OOD, 8/8); green 55 mm octahedron (OOD, 2/8) |

All eight ID errors select blue 65 mm cube for blue 65 mm octahedron. These categories have identical codes in all observed ID goal views, and their identical ordered candidate-board/code group imposes exactly eight unavoidable errors. The model attains that finite ID ceiling of 99.8626%.

OOD has 55 errors. Eleven groups with identical ordered candidate image IDs and identical goal codes but different correct target indices impose at least 46 errors, giving an empirical frozen-channel ceiling of 978/1,024 (95.5078%). Saved predictions are constant within every identical-input group and achieve the majority optimum in all ambiguous groups: 46 errors there and nine elsewhere. This bound concerns the observed finite boards, not all possible scenes. A decoder-only change cannot remove those 46 errors under the same inputs; changing the encoder is necessary. Cross-category code sharing alone does not imply a failure on every board, since candidate context can disambiguate categories that never compete on the same board.

All55 OOD errors have at least one distractor sharing the goal code, among125 such boards total (12.2070%). Correct candidate code differs from goal code on176 boards (17.1875%), including15 errors. These are distinct diagnostics: the decoder uses candidate images, not their re-encoded categorical codes, so candidate-code collisions alone are not an information-theoretic proof of unavoidable errors.

| OOD goal | Wrong selection | Errors |
| --- | --- | --- |
| green 65 mm cube | green 65 mm octahedron | 24 |
| green 55 mm octahedron | green 55 mm cube | 14 |
| green 65 mm octahedron | green 65 mm cube | 8 |
| green 55 mm octahedron | green 35 mm sphere | 6 |
| yellow 65 mm cube | yellow 55 mm sphere | 2 |
| yellow 55 mm octahedron | red 35 mm sphere | 1 |

Reproducible local evidence: `runs/object-selection-20261029-best-ramped-code-conflicts/{analyse.py,summary.json,index.html}`. Analysis SHA256 `025fc13b4a3bc2fc27853804493076eacdd7752f908672de10d7711fb3f475dc`; manifest SHA256 `ce788eb0f1eaa1a942e6810598379111049291d6c4ac3f8adcfbf851133df500`. Checks align every saved record ID/target/prediction, independently reconstruct goal and candidate code mappings, verify duplicate-input predictions, and reproduce existing empirical ceilings exactly. No weights updated, new inference, test-ID evaluation or uploads. Original atlas and old runs are preserved. The local HTML displays coloured full codes and the entire collision/error table.

Untried follow-up: train a controlled representation-separation variant targeting hard-code distinguishability while checking ID/OOD across seeds; softer candidate ranking has not guaranteed distinct hard codes. This inspection does not establish which training change will repair collisions. No new training is launched.


## 29 October 2026 — grid3 corpus complete

Rendering from committed source `5aaec0c` exited normally and produced all 2,640 real MuJoCo RGB images. Complete counts match the registered declaration: 197,064 fit, 1,288 outer-query, 1,288 validation-ID, 1,288 final-ID and 224 OOD records. Loader/checksum verification, every archived package-source hash, exact 27/23/4 category allocation, full pair coverage and equal target counts passed. New namespace: `runs/object-selection-20261029-grid3-v1/dataset`; verification and visual artefacts: adjacent `preview/verification.json`, `grid.pdf`, `grid.titled.pdf`, `grid.csv`, `grid.png`. All 27 real category exemplars were visually inspected, including the four outlined OOD cells; shape, colour and size labels agree with the declared rendering. This is execution/allocation verification, not a learning result. No model was trained or evaluated, and no old queue was restarted.

Manifest SHA256 `8ab4dd55eb3350fb8aea39c5fef360e6cb9d6900c4aba07524042a31ad49ef63`; image-bank SHA256 `7e19f46c1ceb18c0f65f781e29e805e793953d97aa305dd40444a6c774b8b121`. Known EGL DRM warnings appeared while Mesa completed real rendering; no renderer substitution. The earlier pending-render status is superseded. All 322 tests remain the applicable source verification; only completion documentation changed after rendering. The repository retains the unrelated untracked `thoughts.md`.

Remaining work is a separately scoped new training comparison and ontology-aware model-analysis presentation. Historical four-level visualisation/geometry helpers and runners with explicit 56-class/old-schema assumptions must not be relabelled as grid3-compatible. Generic selection loading, producer/consumer execution and balanced pair-cover construction are verified for this corpus. No accuracy direction or uncertainty estimate exists for the new setup yet.


## 29 October 2026 — grid3 16×8 run complete

The authorised seed-0 ramped cycle/contrastive run completed all24,000 updates and its full queued evaluation/analysis in889.85seconds (14.83minutes). Supervisor1848880 and worker1849022 have exited; prior live status is superseded. Namespace `runs/object-selection-20261029-grid3-ramped16x8-v1`. ID validation:1,288/1,288 (100%); OOD:104/224 (46.4286%). No-code controls:184/1,288 ID (14.2857%) and0/224 OOD. The ID competence/code-gap gate passes; this does not establish compositional generalisation or acquisition benefit.

All four OOD categories have56 retained boards: green large cube0/56 (0%), blue medium cube24/56 (42.8571%), blue large tetrahedron24/56 (42.8571%), blue large cube56/56 (100%). This is one training seed with only four held-out combinations and repeated views/boards, not224 independent category samples; no training-seed uncertainty or matched task-only comparison exists. No confirmation or further training is launched.

Independent terminal audit passes fresh CPU initial hashes, zero inherited updates, exact sampler replay, all Adam ages24,000, all24,000 paired ramp weights and48,000 module gradient bounds. Encoder clipping applied on19,439 updates, decoder on none. Ordered ID/OOD record IDs, targets and identity/no-code outcomes are complete; all27-category atlas labels and four OOD cells are verified. The queue report verifies source/corpus/checkpoint/recovery bindings. Production cost24,000 new updates/3,072,000 record visits, training838.99seconds; eight smoke updates remain separate. No scientific source changed after launch;325 prelaunch tests plus completion audits remain applicable.

All23 ID categories have distinct view-consistent codes. Across216 goal views of all27 categories there are24 distinct codes;25 categories use one code across views. OOD full goal/correct-candidate code agreement is75.8929%, and22.3214% of boards contain a distractor with the goal's full code. Exact identical-board/goal-code groups impose16 unavoidable OOD errors (92.8571% finite frozen-channel ceiling), below the actual120 errors; this is a descriptive bound, not a causal diagnosis. Candidate code collisions alone do not prove unavoidable errors because the decoder sees candidate pixels. Untried next work includes inspecting wrong selections/code aliases and a matched task-only/multi-seed comparison; neither is launched.

Evidence: `completion-verification.json`, `comparison/{summary,verification}.json`, `resident-ood/expected/report.json`, complete trial arrays and `code-analysis/expected/{summary.json,class-code-grid.html}` under the run. Comparison SHA256 `3313e5884de941a253c76825d6053e46a94439052710aef1ce062ba8143bfe1b`. Audit source `runs/object-selection-20261029-grid3-ramped-audit.py` SHA256 `746fd3151f4c28bd097b3727f78ecadac813d177d2d4a94b20e288f3ce191e43`. Old runs, failed/censored outcomes and original atlas remain unchanged.


## 29 October 2026 — continuous128 grid3 run complete

The continuous task-only seed-0 run finished all24,000 updates and complete endpoint evaluation/audit in454.40seconds (7.57minutes). Supervisor1883918 and worker1884081 have exited; prior live status is superseded. Namespace `runs/object-selection-20261029-grid3-continuous128-v1`. ID validation1,288/1,288 (100%); OOD184/224 (82.1429%). No-code184/1,288 ID (14.2857%) and0/224 OOD. All outcomes are retained. The ID competence/code-gap gate passes.

OOD counts, each out of56: green large cube49 (87.5%); blue medium cube33 (58.9286%); blue large tetrahedron53 (94.6429%); blue large cube49 (87.5%). Compared with the previous ramped discrete16×8 seed0, aggregate OOD improves from104 to184 correct (+35.7143percentage points), while blue large cube drops from56 to49. Both ID endpoints are100%. This compares full recipes: continuous removes quantisation, score normalisation and auxiliaries, and128 unrestricted real values have greater communication capacity than16 eight-way symbols. One seed/four held-out categories do not establish a reliable generalisation benefit or isolate quantisation. No new runs or geometry analyses launched.

Terminal audit verifies fresh initial hashes equal to the previous discrete initial weights, zero inherited updates, exact sampler replay, all Adam ages24,000, checkpoint/recovery equality, finite unquantised channel values, and complete ordered ID/OOD arrays. Independent status readback additionally verifies summary/checkpoint/current-and-archived source hashes and reconstructs every identity/no-code outcome against declared record IDs and targets. Source unchanged after launch;329 prelaunch tests remain applicable. Production cost24,000 updates/3,072,000 record visits,428.99seconds optimiser loop; eight smoke updates remain separate. This is update-matched, not compute-matched.

Evidence: run `summary.json`, `verification.json`, complete `continuous/validation-*` and `resident-ood/continuous/` outputs. Summary SHA256 `a48124c1d717332b507f723f44b018d1394dd52a73d1a6c97e09ce4a784b9e2c`; checkpoint SHA256 `086490d16005054420e1ab95a224779974018685e6b30462c69b0a3af26fe670`. Next untried comparisons are additional seeds and a discrete task-only control; continuous geometry on this ontology is also unlaunched. Preserve old data, checkpoints, atlas, failures and unrelated `thoughts.md`.


## 29 October 2026 — continuous128 loss and gradient curves

The user asks whether loss plateaued or gradients dropped and requests the curves. `scripts/plot_selection_training_gradients.py` reads saved diagnostics only; no model inference, training, new evaluation or checkpoint selection. Outputs are `runs/object-selection-20261029-grid3-continuous128-curves/{training-gradients,parameter-gradients}.{pdf,titled.pdf,csv,png}`, plus summary/verification JSON. Both main curves and the26-parameter heatmap were visually inspected. Figures use `analysis.figures.save_figure`; all49 recorded ages and1,274 parameter norms are retained without smoothing or filtering.

These are fixed-training diagnostics, not per-update minibatch logs. Loss/gradient measurements use the same128 training examples (diagnostic seed231031), every500 updates including0; accuracy also uses a separate fixed1,120-example training set. Parameter gradients are raw task-loss norms before clipping/Adam. Aggregate encoder/decoder norms are square roots of summed squared tensor norms. Channel-value gradients are separately labelled and are not parameter or optimiser-update norms. The historical JSON key `training_probe_accuracy` means fixed training-set accuracy, not a fitted probing model.

Observed: initial CE1.945931; at4,000 updates CE5.67585e-6 and both fixed-set accuracies100%, followed by transient regressions at4,500–6,000. From6,500 onward both fixed sets remain100%; CE9.23858e-7 at6,500 falls to1.86265e-9 at16,500–17,500. At18,000 it rebounds to6.41750e-6 with gradients rising too, while accuracy stays100%; the cause is not identified. Final CE9.31322e-8. Thus training accuracy saturates and loss becomes negligible, with continued confidence changes rather than monotonic loss or a high-loss plateau.

Final encoder/decoder raw gradient L2 norms4.29381e-6/8.46643e-6, versus early observed peaks12.9025/16.9038, around six orders smaller. Final channel-gradient norm8.53986e-8. All logged norms are finite and no parameter-tensor norm is exactly zero; this does not establish that every individual unit has nonzero gradients. The shared final score bias is near zero throughout, consistent with adding the same bias to every candidate score cancelling in softmax CE, not by itself evidence of a disconnected encoder. Learning rate decays by design to1e-4. The plotted raw gradients do not include that multiplier or Adam preconditioning; they do not measure actual step norms.

Interpretation: evidence is consistent with very small task gradients once the observed training examples are solved. It does not diagnose pathological vanishing gradients or explain residual OOD errors. No intermediate validation/OOD trajectory was retained here, so these plots cannot show whether OOD plateaued, improved or worsened before24,000. Untried follow-up: retain fixed-age checkpoints and separately evaluate their ID/OOD curves; do not infer this trajectory from final82.14% OOD alone.

Verification independently matches the49-row trace against `recovery.pt`, recomputes aggregate norms from individual tensors using NumPy, and checks all1,274 parameter CSV values against the raw log. Lint/whitespace checks pass. This is analysis-only; no new tests or full training-suite rerun needed. Existing329-test training verification remains applicable. Source/config/corpus and all completed model outputs are unchanged; unrelated `thoughts.md` remains untouched.


## 29 October 2026 — 6,400-update continuous run complete

Source `1555c85` launched supervisor2156066, CUDA0 trainer2156273 and endpoint evaluator2158748. All have exited normally. The requested fresh seed-0 run completed exactly6,400 updates plus full evaluation/audit in136.23seconds (2.27minutes), with112.44seconds optimiser-loop time. Namespace `runs/object-selection-20261029-grid3-continuous128-6400-v1`. No Python source changed. ID validation1,288/1,288 (100%); OOD206/224 (91.9643%). No-code184/1,288 ID (14.2857%) and16/224 OOD (7.1429%). ID competence/code-gap gate passes; every failed outcome is retained.

OOD category counts, each out of56: green large cube44 (78.5714%); blue medium cube53 (94.6429%); blue large tetrahedron56 (100%); blue large cube53 (94.6429%). Against the24k continuous result184/224 (82.1429%), this is+22 correct/+9.8214percentage points overall:37 previously wrong boards now correct and15 previously correct now wrong. Green large cube drops from49 to44; gains are not universal. Both ID endpoints are100%.

Terminal audit passes fresh initial hashes, zero inherited updates, exact sampler replay, Adam age6,400, checkpoint/recovery equality, finite continuous values and complete ordered ID/OOD outcomes. Independent readback confirms all current/archived source/config hashes, checkpoint/summary hashes, equal full initial-verification records against the24k run (parameters/sampler/diagnostic batch), and reconstructs both controls' outcomes. FinalLR0.0001;13 fixed diagnostic ages0..6,000 remain distinct from the6,400 final checkpoint. Cost819,200 new record visits; no additional smoke or inherited optimiser cost.

Interpretation remains a single-seed shorter-recipe result, not proof that early stopping improves generalisation. The cosine horizon was shortened to6,400, so duration and post-warmup LR trajectory both change. Four OOD categories/repeated boards do not supply training-seed uncertainty. No new default is adopted and no further training launched. An exact-prefix comparison with the24k schedule or independent seeds remains untried.

Evidence: `summary.json`, `verification.json`, `budget-comparison.json` and full trial arrays under the new run. New summary SHA256 `934e0ad83b281b8a1d1f59a573ed28d39735e0d74128c4ab65013acc78e1ac00`; checkpoint SHA256 `3801ddf5836a6d8c921ddec29f1f712cc6db3a17f6fac2388019972e6363884a`. Prior24k summary SHA256 `a48124c1d717332b507f723f44b018d1394dd52a73d1a6c97e09ce4a784b9e2c` stays unchanged. Previous329-test verification remains applicable to unchanged Python sources. Old runs, figures, failures and unrelated `thoughts.md` are preserved.


## 29 October 2026 — discrete6,400 run complete

Source `14ff027` launched supervisor2163176 and CUDA0 trainer2163315; both have exited normally. The fresh discrete16×8 ramped cycle/contrastive run completed exactly6,400 updates, all ID/OOD evaluation, frozen code analysis and report in264.76seconds (4.41minutes), including219.81seconds optimiser loop. Namespace `runs/object-selection-20261029-grid3-ramped16x8-6400-v1`. ID validation1,288/1,288 (100%); OOD187/224 (83.4821%). No-code184/1,288 ID (14.2857%) and24/224 OOD (10.7143%). ID competence/code-gap gate passes; all37 OOD errors are retained.

Each OOD category has56 boards: green large cube48 (85.7143%), blue medium cube44 (78.5714%), blue large tetrahedron39 (69.6429%), blue large cube56 (100%). Relative to discrete24k104/224 (46.4286%), short discrete gains83 correct/+37.0536percentage points. It remains19 correct/8.4821points below continuous6,400206/224 (91.9643%). All these ID endpoints are100%. Same seed and corpus, but cosine and auxiliary ramp horizons changed with duration; channel, normalisation and losses differ versus continuous. This is not an isolated early-stopping or quantisation effect, and one seed/four categories does not establish reliability or a new default.

Independent audit passes fresh initial model hashes, zero inherited updates, exact sampler replay, all Adam ages6,400, all6,400 paired ramp weights,12,800 module gradient bounds and complete ordered ID/OOD outcomes. Encoder auxiliary clipping on3,742 updates, decoder on none. Source/config/corpus/checkpoint/recovery and report hashes pass. A separate comparison readback binds both reference summaries and exact matching OOD record order/targets; paired flips are recorded in `budget-comparison.json`. Actual cost6,400 new updates/819,200 record visits. No new smoke or Python source change;329-test verification remains applicable.

Hard-code analysis finds23 distinct, view-consistent ID codes. Across216 views of27 categories there are27 observed codes, but this is not one code per category:24 categories are view-consistent and the four OOD categories use8 codes across32 views. OOD goal/correct-candidate full-code agreement58.0357%; distractor full-code collisions31/224 (13.8393%). Identical-board/goal-code groups still impose16 unavoidable errors (92.8571% empirical ceiling). These descriptive results do not establish the cause of remaining37 errors.

Evidence: run `completion-verification.json`, `comparison/{summary,verification}.json`, `budget-comparison.json`, full trial arrays and `code-analysis/expected/`. Comparison SHA256 `31fd954c39df2fa54b0a2dfbc66e67ab156a5478c183be85c5e8f517abd38b34`; independent audit script SHA256 `746fd3151f4c28bd097b3727f78ecadac813d177d2d4a94b20e288f3ce191e43`. Earlier runs, original atlas, failures and unrelated `thoughts.md` remain preserved. No further training launched. Additional seeds and a discrete task-only comparison remain untried.


## 29 October 2026 — discrete OOD window complete

Source `2a84623` launched supervisor2184523 and trainer2184708 (launcher2184506). The fresh6,400-update replay and all15 prespecified5,000–6,400 evaluations completed in254.10seconds; processes exited normally. All64 recovery snapshots remain retained under `runs/object-selection-20261029-grid3-discrete-ood-window-v1/repeat`. All224 OOD and1,288 ID-validation records were evaluated at each requested age, with per-record losses/predictions and checksums retained. No final-ID inference or metric-based selection occurred.

OOD task cross-entropy increased at every sampled age, from3.2624429536 at5,000 to3.4135336043 at6,400 (+4.6312%). Accuracy remained186/224 (83.0357%) throughout and every predicted index was identical across all15 checkpoints. On the unchanged38 errors, mean CE increased19.0683437962→19.9731647278; the186 correct examples improved0.0332804159→0.0303831598. Thus the aggregate increase reflects decreasing correct-target probability on existing errors, not additional misclassifications. ID accuracy stayed100%; ID CE decreased overall0.0001898804→0.0001340067. These are single-seed development observations, not uncertainty across training runs.

The replay did NOT reproduce the original final parameters exactly, despite identical initial producer/consumer hashes, sampler order and optimisation settings. Maximum absolute parameter differences are0.5857495 producer and0.5489022 consumer; this is a different realised trajectory. Its final186/224 must not overwrite the original187/224 (83.4821%). The original final checkpoint was independently evaluated on the same full OOD set: CE2.8937239742, predictions exactly matching its retained outcomes. It is shown as a separate star in the curve. Intermediate checkpoints of the original remain unavailable. The cause of the replay divergence was not isolated; do not infer that changing retention alone changes the mathematical method. No claim that this curve reconstructs the original intermediate losses.

Terminal checks passed archived/current sources and configuration, complete ordered record sets, each requested snapshot's Adam age/LR/independently replayed sampler, final checkpoint/recovery equality and unchanged inference weights. Independent audit verifies fresh initial models, all6,400 paired ramp weights and12,800 module gradient bounds, each saved per-record CE/accuracy aggregate, plus original endpoint predictions. Encoder auxiliary clipping occurred4,062 times, decoder0. Cost6,400 fresh updates/819,200 visits, plus separately recorded eight-update preflight. All333 tests previously passed; no source changed after verification or during the run.

Artifacts: `curve/ood-window.png`, `curve/ood-window.pdf`, `curve/ood-window.titled.pdf`, `curve/ood-window.csv`; `curve/{summary,verification,interpretation}.json` and root `independent-verification.json`. Figure inspected. Summary SHA256 `6b64118a1f999d276265b091d49708508d99c959a732c2afad790829f9c631ec`; curve SHA256 `47640dcf208dea91f779befe77fe1c2ef68caff966b1354e0085480eebc025f8`. Independent audit script is retained as `runs/object-selection-20261029-grid3-ood-window-audit.py`. All original runs and failures remain unchanged. No checkpoint was selected from this window and no further run launched; earlier-age curves, deterministic-kernel replay diagnosis and additional seeds remain untried. Unrelated `thoughts.md` remains untouched.


## 29 October 2026 — full discrete OOD curve complete

From commit `bbe9298`, evaluation PID2455872 completed all65 ages0,100,…,6,400 in47.16seconds with zero additional optimiser updates. It reused the discrete replay's64 archived snapshots and reconstructed update0 with both parameter hashes exactly matching the saved initial record. New output `runs/object-selection-20261029-grid3-discrete-ood-full-v1`; previous training and curve artifacts remain unchanged. All224 OOD and1,288 ID-validation records are present at every age, with identity/no-code predictions and task CE losses retained. No final-ID inference, OOD fitting or checkpoint selection.

OOD CE starts1.9459312175 at update0 (34/224,15.1786% accuracy). The lowest sampled CE is0.2653706075 at1,500 (211/224,94.1964%); highest sampled accuracy is216/224 (96.4286%) at1,700, with CE0.2773125495. ID validation accuracy at those ages is87.3447% and91.0714%, respectively: these descriptive OOD extrema do not imply a selected checkpoint or full ID competence. Final OOD CE3.4135336043 and186/224 (83.0357%), with100% ID accuracy. OOD accuracy is186/224 from2,700 onwards; CE increases throughout that sampled interval. Earlier fluctuations and all errors remain visible.

Independent audit reconstructs every complete ordered outcome and mean loss, checks source/configuration/checkpoint hashes, and confirms every array at all15 overlapping5,000–6,400 ages is bitwise equal to the previous evaluation. All65 evaluations leave model weights unchanged; every saved snapshot passes its own Adam/LR/sampler checks. The original pre-replay endpoint remains separate:187/224, CE2.8937239742, plotted as a star. This full curve describes the same realised replay as the previous late window, not the original run's unavailable intermediate trajectory.

Figure inspected; exports are `curve/ood-window.png`, `.pdf`, `.titled.pdf`, `.csv`. Root `independent-verification.json` records the extrema as descriptive only. Summary SHA256 `b14f5e9c286652ef7ea7b1d82b8b5bc2c0b11e0a1c144c63cda5b586eba0e3a7`; retained audit script `runs/object-selection-20261029-grid3-ood-full-audit.py` SHA256 `c76c0e968f043f01c66d4066a48b4249801e29862818ef9180b63751732372c7`. All10 focused curve/evaluation/recovery tests and Ruff passed; training packages unchanged, previous333-test integrated result retained. No additional training or default change. Additional seeds and isolating schedule/auxiliary effects remain untried; this one-seed trajectory cannot establish their causes. Unrelated `thoughts.md` remains untouched.


## 30 October 2026 — full discrete OOD grid complete

All63/63 requested runs completed successfully at05:31:14 UTC on30October, in6,494.62seconds (1h48m14.62s), under source `f9449df`. Supervisor2871634 has exited. The later user-requested status audit at14:42 UTC independently verified all63 terminal worker audits, all126 latest/best checkpoint hashes, all6,426 per-age trial-file hashes,51 requested ages per run, all configuration/source bindings, earliest-best choices, and all21 three-seed means/sample standard deviations. No failures, missing runs, duplicate seeds or filtered cases. Cost315,000 fresh optimiser updates/40,320,000 training visits, plus the separate16-update preflight. There are3,213 evaluation ages in total. No final-ID inference or new training was launched.

Highest mean OOD-validation-selected checkpoint scores (mean ± sample SD across seeds0/1/2):16×8,94.4940% ±5.5818points;32×64,93.0060% ±3.3507;32×16,91.9643% ±1.1811;32×32,90.1786% ±7.7324. Their corresponding final5,000-update means are68.7500%,74.5536%,72.3214%,78.2738%. The highest final mean is32×32 at78.2738% ±11.6443points. Selected-checkpoint mean ID accuracies for these four are96.0404%,96.5062%,90.8644%,91.7184%; selection does not guarantee perfect ID performance. The full low-performing4×32 group remains included (selected44.0476% ±31.2032points; final21.4286%).

Each run retains `latest.pt`, `best-ood-accuracy.pt`, all50 recovery snapshots and full latest optimiser state, all51 ID/OOD identity/no-code trial arrays and its loss/accuracy figures. Full per-seed rows are `results.json` and `grid.csv`; all21 cell aggregates are `aggregate.json`. Grid heatmap `grid.png` was inspected; plain and titled PDFs are `grid.pdf` and `grid.titled.pdf`. New root `completion-verification.json` records the independent terminal audit, result SHA256 `6cb1f39dc66bb64db8ffba08fd7033c2a4ac47536ef3ba823c4a8cd054e44609` and aggregate SHA256 `523aabd88faad25852bbecba011a5a4b1305341e0601e295c77a5fc0ef5eadc7`. Namespace remains `runs/object-selection-20261030-grid3-discrete-ood-grid-v1`.

Interpretation: these are complete three-seed development comparisons under the user-authorised OOD-selection protocol, not an unbiased test estimate, proof of a reliable architecture ordering, or an independent-consumer acquisition result. Best is selected separately per seed by OOD accuracy, earliest tie. The dataset's four OOD categories and repeated boards are shared across seeds; the reported SD measures between-seed variability only. No new default or follow-on training is adopted. Additional independent OOD validation/test categories, causal loss/schedule ablations and consumer acquisition remain untried. Source/configuration stayed frozen; previous338-test verification remains applicable. Historical runs, failed/censored history and unrelated `thoughts.md` remain untouched.


## 30 October 2026 — learned-code map of the 100% OOD checkpoint

At the user's request to show the code, inspect the learned discrete messages of16×8 seed0, best OOD update2,600. Exact checkpoint `runs/object-selection-20261030-grid3-discrete-ood-grid-v1/slots16_alphabet8-seed0/best-ood-accuracy.pt`, SHA256 `3f1be06f2187fd5e0b3a1ce0f7b9337721b95884ec56d4dd5b011fa6afb1dbca`; task outcomes224/224 OOD and1,258/1,288 ID (97.6708%). No training or weight changes.

New `scripts/show_selection_checkpoint_codes.py` binds the selected checkpoint and complete corpus/source hashes, reads the independently rechecked best-checkpoint trial codes, verifies repeated goal-image identities across boards, and independently re-encodes all216 distinct ID/OOD goal images. Every16-symbol message matches exactly. It emits a27-category modal-code PNG, plain/titled PDFs, all216 view rows in CSV/JSON, and interactive local HTML listing all31 observed category/code variants and highlighting shared messages. Four OOD categories are marked orange; view counts expose every non-modal variant. Numeric symbols0–7 are arbitrary categorical IDs. Code layout is for the grid3 corpus; labels/slot counts and headline accuracy derive from checkpoint metadata.

Observed26 distinct messages across27 categories and216 views;23 categories are view-consistent, including all four OOD categories (8/8 views each). The four varying ID categories are red medium sphere (modal6/8), red small cube (6/8), blue small sphere (5/8) and blue medium tetrahedron (5/8). All four OOD messages also occur for an ID category: green large cube shares with green medium sphere; blue medium cube with green small sphere; blue large tetrahedron with one blue-small-sphere variant; blue large cube with blue medium sphere. A fifth shared-code pair is green large sphere/blue large sphere. Thus100% finite OOD selection accuracy does not establish unique category codes or disentangled factors; no causal claim about the decoder follows from this map alone.

Final artifacts `runs/object-selection-20261030-grid3-best-ood-code-map-v2/{code-map.png,code-map.pdf,code-map.titled.pdf,code-map.csv,all-codes.html,summary.json,verification.json}`. The initial v1 export is retained; v2 derives captions from checkpoint metadata and has identical analytical summary/codes. Both executions verified checkpoint/source immutability and no gradients/final-ID inference. Figure inspected; independent CSV readback verifies all216 rows, and HTML parsing verifies all31 variants/four OOD rows. Ruff and whitespace checks pass. No redundant full training-suite rerun: unchanged model/training packages retain338-test verification; this analysis is checked directly against the saved checkpoint and all images. User-facing display uses modal codes only with exact frequencies; HTML/CSV preserve every variant. Historical runs and unrelated `thoughts.md` remain untouched.


## 30 October 2026 — correction: OOD pair coverage is not full disambiguation

The user questioned the shared ID/OOD messages. A source and actual-record audit confirms a gap in the grid3 evaluation guarantee. `pair_cover.declare` uses all27 categories as the OOD candidate pool but only the four held-out categories as allowed OOD targets; `validate_pair_cover` checks complete goal coverage only for those allowed targets. The existing grid3 tests verify this weaker declared property. Earlier references to complete pair coverage must not be interpreted as bidirectional disambiguation across all27 categories. No claim of global category-unique codes follows from100% on the current OOD split.

Actual records: training has1,173 unique ordered pixel boards, all253 ID-ID category pairs present and tested in both target directions; ID validation has23 boards and the same253/253 bidirectional pairs. OOD has11 boards covering all98 pairs involving an OOD category (92 ID-OOD plus6 OOD-OOD), but only6/98 are tested in both directions. Every one of the92 ID-OOD pairs lacks the ID-target query on that identical OOD board. ID validation uses different boards without OOD candidates. Co-occurrence alone therefore does not force different messages for an ID/OOD pair. Training remains free of OOD images, as intended; this is an evaluation-design limitation, not evidence that held-out pixels leaked into training.

For the selected16×8 seed0 update2,600 model, grouping actual records by identical ordered candidate-image IDs and identical hard goal code gives the irreducible error count
\(E_{\min}=\sum_{(B,z)}[n(B,z)-\max_y n(B,z,y)]\).
ID validation has16 unavoidable errors out of1,288 (actual30 errors); its97.6708% ID score is not perfect. The current OOD-only target set has0 unavoidable errors and actual0/224 errors. Thus its100% OOD result is valid for the declared224 tasks but cannot certify complete27-category disambiguation.

A frozen-model counterfactual verifies the gap directly. Existing OOD board `test_ood/pair-cover/7` contains both green large cube (position1, zero-based) and green medium sphere (position5). Its registered cube query `test_ood/pair-cover/7/c1s2h2/4` shares code `0 4 1 6 0 0 1 5 7 0 0 4 5 1 1 7` with ID-validation goal `val_id/pair-cover/6/c1s1h0/7`. Keeping that exact board and replacing only the goal image with this ID example yields bitwise identical hard codes and decoder score vectors; both queries select the cube. The registered OOD query succeeds; the missing reverse ID query fails. This single counterfactual combines an existing ID-validation goal image with an OOD board and is not a new corpus accuracy estimate. No model/dataset changes, fitting or final-ID inference occurred.

Evidence: `runs/object-selection-20261030-grid3-disambiguation-audit-v1/{audit.json,counterfactual.npz}`. Reproducible diagnostic script `runs/audit_selection_grid3_disambiguation.py`, SHA256 `f3d2df2654431995609df4843bcceee093857c1040ae25e6ca1ff4d76970b9b1`; exact checkpoint SHA256 remains `3f1be06f2187fd5e0b3a1ce0f7b9337721b95884ec56d4dd5b011fa6afb1dbca`. Full original corpus validation passed, exposing the insufficiency of the declared guard rather than a corrupted dataset. All previous grid results and losses remain retained with this interpretation correction.

A stronger evaluation must include both target directions on identical candidate boards for every category pair, including ID queries on boards with OOD candidates, with all declared goal views. Global disambiguation and code collisions should be checked explicitly; perfect paired-query success would require disjoint observed code sets across categories, while view-invariant one-code-per-category remains a separate property. A repair requires a separately versioned evaluation and direct regression guards, retaining original results; no such repair/retraining was launched in response to this diagnostic question. The previous338 passing tests do not establish this stronger guarantee. Preserve this limitation in future reports until a new protocol is implemented and verified.


## 30 October 2026 — descriptive pattern in the selected messages

The user asks for the pattern in `grid3-best-ood-code-map-v2/all-codes.html`. New analysis-only `scripts/analyse_selection_code_patterns.py` reads the already verified216 goal-view messages and bound real128×128 images; no network inference, retraining or final-ID use. Motivation is to distinguish separate abstract-factor tokens from correlated visual features. Preserve the known missing reverse ID–OOD queries and all original outcomes.

A strong red/not-red grouping appears: slot3 is7 for every red view and1 for every green/blue view (216/216). Every red view also fixes slots5/10/11/13/16 at4/2/4/4/3, though some non-red categories use those values. Comparing modal codes for the nine matched shape-size combinations, red↔green changes12.1111 of16 slots on average, red↔blue11.0, green↔blue1.5556. This is descriptive category matching, not nuisance-matched pixel intervention. Every slot uses only2 or3 of the8 available symbols in these images.

Coloured-pixel footprint is measured as count(maxRGB−minRGB>20); the exemplar background is grey. Exact posthoc rules on all216 views: slot7=6 below776 pixels, otherwise3 for red or1 for non-red; slot12=2 below1,520 pixels, otherwise1 for red or4 for non-red. The small-footprint group consists of small tetrahedra/small cubes/medium tetrahedra; the intermediate group small spheres/large tetrahedra/medium cubes; the large group medium spheres/large cubes/large spheres. This is apparent area, not nominal physical size: equal circumscribed diameters render different footprints for different shapes. Both fixed cutoffs remain exact at colour-mask thresholds10 and30; this checks segmentation sensitivity only. Slot7's observed low/high bounds at threshold20 are732/820 pixels; slot12's are1,282/1,758. The cutoffs were chosen between these observed ranges, not independently calibrated.

Two further exact rules: slot6=2 only for red medium/large spheres or cubes,0 otherwise (216/216); for non-red objects, slot14=2 only for large spheres,1 otherwise (144/144). Slots5 and11 agree on211/216 views (97.6852%); mapping slot5=4→slot13=4, else→5 matches213/216 (98.6111%). There is no exact deterministic redundancy between any two entire slots in the inspected216 messages, but several are nearly copies. Shape/size refinements remain distributed and colour-dependent. These observations support an approximate red/not-red plus apparent-footprint description, not proven causal use of area or a clean three-factor code.

An exploratory five-nearest-view surrogate using only red/not-red plus log footprint, excluding every view of the predicted category from its neighbours, reproduces90.5382% of individual symbols but only7.4074% of complete messages. The red-flag-only majority baseline reproduces79.3981% of symbols and11.1111% of complete messages. Full colour plus area gives90.9433%/14.8148%. Other retained baselines use colour, colour+nominal size, colour+shape. This illustrates partial regularity, not a complete grammar; token accuracy is boosted by near-repeated slots. These posthoc surrogates reuse the exploratory atlas and are not independent test evaluations. No neural model is fitted or changed.

Artifacts: `runs/object-selection-20261030-grid3-code-patterns-v1/` contains summary/verification JSON, all-view measured-footprint CSV, category footprint CSV, slot metrics CSV, all surrogate prediction arrays, and an area-sorted code map (`footprint-pattern.png`, plain/titled PDFs, data CSV). Plot inspected; columns3/7/12 outlined and area thresholds separate the rows. Independent export readback verifies all216 rule predictions and recomputes every surrogate token/whole-message score. Mask-threshold robustness is verified with the same fixed cutoffs. Ruff and whitespace checks pass. Analysis-only; unchanged training/model packages retain338-test verification. Controlled image interventions to establish causality remain untried. Unrelated `thoughts.md` stays untouched.

## 2 November 2026 — exploratory NLI list run, hard-code collapse

A fresh seed0 task-only NLI run on Seq-v1 COMPOSE completed10,000updates ×64 using the hard-channel/latent-workspace extensions (four slots,64symbols). All ten development checkpoints scored0/1,380 exact query outputs. Earliest-tie ID selection retained update1,000; final10k weights are preserved separately. The selected checkpoint scored0/2,760 familiar-operation test queries and0/2,760 held-out depth2–4 composition queries. Every development episode emitted the same code `[24,24,24,24]`; no useful task-specific hard abstractions or competence are demonstrated. Complete predictions and failures remain in cluster `runs/nli-compose-20261102-v1/hard-analysis/`.

A separately registered20k deterministic-softmax code control was chosen before these final outcomes were opened and remains in progress at this entry. It has no finite discrete-capacity claim. This is single-seed exploratory training, not an acquisition comparison. Exact method, evidence, uncertainty limitations and next steps: `logs/2026-11-02-nli-list-abstractions.md`.

### Completed relaxed NLI control

The separately registered deterministic-softmax control completed 20,000 updates. All twenty ID-validation checkpoints scored 0/1,380, and its ID-selected checkpoint scored 0/2,760 final-ID and 0/2,760 OOD under native soft inference and explicit hard projection. The final-update checkpoint also fails all development queries. Argmax codes are always `[24,24,24,24]`; selected soft probabilities vary slightly, whereas final probabilities are nearly saturated (mean maximum 0.999997854). Output length/list syntax is learned, but useful task transformations and compositional abstractions are not demonstrated. These are single-seed task-only/workspace NLI extensions with unequal budgets, not a faithful paper reproduction or a compute-matched discreteness comparison.

Both complete runs, selected/final checkpoints, recovery state and every failure are preserved under cluster `runs/nli-compose-20261102-v1/`. Independent readback verifies all 125 Adam states reached the declared update counts and recomputes the saved primary outcomes. No job remains active. Exact seeds, costs, untried ideas and limitations are in the dated log; no acquisition or new competence claim follows.


## 3 November 2026 — normalised hard NLI completed, collapsed

The authorised GPU1 paper-scale control completed all100,000 updates ×512, covering all two million training specifications, and exited normally. Training took5,772.14seconds (96.20minutes), validation43.51seconds; peak CUDA allocation5,891.88MiB. All100 development validations scored0/15,000 exact outputs and used one code. The fixed final100k checkpoint scores0/30,000 final-ID and0/30,000 held-out composition outputs; no-code and shuffled-code controls also score zero. Every native evaluation episode emits `[431,431,431,431]`; individual-token accuracy is about1%, and per-token NLL is about4.60517. Final recorded producer gradient norm is1.30e-10. This establishes collapse under this single-seed recipe, with no useful task abstractions demonstrated. Logit LayerNorm was present; it did not prevent saturation with the512-symbol alphabet. These observations do not isolate the cause or establish failure of the paper's excluded annealed-Gumbel recipe.

The worker PID2840797 is absent and `training/exit.json` records0; do not restart it. Final checkpoint SHA256 is `5cafb3e1371c217f0c6cac93c9deab9e66b6c7eaee849faea61ff718992dc29d`. Independent terminal audit verifies bound source and all assessment array hashes, all93 Adam parameter states at100,000, every ordered evaluation identity and exact NumPy readback of all nine partition/condition outcomes. Full predictions, checkpoints, recovery states, learning curves and development code atlas remain in `runs/nli-paper-control-20261103-v1/training/`; terminal evidence is `runs/nli-paper-control-20261103-v1/terminal-verification.json`. No failures are dropped and no new training is launched. Paper-style noise/schedules and controlled saturation/objective ablations remain untried; no causal or acquisition claim follows. Shared code is unchanged, retaining361-test implementation verification.


## 3 November 2026 — all three300M-token language-model pilots complete

The serial GPU0 queue completed normally at02:46:06UTC in42.0706minutes. At14:40UTC independently verified all three573-update/300M-target terminal records, all1,719 training rows and exact cumulative target counts,13 validation ages per model (0,50,…,550,573), common seed0/corpus/source/GPU bindings, all six latest/best checkpoint hashes and earliest-best selections. Total900M training targets plus the separately retained4,718,592-target preflight. Both GPUs were idle at inspection; no restart or further training was launched.

Final and best development results (selected step573 for every model): hard loss7.703688845, perplexity2216.5093, next-token accuracy3.70169%,14.6225minutes; soft loss7.703538962, perplexity2216.1771, accuracy3.70045%,13.7795minutes; ordinary parameter-matched continuous loss4.670832366, perplexity106.7866, accuracy25.79679%,13.2758minutes. Hard/soft plateau near7.70; the ordinary control continues improving (loss4.7114 at500,4.6822 at550,4.6708 at573). This supports an optimisation/information-propagation failure of the repeated categorical/probability interfaces in this recipe; it does not isolate hard discretisation as the cause, establish a universal failure of discrete representations, or test independent-consumer acquisition. Single seed and development validation only; no OOD claim.

Evidence `runs/discrete-lm-20261103-pilot300m-v1/completion-verification.json`; complete per-step losses/gradients and fixed-probe diagnostics remain in each variant. Shared `validation-curves` and `gradient-curves` each have plain/titled PDFs and CSV. All initial failures/plateaus, snapshots and best/latest states are retained. No model/source changes;352-test verification remains applicable. Data stays under local home as requested.


## 3 November 2026 — Gumbel run complete: familiar-task competence, composition failure

The authorised GPU1 Gumbel run completed100,000 updates ×512 and exited0; PID780574 is absent. All two million training specifications were visited. Training took5,575.03seconds (92.92minutes), validation41.98seconds, peak CUDA allocation5,875.88MiB. Both temperatures reached0.5. The fixed final checkpoint scores29,088/30,000 exact familiar-task outputs (96.96%) and2/30,000 held-out composition outputs (0.00667%). Its ID token accuracy is99.023%;92.38% of ID episodes solve all three queries. Final development accuracy is14,525/15,000 (96.8333%). The diagnostic best development checkpoint peaked at99.2467% at79k, but the registered primary is the fixed final100k checkpoint, not a posthoc substitute.

Native programs remain soft. Hard program projection, keeping the interpreter unchanged, drops ID exact accuracy to19,984/30,000 (66.6133%) and OOD to0/30,000. Shuffling programs gives1,218/30,000 ID (4.06%) and0 OOD; all-skip/no-code gives0 on both. Thus the final model uses task-dependent programs to execute familiar operations, but near-one-hot probabilities (mean maximum0.997535 ID) do not imply lossless discrete symbols: small soft components materially affect execution. There are28 modal ID program patterns and60 modal OOD patterns, not proof of28/60 reusable discrete abstractions. This run does not establish useful zero-shot composition, acquisition, paper replication or cross-seed reliability. No test-time search ran. The earlier hard-STE failures remain retained.

Independent terminal readback verifies all source/assessment hashes, all93 Adam parameter states at100k, scheduled temperatures, complete ordered identities and exact output counts for all12 partition/condition assessments. Native transmitted vectors equal saved soft probabilities; hard/no-code exports are one-hot and saved IDs match executed vectors. Final checkpoint SHA256 `17d39ca7b7927dc909bc38248671e814fb9e92aacb80e8233f1550504ffbc6e3`. Evidence: `runs/nli-paper-gumbel-20261103-v2/terminal-verification.json`; all predictions, recovery/checkpoints, learning curves and the development-frozen modal atlas are retained in `training/assessment/`. No job is relaunched. Further token interventions and support-only search remain untried; source unchanged with366-test implementation verification. Read this terminal result instead of the earlier in-progress estimates.


## 3 November 2026 — correction: direct induction is not the paper's searched inference

The user correctly highlighted the missing gradient search. The completed Gumbel assessment measures direct induction only. Its2/30,000 OOD outputs establish failed direct induction on these compositions; they do not establish that the learned interpreter cannot execute useful compositions when given a searched program. Earlier broad wording about composition failure must retain this qualification. The primary source (https://arxiv.org/html/2604.18907v1, §3.4/Table1) reports Comp-I OOD17% for direct NLI and91% with gradient search; those published scores are not predictions for this adapted single-seed corpus/model.

Paper search freezes network weights and optimises pre-head latent program embeddings against support I/O likelihood, with multiple Gaussian starts, Gumbel sampling and temperature annealing. It executes the optimised soft program; query targets must remain excluded from optimisation and candidate selection. The existing shared `evaluation/search.py::refine_program` is insufficient as a faithful drop-in: it accepts hard initial messages, optimises logits from one start and has neither separate annealed temperatures nor Gumbel sampling. The new experiment runner never called it. No further model training is required to assess the completed checkpoint with a separately declared support-only search procedure. Search implementation/resource preflight and assessment remain unperformed; no searched result or launch is claimed in this explanatory correction. Preserve all direct-inference outcomes alongside future searched results.


## 3 November 2026 — gradient-search pilot completed

All48 fixed tasks completed at8,192starts ×100gradient steps each; worker PID1311043 exited0 and is absent. Search cost1,473.09seconds (24.55minutes), peak CUDA allocation1,768.49MiB. Full terminal familiar-task outcomes (16tasks/48queries): direct46/48, matched Gaussian prior46/48, gradient45/48, hard searched23/48. Held-out composition outcomes (32tasks/96queries): direct0/96, prior16/96 (16.67%), gradient28/96 (29.17%), hard searched18/96 (18.75%). All failures and candidate/support/query evidence remain retained.

The completed pilot supports recovery of some compositions via support-only latent search. Its point estimate exceeds sampling-only by12/96outputs (12.5percentage points), but32OODtasks and one checkpoint/search seed are limited evidence. A descriptive10,000-resample episode-cluster bootstrap (seed2026110302; three queries stay together) gives gradient OOD accuracy95% interval[0.1458,0.4479] and paired gradient-minus-prior interval[0.0312,0.2396]. These are exploratory finite-subset intervals, not cross-seed or published-benchmark replication guarantees. Soft-to-hard loss persists; searched soft programs cannot be treated as equivalently effective discrete abstractions. No full-corpus evaluation or further training follows automatically.

Independent terminal audit verifies48exact declared task identities, source/checkpoint/all task-file hashes, all8,192initial/final candidate score arrays, support-only selected minima and every saved query outcome against targets. Reported frozen model hashes match the checkpoint. Final evidence: `runs/nli-gradient-search-20261103-v1/terminal-verification.json`; complete outputs/plots in `pilot/`. Earlier42-task prefix counts are superseded by these terminal counts. Shared model/runner sources are unchanged, retaining371-test implementation verification. Read completion records before any restart.


## 4 November 2026 — larger search evaluation completed and audited

All1,200declared tasks completed at8,192starts ×100gradient steps each; worker PID1668229 exited0 and is absent. Total search time36,588.47seconds (10.16hours), peak CUDA allocation1,768.49MiB. Composition results across1,000tasks/3,000query outputs: direct0/3,000, matched Gaussian prior250/3,000 (8.3333%), gradient446/3,000 (14.8667%), hard searched284/3,000 (9.4667%). Familiar results across200tasks/600outputs: direct579/600 (96.5%), prior586/600 (97.6667%), gradient586/600 (97.6667%), hard searched370/600 (61.6667%). All failures are retained. These completed counts supersede the536-task prefix.

Search recovers some compositions and improves over sampling alone by196/3,000outputs (6.5333percentage points), but absolute composition accuracy remains limited and below the small pilot29.17% estimate. A descriptive10,000-resample episode-cluster bootstrap, keeping each task's three queries together (seed2026110401), gives gradient OOD95% interval[0.1283,0.1700] and paired gradient-minus-prior interval[0.0483,0.0827]. This measures finite-task sampling uncertainty for one fixed checkpoint/search seed; it does not establish cross-training-seed reliability or paper replication. The hard-projection gap persists. No automatic new training or further search expansion follows.

Independent terminal audit verifies all1,200unique declared identities with zero pilot overlap, all bound source/checkpoint/corpus/task-file hashes, every stored support/query array against the original corpus, all8,192initial/final support-score arrays and selected support-only minima, and every condition's exact query output counts. Frozen model hashes match the trained checkpoint. Evidence: `runs/nli-gradient-search-20261103-v2/terminal-verification.json`; full records, candidate scores, programs and plots remain under `large/`. The run is complete and must not be restarted implicitly. Source unchanged, retaining377-test implementation verification.


## 15 November 2026 —4×16 soft-validation run completed with zero final exact accuracy

Worker2773714 completed all100,000 Adam updates and terminal assessments, exited0 and is absent. Training time5,499.963seconds (91.67minutes), validation25.507seconds, peak allocation5,796.67MiB; all two million training specifications were seen. Both temperatures reached0.1. Final primary deterministic soft-program outcomes: validation0/15,000, familiar final-ID0/30,000, composition final-OOD0/30,000 exact query outputs. All hard-program, no-code and shuffled conditions also score zero on every partition. Failures and complete outputs remain retained.

Best soft validation remains5,832/15,000 (38.88%) at23k; its best-id-diagnostic.pt is retained and verified, separate from the prespecified final checkpoint. Late learning was unstable rather than monotonically degrading:96k–100k validation correct counts2446,8,2519,2368,0. Final mean maximum program probability0.9989996,17modal codes and symbols0/4/11 do not establish useful abstractions. The final run failed exact-output competence; annealing, vocabulary and optimisation effects are not causally separated. No test-time search, retraining or automatic restart follows.

Independent terminal audit verifies all bound source/corpus/checkpoint/assessment hashes, frozen model hashes, optimiser step100k, temperatures, all original support/query arrays, ordered episode identities, soft versus hard transmitted values and every condition's exact counts. Final checkpoint SHA256 `5f9cd7220f63e8ae0e6df3f2b4f5585587c7cfa27398dedddcf6480d335143db`. Evidence: `runs/nli-4x16-gumbel-20261115-v4/terminal-verification.json`; all results and checkpoints remain in training/. The earlier8×16 run remains stopped by the user.


## 15 November 2026 — endpoint0.5 run completed and audited

Worker3941089 completed all100,000 Adam updates and assessments, exited0 and is absent. Training5,489.455s (91.49minutes), validation25.469s; all two million specifications were seen. Both temperatures reached0.5. Final primary soft-program validation9,583/15,000 (63.8867%); familiar test19,046/30,000 (63.4867%); unseen compositions0/30,000. Hard-program familiar test13,678/30,000 (45.5933%), composition0; no-code0 on both and shuffled804/30,000 ID (2.68%)/0 OOD. Hard validation6,837/15,000 (45.58%). All failures retained. These are direct inference results; no gradient search was run on this checkpoint.

Best soft validation12,185/15,000 (81.2333%) at64k is retained in best-id-diagnostic.pt; fixed final100k remains the primary checkpoint. Late96k–100k validation correct counts7511,9494,8733,8390,9583 show continued fluctuation. This matched single-seed warmer-schedule run avoids v4's zero final familiar accuracy but still loses performance after its best checkpoint and shows no direct composition success. Both training schedules and evaluation temperatures differ fromv4, so their effects are not separately identified. No automatic follow-up training/search is launched.

Independent audit verifies source/corpus/checkpoint/assessment hashes, model hashes, optimiser100k state, temperatures, complete original evidence arrays/episode identities, soft and hard transmitted values and every exact-output count. Final checkpoint SHA256 `a98e8f9152faae8a96c9bf8cd28ef0b5ca4dc3a4e11e73951456c870d0136a49`. Evidence: `runs/nli-4x16-temp05-20261115-v5/terminal-verification.json`. Completed outputs must not be restarted implicitly.


## 16 November 2026 — matched4×16 search completed and audited

All1,200tasks completed at8,192starts ×100steps; worker2332465 exited0 and is absent. Search time36,445.051seconds (10.124hours), peak allocation1,714.714MiB. Final100k4×16 checkpoint (endpoint0.5) composition outcomes across1,000tasks/3,000queries: direct0, sampling-only3 (0.10%), gradient4 (0.1333%), hard searched0. Familiar outcomes across200tasks/600queries: direct373 (62.1667%), sampling-only411 (68.5%), gradient401 (66.8333%), hard searched228 (38%). Every declared task/failure is retained. Support-loss optimisation need not improve query success: gradient search trails sampling-only on familiar queries here.

On exactly the same tasks and search settings, previous4×512 gradient search scored446/3,000 composition outputs (14.8667%) and586/600 familiar outputs (97.6667%). The current final4×16 checkpoint is substantially weaker and search recovers almost no compositions. This is one checkpoint/training seed per model, not evidence that every16-symbol language must fail; the best-validation64k checkpoint remains untested by this search. No retraining or further search follows automatically.

Independent terminal audit checks all source/checkpoint/corpus hashes, unchanged model hashes, all1,200unique task IDs/seeds against the prior large evaluation, every original support/query array, all8,192initial/final candidate scores per task, support-only selection and all exact query counts. Evidence: `runs/nli-4x16-gradient-search-20261115-v1/terminal-verification.json`; complete records/plots remain under large/. No task was dropped and no code changed.


## 22 November 2026 — soft-to-hard comparison complete

All six fresh16×8 models completed5,000 updates with full endpoint/checkpoint audits in645.00seconds (10.75minutes). The authorised queue is complete; earlier live status is superseded. There were no execution/numerical failures and no filtered/replaced outcomes. This comparison used genuinely soft task-forward messages at temperature2→0.1 over4,000 updates, then1,000 hard-forward updates with temperature0.1 straight-through gradients; matched controls remained hard with temperature1 gradients. All other declared optimisation/auxiliary settings were matched.

| Seed | Always-hard final ID | Annealed final ID | Always-hard final OOD | Annealed final OOD | Always-hard best OOD | Annealed best OOD |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 100.0000% | 100.0000% | 45.5357% | 42.4107% | 86.6071% | 72.7679% |
| 1 | 100.0000% | 98.2919% | 67.8571% | 71.4286% | 87.0536% | 82.1429% |
| 2 | 100.0000% | 100.0000% | 75.8929% | 68.3036% | 85.7143% | 91.5179% |

Fixed-endpoint mean OOD is60.7143% annealed (sampleSD15.9282percentage points) versus63.0952% always-hard (SD15.7288). Paired differences are−3.1250,+3.5714,−7.5893points, mean−2.3810 (SD5.6174). Final ID means99.4306% versus100%. This schedule shows no consistent benefit in three seeds; do not infer a universal failure of annealing or statistical superiority from this small development comparison.

Secondary OOD-validation-selected best means are82.1429% annealed (SD9.3750) versus86.4583% control (SD0.6819). Annealed best ages are2,000/2,200/2,500; controls1,200/500/1,200. Their selected-checkpoint ID means92.5207%/86.3095%, respectively, so the OOD-selected comparison has a different ID trade-off. Best individual annealed score205/224=91.5179%, seed2 at2,500; it does not exceed the historical100% selected grid3 result. Matched controls here differ from historical realised trajectories; the current comparison, not a historical best seed, is the relevant control. Identical CPU baseline forward/backward equivalence and matched initialisation/order do not imply bitwise reproduction of historical GPU trajectories.

Final annealed soft OOD scores43.75/72.7679/70.9821% are close to corresponding hard42.4107/71.4286/68.3036% (gaps1.3393/1.3393/2.6786points). The large early soft/hard gap mostly closes, but both soft and hard OOD can decline before the hard phase. Example seed2: update2,600 hard/soft88.3929/87.5%; update4,00069.6429/68.75%;4,10066.0714/66.0714%. Therefore the residual low endpoint OOD is not explained solely by an abrupt discretisation gap. This is descriptive trajectory evidence, not an isolated causal mechanism. The treatment changes both forward softness and softmax-gradient temperature; these factors are not separately identified.

Independent completion script verifies all30,000 schedule rows, exact matched initial hashes/sampler seeds and distinct hashes across seeds, all1,224 hard/soft trial-file hashes across306 measurement ages, ordered targets, correct counts, loss means, earliest-best choices and every aggregate/paired statistic. Each worker additionally verifies full sampler replay, Adam age5,000, all auxiliary-ramp/gradient bounds, source/corpus bindings and exact re-evaluation of saved final/best prediction arrays; evaluation preserves weights and CPU/CUDA RNG. All441 prelaunch tests remain applicable; no scientific source changed during the run.

Production cost30,000 fresh updates/3,840,000 training visits;16 preflight updates/2,048 visits are separate. Per-run supported-operation counts include in-loop evaluation and are explicitly labelled, not pure training or complete-operation FLOPs. All task/auxiliary histories, recoveries, initial/latest/final/best evidence and complete arrays remain under `runs/object-selection-20261122-soft-to-hard-v1`. Recoveries are retained but resume is not implemented by this runner.

Figures `accuracy-curves.{pdf,titled.pdf,csv,png}` use save_figure and retain every seed/age with hard and soft curves; PNG inspected. Reproducible independent `audit_and_plot.py`, `completion-verification.json` and `summary.json` are local in that root. SummarySHA256 `127bb19fb5f0b4467adc9f688135be6c4ff0b2e6a0864e84071a5c1eca7c12a9`; analysisSHA256 `d8295ceb568a4537619347bd80de6746cf1e19fd47ff1e3e2131e947788e084b`. Source method commit090d17b; launch chronologyd230a4a. No upload, final-ID inference or older atlas/data/model replacement. The grid3 missing reverse ID-target queries on OOD boards remain uncorrected, so these are exposed development scores, not independent tests or proof of unique category codes.

Untried follow-ups: separate soft-forward training from temperature-dependent surrogate gradients, try an earlier hard-consolidation boundary, and repair bidirectional evaluation before claiming global category disambiguation. No follow-on training or evaluation repair is launched.


## 22 November 2026 — delayed continuous-to-hard comparison complete

The three shared-prefix pairs completed all12,800 lifetime updates per final model in768.09seconds (12.80minutes). There were no execution/numerical failures, dropped seeds or replaced outcomes. Earlier launch/live status is superseded. All models retain the original129,025-parameter continuous architecture and task-only objective. Controls remain raw continuous; annealed models use the declared raw→softmax mixture from5,121 to11,520 and1,280 hard-token consolidation updates.

| Seed | Continuous final ID | Annealed final ID | Continuous final OOD | Annealed hard final OOD | Annealed best hard OOD |
| --- | --- | --- | --- | --- | --- |
| 0 | 100.0000% | 98.3696% | 90.6250% | 62.5000% | 89.2857% |
| 1 | 100.0000% | 100.0000% | 83.9286% | 52.6786% | 67.8571% |
| 2 | 100.0000% | 98.1366% | 89.2857% | 91.9643% | 92.8571% |

Continuous fixed-endpoint OOD mean87.9464% (sampleSD3.5434percentage points), versus annealed hard69.0476% (SD20.4449). Paired differences−28.1250,−31.2500,+2.6786points, mean−18.8988 (SD18.7518). Final ID means100% versus98.8354%. Seed2 succeeds at conversion (206/224=91.9643% OOD,1,264/1,288=98.1366% ID), while seeds0/1 lose substantial OOD performance. The method is inconsistent and does not improve this three-seed mean; this does not establish a universal impossibility of continuous warm-start discretisation.

Best hard annealed checkpoints are89.2857%@12,000,67.8571%@12,600 and92.8571%@11,800 (mean83.3333%, SD13.5212points). Their corresponding ID scores are95.0311%,99.6894%,95.5745%. The per-worker `best` in root summary applies to that worker's phase only; continuous post-fork best mean91.9643% excludes the earlier shared prefix. `lifetime-best.json` merges prefix and branch curves, breaking ties at the earliest age, and is the correct full-trajectory selected comparison. All three continuous lifetime peaks occur in the shared prefix:98.2143%@2,800,99.1071%@2,600 and91.5179%@2,400.
Continuous lifetime-best mean is96.2798% (sampleSD4.1480points). The best individual raw-continuous checkpoint is seed1 at2,600:222/224=99.1071% OOD and1,288/1,288=100% ID, saved as `prefix-seed1/best-development.pt`. This is a new highest recorded raw-continuous development score on the27-category corpus, not an untouched test or a fixed-endpoint result. It does not replace the old64-category99.6094% replacement-decoder result; those setups remain separate.

Boundary diagnostics: seed1 at11,000 (mixture coefficient0.91875) has95.9821% native OOD/0% hard OOD; at11,520, when raw contribution reacheszero, native52.2321% and hard52.6786%, with ID81.5994%. At12,800 ID recovers100% but hard OOD remains52.6786%. Seed0 similarly has87.0536% native/0% hard at11,400, then75.4464%/74.5536% at11,520. The large loss coincides with removing unrestricted values; by pure-softmax time the soft/hard gap is already small. This supports a failure to preserve continuous-channel performance under this conversion, not proof of a unique mechanism. A nonzero mixture coefficient does not quantify information capacity, and the model may adapt raw output scale; raw-norm growth was not measured, so do not claim it as established.

Shared-prefix final accuracies at5,120 were91.9643%,83.0357%,87.5% OOD. The original6,400-update91.9643% baseline is historical, not the matched long-training control; doubling the cosine horizon changes its trajectory from update601. The current exact-state fork removes independent-prefix differences between treatment/control within each seed, while subsequent GPU numerical trajectories may differ. No inference that longer training alone or temperature alone caused every change.

Independent completion verification checks all61,440 new training schedule rows,654 complete per-age trial-file hashes/counts/losses, all three matched prefix recovery hashes/starting model/Adam identities, distinct seed initialisations, all deployment-channel endpoints, earliest phase/lifetime peaks and aggregate/paired statistics. Each worker additionally verifies full sampler replay, correct Adam age, source/corpus bindings and exact saved-final/best trial-array re-evaluation. All444 prelaunch integrated tests remain applicable; no scientific source changed during execution. No sealed final-ID inference.

Actual production cost61,440 new updates/7,864,320 visits with each shared5,120 prefix counted once; separate16-update smoke cost2,048 visits. Per-worker FLOPs include in-loop evaluation and only supported operators. Recoveries retain full prefix/branch state but general interruption resume is not implemented. All historical outcomes, original atlases and unrelated `docs/formalism.png` remain unchanged.

Evidence: `runs/object-selection-20261122-continuous-delayed-anneal-v1/{summary.json,lifetime-best.json,completion-verification.json,audit_and_plot.py}`; every phase has complete histories/curves/arrays/recoveries/checkpoints. SummarySHA256 `8ef0512dfc14bad243bf3a34179839a747726704c98a2c24c05d62fcbe87fb57`; independent analysisSHA256 `b9112688497f6130dc3b6393c9f2aa8c42213a4d2c7302ea20f9d6e607fd7c98`. Source commit222dd15, launch recorde71d2ed. `accuracy-curves.{pdf,titled.pdf,csv,png}` uses save_figure; PNG inspected and all seeds/ages retained. No uploads. The four OOD categories remain exposed validation with missing reverse ID-target queries on OOD boards; these scores cannot certify global code disambiguation or unbiased generalisation.

Untried next work: measure residual raw-channel scale/information reliance through the transition, shorten the raw→simplex blend to allow more adaptation before the final hard phase, or compare a bounded softmax warm-up with this unrestricted warm-up. These would change the method and require separate matched experiments. Bidirectional evaluation repair also remains outstanding. No further training or default change is launched.

## 24 November 2026 — matched list induction on autoresearch

The shared neural interpreter with 99 labelled supports per task predicted
511/512 exact Brainfuck outputs and 457/512 MLMP outputs on fixed development
queries. With 35 supports the same model scored 512/512 and 413/512. A
separate disjoint MLMP sample establishes a three-support empirical oracle
ceiling of 98.61997% (28,941 unavoidable errors among 2,097,124 valid
queries). The larger-support results are model scores on development data.
The final held-out model benchmark has not been scored. Details and costs
are in logs/2026-11-24-matched-list-induction.md.

On two disjoint sets of 128 development programs per domain, conditional
addressing, neighbouring-length transfer and support-induced byte instructions
gave 511/512 and 508/512 Brainfuck, and 491/512 and 492/512 MLMP, at the
1,027-support cap with all query inputs excluded from the extra support bank.
Independently drawn native contexts allow repeated inputs and are reported
separately in logs/2026-11-24-matched-list-induction.md.

## Frozen matched Brainfuck and MLMP test — 24 November 2026

A single support-conditioned generator and recurrent neural interpreter at
autoresearch commit 534cb2e exceeded 99% exact whole-output accuracy on both
datasets given 4,099 labelled supports per query. The extra 4,096 examples
were drawn independently from the native generator before opening any query
episode. All 512 Brainfuck and 1,142 MLMP held-out programs contributed
two quartets and four folds per quartet.

| Support protocol | Brainfuck | MLMP |
| --- | ---: | ---: |
| 4,099 with an independently sampled native bank | 4,071/4,096 (99.39%) | 9,071/9,136 (99.29%) |
| Up to 4,099 with quartet inputs excluded from the extra bank | 4,068/4,096 (99.32%) | 8,874/9,136 (97.13%) |
| Original three supports | 3,855/4,096 (94.12%) | 5,296/9,136 (57.97%) |

In the first row Brainfuck had no repeated inputs. MLMP scored 7,517/7,582
on novel inputs (99.14%) and 1,554/1,554 on repeated inputs. Program-bootstrap
95% intervals on the overall scores were 99.14–99.61% and 98.89–99.62%,
respectively. The point estimates describe this frozen test. Independent
native replay verified every query target, bank hashes and all denominators.
See logs/2026-11-24-matched-list-induction.md and
runs/matched-nli-20261124/full-test-frozen/independent-verification.json.

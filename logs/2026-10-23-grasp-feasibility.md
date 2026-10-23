# 23 October 2026: feasible grasp approaches

## Authorisation, motivation and diagnosis

Following the Stage 1 pause, the user requested feasible scenes or more flexible IK/grasp orientations. This authorises repairing the expert and resuming checks without another approval step. Retain the scene distribution, physical model, collision checks and lift/retention success criteria initially; fix the reproduced planning defect rather than discard the failed scene. Prior results remain immutable in `runs/cube-20261023/`.

Reproduction at scene seed 922200 (55 mm cube, two objects) found a feasible downward grasp at wrist yaw −45 degrees, but the reset yaw is approximately −90 degrees. The first approach waypoint changes Cartesian position by only a few millimetres while demanding the entire 45-degree orientation change. Its IK fails before any physical step. The endpoint-only `choose_yaw` check misses this infeasible approach. Evidence: `runs/cube-20261023/grasp-repair/original-failure.json`; source `environments/manipulation/expert.py`.

Expected repair: smoothly interpolate from the measured reset orientation to a candidate grasp orientation during approach; validate the complete approach/descent kinematic path with actual jaw openings before selecting a candidate. Preserve downward contact where it is feasible, with any further orientation/search extension explicitly recorded. Add a physical regression for the failed scene and guards that planning does not mutate live dynamics or ignore collisions. Run the unchanged 80 separated/112 clutter seeds as development regressions, then freeze the repair and run new independent separated/clutter seeds before returning to the experiment series. No final-test scenes or policy scores inform this repair.

## Revision v4 and initial verification

The new physical regression failed against v3 before the repair (zero-step IK failure). Revision v4 uses quaternion spherical interpolation from the measured wrist orientation at each motion phase to its candidate grasp orientation. It checks the candidate approach and descent in scratch MuJoCo data, with interpolated commanded jaw openings, and considers another ranked yaw if that path fails. All rejected candidates, their failure phase and reason are saved in the expert record. Physical stepping, scene generation, collision tolerance, force limits and success criteria are unchanged. Final contact remains downward because the diagnosed scene has a valid downward grasp; loosening contact geometry is unnecessary to fix its abrupt approach.

The regression now physically lifts and retains the target with correct selection and no wrong pickup. The integrated suite passes **155 tests in 16.62 seconds**, including live-state immutability during search, fallback after an obstructed candidate path, all-path failure retention and collision rejection. Ruff passes for changed Python files. The 80/112 original-seed checks are running in new `*-v4-development` namespaces; these are development regression data after using the prior failure for repair.

## Prospective independent confirmation

Freeze revision v4 after the regression and 155-test suite pass. The original-seed matrices remain in progress with no failures observed at declaration time. To use the idle CPU capacity, overlap their remaining attempts with independently seeded fixed checks under the same frozen code: five separated attempts per cell at base seed 1800000 (80 total), and one clutter attempt per cell at each count 2–8 at base seed 1900000 (112 total). Do not change expert code while any of these runs is active. The empirical per-cell threshold remains 90%; retain all failures and report them before scientific stage advancement. Any further repair would invalidate these runs as independent confirmation of that later revision.

A rendered 200-command demonstration of the repaired cube scene succeeded with correct selection; its trajectory, source snapshot and last RGB frame are saved under `repaired-cube-rendered/`. Independent command replay is being checked.

## Completed development checks

The frozen v4 revision completed **80/80 separated** and **112/112 clutter** successes on the complete original budgets. All 16 shape–size cells passed; the original failed cube scene is included rather than replaced. Independent replay of its 200-command rendered trajectory matched every measured state and RGB pixel exactly (maximum errors zero), and reproduced physical success. New-seed confirmation remains in progress; no code changes have been made during these checks.

## Preparation for resumed Stage 1

While the last independent clutter trials finish, prepare the registered full scene declaration at base seed 10000000 using the existing CLI defaults: 5,600 training families, 560 validation families, 560 final ID families, 80 final OOD families and 80 hard OOD families, plus the predeclared paired-goal sampling. This is scene declaration only; no policy evaluation or fitting. Full collection will use the repaired frozen expert only if the independent gate passes. Keep every attempted scene and failure in collection ledgers; a physical test suite cannot prove feasibility of every future sampled scene.

## Independent confirmation and restored expert gate

Frozen revision `d68ec3c` completed **80/80 independent separated** and **112/112 independent clutter** grasps, using base seeds 1800000 and 1900000. All 16 cells succeeded 5/5 separated and 7/7 clutter. Together with the development regressions, this is 384/384 successful physical grasps; development and confirmation remain separate evidence. Every record also reported correct selection and no wrong pickup. An audit verified complete cell/count coverage, unique/disjoint seeds and identical frozen source hashes across all four runs and the current code. The source manifest SHA-256 is `f4d08db2d27a8fdb010f5319b65d4e9b0f3cd3743053f6a6f31e59b11dc70674`.

Descriptive 95% Wilson intervals for the independent aggregates are 95.4–100% (separated) and 96.7–100% (clutter). Small per-cell samples do not prove universal feasibility: future collection failures must remain in the ledger. The historical v3 failure remains intact. All 384 v4 checks used unchanged scene sampling, physics and success criteria. Full verification is in `runs/cube-20261023/grasp-repair/verification-summary.json`. The finite expert gate is restored; student competence and stages 2–4 remain outstanding.

The full scene declaration completed with SHA-256 `49de0232fd0986bd7dbcb414b0a449741510b7fe5310a707f6082136dd422a6d`: 6,944 training goals in 5,600 families; 721 validation goals in 560 families; 696 final ID goals in 560 families; and 80 goals/families in each OOD partition. Resume Stage 1 by collecting exactly the train and validation declarations under v4, in separate immutable output directories. Final policy evaluation remains sealed. Preserve all failed physical attempts and use only checksum-verified successful demonstrations for behavioural cloning.

## Collection launch and live hand-off

Both full Stage 1 collections started and were confirmed live through their execution handles: train session 78376 writes `runs/cube-20261023/stage1-train/`; validation session 66650 writes `runs/cube-20261023/stage1-val-id/`. Each had one completed successful attempt at the initial poll; neither had a terminal collection manifest. Full console logs are the sibling `.log` files. These are ongoing jobs, not completed corpora. Re-poll the handles or inspect their actual live processes before considering a restart. Preserve each `attempts.jsonl`, source snapshot and eventual summary. Policy training and stages 2–4 have not started.

## Stage 2 readiness check

At the user's subsequent Stage 2 enquiry, both collection processes were verified live after approximately 74 minutes (train PID 3794727, validation PID 3794652). The inspected ledgers contained 314/6,944 training attempts (313 successful) and 314/721 validation attempts (all successful). Neither collection has a terminal manifest; no `checkpoint.pt` exists in the campaign directory. Stage 1 policy training, controls and competence/code-use checks therefore remain incomplete. Stage 2 cannot yet freeze an established learned interface.

The full corpus has exposed a new retained failure: scene seed 10000107, category (1,0,3), a blue 35 mm octahedron. Its accepted approach reached correct selection, but IK failed at physical step 127 with `No precise reachable waypoint pose`; the target had not lifted. This is a lift-phase failure, unlike the earlier zero-motion wrist rotation defect. The v4 planner prechecks approach/descent, not the full dynamically realised lift. Do not reinterpret the 384/384 finite checks as universal scene feasibility. Keep the live fixed-budget collections and frozen method unchanged; diagnose this retained failure before making a new expert revision or a Stage 1 competence claim.

Recommendation: complete Stage 1 before Stage 2, including policy controls and learned-policy ID lift/retention of at least 80%, with a code-removal gap of at least ten percentage points. No scientific stage transition was made during this status check.

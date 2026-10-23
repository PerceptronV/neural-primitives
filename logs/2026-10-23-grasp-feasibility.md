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

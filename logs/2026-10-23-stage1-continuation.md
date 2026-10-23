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

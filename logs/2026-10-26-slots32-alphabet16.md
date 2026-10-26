#32×16 joint decoder —26 October2026


## 26 October 2026 —32×16 joint-decoder experiment, prospective

The user requests32 slots×16 symbols following the completed joint-decoder grid. New config configs/object_selection/balanced_discrete_slots32_alphabet16_24k_v1.json changes slots/alphabet and descriptive fields only from16×8. Namespace runs/object-selection-20261026-joint-slots32-alphabet16-v1. Nominal capacity16^32=2^128 messages/128bits versus48bits for16×8; flattened message input512 versus128. Head/projection shapes change, so identical seed namespaces do not imply identical complete initial weights.

Keep fresh producer/resident seed0, balanced k7 fit+outer data, hard deterministic softmax STE, per-slot LayerNorm over16 symbols (eps1e-4/no affine/scale1), no exploration,24,000 Adam updates/batch128, peak1e-3/warmup600/cosine final1e-4, global clip1. Fixed-final joint-decoder ID/OOD only, no replacement decoder, meta-learning, checkpoint selection, test-ID inference or OOD adaptation. Preserve all older runs on main. Compare against16×8=100% ID/92.5781% OOD; capacity may help or hurt, and one seed on exposed OOD remains developmental.

The existing scripts/run_selection_joint_grid.py now accepts --cells (e.g.32x16) and --devices (e.g.0), checks dimensions/duplicate cells/devices, derives audit count4×number of cells and records requested dimensions/devices. Default three-cell schedule remains available, but prior run retains its historical wrapper snapshot. No scientific model/data/training source changes. New run uses CUDA0, whose observed utilisation was lower; unrelated GPU jobs remain intact. Real-image finite-gradient preflight and required checks precede launch. Use fixed training-batch diagnostics terminology, not training probes.


Prelaunch verification:275 tests passed in48.53s; Ruff and whitespace checks pass. CUDA0 real-image forward/backward produced hard shape(16,32,16), finite loss1.946032 and producer-head gradient6.59676e-5. Producer/consumer parameter counts81,216/97,345. No optimiser update or final-test inference; hashes and evidence in runs/object-selection-20261026-slots32-alphabet16-preflight.json. Earlier grid workers are complete.


Launch verified: commit f84a911 started supervisor2430538 and worker2430751 on CUDA0. At inspection, 2,400/24,000 updates completed with finite batch loss0.170978. Initial parameter hashes match preflight. Source-bound request, adjacent launch record, child command/status and logs are retained. Joint ID/OOD and terminal audits are queued; no decoder replacement. Do not restart or edit bound sources.

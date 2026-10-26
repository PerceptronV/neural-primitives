# Joint-decoder grid completion —26 October2026


## 26 October 2026 — joint-decoder grid completion, prospective

The user requests joint-decoder ID/OOD accuracy for the missing grid cells, explicitly excluding4×2. Its16 messages cannot distinguish all64 categories under the complete-pair-coverage requirement; record it as insufficient capacity, not a measured failure. No4×2 job/config is launched. Run4×8,16×4,16×8, fresh encoder/resident seed0 each,24,000 Adam updates at batch128, deterministic softmax STE, slot LayerNorm eps1e-4/no affine/scale1, warmup600/peak1e-3/cosine final1e-4, clip1, unchanged balanced k7 fit+outer data. Only slots/alphabet and descriptive configuration fields change.

New configs configs/object_selection/balanced_discrete_slots{4,16}_alphabet{4,8}_24k_v1.json cover the three missing cells (existing8×4 remains unchanged). scripts/run_selection_joint_grid.py bounds concurrency to one training child per GPU, queues16×8,16×4 then4×8 on the next available GPU, binds source/config/corpus, retains process/log records and verifies every final ID/OOD identity/no-code trial plus finite checkpoint/recovery equality and24,000 Adam steps. Namespace runs/object-selection-20261026-joint-grid-missing-v1. No existing scientific model/data/training source changes. Previous runs and main branch remain intact.

Scope is joint-decoder ID/OOD only; no replacement-decoder training, meta-learning, test-ID inference, OOD adaptation or checkpoint selection. One encoder seed per cell and previously exposed OOD make this developmental. Nominal capacities4×8=12bits,16×4=32bits,16×8=48bits. More capacity may improve ID while hurting OOD, as earlier negative results show. Initial shapes match8×4/8×8 for4×8/16×4 respectively; confirm actual initial hashes rather than infer exact initialisation. Keep unrelated GPU processes. Verify tests and real-image gradients before launch; full results follow.


Prelaunch checks:275 integrated tests passed in46.89s; Ruff and whitespace checks pass. Real-image forward/backward checks on CUDA1 passed for all three cells with finite nonzero producer-head gradients:4×8=1.00882e-4,16×4=5.16812e-4,16×8=1.11270e-4. Shapes are(16,4,8),(16,16,4),(16,16,8). Parameter counts producer/consumer:50,016/66,625;52,096/68,673;56,256/72,769 respectively.4×8 initial hashes exactly match actual8×4, and16×4 match actual8×8. No optimiser update or final-test inference in preflight. Evidence:runs/object-selection-20261026-joint-grid-preflight.json. The interrupted inspection call before the user's4×2 exclusion was read-only; no4×2 work was created.


Launch verified: commit06c5065 started supervisor2404564.16×4 worker2404617 uses CUDA1 and16×8 worker2404639 uses CUDA0; both exceeded1,000 updates with finite losses.4×8 remains queued for the first free GPU. Actual16×4 initial-verification record exactly matches8×8, including sampler/diagnostic identities. Durable statuses, commands, source snapshots and launch JSON are retained. No4×2 job exists. Do not edit bound source or restart the queue.

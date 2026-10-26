# Joint-decoder grid completion —26 October2026


## 26 October 2026 — joint-decoder grid completion, prospective

The user requests joint-decoder ID/OOD accuracy for the missing grid cells, explicitly excluding4×2. Its16 messages cannot distinguish all64 categories under the complete-pair-coverage requirement; record it as insufficient capacity, not a measured failure. No4×2 job/config is launched. Run4×8,16×4,16×8, fresh encoder/resident seed0 each,24,000 Adam updates at batch128, deterministic softmax STE, slot LayerNorm eps1e-4/no affine/scale1, warmup600/peak1e-3/cosine final1e-4, clip1, unchanged balanced k7 fit+outer data. Only slots/alphabet and descriptive configuration fields change.

New configs configs/object_selection/balanced_discrete_slots{4,16}_alphabet{4,8}_24k_v1.json cover the three missing cells (existing8×4 remains unchanged). scripts/run_selection_joint_grid.py bounds concurrency to one training child per GPU, queues16×8,16×4 then4×8 on the next available GPU, binds source/config/corpus, retains process/log records and verifies every final ID/OOD identity/no-code trial plus finite checkpoint/recovery equality and24,000 Adam steps. Namespace runs/object-selection-20261026-joint-grid-missing-v1. No existing scientific model/data/training source changes. Previous runs and main branch remain intact.

Scope is joint-decoder ID/OOD only; no replacement-decoder training, meta-learning, test-ID inference, OOD adaptation or checkpoint selection. One encoder seed per cell and previously exposed OOD make this developmental. Nominal capacities4×8=12bits,16×4=32bits,16×8=48bits. More capacity may improve ID while hurting OOD, as earlier negative results show. Initial shapes match8×4/8×8 for4×8/16×4 respectively; confirm actual initial hashes rather than infer exact initialisation. Keep unrelated GPU processes. Verify tests and real-image gradients before launch; full results follow.


Prelaunch checks:275 integrated tests passed in46.89s; Ruff and whitespace checks pass. Real-image forward/backward checks on CUDA1 passed for all three cells with finite nonzero producer-head gradients:4×8=1.00882e-4,16×4=5.16812e-4,16×8=1.11270e-4. Shapes are(16,4,8),(16,16,4),(16,16,8). Parameter counts producer/consumer:50,016/66,625;52,096/68,673;56,256/72,769 respectively.4×8 initial hashes exactly match actual8×4, and16×4 match actual8×8. No optimiser update or final-test inference in preflight. Evidence:runs/object-selection-20261026-joint-grid-preflight.json. The interrupted inspection call before the user's4×2 exclusion was read-only; no4×2 work was created.


Launch verified: commit06c5065 started supervisor2404564.16×4 worker2404617 uses CUDA1 and16×8 worker2404639 uses CUDA0; both exceeded1,000 updates with finite losses.4×8 remains queued for the first free GPU. Actual16×4 initial-verification record exactly matches8×8, including sampler/diagnostic identities. Durable statuses, commands, source snapshots and launch JSON are retained. No4×2 job exists. Do not edit bound source or restart the queue.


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

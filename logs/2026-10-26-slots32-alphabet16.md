#32×16 joint decoder —26 October2026


## 26 October 2026 —32×16 joint-decoder experiment, prospective

The user requests32 slots×16 symbols following the completed joint-decoder grid. New config configs/object_selection/balanced_discrete_slots32_alphabet16_24k_v1.json changes slots/alphabet and descriptive fields only from16×8. Namespace runs/object-selection-20261026-joint-slots32-alphabet16-v1. Nominal capacity16^32=2^128 messages/128bits versus48bits for16×8; flattened message input512 versus128. Head/projection shapes change, so identical seed namespaces do not imply identical complete initial weights.

Keep fresh producer/resident seed0, balanced k7 fit+outer data, hard deterministic softmax STE, per-slot LayerNorm over16 symbols (eps1e-4/no affine/scale1), no exploration,24,000 Adam updates/batch128, peak1e-3/warmup600/cosine final1e-4, global clip1. Fixed-final joint-decoder ID/OOD only, no replacement decoder, meta-learning, checkpoint selection, test-ID inference or OOD adaptation. Preserve all older runs on main. Compare against16×8=100% ID/92.5781% OOD; capacity may help or hurt, and one seed on exposed OOD remains developmental.

The existing scripts/run_selection_joint_grid.py now accepts --cells (e.g.32x16) and --devices (e.g.0), checks dimensions/duplicate cells/devices, derives audit count4×number of cells and records requested dimensions/devices. Default three-cell schedule remains available, but prior run retains its historical wrapper snapshot. No scientific model/data/training source changes. New run uses CUDA0, whose observed utilisation was lower; unrelated GPU jobs remain intact. Real-image finite-gradient preflight and required checks precede launch. Use fixed training-batch diagnostics terminology, not training probes.


Prelaunch verification:275 tests passed in48.53s; Ruff and whitespace checks pass. CUDA0 real-image forward/backward produced hard shape(16,32,16), finite loss1.946032 and producer-head gradient6.59676e-5. Producer/consumer parameter counts81,216/97,345. No optimiser update or final-test inference; hashes and evidence in runs/object-selection-20261026-slots32-alphabet16-preflight.json. Earlier grid workers are complete.


Launch verified: commit f84a911 started supervisor2430538 and worker2430751 on CUDA0. At inspection, 2,400/24,000 updates completed with finite batch loss0.170978. Initial parameter hashes match preflight. Source-bound request, adjacent launch record, child command/status and logs are retained. Joint ID/OOD and terminal audits are queued; no decoder replacement. Do not restart or edit bound sources.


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

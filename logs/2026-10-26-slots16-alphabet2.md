# Sixteen binary slots — 26 October 2026


## 26 October 2026 — sixteen binary slots, prospective

The user requests16×2 after the completed8×2 comparison. Preserve all previous experiments on main. New config configs/object_selection/balanced_discrete_slots16_alphabet2_24k_v1.json changes slots8→16 and descriptive fields only. Namespace runs/object-selection-20261026-balanced-discrete-slots16-alphabet2-24k-v1. Nominal capacity2^16=65,536 messages/16bits and flattened32 values match8×4; initial model shapes match, but grouping and normalisation differ. Verify actual initial hashes before claiming identical weights.

Use unchanged balanced k7 corpus, fresh encoder seed0, deterministic softmax STE, per-slot LayerNorm eps1e-4/no affine/scale1, no noise,24,000 Adam updates at batch128, peak1e-3/warmup600/cosine final1e-4, global clip1, fit+outer only. Assess final resident ID/OOD, then freeze encoder and train replacement decoders2000/2001 for8,192 updates with the existing fit-only Adam recipe; fixed OOD ages2,048/8,192. Repeat collision/factor analysis, including all120 binary pairs and three disjoint factor-pair assignments. Pair selection on all64 categories remains explicitly posthoc; separate transfer probes fit on train-fit only. No OOD adaptation, test-ID inference, selection, meta-learning or compression.

Motivation: test whether additional binary slots reduce8×2 collisions/ID underfitting and improve OOD. Reference resident/replacement OOD8×2=72.2656%/69.6289%,8×4=81.7383%/71.5332%. Binary LayerNorm gradient conditioning remains a possible limitation; retain it for this comparison. One encoder/two decoder seeds on exposed OOD are developmental. Joint job uses CUDA1; existing unrelated workloads remain intact. Existing generic queue and analysis support16 slots with no code changes. Verification and launch evidence follow.


Prelaunch verification:275 integrated tests passed in47.24s with PYTHONPATH=. and MUJOCO_GL=egl. Real-image forward/backward on CUDA1 has hard shape(16,16,2), finite loss1.945918 and nonzero producer-head gradient2.3699e-5; no optimiser updates or final-test inference. Producer/consumer parameters50,016/66,625 and both initial hashes exactly match the actual8×4 initial record. Evidence:runs/object-selection-20261026-slots16-alphabet2-preflight.json. Retained setup failures: initial pytest without PYTHONPATH failed collection; initial preflight used an incorrect seed-helper import and failed before model construction. Both corrected without experiment updates.


Launch verified: implementation c24b9e9 started supervisor2380897 and joint worker2381008 on CUDA1. Progress reached1,100/24,000 updates with finite loss0.516293. Actual initial-verification record exactly matches8×4, including both model hashes, order seed and diagnostic records. Source-bound request, process records and adjacent launch JSON remain under the declared namespace. Replacement decoders, fixed OOD evaluations and16-bit pair analysis are queued. Do not restart or edit bound sources.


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

Operational diagnostic correction: an inspection helper initially requested a nonexistent gradient_probe key; the actual field is gradient_diagnostic. It performed no writes or model updates. The corrected comparison binds all source history hashes.

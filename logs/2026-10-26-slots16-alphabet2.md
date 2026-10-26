# Sixteen binary slots — 26 October 2026


## 26 October 2026 — sixteen binary slots, prospective

The user requests16×2 after the completed8×2 comparison. Preserve all previous experiments on main. New config configs/object_selection/balanced_discrete_slots16_alphabet2_24k_v1.json changes slots8→16 and descriptive fields only. Namespace runs/object-selection-20261026-balanced-discrete-slots16-alphabet2-24k-v1. Nominal capacity2^16=65,536 messages/16bits and flattened32 values match8×4; initial model shapes match, but grouping and normalisation differ. Verify actual initial hashes before claiming identical weights.

Use unchanged balanced k7 corpus, fresh encoder seed0, deterministic softmax STE, per-slot LayerNorm eps1e-4/no affine/scale1, no noise,24,000 Adam updates at batch128, peak1e-3/warmup600/cosine final1e-4, global clip1, fit+outer only. Assess final resident ID/OOD, then freeze encoder and train replacement decoders2000/2001 for8,192 updates with the existing fit-only Adam recipe; fixed OOD ages2,048/8,192. Repeat collision/factor analysis, including all120 binary pairs and three disjoint factor-pair assignments. Pair selection on all64 categories remains explicitly posthoc; separate transfer probes fit on train-fit only. No OOD adaptation, test-ID inference, selection, meta-learning or compression.

Motivation: test whether additional binary slots reduce8×2 collisions/ID underfitting and improve OOD. Reference resident/replacement OOD8×2=72.2656%/69.6289%,8×4=81.7383%/71.5332%. Binary LayerNorm gradient conditioning remains a possible limitation; retain it for this comparison. One encoder/two decoder seeds on exposed OOD are developmental. Joint job uses CUDA1; existing unrelated workloads remain intact. Existing generic queue and analysis support16 slots with no code changes. Verification and launch evidence follow.


Prelaunch verification:275 integrated tests passed in47.24s with PYTHONPATH=. and MUJOCO_GL=egl. Real-image forward/backward on CUDA1 has hard shape(16,16,2), finite loss1.945918 and nonzero producer-head gradient2.3699e-5; no optimiser updates or final-test inference. Producer/consumer parameters50,016/66,625 and both initial hashes exactly match the actual8×4 initial record. Evidence:runs/object-selection-20261026-slots16-alphabet2-preflight.json. Retained setup failures: initial pytest without PYTHONPATH failed collection; initial preflight used an incorrect seed-helper import and failed before model construction. Both corrected without experiment updates.


Launch verified: implementation c24b9e9 started supervisor2380897 and joint worker2381008 on CUDA1. Progress reached1,100/24,000 updates with finite loss0.516293. Actual initial-verification record exactly matches8×4, including both model hashes, order seed and diagnostic records. Source-bound request, process records and adjacent launch JSON remain under the declared namespace. Replacement decoders, fixed OOD evaluations and16-bit pair analysis are queued. Do not restart or edit bound sources.

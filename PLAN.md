# Implementation plan

Kind: experiment. Registered 22 October 2026. The source proposal is preserved in SPEC.md; implementation resolutions live here.

## Architecture and ownership

Use a Python package under `src/language_regularisation/` with separate `data`, `models`, `training`, `experiments`, `evaluation`, `analysis` and `common` packages. Data adapters expose typed observations and evaluator-only metadata. Producer and consumer abstract interfaces define the sole communication channel. Fresh consumer factories are the only acquisition construction route. Shared runners implement joint, reset and higher-order acquisition training; domain adapters define prediction and losses.

## Initial decisions

- Preserve the user's project name, including underscore, in the directory/repository/package.
- Implement NLI from its paper unless official code is verified. Do not present LPN as NLI.
- Use the pinned official NEO and ACT implementations as read references. The sequence/list NEO adaptation and deterministic goal-conditioned ACT are explicit extensions.
- MuJoCo is mandatory for manipulation. Existing PyBullet policy-surprise code is reference material only. Physical constants are calibration candidates and do not constitute validated grasp feasibility.
- Fixed slot interface uses explicit masks and a reserved no-op where applicable. Discrete alphabet includes all control symbols. Continuous controls are unrestricted learned vectors, not soft choices over an operator bank.
- Full symbolic defaults are SPEC §9.6.6. Small smoke configurations verify machinery and are labelled diagnostic, never used to claim scientific gates.
- Primary optimisation uses functional differentiable Adam with exact unrolled dependencies and a categorical hard-forward surrogate. CPU mathematical attention is used for higher-order derivatives. Generator optimiser initially Adam at 2e-4; reset lifetime initially 128 updates. Lock after ID-only pilots.
- Reference clones and binary papers are kept outside versioned method files. Version pins, licenses and implementation notes will be recorded under docs/references. Generated data, checkpoints and runs are ignored and intended for the cluster.

## Run matrix and budget

Three Seq-v1 splits and six DeepCoder splits run separately. Cross NLI/NEO, discrete/continuous and joint/reset/acquisition; use matched latent-workspace controls plus separately labelled categorical-state NLI and whole-code consumers. Five independent generator seeds, ten independent final consumer seeds, one/three-support comparisons, published DeepCoder folds, and nine manipulation V/L settings are configured separately. Core starts at Seq-v1 and V=4,L=3 for manipulation; full experiments require competence and physical-expert gates.

Outer symbolic default: 2000 iterations × 4 learners × 128 updates = 1,024,000 consumer updates per condition/generator, plus query/producer cost. Final fixed-update acquisition extends to 2048. Nested sample budgets are 128/512/2048/8192 records, ten passes each. This is accounting, not a runtime promise. No expensive campaign is launched automatically by installation/tests.

## Remaining implementation and verification

Track actual progress in logs and README; do not mark components verified from their presence alone. Physical calibration and scientific training outcomes remain separate from code validation.

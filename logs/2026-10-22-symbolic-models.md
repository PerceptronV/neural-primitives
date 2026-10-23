# Symbolic models, 22 October 2026

Implemented the shared symbolic module contracts after reading the proposal, the NLI paper notes and the pinned official NEO source. Wrote interface-boundary and deliberate-break tests before models. The first targeted execution passed 22 tests, including higher-order functional acquisition, all NLI/NEO hard/continuous and workspace/categorical/whole combinations, hard-export rejection of probability leaks, independent consumer storage and immutable producer forwards. Additional checks cover direct raw-spec prediction, masked suffixes, relaxed original-objective NLI and evaluation-only hard grounding.

The NEO source's detached current state would prevent an external acquisition consumer from sending gradient into the reference trajectory through subsequent proposals. The adaptation therefore defaults to differentiable reference states, retaining source-style detachment as an explicit control. Pure grouped NEO joint training uses its owned reference executor for query replay, with no duplicate optimiser parameters. Acquisition consumers are separately constructed. This is an implementation choice; no experiment establishes its causal effect yet.

The typed NEO uses a categorical hard-forward head and common Transformer workspace instead of claiming to reproduce the source's normalized stochastic VQ or domain-specific models. The categorical NLI executor is paper-shaped, with unresolved source formatting choices documented; original relaxed Gumbel execution is distinct from hard-channel evaluation. A retained-input bank enables shared workspace for DeepCoder but increases memory relative to original categorical NLI. Resource matching must account for it.

No scientific training or competence claim was made. Next: integration with split-audited data, joint/reset/acquisition runners and ID-only pilots. The source audit and design decisions are in `docs/references/neo.md` and `docs/symbolic-models.md`.

## Training audit and executable controls

The adversarial training review identified and repaired missing registered-channel checks, strict typed scoring, consumer buffer-alias checks, query-time mutable buffers, extra-query partition checks and an ignored SGD setting. EOS now explicitly terminates the parallel prediction before strict type/length/value parsing; loss still masks padding. A finite-difference toy with no direct producer-to-query path verifies the through-learning gradient for both SGD and Adam, while detaching inner gradients eliminates it. Gradient clipping now avoids a second-derivative singularity at zero gradients. Ordinary training and outer backward have supported-operator FLOP accounting.

Dataset records now expose lazy batch access and labelled-example identifiers. Concatenation avoids materialising image datasets, and distinct-example accounting counts canonical labelled pairs rather than repeated execution-record indices. Forty-one targeted model/training tests passed after these changes.

Added runnable direct conditional training/evaluation, original-objective NLI/NEO controls and support-only test-time parameter adaptation. The direct and original-control entry points passed a diagnostic end-to-end test on generated, verified SHIFT-L manifests. Test-time adaptation copies the same base weights and creates a fresh optimiser per task/fold, never accepts query targets, and checks an optional executor-call budget before work. This is an implementation result only. Raw-specification support reconstruction includes its own target in the conditioning set, so its adaptation objective can be easy; independent query evaluation remains necessary. No scientific comparisons or competence claims were made.

## Frozen representation and source-style VQ controls

Implemented the SPEC 5.6 frozen generic/VQ exemplar control as an unsupervised
RGB autoencoder with a learned codebook, explicit reconstruction/codebook/
commitment losses and a permanent freeze wrapper. Pretraining uses only deduplicated
`train_fit` exemplars, with family, pixel, file, model and normalisation provenance.
Its first tests were written before implementation and failed on the missing
module, then passed after the implementation. Small two-update checkpoint smoke
runs establish finite gradients, hard export, frozen policy behaviour and hash
validation; they establish no physical or representation quality result.

Added one manipulation condition factory for learned, direct, privileged oracle
and frozen VQ producers. Oracle factors enter only an explicitly privileged
adapter. A self-contained VQ payload can be embedded in policy checkpoints. Frozen
and oracle producers are rejected as acquisition-objective training targets, but
remain valid independent-consumer controls. Main runner and CLI integration are
owned by the coordinating agent.

Added optional NEO normalised VQ for the original-objective control. The producer's
complete reference owns the codebook; export remains hard IDs, and no embeddings
are copied to fresh consumers. Quantised internal vectors use identity STE,
codebook/commitment losses use the selected terminal step, and sampling is
categorical in training with nearest-code evaluation. Parameter codebook learning
is explicit; arithmetic EMA and temperature schedules are not reproduced. The
categorical primary remains the default. Replay, finite gradients, unchanged
state and actual training/checkpoint tests pass. These are implementation checks,
not source-domain reproduction evidence.

An adversarial review also found direct-model warm starts insufficiently bound
to the dataset and compute provenance. Added manifest, support, diagnostic and
model-hash guards; inherited checkpoint/training hashes and accumulated FLOPs are
now recorded. Added actual support count to original-objective checkpoints.

## Runnable interface interventions and factor probes

Audited the intervention utilities against SPEC 8.3 and found two procedural gaps:
there was no acquisition runner, and no-code replacement retained a variable mask,
which could leak NEO length. Added `experiments/interventions.py` for paired fresh
symbolic/manipulation acquisition and resident or fresh physical rollout controls.
The fixed training-only whole-program catalogue now supports variable-length
prefixes via within-length bijections; uncovered query codes are retained as
coverage failures. Random and shuffled baselines have explicit unseen-evidence
policies. No-code now fixes both symbols and masks. Stable symbol renaming leaves
the architecturally privileged symbolic skip ID fixed; asserting exchangeability
of that ID would have been incorrect.

Added full-frame augmented exemplar collection and evaluator-only factor probes.
Slot interpretation is selected on training/development data and stored before
final OOD use. A holistic one-slot code can predict multiple factors through
independently selected tables. Initial missing-module tests failed before coding;
six targeted tests now pass, including checkpoint-free acquisition, whole-code
coverage failures, development-to-OOD probe reuse and mocked physical runner
orchestration. This checks wiring and invariants, not physical success or a causal
relationship between a probe score and compositional generalisation.

A further audit identified that nonzero NEO grounding_weight could be ineffective
outside original-objective training unless the normal loss explicitly calls the
auxiliary helper. This was reported to the coordinating agent for a labelled
matched-auxiliary objective or a rejecting guard. Length coefficient one removes
the multiplicative length penalty; exact-prefix stopping remains a separate
architectural choice.

## E6 observation-interface inheritance

Added a narrowly scoped factory for the adapted E6 condition in SPEC 7.4. It
copies only `reference.encoder.embedding.weight` and the affine `reference.readout`
weight/bias, detaches them into each independent consumer and freezes those
copies. All other consumer state is newly initialised, including the symbol
embedding/codebook and transitions. The factory records the exact inheritance
and source hash, rejects incompatible vocabulary/width/channel settings, and
rejects a reference changed after snapshotting. Tests were first missing-module
failures, then verified independent storage, new seeds affecting only fresh
weights, an optimiser step preserving inherited tensors, and stale/incompatible
source rejection. This is a separate inherited-representation control and does
not weaken complete-replacement acquisition.

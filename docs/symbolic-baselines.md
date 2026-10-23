# Runnable symbolic baseline procedures

The task-only joint, reset-only and explicit acquisition procedures live in `training/regimes.py` and `experiments/symbolic.py`. Two additional entry points make the proposal's raw-specification and original-objective controls executable on the same versioned datasets. These procedures select checkpoints on ID validation only, retain failed-run records, and bind checkpoints to a dataset-manifest hash.

## Direct conditional prediction

`experiments.direct.train(config, data_dir, output)` constructs `make_direct_predictor`, pools the `train_fit` and `train_outer_query` allocations for ordinary task updates, and selects by resident `val_id` exact-output accuracy. The configuration uses the existing `model` and `training` dictionaries, plus `seed`, `support_count`, `selection_interval` and the explicit `diagnostic` flag. It returns a checkpoint whose baseline is `direct`. This model sees the raw support pairs and query input in one network. There is no hard bottleneck and no claim that its internal support activations are a portable language.

`direct.evaluate(checkpoint, data_dir, output, config, final=False)` evaluates ID development, or the separate ID/OOD final partitions when `final=True`. The dataset manifest must match the training checkpoint. A diagnostic checkpoint cannot become confirmatory merely by changing the evaluation flag. Configuration may contain an `adaptation` dictionary to request the support-only parameter-adaptation control below.

## Test-time parameter adaptation

`evaluation.test_time_training` exports `AdaptationConfig`, `adapt_direct` and `adapt_consumer`. Both functions receive support inputs, support outputs and query inputs. Neither accepts a query target. Consumer adaptation also receives the frozen support-derived Program. For every task or published-test fold, the implementation deep-copies the same base checkpoint and creates a fresh optimiser. It discards that adapted copy after prediction, leaving the base weights, producer and frozen code unchanged.

The adaptation objective is support reconstruction. The raw-specification model remains conditioned on the complete support set while reconstructing each support output; this includes the pair being reconstructed and can be an easy objective. Independent query accuracy is therefore the relevant outcome. This is a disclosed test-time-training baseline, not new-consumer acquisition and not the original NLI latent-code search. The consumer version changes consumer weights while leaving its code fixed; gradient code search changes the code while preserving weights.

An update uses every available support once. For $B$ tasks with $S$ supports, $Q$ query inputs and $K$ updates, the recorded executor example-call budget is $B(KS+Q)$. The optional `max_executor_example_calls` is checked before any update. FLOPs include the support forward/backward and query forward, within the operators supported by PyTorch's counter. Parameter-copy and optimiser costs remain reflected in elapsed time. A fair comparison declares matching update, example-call or FLOP budgets; the baseline does not label different costs matched automatically.

Provide stable `task_seeds` when batching an evaluation dataset, so changing batch boundaries cannot change adaptation randomness. `direct.evaluate` derives them from record identifiers. Its flattened execution records may repeat the same episode for separate query examples; each is reset independently and the repeated computation is counted. Published-test callers must invoke adaptation independently per fold and supply only that fold's supports.

## Original-objective controls

`experiments.original_controls.train(config, data_dir, output)` uses `architecture='nli'` or `'neo'` and the same dataset/configuration format. Its checkpoints are compatible with the symbolic acquisition evaluator. They are labelled `original-objective-on-adapted-benchmark`, with `paper_reproduction=False`.

For NLI, each training group contains the provided support pairs plus one training query pair. Every pair is held out in turn, and its prediction is induced only from the other pairs. The objective averages these leave-one-out likelihoods and the separately configured token-reuse term, whose default weight is $10^{-5}$. The configuration records whether execution uses the hard adaptation or relaxed categorical channel. The faithful relaxation choice is `channel='relaxed', consumer_mode='categorical', sample_relaxed=True`; the paper's full temperature schedule and original datasets are not implied by these flags.

For NEO, each execution record's training input/output pair is treated as one ungrouped observation. The full producer reconstructs that pair using its resident reference executor, adding the configured grounding term and applying its configured prefix-selection coefficient. This is deliberately distinct from grouped-transfer query training. Validation always returns to support-only induction and independent query execution. The common typed-state architecture and categorical head differ from the released VQ model, so this control does not claim to reproduce the original NEO implementation.

Source-objective training can use training labels as evidence for another leave-one-out fold, or as the outcome of an ungrouped observation. Final query labels never enter induction or adaptation. Flop counters include all NLI folds, so the additional evidence processing is visible rather than hidden behind one optimiser-update count.

## Verification boundary

Tests run the direct and both original-objective entry points on generated, checksum-verified Seq-v1 manifests. They verify same-base reset across tasks, no base/code mutation, support-only function signatures, call-budget rejection, typed exactness and failure records. The higher-order acquisition audit separately disables the producer's direct query path and matches the remaining through-learning derivative against finite differences for SGD and Adam. A deliberately detached inner update removes that path. These are implementation checks, not evidence that any model passes the competence gate.

Original-objective NEO can additionally select the normalised VQ control via
`model.neo_quantizer: normalized_vq`. The training record reports quantiser choice,
commitment coefficient and parameter-based codebook updates. This follows the
source objective structure on the adapted benchmark and is not an original-domain
reproduction. Its checkpoint records the actual support count, including the
runner default.

Direct-model warm starts now require identical dataset manifest, support count,
model configuration and verified model hash. Diagnostic checkpoints cannot enter
confirmatory training. The sibling training record supplies source compute costs;
its SHA-256 and the source checkpoint SHA-256 are retained. Both current FLOPs and
`flops_including_warm_start` are reported, so comparison code can count inherited
pretraining. Evaluation uses the checkpoint evidence count and rejects an
undeclared change.

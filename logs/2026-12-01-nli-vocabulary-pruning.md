# NLI vocabulary usage and hard-program compaction

## 1 December 2026 — completed diagnostic, no retraining

The user asked how many codes the best hard-program/soft-state generator uses and wanted a reduction without accuracy loss. Hypothesis: its nominal512-symbol vocabulary is sparsely used under deterministic argmax, allowing inference-only compaction. Source checkpoint is the fresh generator8→0.1/interpreter2→0.5 run at63k, `runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt`, SHA256 `0966305ac1a1e1e1f6823b301a1a9dc182db94885eeace86eadd8f53b1cff4db`. Native temperatures remain0.5059997901065109/0.8350922028895823. Four programme slots, hard argmax programme, soft interpreter state, no noise/search throughout.

Both GPUs were idle before inference. Only physical GPU1 was used, with the existing advisory lock. The diagnostic imported the original frozen source snapshot through PYTHONPATH, verified every bound source checksum, checkpoint/module hashes and corpus/partition checksums, and reproduced the original full validation prediction array exactly before intervention. No training process or original checkpoint was changed. The prior four-mode NPZ stores predictions but not codes; those codes were therefore regenerated from support I/O rather than inferred from final100k atlases.

### Usage and training-only selection

Select10,000 train_fit specifications without replacement using NumPy seed20261201; infer each code from its first three I/O pairs, matching evaluation support count. This subset is calibration, not a full1.8million-training-specification audit. Deterministic codes use exactly16 IDs:0,17,18,56,80,84,106,134,149,179,189,202,318,433,437,475. Symbol0 is skip. All5,000 validation specifications use precisely the same set, with27 distinct four-slot programmes. Per-slot distinct symbol counts including skip are3/5/6/13. Of20,000 validation slot assignments,13,676 are skip (68.38%); non-skip semantics are not established merely by counting symbols.

Rank symbols by calibration frequency only, always retain skip, and break frequency ties by original ID. Mask removed symbols before argmax, preserving original-ID tie order. All tested sizes512/256/128/64/32/17/16 produce exactly the original validation programmes/predictions:13,527/15,000 correct (90.18%). Eight symbols give9,170/15,000 (61.1333%), losing4,357 previously correct queries and gaining none; four give3,417/15,000 (22.78%), losing10,110 and gaining none. Sizes9–15, semantic merging and distillation were not tested;16 is an observed lossless compaction, not a proof of minimum vocabulary.

### Physical4×16 export and independent reload

`compact.py` constructs a16-symbol model, copies retained rows of the generator head weight/bias and interpreter control embedding, remaps skip to0, and copies every other parameter unchanged. Export is `runs/nli-vocabulary-diagnostic-20261201-v1/compact-4x16-hard-program.pt` (format `nli-hard-program-pruned-v1`, inference_only=true), SHA256 `42e799750ca6d49829376c64ecb25bc808e6d8fb4719c96e0e14d133a0c26618`. It includes original-ID mapping, native temperatures, model configuration and original source/checkpoint/corpus provenance. It deliberately has no optimiser state and is not an ordinary training recovery checkpoint.

The saved artifact was reloaded before evaluation. Every batch verifies compact argmax equals original-score argmax restricted to retained symbols. Non-affine logit LayerNorm and positive-temperature softmax preserve ordering; changing their vocabulary dimension is therefore compatible with hard decisions, but changes soft probabilities and stochastic/training/search behaviour. This is NOT a lossless soft-program model or an established4×16-from-scratch training recipe.

| Historical partition | Queries | Original correct | Compact correct | Exact full output arrays |
| --- | ---: | ---: | ---: | --- |
| Validation ID |15000|13527|13527|Identical|
| Test ID |30000|27275|27275|Identical|
| Test composition OOD |30000|2|2|Identical|

All75,000 query predictions and all25,000 inferred four-slot programmes are unchanged (after ID remapping), and each partition uses the same16 original symbols. Familiar test accuracy is90.9167%; composition remains0.006667%. Preserve the latter failure: compaction does not repair generalisation. These are finite historical, previously inspected task sets at training seed0, not a universal equivalence guarantee or independent-seed finding. No query labels were used to choose the16-symbol keep set. No uncertainty interval is needed for the exact identity assertion on these fixed arrays; extrapolation remains unmeasured.

Combined generator/interpreter parameters fall from1,096,933 to969,461 (127,472 fewer, about11.62%), despite a32-fold vocabulary reduction. Encoder and transition parameters dominate, so do not claim32-fold total model or speed improvement. Original and compact weights remained unchanged throughout verification.

### Evidence and next steps

Scripts and outputs are retained under `runs/nli-vocabulary-diagnostic-20261201-v1/`: `diagnose.py`, `compact.py`, `codes.npz`, per-size and per-partition prediction arrays, `summary.json`, `compact-verification.json`. Each completed summary binds its script SHA; full calibration indices and all failed outcomes are retained. All inference commands exited0. Use the original frozen source snapshot to load the exported model via `make_pair(SymbolicConfig(**artifact["model_config"]), artifact["annealing"])`, load producer/consumer state dictionaries, set temperatures at artifact update, put both in eval mode and explicitly argmax the programme before executing soft states. Original training files are untouched.

Recommended next use is this compact16-symbol model for hard-program inference. Further reduction would need separately tested masking/merging or training/distillation with teacher hard-program outputs and fixed evaluation criteria; none was launched. Reusing the compact model for soft programmes, continued Gumbel training or gradient search requires a new declared experiment. No source model changes or broad test suite were needed: checks directly verify original-array reproduction, physical export/reload, argmax restriction,75,000 paired outputs, source/corpus identities and unchanged parameters.

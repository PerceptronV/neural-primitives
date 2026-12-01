# Training-free tests of NLI bases

## 1 December 2026 — completed frozen-model diagnostics

The user correctly asked whether the proposed basis hypothesis could be tested without additional training. Executed both an algebraic embedding-factorisation ablation and an executable-symbol substitution search. No optimiser, backpropagation, fine-tuning or new corpus was used. GPU1 only was idle and advisory-locked; GPU0 stayed free. All outputs are retained in `runs/nli-frozen-basis-20261201-v1/`. The compact4×16 checkpoint SHA256 is `42e799750ca6d49829376c64ecb25bc808e6d8fb4719c96e0e14d133a0c26618`; original model/source/corpus hashes were checked. The frozen historical source snapshot was imported. Models remained in eval mode with gradients disabled, hard programmes and soft interpreter states at the63k native temperatures.

### Embedding basis without learning

Compute uncentred SVD of the15 non-skip128-dimensional interpreter embeddings, retain topK factors, replace those rows algebraically and leave skip and all other parameters unchanged. This changes embeddings but is not gradient training. Original embeddings are restored and their module hash checked afterwards. Baseline outputs reproduce the saved15,000-query validation array exactly.

| Rank | Validation correct /15000 | Accuracy | Changed predictions |
| ---: | ---: | ---: | ---: |
|1|484|3.2267%|13097|
|2|1834|12.2267%|11748|
|4|8532|56.88%|5015|
|8|13506|90.04%|21|
|12|13527|90.18%|0|
|15/original|13527|90.18%|0|

Rank4 retains86.63% of squared embedding norm but only56.88% task accuracy, directly refuting an inference from high geometric reconstruction to unchanged execution. Rank8 loses21 previously correct validation queries. Rank12 preserves the validation array. Full historical ID test: original27275/30000, rank8 27238/30000 (37 lost correct;38 outputs changed), rank12 27276/30000 (one previously wrong output corrected; one output changed). OOD correctness remains2/30000 for both; rank8 changes10 wrong outputs and rank12 none. These are finite exploratory diagnostics, not a universal equivalence theorem. Embedding factorisation retains the16-symbol generator alphabet and symbol-specific coefficients; it is not a12-symbol language. No compressed factorised checkpoint was exported; script reconstructs these ablations.

### Executable basis search without changing any network weights

Build a248-state calibration bank exclusively from the10,000-training-specification sample already indexed with seed20261201:128 raw one-hot query inputs plus8 genuine pre-token soft states for each of15 non-skip symbols. Sampling indices/occurrences are recorded. No query targets enter candidate search. A custom single-transition helper was checked against the original interpreter on four-step training traces before use.

Enumerate the empty sequence,15 singletons and225 ordered pairs (241 candidates). Compare each candidate's soft output with each original token on the same bank, recording mean absolute probability error and fraction of complete modal lists matching. Exclude the target token from its own replacement. Select minimum-error replacements on the training bank, then test each substitution in the actual frozen validation programmes. Failures remain saved: e.g. replacing56 with84→475 loses768 correct queries despite95.16% bank modal agreement. This illustrates why isolated geometric/output agreement is not enough to establish contextual equivalence.

Some independent replacements preserve all15,000 validation predictions:18→189→189;134→189→18;433→437;437→433. The reciprocal433/437 mappings must not be applied together. Others lose one or many outputs; all15 candidate replacements and predictions are retained. No symbolic meaning (increment, rotation, etc.) is inferred solely from these IDs.

An unconstrained greedy elimination, using training-bank probability error and only still-retained symbols, preserves validation through14 total symbols, loses one correct query at13 and12 total symbols, then drops to71.6067% at11,10 and9. The full failed path is retained; this is not a proof that a better smaller basis cannot exist. Existing expansions are updated transitively, preventing cyclic definitions. The execution-budget cap was raised to64 for the diagnostic without weight changes, but the actual examined programmes need at most4 non-skip steps on that greedy path.

### Stricter bank criterion and combined13-symbol execution dictionary

As an exploratory follow-up after viewing the initial diagnostic, require100% modal-list agreement on the training-derived state bank, then minimise soft probability error among eligible replacements. No held-out task targets choose mappings. This stricter rule eliminates18→[189,189],134→[202,318],433→[437], leaving12 non-skip executable primitives plus skip (13 total). Existing symbol IDs are retained for auditability. The unchanged generator still chooses among16 symbols; a fixed lookup expands its output into the13-symbol execution dictionary. Do not call this a trained13-symbol generator. The fixed mappings and elimination order are in `basis-mapping.json`.

| Partition | Original correct | Executable13 correct | Changed complete outputs |
| --- | ---: | ---: | ---: |
| Validation,15000 queries |13527|13527|0|
| Familiar test,30000 queries |27275|27274|1|
| Composition test,30000 queries |2|2|2|

Thus executable13 is near-lossless, NOT lossless across all retained sets. The one familiar-test regression is episode982/query0, whose original programme is[0,0,0,134]. Both altered OOD outputs remain wrong. Final validation remains90.18%; familiar accuracy goes90.9167%→90.9133%. Validation mean active steps increases1.2648→1.3434; maximum stays2. Maximum active steps on OOD rises to3. All remain within the original four-slot budget on these observed programmes, although the fixed lookup can in principle expand other four-token programmes further. This dictionary has not been validated on new seeds/unseen populations, soft programmes or gradient search.

Original weights were hash-identical at the end of each script, all commands exited0, and both GPUs were empty afterwards. `analyse.py`/`summary.json` retain calibration construction, all candidates, all ablations and source/checkpoint/script identities. `verify_basis.py`/`basis-verification.json` retain the follow-up rule and complete75,000-query arrays for executable13, rank8 and rank12. Validation/final historical records are not being reclassified as fresh confirmatory data. No failed case was dropped and no retrained or permanently modified neural checkpoint was produced.

Next untried work: deeper executable expansions, considering previously found expansions during search rather than only fresh singleton/pair candidates, context-aware substitution selection on training episodes, sparse/nonnegative embedding dictionaries, and direct factor-emitting generators. The completed diagnostics already support testing bases without any training; additional training is an optional subsequent route, not a prerequisite.

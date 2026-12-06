# 2 December 2026 — minimum vocabulary with partial programme coverage

## Motivation and declared objective

Following the certified16-symbol exact-reconstruction minimum, the user asked whether some training programmes could be removed. We treated this as permission to quantify relaxed coverage, not to delete data or restart training. For each vocabulary budget K=1..16, maximise the number of covered training calibration specifications, using observed programme frequency as weight. The calibration remains10,000 specifications/29 distinct programmes/seed20261201. Fitting sees only original hard programme IDs; no query labels or held-out data enter either objective. A secondary objective minimises expanded dictionary RHS size at the optimal covered-episode count. This is maximum training coverage, not maximum task accuracy or a claim that all equally optimal dictionaries generalise identically.

All99 contiguous phrase candidates (lengths1..4, including singleton literals) remain available. Each programme has an optional segmentation path; its coverage indicator sets flow from source to sink. Selected phrase count is constrained by K. All excluded original programmes and their multiplicities are retained. Held-out programmes that cannot be encoded are abstentions counted wrong on every query, with the original evaluation denominators unchanged. Representable programmes expand to exactly their original symbols. No fallback to the old alphabet is hidden in the count. Original neural weights and training data remain untouched.

## Outcome

Every one of the16 primary and16 secondary MILP solves completed OPTIMAL with zero gap. Each selected dictionary uses exactly K entries. All selected entries are singletons under the declared tie-break: phrase macros provide no improvement in the best attainable training coverage over these singleton subsets. This does not assert uniqueness of the optimum.

| Vocabulary | Training episodes excluded /10000 | Distinct programmes excluded /29 | Validation accuracy % | Familiar-test accuracy % | Composition-test correct |
|---:|---:|---:|---:|---:|---:|
|16|0|0|90.1800|90.9167|2/30000|
|15|16|3|90.1000|90.8567|2/30000|
|14|421|4|85.9667|86.7033|1/30000|
|13|837|5|81.9467|82.3467|1/30000|
|12|1260|6|78.1467|77.8967|1/30000|
|11|1686|7|73.5333|73.4467|1/30000|
|10|2119|8|69.2733|69.1967|1/30000|
|9|2554|9|65.4733|65.0867|1/30000|
|8|3028|10|61.0533|60.8067|0/30000|
|7|3503|11|56.9933|56.2167|0/30000|
|6|4378|13|48.9933|47.2767|0/30000|
|5|5623|17|36.2533|34.8867|0/30000|
|4|6929|21|22.7800|21.1667|0/30000|
|3|7810|23|13.0000|12.8000|0/30000|
|2|8672|27|4.0600|4.5900|0/30000|
|1|9147|28|0.0000|0.0000|0/30000|

The useful small relaxation is16→15: exclude the rare symbol437 and its three training programmes, [437,0,0,56] (1 episode), [437,0,0,179] (14), [437,0,0,475] (1). This drops16/10000 training specifications (0.16%). Held-out coverage remains4996/5000 validation (99.92%),9994/10000 familiar test (99.94%) and9995/10000 composition test (99.95%). Validation loses12 previously correct queries,13527→13515 (90.18%→90.10%); familiar test loses18,27275→27257 (90.9167%→90.8567%). The five uncovered composition episodes were already wrong, retaining2/30000 correct. Going to14 also removes symbol318 and excludes421 training specifications in total (4.21%), with noticeably larger held-out losses. A one-symbol maximum-coverage dictionary retains only skip0, covering the already-failing identity-like predictions and yielding0% task accuracy; coverage and competence must not be conflated.

No new neural evaluation was performed. The diagnostic reuses previously verified original predictions and counts uncovered queries as failures. This is an exact estimate of that abstaining inference wrapper, not a measurement of retraining on a reduced corpus. Source checkpoint SHA and prior prediction arrays/summary are bound in summary.json. No GPU was used.

## Implementation and verification

`fit_dictionary(..., max_symbols=K)` in `experiments/nli_paper_control/phrase_dictionary.py` adds the optional maximum-coverage objective; omitted max_symbols preserves the exact full-coverage minimum-cardinality API. Metadata separates solver proof of maximum coverage from the full-corpus rank lower bound; the latter is never mislabelled as a certificate for partial coverage. `experiments/nli_paper_control/phrase_coverage_sweep.py` runs budgets16..1 and writes frozen dictionaries, encoded arrays, coverage flags, original/retained correctness flags and a tradeoff CSV. Input/solver/source identities and all dropped training programmes are retained.

Two new guards compare partial coverage with exhaustive small dictionary search and verify frequency weighting, invalid budgets, retained failures and no hidden fallback. All74 focused tests under tests/nli_paper_control pass in5.61seconds; Ruff passes. The complete saved sweep is audited by reloading every dictionary/array and checking400,000 held-out episode/budget combinations, including uncovered examples. This is not a new integrated-suite total.

Artifacts: `runs/nli-phrase-coverage-20261202-v1/{summary.json,tradeoff.csv,vocab-*/dictionary.json,vocab-*/*.npz,solver-and-evaluation.log,source/,artifact-checksums.json}`. Executed source was snapshotted before removing two redundant int(round(...)) casts to satisfy Ruff; the preserved source matches the recorded run hashes and the lint-only change does not change the objective or inference. Full-covered16-symbol result remains in runs/nli-minimum-phrase-vocabulary-20261202-v1 and its prior log.

Reproduce into a fresh output directory:

```bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.nli_paper_control.phrase_coverage_sweep --training-codes runs/nli-vocabulary-diagnostic-20261201-v1/codes.npz --verification-directory runs/nli-huffman-transport-20261202-v1 --output NEW_OUTPUT_DIRECTORY
```

No corpus deletion, network retraining, behaviour-equivalent replacement or choice based on held-out accuracy was performed. Those remain separate possible follow-ups; this sweep is complete.

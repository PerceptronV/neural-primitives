# 5 December 2026 — training specifications made from compositions

The question is which primitives an interpreter and generator learn when demonstrations describe compositions. At the user's request we matched our original NLI baseline's 2,000,000 training specifications and 23 Seq operations. The new dataset lives under `runs/nli-composition-training-20261205-v1/dataset`. The six-operation Comp-I pilot is a separate experiment.

## Sampling and evaluation

We inspected MLMP at `/home/ubuntu/vincent-in-georgia/mlmp`, revision `7b8466f`. Its generator enumerates typed program sketches. Its sampler uses variable-length inputs and filters for informative outputs. To preserve the original NLI input distribution and guarantee a specified sample size, `scripts/nli_composed_dataset.py` enumerates the existing 23 operations with the repository's exact Seq semantics. Inputs have 20 independent uniform integers from 0 to 99, with addition modulo 100. The learner receives only observable input/output pairs. Function IDs and witnesses are stored in evaluator sidecars.

We chose equal specification quotas for minimum source depths two, three and four. Breadth-first enumeration identifies equivalent source programs by their positional permutation and modular increment, so cancellation and other aliases cannot leak a singleton target into training. At each depth, canonical functions are sampled uniformly with replacement. A fixed, randomly selected tenth of the canonical functions at each depth is reserved for the OOD split. This tests new functions at familiar depths. The eight slots in the learned program are independent of the length of a generating witness.

| Minimum source depth | Familiar functions | Reserved functions |
|---|---:|---:|
| 2 | 220 | 25 |
| 3 | 1,719 | 191 |
| 4 | 12,434 | 1,382 |

The corpus seed is 20261205. All 14,373 familiar functions occur in train-fit alone. The 1,800,000 fit specifications and 200,000 outer-query specifications each supply four I/O pairs and are pooled by this joint trainer. The 5,000 ID validation, 10,000 ID test and 10,000 OOD test specifications each supply three support pairs and three fresh query pairs. The OOD sample contains 1,467 of the 1,598 reserved functions. All 23 operations appear in canonical witnesses. Every one of the 8,150,000 saved outputs passed replay against the primitive witnesses. All canonical function/input keys were unique within and across splits. Native array checksum verification passed. The final manifest SHA-256 is `4e2cff01bea8346f502f49405e7bd0c0508973488245f79c7f257b0d0e5b7308`.

## Eight-slot training smoke

`configs/nli_paper_control/compose_mixed_8x512_gen05_int01.json` uses fresh seed 0, length 8, 512 symbols, width 128, two encoder and two executor layers. The intended full recipe anneals the generator from 8 to 0.5 and the interpreter from 2 to 0.1 across 100,000 updates. Only a CPU smoke was requested and run. It uses the native four-fold leave-one-out NLL and reuse penalty, and compresses the exponential temperature schedule into 24 updates to exercise both endpoints. Batch 12, 288 distinct training specifications, four CPU threads, 3.72 seconds in the optimiser loop.

Both modules received finite nonzero gradients at every step. Parameter changes in L2 were 1.89225 for G and 1.17554 for D. Checkpoint reload reproduced both validation readouts bit for bit. On 128 ID specifications (384 query lists), both readouts solved zero whole lists, with 3.79% position accuracy. All eight argmax slots selected skip on every validation specification. The observed first and last training losses were 98.56 and 353.52 as the temperature fell. This smoke establishes executable data and gradient paths. It does not establish acquisition or recovery of source primitives. A later trained model can be probed by compressing its inferred training programs and comparing its singleton and multi-symbol entries on common fresh inputs, including against the 23 reference operations. Such matches measure behaviour and need not identify a unique factorisation.

The run artefacts, fresh weight hashes, sampled training and validation indices and readback results are in `runs/nli-composition-training-20261205-v1/smoke/report.json` and its siblings. The reproducible commands, from the repository root, take fresh output directories.

```sh
PYTHONPATH=src:. .venv/bin/python scripts/nli_composed_dataset.py --seed 20261205 --output NEW_DATA
PYTHONPATH=src:. .venv/bin/python scripts/nli_composed_smoke.py --config configs/nli_paper_control/compose_mixed_8x512_gen05_int01.json --data NEW_DATA --output NEW_SMOKE
```

The native launcher checks corpus identity, seed and sizes before allocating a GPU and the worker repeats the check against the verified manifest. The historical generator rejects this configuration and identifies the composition entry point. The complete NLI control suite passed all 86 tests, including the new composition corpus-binding and semantic holdout regressions.

### Production batch feasibility on H100

After the matched pilot released GPU 0, we ran a bounded seed-0 check of the real batch-512, four-fold objective. Sixteen consecutive Adam updates used the original 100,000-update annealing clock and the complete training pool resident on the GPU. All gradients were finite. Peak allocated memory was 9,799 MiB and the last twelve updates averaged 93.4 ms. That rate extrapolates to about 2 h 36 min for the optimisation loop alone at 100k updates. It excludes validation, checkpoints and final assessment. This measures initial compute cost only. The diagnostic, per-step records, source digest and hardware UUID are in `runs/nli-composition-training-20261205-v1/{check_training_batch.py,batch512-gpu.json}`. GPU 1 continued the local matched pilot during this check.

## Source-function basis and the eight-slot learned program

The corpus generator selects targets of minimum source depth 2, 3 or 4. The generator network emits eight learned symbol slots. To interpret any primitive-recovery claim, we checked the source basis independently of the networks.

With arbitrarily long programs, three of the original operations suffice. In SymPy, the permutation group generated by `R1` and `E` has order 2,432,902,008,176,640,000 (20 factorial). These are rotate-left-one and even indices followed by odd indices, using zero-based indices. They therefore generate every positional permutation. Adding `I1` generates every uniform increment modulo 100. Three are necessary within the original vocabulary. Some training targets increment values, so an increment is required. The training set contains both rotate-left-one plus one and full reversal plus one. Their positional parts do not commute, so powers of one positional operation cannot cover both.

With a limit of four source operations, all 23 are necessary already on training functions. Using the saved evaluator identities in `runs/nli-composition-training-20261205-v1/dataset/` and the operations in `src/language_regularisation/data/sequence/semantics.py`, enumerate all 292,561 words of lengths zero through four. For each resulting (permutation, increment), retain every set of primitives used by a word. Removing a primitive loses a target exactly when every such set for that target includes the primitive. Each individual removal lost between 702 and 6,509 of 14,373 distinct training targets (smallest loss for I3, largest for E). Across all five saved splits each removal lost between 776 and 7,180 of 15,840 distinct targets. The training corpus contains the pure increment by 36, achievable in four I9 steps but requiring 36 I1 steps in the unrestricted three-operation basis.

These exact source-language calculations leave open the minimum basis at an eight-step cap and the inventory recovered by the neural interpreter.

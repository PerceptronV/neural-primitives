# Three-seed local NLI training on composed list functions

The compact five-change study identified a three-change local architecture that recovered the author model's early familiar-operation accuracy. This run tests it from scratch on the two-million-specification composition-only corpus. Generator and interpreter have separate list-value embeddings and the interpreter keeps its original local initialisation. D adds the current instruction before self-attention. G applies trainable LayerNorm before symbol projection and encodes demonstrations with continuous positions across slots, input and output using a lab-style pre-norm/ReLU Transformer. The local categorical state includes its padding category.

Use seeds 0, 1 and 2; eight program slots, 512 instruction symbols, 20 positions, and values 0–99. Both sides have two layers at width 128, eight heads and feed-forward width 512. Train for 200,000 updates per seed, batch 512, with the sealed composition corpus and its four-support supplement. The generator anneals linearly from 8 to 0.1 and the interpreter from 2 to 0.5. Adam, cosine LR from 0.001, gradient clipping at 1, and the expected-symbol-use penalty of 0.00001 match the completed released-model composition run. The primary comparison is full-split direct exact-list accuracy with relaxed state on familiar and held-out functions, reporting hard and relaxed programs for every seed. Program induction and evaluation use only the observed support input/output pairs.

The requested placement uses seed 0 on GPU 0 and seeds 1 and 2 on GPU 1. The supervisor measures a full-batch worker before co-locating the third process, with a single-worker placement available if GPU memory is insufficient. Per-seed model and optimiser recovery states and final evaluations are retained. The reference run used one training seed, so its score is a descriptive comparator.

## Implementation and checks

The opt-in model is `experiments/nli_paper_control/composed_local.py`. At compact dimensions it matches the selected local model's starting parameter tensors, sampled programs, output log probabilities and gradients under the same seed. For the depth-two generator, the PyTorch Transformer creates two separately trainable layers using its standard cloned-layer initialisation. The interpreter retains local post-LayerNorm/GELU blocks, its own value embedding, a 101-way internal distribution including padding, and the original skip mixture. The loss reads raw-value probabilities after slicing away the pad column, preserving the probability assigned to padding.

The local training entry point is `scripts/nli_composed_lab_train.py --architecture local-11010 --seed N`. It shares corpus bindings, scheduling, evaluation and recovery logic with the author run. Each local checkpoint also binds the implementation, local source digests and seed. Two updates of the full architecture on CPU changed 66 tensors with finite loss, and a restart from the first update reproduced model and optimiser states, RNGs and all final smoke counts exactly. Verification is in `runs/nli-composition-local-11010-verification-20261205-v1/verification.json`. A real batch-512 eager GPU step on the first training examples produced loss 98.3702 and pre-clip gradient norm 3.5632, with peak allocation 1,864 MiB and reservation 2,582 MiB. All 104 NLI tests passed.

## Production launch

Supervisor PID 2390985 launched seed 0 on physical GPU 0 (PID 2391200), seed 1 on physical GPU 1 (PID 2391201), and seed 2 on the same physical GPU 1 (PID 2395538). After 200 full-batch updates on seed 1 the estimated footprint was 3,371 MiB, with 77,709 MiB free, so the requested concurrent placement passed. Each request records a distinct seed, the local 11010 implementation and eight slots. At 18:48 UTC each process had made at least 600 finite optimiser updates. The full runs and validation results are under `runs/nli-composition-local-11010-20261205-v1`; `cohort.json` records each attempt and `evaluations.json` collects all seeds' terminal metrics when finished.

## Completed cohort, verified 6 December 2026

All three workers exited successfully on 5 December. Each terminal status records update 200,000 and each final checkpoint is present. The local model underperformed the single seed of the released architecture on both full test splits in both program modes. Seed 1 had the lowest local accuracy. These runs alone do not identify the architectural cause.

Each cell below counts exactly correct query lists out of 30,000, using four support pairs and relaxed interpreter state. Familiar functions and held-out functions use separate test specifications.

| Architecture and seed | Familiar, hard G | Familiar, relaxed G | Held-out, hard G | Held-out, relaxed G |
|---|---:|---:|---:|---:|
| Local 0 | 1,318 | 1,381 | 268 | 297 |
| Local 1 | 210 | 218 | 111 | 87 |
| Local 2 | 1,480 | 1,744 | 367 | 392 |
| Released 0 | 4,232 | 4,867 | 3,580 | 3,968 |

Counts are in `runs/nli-composition-local-11010-20261205-v1/evaluations.json` and `runs/nli-composition-lab-20261205-v1/training/final-evaluation.json`.

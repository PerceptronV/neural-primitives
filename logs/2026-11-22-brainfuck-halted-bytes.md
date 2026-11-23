

## 22 November 2026 — halt then read bytes

The user selected the original terminal readout design with byte targets. Run
`experiments.brainfuck_nli.run` with `configs/brainfuck_nli/halted_byte_pilot.json`
and the frozen curated bank from the byte-stream pilot. The interpreter performs
up to 32 shared state transitions. Inference selects each query's first voluntary
halt, then a two-layer causal Transformer cross-attends to that final state and
predicts bytes and EOS. The alignment DP remains specific to streaming arms.
Terminal training uses expected per-target-token cross-entropy (including EOS)
and 0.01 per expected state transition. The residual probability at the cap is
assigned to its readout for training. Evaluation records a cap without a chosen
halt as a timeout and scores missing decoder EOS separately. See
`logs/2026-11-22-brainfuck-halted-bytes.md`.

The comparison asks whether decoupling state transitions from output timing helps
the learner predict byte values. Keep seed 0, the 4,096-program curated bank,
three examples per specification, all four query folds, soft eight-slot 512-way
programs, the 64 × 128 continuous state, two transition blocks and the original
10,000-update, batch-32 Adam schedule. Both the recurrent budget and the separate
output cap are 32 in their respective units. During training every candidate
stopping state gives a teacher-forced readout from a BOS-shifted prefix with a
causal mask. The endpoint decoder takes state as its only cross-attention memory.
At inference the decoder uses its own preceding bytes, with an extra decision
for EOS following the maximum number of bytes. Readout steps have no recurrent
step penalty. Training loss scale and output-head capacity differ from the byte
stream baseline. Primary comparison is held-out exact bytes with voluntary halt
and EOS; the byte-stream baseline finished at 2/512.

Three new tests cover the weighted loss and halt gradients, byte zero and EOS
handling, causality, decoding after halt only, and output-cap failures. CUDA1
full-batch two-update smoke finished at loss 5.2566 with 7,300,487,168 bytes peak
CUDA allocation and 512/512 greedy timeouts. Both training ledgers and all 512
validation identities/reference outputs match the byte-stream corpus. Evidence:
`runs/brainfuck-nli-halted-bytes-preflight-20261122-v1/`. Production starts fresh.

The full integrated suite passed all 458 tests in 52.36 seconds.

The full seed-0 worker launched on CUDA 1 from frozen commit `81e4f6e`
as PID 1856587 under `runs/brainfuck-nli-halted-bytes-20261122-v1/`.
Launch verification checked the live command, working directory, configuration,
source and corpus hashes. At update 500 all 512 held-out queries halted after
one transition and emitted EOS. Exact outputs were 0/512, with 164/512 correct
lengths. The byte-stream baseline scored 1/512 at update 500. All query
identities and expected bytes matched in order. See
`validation-500-comparison.json`. Training continued towards 10,000 updates.

## 23 November 2026 — final checkpoint

The seed-0 run completed 10,000 updates. All 512 final validation queries
halted at the first transition and emitted EOS. It reproduced 4/512 byte
strings and 426/512 lengths. The byte-stream baseline reproduced 2/512
strings and 511/512 lengths on the same ordered sources, folds, executions
and target bytes. The final training batch had 1.00023 expected steps. This
single-seed pilot gives no clear exact-output advantage. Evidence is in
`runs/brainfuck-nli-halted-bytes-20261122-v1/training/{status.json,validation-10000.jsonl}`.

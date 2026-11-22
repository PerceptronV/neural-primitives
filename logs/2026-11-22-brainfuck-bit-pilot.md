

## 22 November 2026 — serial bit prediction on the curated Brainfuck bank

The user requested bit prediction after the curated byte-head run finished at 2/512 exact.
Use `configs/brainfuck_nli/bit_pilot.json` and the byte run's frozen 4,096-program bank.
Each recurrent step emits one MSB-first bit or null before the halt decision. Supports and
the reference interpreter use byte I/O. The state, program generator, data seed, optimiser,
temperatures, loss family, step cost 0.01, batch and 10,000-update budget follow the byte
pilot. The cap is 80 recurrent steps: the grammar-derived maximum for this bank is eight
bytes (64 bits), leaving 16 silent steps for a longest output. This increases recurrent
compute and changes the cost to emit a complete byte. Primary scoring requires a voluntary
halt and the exact entire bit string including its length. Report partial bytes, timeouts,
exact bit length and matching bit positions divided by the larger length per query (summed
across queries). See `logs/2026-11-22-brainfuck-bit-pilot.md`.

Motivation: the byte baseline matched 511/512 output lengths but only two complete strings.
A three-way head may learn shared bit structure, while serialisation imposes additional
timing and credit-assignment demands. The byte baseline's end predictions matched
6,824/11,456 bit positions (59.57% with unmatched positions counted as errors).
The seed-0 fixed endpoint is primary. Greedy evaluation retains every raw predicted
bit including non-byte-aligned tails. Predicted bytes store only complete groups.
The run uses the same 128 held-out programs, 512 queries and program bank checksum
b7b89a5de7a12260e4f3d07e452b3ecf5da994fd95bd20e1ebd8717161a4b0c4.
Generation and the objective use the original bounded byte reference, exclude buffer padding
and preserve all leading and trailing zero bits of real output bytes.

Implementation in `experiments/brainfuck_nli/{model,run}.py`; tests in
`tests/brainfuck_nli/test_stream.py` include exhaustive bit-DP gradient agreement,
MSB ordering, zero byte and padding, final-bit emission before halt, timeout and
partial-byte rejection. GPU1 full-batch smoke completed two updates with 14,240,282,112
bytes peak CUDA allocation, finite losses and gradients, and 512/512 hard-evaluation
timeouts. Its full program/execution ledgers for both training batches agree with the
byte baseline; all 512 validation identities and targets match. Evidence is under
`runs/brainfuck-nli-bits-preflight-20261122-v1/`. Production uses fresh parameters.

Bit pilot verification on 22 November 2026: all 455 integrated tests passed in 51.95 seconds.

Fresh bit pilot launched from b40f7b4 on GPU1 as PID 497981 in `runs/brainfuck-nli-bits-20261122-v1/`. The launch audit verified 43 finite updates, the intended bank and all 110 source hashes.

At matched update 500 the serial bit head scored 0/512 exact and 5991/40960 matching bit positions, with 512 timeouts and 0 non-byte-aligned predictions. The byte head scored 1/512 and 5,061/13,848 at that age. All target bytes, query identities and reference execution counts agree. Training continues to its fixed endpoint.

The serial bit pilot completed all 10,000 updates. Final hard validation on the same 512 queries as the byte pilot: 0 exact outputs, 512 voluntary halts, 509 correct bit lengths, zero partial bytes, 6,423/11,456 matching positions. The byte pilot scored 2 exact, 511 correct lengths and 6,824/11,456 matching bit positions. Best periodic exact counts were 1/512 bit and 5/512 byte. Worker exited; terminal records are under `runs/brainfuck-nli-bits-20261122-v1/training/`.

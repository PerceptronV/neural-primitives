# Which changes to the generator example encoder help early acquisition?

The [cumulative experiment](2026-12-05-nli-cumulative-architecture.md) changed several things together. Replacing the generator's example encoder raised the three-seed score from 2 to 127 exact lists out of 576. We tested whether the gain came from how input and output tokens are distinguished, the placement of layer normalisation, the activation, or the underlying encoder block and its starting weights.

## Experiment

We used the same six familiar Comp-I functions, 16,384 training specifications, four supports and one held-out query per specification. Every arm started from scratch with seeds 0, 1 and 2, batch size 128, the same matched minibatches, the interpreter and shared value embedding from cumulative stage 2, and 6,000 updates on the original 32,000-update schedule. Primary accuracy is direct whole-list agreement on the original 192 common familiar queries. The two-million-specification composition run is a separate experiment.

All eight factorial conditions used the same PyTorch encoder block and identical initial values for their shared parameters within each seed. Each condition independently switched three settings:

- **Positions and types.** The original layout restarts sinusoidal positions at zero in each input and output sequence, adds separate learned input/output type vectors and leaves the four program slots unpositioned. The lab layout numbers all 24 tokens continuously across the slots, input and output, and removes the type vectors. These two aspects of the positional scheme were tested together.
- **Normalisation.** Apply layer normalisation before attention and feed-forward branches (pre-LayerNorm) or after each residual addition (post-LayerNorm).
- **Activation.** Use ReLU or GELU in the feed-forward branch.

The three digits in each run directory correspond to these switches in order. The all-on condition reproduces the cumulative stage-3 definition. The all-off condition retains the stage-2 layout, post-LayerNorm and GELU while using PyTorch's packed-attention block and its native parameter initialisation. The original stage-2 comparison uses the local mathematical attention block.

After the all-off result, we added two three-seed controls. One transfers every original stage-2 encoder parameter into the PyTorch block, including the concatenated query, key and value matrices. All other initial parameters are identical. The second changes only the attention projection initialisation in the original local generator block, preserving the local backend and random weight directions. These follow-ups were chosen after observing the initial comparison.

The independent evaluation uses 1,536 new familiar specifications, 256 per function, generated with seed 2026120517. All five inputs in every episode are disjoint by function and input from the original corpus and from other new episodes. The pinned author's primitives independently reproduce the target lists. The same new specifications are used across every model. The number of independent training replicates is three.

## Weight controls

The reciprocal control also placed the entire replacement encoder's starting weights into the original local implementation. In each direction the initial G outputs agreed within \(1.6\times10^{-15}\) in float64 on all 192 familiar specifications per seed, and parameters outside the encoder block matched exactly.

| Starting weights of G's example encoder | Local attention implementation | PyTorch attention implementation |
|---|---:|---:|
| Original local initialisation | 2/576 (0.35%) | 15/576 (2.60%) |
| Transferred or native PyTorch initialisation | 81/576 (14.06%) | 126/576 (21.88%) |

The weights mattered on both implementations. The implementations also followed different training trajectories from initially equivalent functions, so the entire observed gap cannot be attributed to the weights.

A smaller intervention retained the original implementation, original random draws and original feed-forward weights. It multiplied G's initial query, key and value weight matrices by \(\sqrt{1.5}\) (the ratio of the Xavier-uniform bound on a packed \(3d\times d\) matrix to the local linear-layer bound) and set the three projection biases and the attention output projection bias to zero. The change reproduced 125/576 (21.70%) on the primary bank compared with 2/576 for the original. The seed-level counts rose from 2, 0, 0 to 22, 40, 63. Fresh-bank accuracy rose from 15/4,608 (0.33%) to 1,042/4,608 (22.61%). We then tested the scale and bias edits individually in the same local model.

## Encoder layout, normalisation and activation

| Position scheme | Norm | Activation | Seed 0, 1, 2 (out of 192 each) | Original | Fresh |
|---|---|---|---|---:|---:|
| Restarted, with types | Post | GELU | 55, 17, 54 | 21.88% | 23.74% |
| Continuous, no types | Post | GELU | 21, 53, 78 | 26.39% | 29.60% |
| Restarted, with types | Pre | GELU | 5, 0, 32 | 6.42% | 6.97% |
| Restarted, with types | Post | ReLU | 7, 1, 48 | 9.72% | 10.74% |
| Continuous, no types | Pre | GELU | 36, 34, 39 | 18.92% | 22.29% |
| Continuous, no types | Post | ReLU | 1, 14, 70 | 14.76% | 16.84% |
| Restarted, with types | Pre | ReLU | 26, 1, 3 | 5.21% | 5.30% |
| Continuous, no types | Pre | ReLU | 76, 23, 28 | 22.05% | 26.13% |

On the fresh bank, switching to continuous positions without type vectors improved accuracy by 12.03 percentage points averaged over the four norm/activation backgrounds. The three seed-specific means were +6.62, +17.17 and +12.29 points. Pre-LayerNorm and ReLU averaged −5.06 and −5.90 points. The effects depend on the other switches. The highest of the eight observed means used continuous positions, post-LayerNorm and GELU (29.60% fresh). Across all three seeds, that condition solved familiar shifts, reversals and adjacent swaps; it recorded zero exact lists for interleave, deinterleave and half swaps on the fresh bank.

The all-on condition matched the previous stage-3 predictions on both banks in every seed. Primary counts were independently recounted from the original accelerator predictions. CPU checkpoint evaluation on the primary bank changed the exact count by one query in two of the 24 factorial runs. All fresh-bank counts use the same CPU protocol.

## Isolating the two initialisation changes on the local model

| Initialisation | Seed 0, 1, 2 (out of 192 each) | Original exact | Fresh exact |
|---|---|---:|---:|
| Original | 2, 0, 0 | 2/576 (0.35%) | 15/4,608 (0.33%) |
| Increase query/key/value weight scale alone | 0, 14, 47 | 61/576 (10.59%) | 435/4,608 (9.44%) |
| Zero attention projection biases alone | 14, 5, 67 | 86/576 (14.93%) | 763/4,608 (16.56%) |
| Both changes | 22, 40, 63 | 125/576 (21.70%) | 1,042/4,608 (22.61%) |

Both individual changes increased mean accuracy. The combination improved over the original for every paired seed. Each seed drew different weights and minibatches, and the relative benefit of the two individual edits varied. The lab reference trained independently on the same protocol scored 131/576 (22.74%) on the original familiar queries. These results answer the early acquisition question at 6,000 updates. The durability of the benefit at 32,000 updates and transfer to held-out compositions remain open.

## Reproduction

- The training driver is `scripts/nli_example_encoder_ablation.py`. It uses the training loop from `scripts/nli_cumulative_smoke.py`. The two transfer controls use `scripts/nli_encoder_bridge.py` and `scripts/nli_encoder_reciprocal.py`. The joint attention edit and its two components use `scripts/nli_encoder_attention_init.py` and `scripts/nli_encoder_attention_init_components.py`.
- The complete factorial outputs are in `runs/nli-example-encoder-factorial-20261205-v1`. The `evaluation/` directory contains the independent primary recount, new balanced-bank inputs/outputs, per-seed prediction files and marginal effects. Its `controls/` and `attention-components/` subdirectories hold both sets of follow-up scores. Recompute them with `scripts/nli_encoder_ablation_report.py`. Each run records its dataset and source hashes.
- The NLI control suite passed 97 tests, including checks that all common starting parameters are identical across the factorial cells and that enabling all three settings reproduces cumulative stage 3.

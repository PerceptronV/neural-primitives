# Minimal program-generating self-play

This experiment reuses `experiments.discrete_lm.model.LanguageModel(..., "continuous")`
verbatim for independently initialised generator and learner models. It uses the
objectives of [Self-Play Pretraining with Zero Data](https://arxiv.org/html/2609.30063v1).
It is an experimental implementation, not a numerical reproduction of that paper.

```bash
PYTHONPATH=. uv run python -m experiments.self_play \
  --config configs/self_play/minimal.json \
  --output runs/self-play-development-NEW --device cuda:0
```

The supplied configuration is deliberately small and untuned: 100 rounds, 24
programs/round, 255 output bytes/program. It is not the proposed ICL experiment
or the paper's 4,096-token training protocol. Nothing launches on import.
Set `training.uniform: true` in a copied configuration for the IID uniform-prior
control, with the same number of learner rows and identical learner initialisation.
The control has no learned generator update, replay or mutation; costs differ.

Only five modules implement the method:

- `executor.py`: executor protocol, byte outputs and the modified Brainfuck machine.
- `pool.py`: replay occurrences and a niche-balanced mutation archive.
- `objectives.py`: byte cross-entropy, alignment reward and generator losses.
- `train.py`: shared model construction and one-round updates.
- `__main__.py`: configuration, source snapshots, logs and final checkpoint.

## Objectives

Let $y_i$ be the byte sequence emitted by program $x_i$. All output positions,
including the zero-filled tail, contribute to the learner's mean token
cross-entropy $\mathcal L_i(\theta)$. Each round trains on fresh, mutated and replayed
programs. The learner sees only `O` followed by preceding output bytes; it never
receives source programs or executor metadata.

Before either update, the generator receives

$$r_i=\left|\nabla_\theta\mathcal L_i(\theta_e)^\top
\left[\frac{\eta_e}{\sqrt{\hat v_e}+\epsilon}
\odot(\theta_{\lfloor e/2\rfloor}-\theta_e)\right]\right|.$$

`alignment_rewards` computes the exact directional derivative with `torch.func.jvp`,
under a local mathematical-attention scope. There is no finite difference or
through-training unroll. Moments are from the completed learner updates preceding
round $e$; the learning rate is that scheduled for the current round. At round zero
the parameter displacement and reward are zero. The learner still trains, and
the generator can receive its prior-regularisation gradient.

The generator objective is the sum of:

1. A policy-gradient surrogate with batch-standardised rewards and the
   $-\beta(\log g_\phi(x_i)-\log g_0(x_i))$ penalty inside its detached advantage,
   where $\log g_0(x_i)=-\ell(x_i)\log|\mathcal A|$.
2. Reward-weighted sequence imitation, $-\sum_i w_i\log g_\phi(x_i)$,
   $w_i=r_i/\sum_j r_j$, with coefficient one by default. All-zero rewards give
   zero imitation loss.

Replay uses its original proposal log probability and a detached importance ratio
clipped to $[e^{-20}, e^{20}]$. Mutations have no known proposal density: they enter
imitation and learner training but never policy gradients, even if later replayed.
The advantage statistics include the full pool. Sampling and scoring both
normalise over the same allowed instruction alphabet, and sequence scores include
sampled `F`. Reaching the length cap does not force or score an artificial `F`.

## Architecture and protocol choices

The shared continuous LM supplies RMSNorm, token-axis RoPE, causal attention,
SwiGLU, untied embeddings and zero dropout. There is no new Transformer copy.
Its existing initialisation and attention wiring are preserved; matching the
authors' exact model implementation is not claimed. Width 256, eight blocks,
four heads and `continuous_ff_width: 640` give approximately 6.16M parameters per
byte-vocabulary model. The example uses width 128/four blocks instead.

| Detail | Paper/release | This implementation |
| --- | --- | --- |
| Optimisation | AdamW learner moments define the reward; training code is unreleased | Independent AdamW for both models |
| LR schedule | Short fixed warm-up, then constant | Linear warm-up, then constant |
| LR, generator/learner LR ratio, batch size, KL | Tuned by model scale; natural DCLM/DNA validation guides tuning | Explicit untuned example values; no natural-data tuning |
| Adam betas, epsilon, weight decay, gradient clipping | No complete self-play recipe found in v1 or the released architecture config | 0.9/0.999, 1e-8, zero decay, clipping disabled; configurable |
| Importance-ratio clipping | $[e^{-20}, e^{20}]$ | Same; this is not weight or gradient clipping |
| Imitation coefficient | 1 | 1 |
| Mutation archive | At most 36 niches, eight elites/niche, rewards decay 0.97/round | Same for Brainfuck; duplicate programs occupy one elite slot |

The paper's Appendix A learning-rate/weight-decay sweep and final cosine decay
describe subsequent **natural-data pretraining**, not the self-play schedule.
We do not import them into self-play. The released 6M config specifies architecture
only. Exact pool proportions, warm-up length and first-round conventions are
explicit local choices. Replay is sampled without replacement from all prior
non-replay occurrences, including mutations with unknown proposal density.
Unavailable replay/mutation slots at start-up are filled by fresh programs.

## Replacing the executor

Construct `SelfPlay(model_spec, Config(...), executor, history_dir, device)` with
an object implementing `Executor`. It declares the generator vocabulary, allowed
tokens, prefix and stop token, and implements
`execute(program, numpy_rng, output_length) -> Execution`.
Programs contain generated tokens only, excluding the prefix. Return a fixed-length
`np.uint8` byte vector and an executor-defined niche tuple. Per-execution RNGs are
derived from `(seed, round, row, 4)`, independent of pool and model sampling.
The learner vocabulary remains 256 bytes. A larger program alphabet is supported
without changing the Transformer blocks or objective.

The bundled machine executes all 19 symbols, circular byte cells, macro expansion,
matched loops and unmatched-bracket no-ops under a primitive-instruction budget.
Zero-output, truncated and step-limited programs remain training examples and
are logged. Loop-depth niches measure entered loops after macro expansion.
No Python `eval` or host-code execution is involved.

A neural executor can generate bytes through this boundary, but training its
parameters is a separate future design choice. Self-play here supplies no gradient
or supervision for that executor. If its semantics change, old programs are
re-executed under the current executor; freeze or version that change explicitly.

## Limits and evidence

This is a straightforward FP32 reference, with a Python executor, uncached
autoregressive sampling and mathematical attention for the reward JVP. Learner
loss/reward microbatches preserve a single update and full-pool weighting; generator
sequence losses use the complete pool. It is not throughput-validated for long
contexts, full paper batches or 6M training. Earlier conversational GPU-time
estimates were hypothetical and must not be used as measured capacity.

The exact growing lookback stores every learner parameter snapshot on disk:
roughly $4NT$ bytes for $N$ parameters and $T$ rounds, about 101 GB decimal for a
6.16M model and 4,096 rounds. This simple implementation has no history pruning,
compiled kernel, distributed training, AMP or automatic resume. There are no new
dependencies. Such optimisations can follow a measured need.

New output directories contain the resolved request and source copies, all-round
metrics and program ledgers, learner history, and a final model/optimiser/RNG/pool
checkpoint. Failed or interrupted foreground runs keep their partial outputs and
an exception status when Python can catch the interruption. A missing terminal
status is incomplete, never success. Reusing an existing directory is rejected.
Training loss is on a changing synthetic distribution and is not a transfer/ICL
metric. No scientific acquisition or reproduction result follows from this module.

Reference semantics and release status checked at upstream commit
`d33e2aeda8352d1d5e711cf5a96b8be1262f6382`:
[machine](https://github.com/nourya-aliz/self_play_pretraining/blob/d33e2aeda8352d1d5e711cf5a96b8be1262f6382/scoring/src/framework/machine.py),
[release notes](https://github.com/nourya-aliz/self_play_pretraining/blob/d33e2aeda8352d1d5e711cf5a96b8be1262f6382/scoring/README.md).
The machine is independently implemented from the stated semantics.

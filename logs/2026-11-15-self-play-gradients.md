# 15 November 2026 — self-play gradient spike diagnosis

The user requested an explanation of the large gradients and possible differences
from arXiv:2609.30063v1. The target is the retained seed 20261114 three-round CUDA
implementation smoke, not a completed self-play training experiment. Motivation:
distinguish a loss implementation error, replay amplification, reward-standardisation
failure and actual optimiser-step divergence before changing the protocol.

Expectation: the paper's sequence-level replay importance ratios can amplify a
program reinforced in the preceding round. Investigate this at identical model
states, then use bounded, separately labelled LR/clipping comparisons. GPU0 was
idle; GPU1's concurrent NLI training was left intact. No campaign was launched.

## Reproduction and observed mechanism

Evidence is `runs/self-play-gradient-diagnosis-20261115/`. `diagnose.py` verifies
every training/model source hash against the old smoke request before running.
It instruments the unchanged objective with `autograd.grad`, retaining the graph
for the original backward/update. All baseline metrics and both final model state
dicts reproduce **bitwise exactly**, with maximum absolute difference zero.
See `baseline/reproduction.json`; this checks that instrumentation did not alter
the observed trajectory. The complete per-round/per-program decomposition is
`baseline/diagnosis.json`. The script and source identities are hashed in
`verification.json`; public primary sources are retained under `paper-source/`.

At zero-indexed round 2, replay selects `ZL>GL+VH]]C<>[-G`, a 16-token capped
prefix sampled in round 1. Its stored proposal log probability is -46.94095993;
its current log probability is -41.39484787. Thus

\[
\rho=\exp(-41.39484787+46.94095993)=256.23938.
\]

The probability increase is a geometric-average factor of about 1.414 per token.
The standardised reward is 2.64570 and the KL penalty is 0.05716, yielding
advantage 2.58854. There are six PG-eligible rows (two mutations excluded).
This one row's PG coefficient has magnitude approximately 110.55 before imitation;
its sequence-score gradient norm is 86.68275. Including imitation gives this
row a gradient norm 9595.69, essentially the entire total 9595.50 (other rows partly
cancel). This is amplification of a previously reinforced replay occurrence.

| Round2 quantity at the identical baseline state | Gradient norm |
| --- | ---: |
| Original full generator objective | 9595.50 |
| Policy gradient alone | 9581.15 |
| Imitation alone | 30.38 |
| Full objective with all eligible replay ratios set to 1 | 52.55 |
| Full objective with ratios capped at 2 | 89.00 |

The last two are frozen-state diagnostic interventions, not adopted objectives.
Clipping the importance ratio at 2 would change the published method. Reward
standard deviation is 0.000561682; normalised rewards range from -0.37796 to 2.64570.
There is no enormous standardised advantage or division-by-near-zero explosion
in this case. Seven rows have the same reward; the one distinctive row dominates
the small batch. Fresh proposal/score ratios agree with 1 within FP32 rounding;
the dominant replay denominator is its original sampling probability as required.
No mismatch in these objective/proposal paths was identified.

## Bounded comparisons and optimiser steps

Three conditions each ran exactly three rounds, with the same seed 20261114,
820,352 parameters/model, context 64, eight programs, program cap 16, execution
budget 512 and tape 64. Only the named configuration field changes. These are
single-seed diagnostics; policy changes can change subsequent sampled data.

| Condition | Round2 maximum replay ratio | Round2 pre-clip generator norm | Round2 actual Adam update norm |
| --- | ---: | ---: | ---: |
| Original LR 3e-4, generator ratio 1, no clipping | 256.24 | 9595.50 | 0.16755 |
| Generator LR ratio 0.1; learner unchanged | 2.19 | 92.72 | 0.02052 |
| Global norm clip 1 on each model; LR unchanged | 164.82 | 6216.99 | 0.17897 |

Counterfactual trajectories are retained in `generator_lr_tenth/diagnosis.json`
and `clip_one/diagnosis.json`. Clipped norms in this table are explicitly measured
**before clipping**. Clip 1 bounds the gradient entering Adam but did not prevent
large sequence-probability changes in this short check. Adam's dependence on
normalised moments means gradient clipping is not a policy-distance constraint.

The original generator parameter norms are about 37.406. Its actual parameter-step
norms over rounds 0/1/2 are 0.13033, 0.19432, 0.16755. The step during the raw-gradient
spike is smaller than the preceding step and approximately 0.448% of parameter
norm. Hence this evidence establishes a raw-gradient/importance-weight spike,
not exploding parameter updates or long-run divergence. Learner gradient norms
decrease 46.96, 27.95, 16.05; the huge spike is specific to the generator.

## Differences from the paper and interpretation

The [paper's section 2.2](https://arxiv.org/html/2609.30063v1#S2.SS2)
uses the same stored-proposal sequence ratios, detached advantages, mutation
exclusion, sequence imitation and ratio bound\([e^{-20},e^{20}]\). Its upper
bound is about 485 million and does nothing to a ratio 256. The diagnosed amplifier
is part of the published objective, not a locally invented ratio calculation.

The [scaling recipe](https://arxiv.org/html/2609.30063v1#S3.SS1) tunes learner LR,
generator/learner LR ratio, batch size and KL strength for each model scale. Our
LR 3e-4, ratio 1, KL 0.01 and Adam settings are untuned choices. The smoke further
uses only eight programs and two warm-up steps, unlike even the supplied local
example's 24 programs and 10 warm-up steps. Reducing generator LR is the tested
candidate most directly connected to the measured policy drift; it is not yet a
validated long-run recipe. The initial KL-only gradient is merely 0.19 but still
induces an Adam step of 0.13, so a small surrogate gradient does not imply a tiny
first policy update.

The smoke uses 63 output bytes and very short execution limits; the paper uses
4095 output bytes, and its released sampling harness uses up to 255 program tokens
and model-scaled machine limits. Our tiny batch emits only 1/4/2 bytes over the
three rounds, while every round trains on 504 positions including zero tails.
The paper also trains on zero tails, so padding itself is not a discrepancy;
the short diagnostic changes the output/reward distribution. The contribution
of batch size, warm-up, context and machine limits has not been separately tested.

The deliberately reused shared Transformer differs from the released inference
model: ordinary multi-head attention versus grouped-query attention, local
FF width 320 at width 128 versus released width 512, and RoPE base 1e6 versus 1e4.
Our Normal(0,0.02) initialisation and depth-scaled residual projections are inherited
from the shared model. The release is inference-only and does not establish the
authors' training initialisation; its constructor defaults cannot be treated as
that recipe. These differences can change policy sensitivity and appropriate LR,
but no architecture ablation was performed and none is needed to explain the
observed replay amplification. The official
[release README](https://github.com/nourya-aliz/self_play_pretraining/blob/main/scoring/README.md)
explicitly excludes training code. Exact author optimiser/clipping settings remain
unverified; do not claim the paper used clipping or a smaller LR.

## Decision and remaining work

No production code, default configuration, architecture or objective changed.
Record the mechanism rather than silently treating a clipped run as a repaired
replication. A next bounded stability experiment should preserve the shared model
and published loss, test a lower generator LR, and track replay-ratio quantiles,
raw gradient norms, actual parameter updates and output diversity. Gradient
clipping may be an additional declared safeguard, but does not replace controlling
policy drift. Longer runs and more seeds are untried; useful curriculum, transfer,
ICL and a paper replication remain unestablished. No unit tests were added or
rerun for this documentation-only change; exact trajectory reproduction and
gradient decomposition are the relevant verification here.

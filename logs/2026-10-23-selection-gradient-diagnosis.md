# 23 October 2026 — selection gradient diagnosis

The user requested studying gradients at the earliest available opportunity to establish whether learning works. At inspection the authorised longer run had already completed 30,000 total updates, so the study used immutable 6,000- and 30,000-update checkpoints. No training process was interrupted or restarted. Main remains the working branch; no model, optimiser checkpoint, dataset or final test result was overwritten.

## Completed longer-training result

Full ID validation is **447/1,120 (39.91%)**, down from 625/1,120 (55.80%). All 673 incorrect final predictions are retained and were recounted from `validation-trials.npz`. No-code scored 211/1,120 (18.84%); the code-use gap passes, but the 80% competence gate fails. Six codes are occupied on final ID validation. The fixed training probe reached ten codes temporarily, then returned to six; its final accuracy was 44.20% and any-distractor code collision was 89.91%. These training diagnostics are not ID validation scores.

The extension completed all 24,000 additional updates, 3,072,000 additional example visits and all 13,439 canonical training examples. Recorded continuation-loop time was 506.38 s, with 157.51 s inherited training-loop time recorded separately. The extension restarted Adam because the first checkpoint omitted optimiser state; do not attribute the entire deterioration solely to duration. Final ID/OOD tests remain unevaluated, and stages 2–5 remain unrun.

## Method and retained evidence

`scripts/diagnose_selection_gradients.py` draws eight paired batches of 128 records plus a disjoint 128-record training query from the existing fit/outer training pool, with fixed seed 231030. Both checkpoints see the identical 1,024 gradient records. Source hashes, loaded producer/consumer hashes and the final recovery-model identity are checked. The producer and consumer contain no dropout or batch normalisation, so their evaluation-mode forward paths match training mathematics while autograd remains enabled.

The audit records all 26 parameter gradients, upstream code gradients, head-logit gradients, softmax confidence/entropy/margins, ReLU zero fractions, and controlled Adam steps on disposable copies. It checks the per-slot straight-through identity
\[
\frac{\partial\mathcal L}{\partial a_j}
=p_j\left(g_j-\sum_k p_k g_k\right),\qquad
p=\operatorname{softmax}(a),\quad g=\frac{\partial\mathcal L}{\partial z}.
\]
It does not incorrectly compare the surrogate producer gradient to a finite difference through hard argmax, whose local behaviour is different by design.

For 6,000-update steps, Adam is fresh because no saved state exists. For 30,000-update steps, the actual saved Adam state is restored independently for each probe. Global clipping at 1 matches training; producer-only/consumer-only probes suppress the other module's update after computing the same clipped gradients. No probe-trained model is saved or deployed. Checkpoint and recovery hashes remain unchanged.

Primary evidence: `runs/object-selection-20261023-gradient-diagnosis/audit-v1/` contains the executed script, request/record identities, all per-batch gradients, 48 controlled-step records and successful completion marker. `summary.json` aggregates them. `gradient-flow{,.titled}.pdf` and CSV, plus `training-probe-trace{,.titled}.pdf` and CSV, were exported through `analysis.figures.save_figure`. The script's scalar-conversion warning affected only diagnostic reporting; no graph dependency was truncated before backward.

## Findings

All parameter gradients exist and are finite. Maximum absolute discrepancy from the analytical straight-through formula was \(3.51\times10^{-9}\) at 6,000 updates and \(2.95\times10^{-10}\) at 30,000. This rules out a disconnected/missing gradient path in these probes; it does not make the surrogate an unbiased gradient of discrete decisions.

Values below are means across the eight paired training batches, not independent training-seed replications:

| Quantity | 6,000 updates | 30,000 updates |
| --- | ---: | ---: |
| Code-logit gradient L2 | 0.02718 | 0.000002895 |
| Upstream code gradient L2 | 0.1121 | 0.01538 |
| Producer-head gradient L2 | 0.6191 | 0.00004077 |
| Producer-CNN gradient L2 | 0.4181 | 0.00011697 |
| Consumer-CNN gradient L2 | 0.5430 | 0.3395 |
| Slots with softmax confidence above 99% | 64.23% | 94.04% |
| Slots with max probability rounded to exactly 1 in float32 | 47.43% | 82.49% |
| Mean of batch-median winning-logit margins | 15.00 | 178.06 |

The code-logit gradient is **9,388 times smaller** at the final checkpoint. Saturation is substantial, but not every slot has zero derivative; the upstream decoder signal also weakens, and its direction matters. Producer ReLUs become sparser without all gradients disappearing. Do not describe the entire model as having zero gradients or blame a detach bug.

At 30,000 updates, every producer-only step changes numerical weights (mean update L2 0.000714) but flips no codes on the sampled training or disjoint training-query records and changes neither hard-forward loss. Consumer-only steps reduce the sampled batch loss in all eight cases, mean change -0.001652. Updating both modules produces essentially the same improvement. This is evidence that late short-term optimisation primarily adjusts the consumer while the hard interface is effectively stuck on these probes, not proof that every possible later producer step is ineffective.

To assess direction as well as magnitude, nine one-symbol changes were evaluated per record with the consumer fixed. At 30,000 updates, 68.75% of records had at least one loss-reducing change, but the change ranked best by the local code gradient improved only 32.62%; mean per-batch rank correlation between predicted and actual loss changes was -0.134 (versus +0.517 at 6,000). These target-informed counterfactuals diagnose local surrogate quality; they are not a usable policy, a category-consistent encoding, or an achievable supervised accuracy claim. Finite symbol switches traverse nonlinear decoder behaviour and may use messages absent from training.

## Bounded follow-ups, not adopted training changes

After the initial audit, `scripts/probe_selection_gradient_steps.py` tested producer-only steps on the same fixed batches. Exact records and the executed script are retained under `step-probes-v1/`. The follow-up is exploratory and not an independent confirmatory comparison.

At 6,000 updates, a fresh-Adam producer step at LR 1e-3 flips 8.40% of sampled codes on average and increases mean batch loss by 0.06007 (and the separate training-query loss by 0.02095); only two of eight batches improve. LR 1e-4 flips 0.78%, with mean batch loss change -0.001003 and no query change. LR 1e-5 flips none. This makes an overly disruptive restarted step plausible, but does not establish that the optimiser restart caused the complete later deterioration.

At 30,000 updates, changing only the backward softmax temperature from 1 to 10 increases the diagnostic logit-gradient norm about 67-fold while preserving the exact same hard-forward loss before the step. Restored-Adam producer update L2 rises from 0.000714 to 0.01899. Nevertheless, neither temperature 5 nor 10 flips any codes or improves sampled hard loss in one step. Increasing gradient size alone is therefore not demonstrated to fix this checkpoint; multi-step effects remain untested.

## Interpretation and next steps

Backpropagation is implemented and active. The present hard-interface optimisation is ineffective late in this run: stronger logit saturation, weaker producer gradients, poor local guidance for finite symbol changes, and a stable ambiguous code partition coexist with an actively updating consumer. More unchanged training worsened held-out ID competence. This is stronger evidence than the raw count of six codes, which is not itself inadequate for the single-factor-negative task (four properly organised codes suffice mathematically).

Before another full run, test a prospectively labelled discrete-interface recipe that controls logit scale/temperature and producer step size, with matched task-only controls. Keep this diagnosis distinct from a validated repair: no new training condition has been adopted, no checkpoint has been replaced, and no later stage or final test was opened. A causal decomposition of restart effects, logit saturation, surrogate bias and decoder co-adaptation still requires controlled training comparisons.

## Follow-up: initial exploration and Slot Attention paper review

The user asked whether to encourage initial exploration, then requested reading Slot Attention and clarified that sampling is acceptable to consider. Reviewed Locatello et al., NeurIPS 2020, Section 2.1/Algorithm 1 and Section 4.1, supplementary ablations, and the official implementation:

- https://papers.nips.cc/paper/2020/file/8511df98c02ab60aea1b2356c013bc0f-Paper.pdf
- https://papers.nips.cc/paper_files/paper/2020/file/8511df98c02ab60aea1b2356c013bc0f-Supplemental.pdf
- https://github.com/google-research/google-research/blob/master/slot_attention/model.py

The method samples continuous initial slots from a shared learned Gaussian on each call, including inference in the official implementation. It then uses soft competitive attention, weighted means and recurrent refinement; its slot vectors are continuous, unlike our categorical message positions. It does not use a discrete straight-through estimator for this routing. The paper explicitly motivates learning-rate warmup by avoiding early attention saturation; supplementary ablations find its benefit mainly in object discovery, so this is not evidence that warmup will repair our selection task.

Proposed, untried next comparison: matched fresh-seed deterministic baseline, learning-rate warmup/decay control, and that same schedule with stochastic hard-message sampling. Monitor gradients, logit margins, candidate collisions and deterministic ID validation; retain task-only supervision and all failed seeds. This separates schedule effects from sampling effects. Gaussian slot initialisation is not evidence for a particular categorical estimator. The current dataset already supplies individual candidate images, so scene decomposition is not the demonstrated bottleneck. No new recipe was adopted or launched in this review; expected prevention of premature commitment remains a hypothesis with no observed effect. A prospective method/budget amendment must precede corrective training.

Technical distinction for any future implementation: dividing all noisy logits by a positive relaxation temperature does not change their hard argmax. Exploration requires actual stochastic choices and control of logit-to-noise scale, separately from the backward relaxation. Full codebook occupancy is not a task requirement.

## Follow-up: NEO and NLI discrete gradients

At the user's request, re-read NLI v1 Sections 3.2–3.4/4.3 and Appendices C/D (https://arxiv.org/html/2604.18907v1), NEO v1 Sections 3.2–3.4 (https://arxiv.org/html/2605.03413v1), and our existing `docs/references/{nli,neo}.md` audits. NLI explicitly uses soft Gumbel samples with straight-through disabled, gradually sharpens them, and retains soft representations for final searched execution. Its annealing ablation supports avoiding rapid hardening on its own task, not a verified repair here. NLI's table/appendix schedule discrepancy remains recorded in its reference audit.

NEO's paper uses VQ with commitment/codebook losses. The retained pinned-code audit additionally records unit-normalised vectors, stochastic categorical selection during training, nearest-code evaluation and an identity straight-through gradient through the normalised proposal. Arithmetic uses EMA centroid updates. Upstream pinned code URLs could not be fetched in this review; these implementation details rely on the existing source audit, not a newly verified release. In contrast to our categorical softmax surrogate, VQ's identity estimator avoids multiplying the task gradient by the categorical softmax Jacobian, but remains biased and can still collapse or suffer weak upstream gradients/normalisation effects.

Our current selection model uses neither published recipe. The symbolic package has a separately labelled `NormalisedVQControl` in `models/symbolic/neo/quantizer.py`, restricted to its original-objective control; it is not active in selection. The primary hard-channel symbolic adaptations also differ from published NLI/NEO. A normalised stochastic VQ selection control is now an additional untried idea, motivated by the diagnosed gradient attenuation. A soft NLI-style control would change the forward channel and must not count as evidence of hard finite-message competence. No model/configuration changed, no new training started, and no observed improvement exists from these literature comparisons.

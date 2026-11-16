# Cold4×16 failure diagnosis — 16 November 2026

The user asked for gradients, weight norms and evidence for a code mismatch during70–100k of the4×16 endpoint0.1 run. This is a frozen-checkpoint diagnosis of `runs/nli-4x16-gumbel-20261115-v4/training/`, not new training. Motivation: distinguish large updates, increasingly confident errors, programme collisions, drifting interpreter behaviour and Gumbel/noise-free execution mismatch. No mechanism was assumed in advance.

## Method and provenance

Results live in `runs/nli-cold-failure-20261116-v1/`. Four CPU threads were used; both occupied H100s and their existing source-bound queues were untouched. `scripts/diagnose_nli_cold_failure.py` checks source/checkpoint/corpus identities, reads all logged gradients, measures checkpoint norms/Adam moments, reproduces full native validation and runs frozen temperature/cross-checkpoint controls. `scripts/probe_nli_cold_symbols.py` probes individual symbols and a declared temperature grid. `scripts/probe_nli_cold_noise.py` separates producer/interpreter noise. `scripts/report_nli_cold_failure.py` exports figures through the standard two-PDF/CSV helper.

Native validation at70/80/90/100k uses all5,000 episodes/15,000 queries, first three I/O pairs as support. Model arguments contain no evaluator labels. Counterfactuals use a fixed460-episode/1,380-query development subset:20 episodes per23 primitive tasks, seed20261116, selected without reference to model outputs. All episodes and failures are retained. Labels enter only stratification/analysis. The23k best checkpoint provides an earlier reference; its fixed0.5 condition is colder than its native temperatures and must not be described as a warming intervention. All reported late-run swaps use identical0.5/0.5 temperatures. Native versus subset aggregates have different task weights and are labelled separately.

The original consumer forward is retained. Readout hooks reconstruct its raw recurrent state from actual logits and skip probabilities; exact tensor agreement with the returned clamped log probabilities is asserted. Correct-target floor fractions refer to raw state probabilities before `clamp_min(1e-9)`. No optimiser update or source-model change occurs. Native full exact counts match recorded validation at every checkpoint;100k predictions match the original saved prediction arrays exactly, with zero token differences.

## Native full validation and confidence

| Update | Exact correct /15,000 | Exact % | NLL/token | Correct values % | Correct-target probability ≤1e−9 % | Confidence on wrong output values % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|70k|18|0.1200|6.96071|34.2267|13.4100|87.0587|
|80k|1,747|11.6467|7.57782|37.6033|16.4210|93.1153|
|90k|1,577|10.5133|9.78213|36.5297|36.7837|94.2810|
|100k|0|0|11.86504|31.6477|48.0807|96.9376|

Mean programme maximum probability grows0.97172→0.99900 and programme entropy falls0.12754→0.00351bits/slot. Output entropy falls0.43375→0.10224bits/position. Raw interpreter readout spread also grows. Rising NLL therefore reflects increasingly confident wrong outputs, even when exact accuracy temporarily recovers on some tasks. The clamp suppresses the direct derivative through a target probability below its floor; this is an additional plausible optimisation concern, not proof that the entire loss gradient vanishes or that the measured validation floor rate equals the stochastic training floor rate.

## Gradients and weights

The runner records pre-clipping global gradient norms and producer norms every100 updates. Every sampled point in70–100k exceeds the global clipping threshold2. The following windows exclude their lower boundary and include their upper boundary; each contains100 logged updates, not every optimiser step.

| Window | Global median | Global p95 | Global max | Producer median | Median clipping multiplier |
| --- | ---: | ---: | ---: | ---: | ---: |
|(70k,80k]|1,456.57|15,365.57|65,381.07|504.51|0.001373|
|(80k,90k]|1,613.60|10,116.15|207,794.67|716.00|0.001239|
|(90k,100k]|1,400.07|10,872.72|35,569.61|610.84|0.001429|

The largest sampled spike is at86k: global207,794.67, producer207,682.98. Large unscaled gradients do not establish exploding parameter updates. At20–30k, gradients were already large (median848.99, all sampled updates clipped), so this is not a new clipping threshold crossing late in training.

| Checkpoint | Producer L2 norm | Interpreter L2 norm | Reconstructed last Adam-update L2 norm, whole pair |
| --- | ---: | ---: | ---: |
|70k|132.46885|79.27416|0.04018|
|80k|133.09139|79.80528|0.05290|
|90k|133.64138|80.31529|0.05010|
|100k|134.15145|80.88265|0.04460|

All weights are finite. Norm growth70→100k is1.27% producer/2.03% interpreter. Consecutive10k checkpoint displacements are approximately10–11 in producer parameter space and9.5–10.1 in interpreter space: stable norms do not mean unchanged directions/functions. Adam-update norms are reconstructed from saved bias-corrected moments, epsilon and LR; they describe the saved update, not every unrecorded update or the86k spike. There is no observed checkpoint weight-norm explosion.

## Code collisions and interpreter drift

At80k, R2 and R3 share modal argmax programme `[0,11,0,0]` for every validation support episode; R4/R5 similarly share `[11,11,0,0]`. These are summaries of soft vectors, not assertions that every probability is identical. The behavioural confusion is real:525/639 R3 query outputs exactly implement R2, and468/669 R5 outputs implement R4. Nearly all exact successes at80/90k are even rotations R2/R4/R6/R8. Incidental recovery of these tasks explains much of the aggregate accuracy fluctuation.

The fixed-code probe holds256 inputs and one-hot `[symbol,0,0,0]` programmes constant. Symbol11's rotate-by2 exact agreement is0%,85.15625%,79.296875%,0% at70/80/90/100k; individual-value agreement is43.6719%,99.1602%,98.7891%,64.5703%. Native and fixed0.5 interpreter temperatures give the same argmax outputs in this single-active-instruction probe. This isolates a change in the interpreter's weights/function rather than a producer-code change. Symbol4 also changes: at fixed0.5, individual-value agreement with increment2 falls84.4336%→41.1133%, while agreement with increment3 rises14.9219%→52.6367%. These are approximate, input-dependent behaviours, not exact discovered operators.

Swapping networks at fixed0.5/0.5 on the same1,380 queries:

| Producer | Interpreter70k | Interpreter80k | Interpreter90k | Interpreter100k |
| --- | ---: | ---: | ---: | ---: |
|70k|0%|6.81%|6.52%|0%|
|80k|0%|11.30%|9.86%|0%|
|90k|0%|11.45%|10.00%|0%|
|100k|0%|11.38%|9.86%|0%|

An older producer does not rescue the100k interpreter; the100k producer still produces useful inputs for the80/90k interpreter. That supports interpreter degradation as part of the late collapse, rather than only an incompatible relabelling of otherwise intact symbols. Programme argmax patterns also change on47.0%,26.44%,12.98% of episodes across70→80→90→100k, measured at common0.5 temperature. Both parts evolve.

Twenty100k temperature combinations (producer0.1/0.3/0.5/1/native23k temperature2.92007; interpreter0.1/0.3/0.5/native23k temperature1.00416) all give0 exact successes on the fixed subset. NLL ranges down to5.09745 from11.96091 at native0.1/0.1. Re-softening improves confidence calibration but does not restore whole-list competence for this checkpoint. This is a finite exploratory grid, not a proof about every temperature.

Identity copying is accounted for separately:2,019/3,897/3,993/3,963 outputs at70/80/90/100k exactly copy the input. At100k only two other outputs match any of the23 known non-identity primitives;11,035/15,000 match neither identity nor a known primitive. Do not describe every failed output as an intact but wrong primitive.

## Persistent training–validation noise mismatch: a normalisation constraint

The actual channel computes

\[
z_{\mathrm{train}}=\operatorname{softmax}((s+g)/\tau),\qquad
z_{\mathrm{val}}=\operatorname{softmax}(s/\tau),
\]

where per-slot scores\(s\) have zero mean and variance at most1 from non-affine LayerNorm, and\(g\) has independent unit-scale standard Gumbel entries. Reducing\(\tau\) sharpens each noisy sample; it does not reduce its argmax randomness. Conditional on scores, training argmax probabilities are\(\operatorname{softmax}(s)\), independent of\(\tau>0\).

At100k on the balanced subset, deterministic programme confidence averages99.9005%, but the measured scores imply22.1937% expected slot-argmax disagreement and63.2704% expected whole-programme disagreement with the deterministic mode. Three direct Gumbel-noise replicates give21.9746% slot and64.0580% programme disagreement, consistent with that expectation. Across70/80/90/100k, expected whole-programme disagreement is72.96%/65.86%/64.66%/63.27%.

There is a structural upper bound. For\(V\) zero-mean unit-variance scores,\(s_{\max}\le\sqrt{V-1}\), and Jensen's inequality gives

\[
p_{\max}\le\frac{1}{1+(V-1)\exp[-V/\sqrt{V-1}]}.
\]

At\(V=16\), the most likely noisy symbol has probability at most0.805829. Independent slot noise means a four-slot sampled programme can match the full deterministic modal sequence with probability at most0.421669: at least57.8331% mismatch, irrespective of relaxation temperature. The observed63.27% is already near this lower bound. A200,000-draw extremal-score check (seed20261116) obtains0.805785 modal frequency; identical Gumbel samples have identical argmax at temperatures1 and0.1. LayerNorm epsilon can only reduce the available variance. These are bounds on symbol identity, **not on semantic correctness**: different symbols/programmes could execute equivalently or redundantly.

The bound is much looser for512 symbols (maximum noisy-slot probability approximately0.999999926), so reducing vocabulary under fixed normalisation changes both capacity and unavoidable channel noise. It also differs across the running product2,048 sweep; keeping slots×vocabulary constant does not match sampling reliability. No new sweep outcome or universal impossibility claim follows. Crucially, never describe Gumbel temperature annealing alone as annealing away the sampling noise.

At100k, a2×2 noise probe (three seeds20261116/17/18, same validation support/query layout) gives mean NLL11.961 with no noise,13.580 with producer noise,13.320 with interpreter noise and14.500 with both. Exact accuracy is0% without noise and effectively0% with noise (at most one occasional correct query per1,380). This shows a large execution-distribution mismatch and worse noisy performance, but deterministic execution also fails. The mismatch alone is not a complete explanation of the learned failure.

## Verification, retained failures and next tests

`verification.json` independently reads predictions against original targets for all four full native validations and71 intervention arrays; checks12 noise conditions, all checkpoint hashes and frozen model hashes; and records the analytic-bound simulation. All100k original prediction tokens match. The initial noise probe incorrectly expected a `SymbolicConfig.dropout` field and stopped before evaluation. Its script/error/log are retained under `noise/`; `noise-v2/` checks actual Dropout/MultiheadAttention modules and passes. Initial follow-up/figure versions remain retained; final figures are in `figures-v2/`. PDFs/CSV use the standard figure helper. Ruff/whitespace checks pass. Existing415 integrated tests are unchanged; no shared training/model kernel was edited, and inference/readback checks directly validate these diagnostics.

The evidence supports a combination of programme collisions, drifting/degraded interpreter behaviour and increasingly sharp wrong predictions. Persistent Gumbel mismatch is established mathematically and empirically; its causal contribution to training failure remains a hypothesis requiring a training ablation. A clean next test would change only producer Gumbel amplitude (\(s+\beta(t)g\)), retaining the declared temperature schedule, corpus, seed and budget. Separate producer/interpreter noise changes rather than conflating them; post-normalisation logit scaling is another untried control and changes effective temperatures as well. These are proposals only: no new training, noise recipe or live-run intervention was launched.


## Follow-up — noise validation across all saved checkpoints

At the user's request, expanded the matched noise factorial from100k to all ten10k recovery checkpoints plus the23k peak-validation checkpoint. `scripts/probe_nli_cold_noise.py` now accepts explicit unique `--steps`, defaults to100k, names every NPZ with its checkpoint, records request/source/checkpoint/corpus identities and writes progress after each completed checkpoint. `scripts/plot_nli_noise_checkpoints.py` plots accuracy, NLL and aligned original temperatures, with CSV and titled/untitled PDFs. No training/model source changed.

The new immutable output is `runs/nli-cold-failure-20261116-v1/noise-all-checkpoints/`. Same460 episodes/1,380 queries, same three noise seeds20261116/17/18, four producer/interpreter-noise conditions, original native temperatures at each checkpoint:132 complete evaluations. There is no best-of-samples choice, voting or programme search. Repeated deterministic evaluations have identical outputs; error bars describe variation across noise draws, not cross-training-seed uncertainty.

| Checkpoint | No noise exact % | Producer noise % | Interpreter noise % | Both noises % | No-noise NLL | Both-noise NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|10k|1.0145|0.2415|0.0000|0.0000|2.9887|3.5896|
|20k|11.3043|5.8937|0.0000|0.0000|1.3294|2.5398|
|23k|39.3478|26.7150|2.1739|0.9903|1.0671|2.1397|
|30k|29.4928|24.1546|8.2126|3.5507|1.0418|2.2354|
|40k|31.5217|24.2995|6.6425|3.2850|1.1081|2.7935|
|50k|23.6957|15.3382|0.5556|0.1691|1.3561|4.1716|
|60k|0.7971|0.2174|0.0966|0.0242|4.6696|7.8425|
|70k|0.0000|0.0000|0.0000|0.0000|7.0935|9.4919|
|80k|11.4493|4.1304|10.6763|3.5507|7.5141|10.6595|
|90k|9.7101|3.9372|8.8164|3.4783|9.7333|12.7787|
|100k|0.0000|0.0242|0.0000|0.0242|11.9609|14.5004|

Noise in both modules increases NLL at every tested checkpoint. At23k, exact accuracy falls39.35%→0.99%; interpreter-only noise drops it to2.17%, while producer-only retains26.71%. At80/90k the relative sensitivity changes: interpreter-only accuracy stays10.68%/8.82%, close to deterministic11.45%/9.71%, whereas producer-only falls4.13%/3.94%. Both-noise accuracy still collapses around60–70k, partially recovers at80–90k, and is effectively zero at100k. Thus the late failure is not removed by matching validation channel noise to training. The23k subset deterministic score differs from the full-corpus38.88% because this fixed balanced subset has different task/input weights; do not silently mix those denominators.

Independent verification checks the full132-condition Cartesian product, every saved prediction against the original query targets, token accuracy/NLL, programme normalisation, invariant subset identity, unchanged checkpoint/model hashes and identical producer samples when only interpreter noise changes. All12 repeated100k conditions reproduce the earlier `noise-v2/` prediction/NLL/programme/index arrays bitwise. Evidence: `verification.json`. Ruff and whitespace checks pass; the final plot was visually inspected. Final plot: `checkpoint-noise-comparison.titled.pdf` (plus untitled PDF and CSV). All work ran on four CPU threads; no GPU queue, optimiser update or training recipe changed. Remaining causal experiment proposals are unchanged and unlaunched.


## Formalism and live sweep status — 16 November 2026

The user supplied a formalism image and explicitly requested these names in future replies: specification \(S\), generator \(G_\phi\), programme \(z=(z_1,\ldots,z_L)\) over vocabulary \(\mathcal A\) with size \(V\), interpreter \(D_\theta\) receiving query \(x\), and predictor \(M(S,x)=D_\theta(x,G_\phi(S))\). Programme symbols in the figure are discrete; for these soft-channel experiments explicitly distinguish the relaxed distribution over symbols when needed. This is a communication convention, not a request to rename source/state-dict keys or alter model semantics.

The user's hypothesis is that the interpreter deteriorates faster than the generator. The80k→100k fixed-temperature swap supports a narrower functional claim: holding \(D_{\theta_{80k}}\) fixed, replacing \(G_{\phi_{80k}}\) by \(G_{\phi_{100k}}\) changes exact accuracy11.30%→11.38%; holding \(G_{\phi_{80k}}\) fixed, replacing \(D_{\theta_{80k}}\) by \(D_{\theta_{100k}}\) changes11.30%→0%. Thus interpreter deterioration dominates this particular comparison. It does not establish a universal rate across tasks/checkpoints, nor an intact generator: code collisions already exist. Evidence is the previously verified same1,380-query,0.5/0.5 swap matrix; no new model evaluation was needed.

Live process/GPU inspection finds supervisor509521 and both original workers alive. At the status observation the32×64 run is about43.7k/100k and64×32 about22.3k/100k. Latest complete validations are43k and22k: both0/15,000 exact, token accuracies0.983%/0.998%, NLL4.60668/4.60624. These values are near uniform100-value prediction; no useful task performance is established. Both share one all-zero argmax programme pattern, but transmitted programmes remain soft, with mean maximum slot probabilities0.3052/0.1080, so do not describe them as executed hard all-skip programmes.16×128 and8×256 remain queued, in that order behind32×64. Recent training speeds are0.329s/update and0.643s/update respectively, suggesting about5.1h and13.9h of training remaining for the active runs, plus validation/assessment. No jobs were stopped, restarted or changed. Snapshot: runs/nli-product2048-20261116-v1/status-observations/status-20261116T213853Z.json, captured 2026-11-16T21:38:53.377218+00:00. Existing user-added `docs/formalism.png` was left untouched and unstaged.

# 2 December 2026 — interpreter sharpness, argmax and consistency

## Motivation and prospective diagnostic

The user asked whether high interpreter evaluation temperature makes consistency difficult to measure, whether argmax should replace soft execution, and how sharp the output value distributions are. The previous consistency metric already compares final argmax lists and hard programmes; intermediate states remain soft. A tiny near-tie can change the modal value, and exact20-position agreement amplifies isolated changes. Conversely, confident changes would be evidence against a pure near-tie explanation. Hardening intermediate states changes execution, not merely measurement.

New read-only CPU diagnostic evaluates the seven completed soft-Gumbel categorical controlled-list runs at70/80/90/100k (additional updates for continuations). It reuses the previous group's EXACT fixed input/code bank and source-bound checkpoint inventory. No incomplete or failed control is reclassified as a completed soft-Gumbel run. Compare (1) soft states at fixed D temperature1, (2) soft states at fixed0.5 and (3) one-hot argmax state projection AFTER every complete transition/skip mixing. Hard programmes and inputs are identical across these conditions and checkpoints. No sampling or query-target labels enter measurements. Two CPU subprocesses/four threads each import each run's verified frozen source; GPUs are unused.

Measure per-position winning probability, top-two probability margin, entropy, whole-list and position agreement, adjacent Jensen–Shannon divergence in bits, and confidence at BOTH ends of changed positions. Save full per-position summary arrays and predictions. Report sharpness on the512 native programmes generated at each checkpoint separately from the shared-bank population used for temporal consistency. Native programme populations change with G and are descriptive; the consistency bank stays fixed. Soft-execution readout hooks reconstruct post-skip states and assert their final log probabilities EXACTLY match the unmodified forward pass on every batch. Intermediate summaries include non-skip transitions among the first three slots, on the shared bank (different denominator from native final-state summaries).

## Findings

For fresh4x512 with G8→.1/D2→.5, at fixed evaluation D temperature1:

| Checkpoint | Mean final winning probability, native programmes | Positions with winning probability≥.9 | Near-tie positions: top-two gap<.1 |
| --- | ---: | ---: | ---: |
|70k|99.98%|99.98%|0.00%|
|80k|92.68%|78.50%|1.77%|
|90k|85.58%|71.28%|15.95%|
|100k|83.27%|66.49%|16.43%|

The100k median winning probability is99.98%, but the lower-confidence subset materially lowers the mean. Mean entropy rises from0.0025 to0.4650 bits, versus log2(101)≈6.658 bits for uniform value probabilities. These states are not broadly uniform. Non-skip intermediate-state mean winning probability on the shared bank falls98.69%→82.71%. Warm-G fresh512 instead rises91.78%→96.72% native final confidence. Thus temperature1 does not force diffuse outputs; learned weights matter.

Whole-list late agreement (mean70→80,80→90,90→100), with the identical shared code bank within each group:

| Run | Soft states T1 | Soft states T.5 | Hard states |
| --- | ---: | ---: | ---: |
| Fresh512 G→.5 |50.75%|50.81%|50.76%|
| Fresh512 G→.1 |37.07%|37.18%|39.09%|
| Continuation G only |69.88%|69.88%|56.41%|
| Continuation D only |58.85%|58.85%|58.81%|
| Continuation both |36.71%|36.71%|36.30%|
| Fresh16 both→.5 |28.89%|22.97%|15.35%|
| Fresh16 both→.1 |14.23%|14.37%|14.70%|

Lowering evaluation temperature sharpens final probabilities in the100k cold512 native sample (mean83.27%→86.52%) but barely changes whole-list temporal agreement. Hard-state execution is not a general remedy and makes some models less consistent. It can implement a different function: hard versus soft-T1 predictions agree on only69.74% of shared-bank lists for cold512 at100k. The imposed one-hot confidence in hard-state outputs is NOT evidence of learned certainty.

For cold512,33.72% of all late changed positions have winning probability≥.9 at BOTH checkpoints at T1; for the first70→80 collapse this is67.61%. These are confident switches to a different value, not tiny near-tie flips. Other changes can involve ambiguity. Average per-position agreement is80.34% while whole-list agreement is37.07%; report both rather than suggesting most positions change whenever a list differs. Mean adjacent distribution JS is0.1368 bits. No single summary proves the cause of the weight drift.

Final argmax is already the right discrete observable for the user's same-output definition. Add positional agreement and distribution/margin diagnostics to distinguish large semantic changes from near ties. At FIXED logits, positive temperature scaling preserves argmax; inside this recurrent interpreter, temperature changes earlier soft states and can therefore change later logits. Hardening all intermediate states is a separately labelled execution ablation. Under hard programmes/hard states the scalar positive temperature before each projection is theoretically irrelevant except numerical ties; this diagnostic need not equate hard execution with retraining at low temperature.

## Verification, artifacts and limitations

`scripts/analyse_nli_output_sharpness.py` completed7×4×3 evaluations. All28 T1 checkpoint predictions exactly reproduce the previous retrospective; all soft trace endpoints exactly reproduce frozen-source forwards; source/request/checkpoint/bank hashes and unchanged interpreter weights are checked. An independent128-query100k cold512 check matches the existing `hardening.execute(..., hard_states=True)` implementation. Readout-hook loop capture was explicitly bound after execution to satisfy Ruff; the preserved executed script differs only in that binding, which does not change these synchronously completed hooks. No training source/default was changed and no GPU work was launched. The pre-existing reuse run completed on its own during this period; this analysis did not stop it or change its budget.

`scripts/report_nli_output_sharpness.py` verifies raw arrays and produces aggregate JSON/CSV. Ruff and git diff checks pass; these analysis checks are not a new integrated-test claim. Frozen source, request, worker logs, probabilities' per-position summaries, predictions, report and artifact hashes live under `runs/nli-output-sharpness-20261202-v1/`. No held-out accuracy is claimed: these are the same512 training probe specifications/seed20261202, all training seed0, and fixed-bank sensitivities from the preceding retrospective still apply. Native confidence and shared-bank consistency have different programme distributions and must remain labelled separately.

Reproduce report:

```bash
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/report_nli_output_sharpness.py --root runs/nli-output-sharpness-20261202-v1
```

Remaining/unlaunched: matched replicated training-temperature holds and frozen-G/D interventions from the previous log. No causal claim or new training launch follows from these diagnostics.

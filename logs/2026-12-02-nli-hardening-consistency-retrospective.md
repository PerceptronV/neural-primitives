# 2 December 2026 — hardening and late code-meaning consistency

## Question and scope

The user asked whether the late deterioration in same-code output consistency correlates with aggressive programme hardening across our training runs. Expected mechanism: a colder generator may make changing codes harder, while the interpreter continues to move. This is a hypothesis; the retrospective measures behavioural drift, not an optimisation barrier or individual-symbol semantics.

Inventoried all relevant controlled-list categorical NLI runs: eight completed100k trajectories (including three100k additional-update continuations), one active reuse-penalty trajectory captured through80k, and three stopped prefixes. Initial latent-workspace10k/20k runs lack this architecture and late window;20-update preflights, exported/compressed checkpoints and gradient-search outputs are not independent training runs. Other task families are not comparable. Exact included paths/configurations/statuses/checkpoints and exclusions are frozen in `runs/nli-hardening-consistency-retrospective-20261202-v1/plan.json`. Stale status files on32x64/64x32 do not mean those stopped workers are alive. No4x256 training run was found.

## Measurement

For a fixed bank B, consistency is

\[
C_{ij}(B)=\frac{1}{|B|}\sum_{(x,z)\in B}\mathbf1[\arg\max D_{\theta_i}(x,z)=\arg\max D_{\theta_j}(x,z)].
\]

Equality requires the entire20-value output list. The exact same hard programme z and query x are used at both checkpoints. States remain soft; interpreter temperature is fixed1 for every evaluation, without noise. This removes direct evaluation-temperature changes but does not undo the training schedule's effect on weights. Query correctness never enters this metric: matching wrong outputs count as agreement. Task accuracy is plotted separately and is a512-training-probe diagnostic at D temperature1, not the original full validation metric.

Probe evidence is the existing seed20261202 set of512 training specifications (three supports plus one query). Within each matched group, pool all distinct (input, hard programme) pairs from every captured0/10k/... checkpoint and every group member; keep this bank fixed across every interpreter. Group bank sizes are4085 fresh512,4646 fresh16,819 continuations,1024 each failed/stopped control. All-skip programmes are retained (512,512,29 respectively in the first three groups); separately report non-skip results. Programmes can be unfamiliar to another member's interpreter, so shared-bank results describe library-wide preservation under that bank, not just native-generator traffic.

Late means the mean of adjacent70→80,80→90,90→100k agreements. Middle means40→50 and50→60k. Continuation axes count additional updates;0 is the inherited100k parent, not random initialisation. Partial runs have explicit available interval counts and are not treated as complete late results. Secondary banks fix each model's own512 G60k codes, and, after observing sensitivity to that choice, a shared union of the paired models' G60k codes. This additional sensitivity is declared post hoc, with no model re-evaluation or target-based selection.

## Observed results

| Run / training endpoints | Middle consistency | Late consistency | Late minus middle | Own-G60k late consistency |
| --- | ---: | ---: | ---: | ---: |
| Fresh4x512 G8→.5, D2→.5 |16.90%|50.75%|+33.84pp|55.08%|
| Fresh4x512 G8→.1, D2→.5 |56.76%|37.07%|−19.69pp|76.30%|
| Continuation G.5→.1, D fixed.5 |73.02%|69.88%|−3.13pp|71.22%|
| Continuation G fixed.5, D.5→.1 |58.61%|58.85%|+0.24pp|70.70%|
| Continuation G.5→.1, D.5→.1 |61.60%|36.71%|−24.89pp|48.24%|
| Fresh4x16 G8→.5, D2→.5 |24.87%|28.89%|+4.02pp|70.12%|
| Fresh4x16 G8→.1, D2→.1 |19.35%|14.23%|−5.12pp|12.83%|
| Hard STE fixed1, failed |0%|0%|0pp|0%|

The active stronger-reuse run has only70→80k in the frozen late window:74.17% shared-bank /94.53% own60 agreement, compared with33.19% /89.45% for the original cold-G run at that same interval. It cannot establish100k stability. The stopped8x16/32x64/64x32 trajectories end before70k; no late estimate exists. Their available shared-bank consistency is50%, entirely explained by half the bank being stable all-skip cases, despite0% task accuracy. Hard-STE agreement is0% even though its generator uses one symbol late: fixed codes do not guarantee fixed interpreter outputs.

### Matched comparisons and uncertainty

Fresh4x512 configs differ scientifically only in generator endpoint. The shared-bank late difference (cold minus warm) is−13.68pp; paired512-episode cluster bootstrap95% interval[−15.20,−12.13]pp. Both continuations with D.5→.1 share parent/optimiser and D schedule: cooling G additionally gives−22.14pp[−25.86,−18.57]. With G.5→.1 held fixed, additionally cooling D gives−33.17pp[−36.54,−29.84]. The4x16 cold difference is−14.66pp[−16.20,−13.16], but both temperatures changed.

These3000-resample intervals (seed20261202) describe probe sampling conditional on these trained models, not uncertainty across training seeds. Do not count checkpoint pairs as independent runs. All runs are seed0 and continuations share a parent; there is no extra100k fixed.5/.5 continuation control. We therefore do not report a pooled causal coefficient or p-value.

### Material bank sensitivity

The absolute fresh512 late ranking reverses on each model's own G60k bank: cold76.30% vs warm55.08%. Even using the SAME union of those two G60k banks (1024 pairs), cold57.29% vs warm52.80%. Thus “aggressive hardening always gives worse late consistency” is not supported robustly. It depends on whether early/foreign codes are included and on learned phase. Cumulative60→100 preservation also favours the cold fresh model on the all-checkpoint bank (26.41% vs21.96%).

The deterioration over time remains: on the shared60 bank the cold fresh model goes71.19% middle→57.29% late, whereas warm goes14.79%→52.80%. The strongest continuation comparison is robust: on its581-pair shared60 bank, both-cold goes67.30%→42.97%, while D-only goes67.56%→67.41%. On each model's own60 bank it is48.24% vs70.70% late. Excluding all-skip codes also retains the shared-bank direction (both-cold34.39%, D-only57.34%, G-only68.78%).

Generator confidence supports timing but is not a sufficient explanation. In fresh512 the colder generator is already mean-max-probability.999 at70k, versus.852 for warm; warm reaches.998 at100k without the same consistency downturn. Both G-only and G+D continuations are approximately one-hot throughout60–100k, but G-only is much more stable. Training-temperature interactions and learned interpreter state matter; confidence alone does not predict drift.

## Interpretation and next tests

Evidence supports an association between aggressive annealing and late deterioration, especially when both G_phi and D_theta are cooled. It does not support a universal monotone relationship between programme hardness and absolute consistency, establish that code changes cause the failure, or show generator hardening alone is sufficient. The continuation contrast is strongest because the parent and interpreter schedule are matched and the conclusion survives code-bank changes. Smaller4x16 corroborates a combined-hardening failure but cannot isolate G.

A causal follow-up, NOT launched: resume one common competent checkpoint with full optimiser/RNG state; compare holding versus lowering generator temperature under each interpreter schedule, including the missing hold/hold continuation, with replicated seeds and a prospectively frozen code/input bank. Add G-frozen and D-frozen branches to distinguish code reassignment from interpreter drift. Keep consistency and correctness separate, and compare temperature hold/rescue before and after the observed downturn. No training intervention was made in this retrospective.

## Execution, verification and artifacts

New `scripts/analyse_nli_hardening_consistency.py` orchestrates CPU-only subprocesses (two workers, four threads each), each importing its run's frozen source. It verifies request/source/data/evidence/checkpoint hashes, fresh initial hashes, continuation parent hashes, update indices and no interpreter mutation. All12 runs completed both encoding and evaluation. Fresh/checkpoint configurations and source modules remain unchanged. GPU0 stayed free; active PID227459 remained on GPU1, observed at84k during reporting, and its retrospective cutoff remains80k.

`scripts/report_nli_hardening_consistency.py` verifies saved outputs/banks, computes full symmetric matrices with100% diagonals, adjacent metrics, matched contrasts and sensitivity banks. All100 overlapping G-by-D prediction arrays for the original cold512 match the previous independently executed grid exactly. Ruff and git diff checks pass; no integrated-suite claim or new training competence claim. Initial lint found missing explicit subprocess check=False/import formatting/loop closure capture; these were corrected, with no numerical changes. The preserved executed evaluator source differs from final source only by explicit check=False (the previous implicit default).

The artifact directory contains source snapshots/hashes, per-run logs and encodings/outputs, complete plan and source identities, group code banks, summary.json, consistency-matrices.npz, and figure CSVs. Both figures use analysis.figures.save_figure with titled/untitled PDFs. The main PNG was visually inspected. The reporting script is reproducible with:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 PYTHONPATH=.:src .venv/bin/python scripts/report_nli_hardening_consistency.py --root runs/nli-hardening-consistency-retrospective-20261202-v1
```

PDFs:

`/lambda/nfs/vincent-in-georgia/language-regularisation/runs/nli-hardening-consistency-retrospective-20261202-v1/hardening-consistency.titled.pdf`

`/lambda/nfs/vincent-in-georgia/language-regularisation/runs/nli-hardening-consistency-retrospective-20261202-v1/own60-consistency.titled.pdf`

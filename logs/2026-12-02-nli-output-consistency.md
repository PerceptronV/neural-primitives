# 2 December 2026 — correction: code compatibility means output consistency

The user objected to task accuracy as the compatibility measure and requested same-code/same-output consistency. The preceding100-cell grid measured task correctness under checkpoint swaps, which remains useful but is distinct from preserving code meanings. Its counts/results remain retained; the plotting script's future title now explicitly says task accuracy. No historical measurement is rewritten or relabelled as consistency.

New `scripts/plot_nli_checkpoint_consistency.py` derives two exact full-output agreement matrices from the complete saved predictions, without neural execution, GPU use, target labels or changes to the running penalty experiment. Both use the original4x512 checkpoints0,10k,..90k, hard programmes, soft interpreter states, fixed interpreter temperature1 and no noise. The original prediction/evidence hashes are verified before use.

## Primary fixed-bank interpreter consistency

Define a single bank B of distinct (query input x, hard programme z) pairs, pooled from all ten generator checkpoints on the original512 training-probe specifications. Deduplicate exact input/programme pairs, verify their output predictions are identical under every interpreter, and weight each distinct pair once. This produces2121 pairs, including512 all-skip cases and1609 non-skip cases. All-skip cases remain in the primary score; the non-skip-only diagnostic is retained separately in NPZ without silently changing the denominator. No task correctness is used to select or weight the bank.

For each pair of interpreter checkpoints i,j, report the fraction of B on which D_theta_i(x,z) and D_theta_j(x,z) produce exactly the same complete20-value output list. Both axes are interpreters, every cell has the same input/code distribution, the matrix is symmetric and every diagonal is100%. Agreeing wrong outputs count as agreement. The80k/90k score is52.1452%;60k/70k is85.38% rounded. These are finite code-meaning preservation measurements, not claims of correct task execution or a causal optimisation barrier.

## Generator-conditioned consistency preserving the old axes

For row i, fix the512 programmes z_i=G_phi_i(S). Compare D_theta_j(x,z_i) with that row's reference D_theta_i(x,z_i), without looking at targets. Rows remain generator checkpoints (and identify the corresponding reference interpreter); columns are comparison interpreters. Each row has a different code distribution, so this matrix need not be symmetric. Its diagonals are100%. Row80k/column90k agreement is69.7266%; row90k/column80k is70.1172%. The difference from the symmetric fixed-bank52.1452% is expected: the bank and weighting differ. Row10k consists entirely of the stable all-skip code and has100% consistency across interpreters despite0% task accuracy; do not conflate consistency with competence.

## Artifacts and verification

`runs/nli-checkpoint-consistency-20261202-v1/` contains interpreter-self-consistency and generator-conditioned-consistency PDFs (titled/untitled), full100-cell CSVs for both, PNG previews, consistency.npz containing all per-pair agreement masks and the exact fixed bank, summary.json, executed source and artifact checksums. Both figures use analysis.figures.save_figure; the primary preview was visually inspected. Assertions verify original source prediction/evidence hashes, all diagonal identities, full matrix symmetry, duplicate-pair output equality and bank alignment. The computation never accesses query labels for scoring. Ruff/git diff --check pass; no new training or integrated-suite claim. Original accuracy artifacts and all failed task examples remain retained.

Command:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src .venv/bin/python scripts/plot_nli_checkpoint_consistency.py --grid runs/nli-checkpoint-grid-20261202-v1 --output NEW_OUTPUT_DIRECTORY
```

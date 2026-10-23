# Results

No scientific acquisition comparison has run. The evidence below concerns implementation and finite simulation feasibility.

| Gate | Evidence | Status |
| --- | --- | --- |
| G0 invariants and data | 151 tests passed in 9.60 seconds; deliberate-break guards, exact data/evaluator audits, final Ruff checks and isolated wheel verification. | Passed implementation verification |
| G1 symbolic competence/code use | Short diagnostic runs across NLI/NEO, hard/continuous and joint/reset/acquisition. | Not established; smoke accuracy is not competence |
| G1 physical expert, each shape/size | Historical confirmation: 80/80 separated and 112/112 clutter. Current Linux recheck: 80/80 separated and 111/112 clutter; size-2 cube cell 6/7 (85.7%). | Current clutter per-cell gate failed; Stage 1 on hold |
| G1 manipulation student | Planned collection, one-update full ACT, four control routes and one exact meta-update executed; learned-policy diagnostic lift 0/1. | Not established |
| Acquisition comparison | No five-generator, ten-consumer confirmatory campaign. | Not run |
| Full-budget resource feasibility | Width-128, 128-update diagnostic resource preflight crossed 4 GiB host-memory cap; smaller width-16 diagnostic completed. | Full campaign not resource-validated |

The planned physical diagnostic retained 3/4 successful training attempts and 2/2 validation attempts, including its failed trajectory in the ledger. The real-data control checks used 400 inner-fit frames, 200 outer-query frames and 400 validation frames. Learned-exemplar, direct-exemplar, privileged-oracle and frozen-VQ controls each completed one policy update. The VQ representation used one fit-image update. The exact ACT meta-check used two fresh learners, one inner step and one outer update plus development selection. These small budgets test procedures; their scores cannot support the acquisition hypothesis.

All 6,000 released DeepCoder programs and 18,000 I/O pairs were replay-verified. Fresh full-budget DeepCoder generation remains unrun; source search cost can be substantial. Details and repaired defects are in [verification scope](docs/verification.md) and the [completion review](docs/audits/2026-10-22-completion-review.md). Dated logs preserve failed and abandoned attempts.

Future scientific results must report seeds, nested uncertainty, total resources including source/pretraining/selection cost, failures, deviations and links to complete cluster artefacts. No successful test suite constitutes evidence for the acquisition hypothesis.

## 23 October 2026: hardware verified; Stage 1 paused on expert failure

The cluster installation passed all 151 tests (24.31 seconds), actual MuJoCo EGL rendering and a full-default ACT CUDA optimiser update on each of two H100s. Graphics uses Mesa llvmpipe software rendering. Batch-one execution does not establish full higher-order budget feasibility.

At the previously logged seeds, the frozen separated expert succeeded 80/80. The clutter check succeeded 111/112; the 55 mm cube cell achieved 6/7, below the 90% per-cell threshold. Scene seed 922200 failed before motion with `No precise reachable downward grasp`. The historical 112/112 outcome was not reproduced; its cause is unresolved. No failed case was removed. Descriptive 95% Wilson intervals are 95.4–100% for separated aggregate, 95.1–99.8% for clutter aggregate and 48.7–97.4% for the failed cube cell; these are finite diagnostic checks, not scientific acquisition evidence.

Policy training and stages 2–4 have not started. The user-requested pause is in effect pending review of the failure. Complete outcomes and next steps are in [the dated log](logs/2026-10-23-hardware-and-cube-stages.md); machine-readable records are in cluster `runs/cube-20261023/stage-status.json`, with complete frozen-source trial ledgers in its sibling expert directories.

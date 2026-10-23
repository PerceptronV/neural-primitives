# Results

No scientific acquisition comparison has run. The evidence below concerns implementation and finite simulation feasibility.

| Gate | Evidence | Status |
| --- | --- | --- |
| G0 invariants and data | 151 tests passed in 9.60 seconds; deliberate-break guards, exact data/evaluator audits, final Ruff checks and isolated wheel verification. | Passed implementation verification |
| G1 symbolic competence/code use | Short diagnostic runs across NLI/NEO, hard/continuous and joint/reset/acquisition. | Not established; smoke accuracy is not competence |
| G1 physical expert, each shape/size | Independent frozen expert: 80/80 separated attempts, five per cell; 112/112 clutter attempts, every cell at counts 2 through 8. | Finite confirmation protocol passed; sensitivity and real-robot validity unestablished |
| G1 manipulation student | Planned collection, one-update full ACT, four control routes and one exact meta-update executed; learned-policy diagnostic lift 0/1. | Not established |
| Acquisition comparison | No five-generator, ten-consumer confirmatory campaign. | Not run |
| Full-budget resource feasibility | Width-128, 128-update diagnostic resource preflight crossed 4 GiB host-memory cap; smaller width-16 diagnostic completed. | Full campaign not resource-validated |

The planned physical diagnostic retained 3/4 successful training attempts and 2/2 validation attempts, including its failed trajectory in the ledger. The real-data control checks used 400 inner-fit frames, 200 outer-query frames and 400 validation frames. Learned-exemplar, direct-exemplar, privileged-oracle and frozen-VQ controls each completed one policy update. The VQ representation used one fit-image update. The exact ACT meta-check used two fresh learners, one inner step and one outer update plus development selection. These small budgets test procedures; their scores cannot support the acquisition hypothesis.

All 6,000 released DeepCoder programs and 18,000 I/O pairs were replay-verified. Fresh full-budget DeepCoder generation remains unrun; source search cost can be substantial. Details and repaired defects are in [verification scope](docs/verification.md) and the [completion review](docs/audits/2026-10-22-completion-review.md). Dated logs preserve failed and abandoned attempts.

Future scientific results must report seeds, nested uncertainty, total resources including source/pretraining/selection cost, failures, deviations and links to complete cluster artefacts. No successful test suite constitutes evidence for the acquisition hypothesis.

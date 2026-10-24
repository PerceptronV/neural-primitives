# Frozen balanced OOD evaluation —24 October2026


## 24 October 2026 — explicitly authorised frozen OOD evaluation

The user now requests “Validate on OOD”, superseding the previous unopened-OOD boundary for the two completed balanced seed0 checkpoints only. Evaluate the previously selected12000-update discrete and continuous checkpoints from `runs/object-selection-20261024-balanced-channel-comparison-v1/` on all1024 `test_ood` records in the balanced corpus. These contain128 records per each of eight held-out target combinations (yellow/green ×55/65mm ×cube/octahedron), with seven candidates. Keep final test-ID unopened to models. No training, adaptation, checkpoint reselection, extra seeds or acquisition stage is authorised.

Use the separate `scripts/evaluate_selection_ood.py` and new namespace `runs/object-selection-20261024-balanced-channel-ood-v1/`. The existing estimator-development validator keeps its ID-only guard. Verify model/source/corpus/checkpoint hashes and the selected update; run evaluation mode/inference mode only, retain every ordered prediction/target/channel output for identity and no-code, report all eight target classes, and recheck unchanged parameters and files afterwards. Learned evaluation uses CUDA0 and continuous usesCUDA1. Shared records are verified against the manifest; factors serve audit/stratification only and never enter either model. Preserve continuous channel type and omit undefined discrete code statistics. Both controls are single-seed descriptive OOD results; correlated views/boards are not independent seed replications. The selected discrete recipe and unrestricted continuous control still differ in normalisation as well as quantisation.

This first opening makes this OOD split observed evidence for any later method decisions; do not describe later tuning on these results as blind confirmatory assessment. Record results even if poor. Save standard titled/untitled PDFs and data CSV with analysis.figures.save_figure. The evaluator's Ruff checks pass; the257 integrated tests passed before the frozen training run, and no training/model/data source is changed for this evaluation.

Prospective registration: evaluation not launched yet.

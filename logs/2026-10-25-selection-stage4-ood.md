# Stage 4 OOD evaluation


## 25 October 2026 — authorised Stage 4 OOD check, prospective

The user requests “Check OOD”. Evaluate continuous and discrete four-slot interfaces before and after the completed 128-step Stage4 meta-training. Each uses its two already trained 2,048-update assessment decoders (labels2000/2001), not its resident decoder or a random untrained decoder. Fixed checkpoint paths are declared in configs/object_selection/stage4_ood_v1.json; scripts/evaluate_selection_meta_ood.py verifies their producer/decoder hashes, training age, seed and source/corpus bindings. No optimisation, support adaptation or checkpoint reselection occurs. Evaluate all 1,024 test_ood records, 128 for each of eight held-out yellow/green ×55/65mm ×cube/octahedron combinations, saving ordered identity/no-code predictions and per-category counts for every decoder. Only test_ood receives inference; test_id remains unevaluated.

Use the new namespace runs/object-selection-20261025-stage4-ood-v1. Retain all failures. Report individual/mean decoder scores and ranges, with one producer seed/two decoders and previously exposed OOD history clearly stated; ranges are not confidence intervals. Continuous raw latents differ in normalisation and information capacity from discrete codes, so do not attribute differences solely to quantisation. New OOD evidence supersedes the prior unevaluated status only for these declared frozen pairs. No new training or Stage5 campaign is implied. Figures use analysis.figures.save_figure with plain/titled PDFs and CSV.

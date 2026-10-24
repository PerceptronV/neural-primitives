# Balanced informative sampling —24 October2026


## 24 October2026 — authorised longer-checkpoint OOD followed by sampling experiment

The user requests OOD results, then informative sampling (proposal1). First evaluate the frozen24k and48k discrete seed0 checkpoints on all1024 balanced test-OOD records, with no adaptation, no-code controls and every outcome retained. Use scripts/evaluate_selection_longer_ood.py and a new runs/object-selection-20261024-longer-ood-v1 namespace. Verify each original source snapshot and unchanged inference/model/data sources; record the24k-to-current continue_training.py recovery-support difference explicitly as a non-inference change. This does not waive model/data provenance. No test-ID inference. OOD has already been exposed and subsequent method development is exploratory.

After these outcomes, implement a separately labelled balanced50% uniform/50% high-loss training-board/view sampler with shared differentiable candidate features within each update, and compare against matched uniform grouped-board sampling from the same48k model/Adam state. Pin the training budget and sampling details before either arm launches. Mine training records only, never validation/OOD. Preserve all earlier datasets/results. No64-code enumeration or teacher objective is authorised.

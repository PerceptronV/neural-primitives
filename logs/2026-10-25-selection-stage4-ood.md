# Stage 4 OOD evaluation


## 25 October 2026 — authorised Stage 4 OOD check, prospective

The user requests “Check OOD”. Evaluate continuous and discrete four-slot interfaces before and after the completed 128-step Stage4 meta-training. Each uses its two already trained 2,048-update assessment decoders (labels2000/2001), not its resident decoder or a random untrained decoder. Fixed checkpoint paths are declared in configs/object_selection/stage4_ood_v1.json; scripts/evaluate_selection_meta_ood.py verifies their producer/decoder hashes, training age, seed and source/corpus bindings. No optimisation, support adaptation or checkpoint reselection occurs. Evaluate all 1,024 test_ood records, 128 for each of eight held-out yellow/green ×55/65mm ×cube/octahedron combinations, saving ordered identity/no-code predictions and per-category counts for every decoder. Only test_ood receives inference; test_id remains unevaluated.

Use the new namespace runs/object-selection-20261025-stage4-ood-v1. Retain all failures. Report individual/mean decoder scores and ranges, with one producer seed/two decoders and previously exposed OOD history clearly stated; ranges are not confidence intervals. Continuous raw latents differ in normalisation and information capacity from discrete codes, so do not attribute differences solely to quantisation. New OOD evidence supersedes the prior unevaluated status only for these declared frozen pairs. No new training or Stage5 campaign is implied. Figures use analysis.figures.save_figure with plain/titled PDFs and CSV.


## 25 October 2026 — frozen Stage 4 OOD results complete

The explicitly authorised evaluation completed all eight frozen encoder/decoder pairs on all 1,024 test_ood records (128 per held-out category). Every decoder was already trained for 2,048 train-fit updates; no OOD adaptation, optimisation or checkpoint selection occurred. Root runs/object-selection-20261025-stage4-ood-v1 contains request/config/checkpoint/source bindings, ordered record IDs, all per-decoder identity/no-code/channel arrays, category counts, reports, summary.json and verification.json. No test-ID inference occurred. Earlier unevaluated statements remain history and are superseded only for these eight declared pairs.

| Interface | Decoder 2000 | Decoder 2001 | Mean OOD accuracy |
| --- | ---: | ---: | ---: |
| Continuous before meta | 987/1,024 (96.3867%) | 980/1,024 (95.7031%) | 96.0449% |
| Continuous after 128-step meta | 959/1,024 (93.6523%) | 899/1,024 (87.7930%) | 90.7227% |
| Discrete before meta | 485/1,024 (47.3633%) | 485/1,024 (47.3633%) | 47.3633% |
| Discrete after 128-step meta | 505/1,024 (49.3164%) | 566/1,024 (55.2734%) | 52.2949% |

Continuous meta-training reduces mean OOD accuracy by 5.3223 percentage points, with both paired decoders worse (minus 2.7344 and 7.9102 points). This contrasts with its small mean ID final gain. Discrete meta-training improves mean OOD by 4.9316 points, with both decoder scores higher, but remains substantially below continuous and had reduced ID competence. These are one producer seed/two trained decoders, not a replicated causal or statistical confirmation. The continuous baseline is strongest among these frozen pairs. Raw continuous versus normalised/quantised discrete differs in both normalisation and channel capacity; do not isolate a quantisation mechanism from this comparison.

Largest continuous category-level decline is yellow 55mm cubes (c2s2h2), mean 90.2344% before versus 66.7969% after meta-training. Yellow 55mm octahedra fall 100% to 97.6563%; yellow 65mm octahedra 96.8750% to 90.6250%; green 55mm octahedra 92.5781% to 84.3750%; green 65mm octahedra 88.6719% to 86.3281%. Yellow 65mm cubes and both green cube sizes remain 100% in this finite OOD set. All class-level outcomes remain saved; no failures were removed.

No-code counts, decoder2000/2001 respectively: continuous before 24/24, continuous after 32/80, discrete before 176/272, discrete after 184/224, each out of1,024. These are observed controls and must not be replaced by the 1/7 uniform-random expectation: a trained decoder without its code need not choose objects uniformly on the OOD subset. Mean no-code accuracies are 2.3438%, 5.4688%, 21.8750% and 19.9219% respectively. These results use independently trained replacement decoders and are not directly interchangeable with earlier resident-decoder OOD figures (e.g. the original four-slot resident 71.0938% or older 12-value continuous resident 92.1875%).

Evaluation and figure production completed without error; the recorded evaluation window was 7.79 seconds excluding setup/provenance checks. Ruff/whitespace checks passed. An independent array audit verified all 16 ordered identity/no-code prediction arrays, exact target agreement, finite channel values, individual/mean accuracies, class totals, and unchanged checkpoint/source hashes. The existing 267-test full-suite pass remains the latest integrated run; no model/training source changed for this read-only evaluation. Figures are ood-comparison.pdf, ood-comparison.titled.pdf and ood-comparison.csv via analysis.figures.save_figure. Ranges across two decoders are descriptive, not confidence intervals. OOD was already exposed during prior development and is now further exposed by these comparisons; subsequent tuning is exploratory. No new training or Stage5 run was launched. Potential next investigations include producer drift and why the continuous yellow-small-cube decision worsened, but neither mechanism is established and no follow-up is automatically authorised.

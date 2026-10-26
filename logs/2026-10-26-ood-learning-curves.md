# OOD learning curves —26 October2026


## 26 October 2026 —32×16 and16×8 OOD learning curves, prospective

The user pauses the requested32×{2,4,8,32} sweep before launch and instead requests OOD validation every2,000 updates for32×16, then adds16×8. No sweep configs or workers were created. Both completed originals retain final checkpoints/recovery only, so rerun fresh seed0 with identical training/sampler/diagnostic schedules and new optional snapshot retention. Preserve original models/results on main. New configs configs/object_selection/slots{32,16}_alphabet{16,8}_ood_curve_v1.json retain snapshots at2,000,4,000,...,24,000; exact registered pairs are32×16 and16×8. Namespace runs/object-selection-20261026-ood-learning-curves-v1.

Motivation: determine whether either final OOD score misses an earlier peak or late deterioration while ID fit improves. Assess both ID and OOD accuracy and cross-entropy at all12 prespecified ages, plus no-code controls and complete trial arrays. These are exposed development diagnostics, not confirmatory results. Fixed endpoint remains24,000; report any descriptive peak without selecting/replacing the original checkpoint or early stopping. No OOD updates, test-ID inference, meta-learning or replacement-decoder training.

train_more gains opt-in cfg.snapshot_interval, a positive integer multiple of save_interval. It atomically archives copies of already-written recovery files at those ages without model/optimiser/RNG operations; default unchanged. Guard in tests/selection/test_resume_training.py verifies exact final parameters, optimiser/sampler/RNG state, immutable intermediate ages and invalid interval rejection. scripts/run_selection_ood_curves.py trains32×16 onCUDA0 and16×8 onCUDA1, then evaluates each retained snapshot in a separate process on its GPU. Evaluating archived weights after training avoids validation affecting its trajectory. Original final parameter equality and initial-verification equality are explicitly checked/reported; any GPU replay difference must be retained and not hidden.

The worker/evaluator binds source/config/corpus and records all child commands/logs. Evaluation checks saved Adam age/LR, hard messages, finite parameters/scores, exact targets and no model mutation, retains every record, and verifies final ID predictions against the ordinary final evaluation. Curves have plain/titled PDFs, CSV and local PNG via save_figure. Prior scientific source snapshots remain immutable; no active earlier jobs. Both models use the unchanged24,000-update scheduled recipe; no broader sweep resumes automatically. Tests and launch verification follow.


Prelaunch verification:277 integrated tests passed in48.29s after adding immutable snapshot/non-interference and curve-evaluation boundary guards. An earlier276-test pass preceded the final evaluator guard. Ruff/whitespace checks pass; two initial set-comprehension lint findings were corrected. A tool-orchestration syntax error occurred before shell execution and was retried without partial changes. Config diffs are exactly experiment/condition_label/comparison/snapshot_interval; all optimiser/model/sampler budgets match the originals. The new evaluator rejects test_id and both training partitions, preserves all model parameters and retains complete target/prediction/loss arrays for ID/OOD. No production model updates or OOD inference yet.


Launch verified: source commit e133f50 started supervisor2448880,32×16 worker2448966 onCUDA0 and16×8 worker2448990 onCUDA1. Both passed2,000 updates with finite loss and retained their first immutable recovery-step-2000.pt. Actual initial-verification records exactly match both original runs, including producer/consumer hashes, order seed and fixed diagnostic identities. This establishes initial agreement only; final replay equality remains to be measured. No wider sweep jobs/configs exist. Source-bound logs, child commands and adjacent launch JSON are retained.


Live replay correction: despite exactly matching initial-verification records, both reruns diverge numerically from original GPU trajectories. At update0 forward loss/accuracy agree, but a few convolution-weight gradient norms differ by tiny amounts (32×16 consumer first-layer norm differs2.3030e-11; producer examples1.36e-13/1.65e-13). At2,000 updates learned codes/accuracy differ materially. This is consistent with non-bitwise GPU reductions, but the exact backend cause is not established. unique_parameters preserves traversal order, so the investigated hypothesis of unordered parameter enumeration is unsupported. The CPU snapshot-retention guard establishes exact non-interference for that tested execution, not universal GPU reproducibility. Evidence: root replay-difference-diagnostic.json retains original/new step0 diagnostics and original history hashes. Do not call these reconstructed original histories or suppress divergent runs; retain both complete same-settings reruns and report their final parameter/prediction comparison explicitly. No running source/settings changed.


## 26 October 2026 — both2,000-step OOD curves complete

Supervisor2448880 completed both24,000-update reruns and evaluations of12 archived checkpoints per model. Training workers32×16=2448966 and16×8=2448990 finished normally. Namespace runs/object-selection-20261026-ood-learning-curves-v1. All24 recovery snapshots,48 complete ID/OOD trial files and96 identity/no-code control arrays are retained. No failed/censored/replaced model runs, omitted records or early stopping. The requested32×{2,4,8,32} sweep remains on hold and unlaunched.

Both fresh runs share original initial weights, sampler/diagnostic identities and training settings, but neither exactly reproduces original final parameters or OOD predictions. Tiny convolution-weight gradient-norm differences were observed before the first update, followed by diverging trajectories. The exact GPU/backend cause is unconfirmed; do not present GPU reduction nondeterminism as proven. Original results remain16×8=92.5781% and32×16=88.3789% OOD; these reruns finish91.3086% and85.0586% respectively. Because original intermediate weights were not retained, these curves cannot retrospectively establish where either original peaked. Snapshot copying is CPU-tested as non-interfering; same seed does not guarantee bitwise GPU replay.

Joint-decoder validation curves, full5,824 ID and1,024 OOD records at every age:

| Updates | 16×8 ID | 16×8 OOD | 32×16 ID | 32×16 OOD |
| --- | ---: | ---: | ---: | ---: |
| 2,000 | 87.6889% | 82.1289% | 90.9856% | 82.3242% |
| 4,000 | 95.4499% | 77.0508% | 95.3812% | 68.4570% |
| 6,000 | 97.9396% | 72.6562% | 99.4162% | 82.9102% |
| 8,000 | 98.7637% | 88.6719% | 99.5192% | 74.9023% |
| 10,000 | 99.9828% | 82.8125% | 100.0000% | 88.3789% |
| 12,000 | 99.4162% | 73.0469% | 99.9828% | 80.6641% |
| 14,000 | 99.7596% | 72.4609% | 99.9657% | 79.0039% |
| 16,000 | 100.0000% | 90.0391% | 99.5364% | 88.4766% |
| 18,000 | 99.9485% | 83.9844% | 100.0000% | 87.9883% |
| 20,000 | 100.0000% | 84.7656% | 100.0000% | 86.7188% |
| 22,000 | 100.0000% | 90.1367% | 100.0000% | 84.9609% |
| 24,000 | 100.0000% | 91.3086% | 100.0000% | 85.0586% |

For the32×16 rerun, the highest measured OOD accuracy is906/1,024=88.4766% at16,000 updates versus871/1,024=85.0586% at24,000: a3.4180-point decline while ID rises99.5364%→100%.87 records correct at the peak become wrong and52 wrong become correct, net35 extra errors. OOD cross-entropy rises0.94930→1.50581 across that interval. This supports late OOD deterioration/overfitting in this rerun, although accuracy is not monotonic and no cross-seed causal claim follows. Minimum OOD cross-entropy is0.46959 at2,000, where accuracy is82.3242%; minimum loss and maximum accuracy are different endpoints.

For16×8, maximum measured OOD accuracy is935/1,024=91.3086% at the final24,000 updates, so this rerun provides no accuracy-based reason to stop earlier among the measured ages. OOD cross-entropy is lowest0.33270 at2,000 and ends0.45433; its large middle-training fluctuations and late loss increases show that improved classification accuracy does not imply monotonically improved predictive probabilities. Both models finish100% ID. These descriptive peaks are not selected/replaced checkpoints; the fixed24,000 endpoint remains primary for this diagnostic. No OOD gradients, adaptation, test-ID inference, replacement decoders or meta-learning.

Verification:277 integrated tests passed in48.29s before launch. New guards establish CPU parameter/optimiser/sampler/RNG equality with archival retention, correct distinct ages, invalid interval rejection, complete evaluation trials/no parameter mutation and sealed test-ID rejection. Production evaluation verifies every snapshot's binding/config/source hashes, Adam step and scheduled LR, finite parameters/scores, hard messages and no parameter mutation. Final snapshot parameters equal the ordinary final checkpoint; final ID predictions match that run's original end-only evaluation. Independent audit verifies all24 snapshot hashes and all96 control arrays against ordered declared targets, stored predictions and per-record cross-entropies; all source snapshots remain unchanged. Evidence: terminal-verification.json and audit_curves.py.

Costs: each model uses3,072,000 training visits across9,464 canonical examples and fresh optimiser state. Training/diagnostic/recovery times32×16=503.58s,16×8=634.67s; whole workers513.87/645.04s. Archived-checkpoint evaluation35.77/41.78s. Full parallel queue11.77minutes. Supported training FLOPs395,132,973,809,664 and394,201,410,502,656 respectively; unsupported operations and separate evaluation overhead are not silently included. Unrelated GPU workloads limit timing comparisons.

Evidence: root summary.json, terminal-verification.json, replay-difference-diagnostic.json, sources and child logs; per-model curve.json/summary.json, ordered record sidecars and step-age split trials contain every accuracy/loss/control result and snapshot hash. learning-curves.pdf/.titled.pdf/.csv/.png were generated via save_figure and visually checked; all artifacts remain local. No uploads. This request is complete and no further training has launched. Future interpretation should keep original runs and reruns separate, avoid assuming same-seed GPU reproducibility, and establish repeatability before treating small capacity rankings as robust.

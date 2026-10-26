

## 26 October 2026 — oracle and continuous decoder-seed replication, prospective

The user requests more seeds for both the perfect factor oracle and continuous interface. Add decoder labels 2002–2009 to each condition, retaining the completed 2000/2001 outcomes unchanged: ten decoder seeds per fixed interface. The oracle remains exact shape/colour/size (three four-way slots); continuous remains the original frozen pre-meta 16-value producer. This measures decoder-initialisation/training variability conditional on one corpus and one continuous encoder, not encoder-seed or dataset uncertainty.

Use configs/object_selection/stage2_seed_replication_v1.json and its two condition configs, with scripts/run_selection_seed_replication.py supervising two GPU lanes. Each condition has four new seeds per GPU; both conditions for each seed use the same GPU, and condition order alternates across seed pairs. All decoders receive 8,192 fresh Adam updates, batch 128, constant LR 1e-3, clip 1, train_fit only. Fixed ID/OOD comparisons at 2,048 and 8,192; no endpoint selection, producer update, meta-learning or OOD adaptation. Report every seed, mean, sample standard deviation, range and number of perfect OOD decoders. The earlier two-seed means of 97.6563% oracle and 97.3633% continuous motivate replication, not a predicted ranking. OOD is already exposed development data; test-ID stays unevaluated.

New namespace: runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1. Preserve old runs and every new failure. The queue verifies source/config/corpus and historical checkpoint bindings, retains per-command logs and lane status, stops new launches on failure and does not silently resume or replace seeds. scripts/evaluate_selection_seed_ood.py is a separate evaluator with explicit seed declarations (including singleton evaluation), preserving the historical evaluator and its audit hashes. Its regression rejects duplicate, empty or malformed seed declarations. The queue's terminal audit requires all twenty complete acquisitions, distinct initial decoder hashes within each condition, all ID snapshots, exact factor codes and ordered OOD identity/no-code predictions before aggregation. Figures use analysis.figures.save_figure (plain/titled PDFs and CSV).

Additional budget: sixteen new decoders, 131,072 updates and 16,777,216 training record visits. Retained decoder costs and the continuous parent's 24,000-update inherited cost remain separate; oracle has privileged semantic supervision and a 12-input projection, continuous has 16 inputs. No scientific source or existing runner changes. Full checks precede launch; jobs have not yet launched at this amendment.


Prelaunch verification, 26 October 2026: all 271 integrated tests passed in 46.91s, including frozen-continuous acquisition and explicit decoder-seed validation. Ruff passes. Both GPUs were idle; no pre-existing training is displaced. No run has launched at this check.


Launch verified, 26 October 2026: committed implementation 2c32d81 started supervisor PID 1589770. Continuous labels 2002/2003 started first on CUDA 0/1 as PIDs 1589840/1589864; both reached 3,277/8,192 updates with finite ID reports. This verifies actual training progress, not final OOD performance. Queue request/status, lane status, per-command logs and adjacent launch JSON are durable under the declared namespace. Sixteen new runs remain queued/running; do not start duplicate workers or change bound source. Terminal aggregation will require all twenty completed decoders, including the four retained outcomes.


## 26 October 2026 — ten-seed oracle/continuous replication complete

All sixteen additional decoder runs completed normally, giving ten seeds (2000–2009) per condition with the four prior runs retained unchanged. Supervisor PID 1589770 and both lanes reached complete; no failed, censored, omitted or replacement seeds. Each decoder trained for 8,192 updates with the fixed oracle or frozen original pre-meta continuous producer. No producer optimisation, meta-learning, OOD adaptation or test-ID inference occurred.

| Interface | Mean OOD at 2,048 | Mean OOD at 8,192 | Sample SD at 8,192 | Final OOD range | Perfect decoders | Mean final ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| oracle | 90.7812% | 96.8750% | 2.4978 pp | 91.4062–100.0000% | 1/10 | 100.0000% |
| continuous | 94.4824% | 97.5293% | 1.5122 pp | 95.2148–99.6094% | 0/10 | 99.9262% |

All per-seed OOD counts below have denominator 1,024; columns are fixed ages 2,048 / 8,192. These are complete retained trajectories, with no best-checkpoint selection.

| Decoder seed | Oracle correct | Continuous correct |
| --- | ---: | ---: |
| 2000 | 864 / 976 | 1002 / 979 |
| 2001 | 896 / 1024 | 931 / 1015 |
| 2002 | 864 / 936 | 904 / 981 |
| 2003 | 880 / 1008 | 992 / 1020 |
| 2004 | 944 / 1000 | 919 / 1008 |
| 2005 | 1016 / 976 | 1003 / 975 |
| 2006 | 952 / 984 | 1003 / 1004 |
| 2007 | 952 / 992 | 1000 / 997 |
| 2008 | 984 / 1016 | 971 / 1003 |
| 2009 | 944 / 1008 | 950 / 1005 |

Longer training improves oracle mean OOD by 6.0938 percentage points and continuous by 3.0469 points. Nine oracle seeds improve and one worsens; seven continuous seeds improve and three worsen. Even an exact factor message does not guarantee monotonic OOD improvement or a perfect learned image/scoring decoder. All ten oracle decoders achieve 100% ID at the final age, but only one reaches 100% on this finite OOD set.

Continuous has a 0.6543-point higher final mean and lower observed seed variability in this sweep. This modest gap does not establish general superiority: the sample varies decoder seeds only, conditional on one continuous encoder and one already exposed OOD corpus. Oracle receives privileged factors and has a 12-input projection (65,345 parameters), versus 16 continuous values (65,601 parameters) and inherited encoder-training costs. The results support high OOD competence for both interfaces under this decoder recipe, while neither achieves reliable 100% across seeds. They do not isolate the cause of the much poorer learned-discrete interface or validate a new meta-learning method.

Terminal audit passed all 360 complete ordered ID trial sets and snapshot hashes, 120 ID/OOD identity/no-code prediction arrays, distinct initial decoder hashes within each condition, exact oracle codes, actual seed labels and unchanged source/config/corpus/producer bindings. All twenty declared acquisitions and both fixed OOD ages are present. The queue stopped normally after aggregation. Latest full integrated check: 271 tests passed in 46.91s; no bound scientific source changed during the queue.

Additional costs: sixteen new decoders, 131,072 optimiser updates and 16,777,216 train-fit record visits. Each saw all 8,736 canonical fit examples. Historical four-decoder costs remain separate, as do the continuous parent's 24,000 training updates; oracle uses semantic supervision rather than encoder training. The complete two-GPU queue took 23.89 minutes, including process startup, data verification/loading, ID/OOD evaluations and terminal audit. Supported-operation FLOPs per new decoder were 120,489,344,385,024 for oracle and 127,484,885,549,056 for continuous; unsupported operations remain uncounted.
New oracle acquisition/evaluation worker time: mean 157.53s, range 124.81–174.95s; additional post-training controls/startup are included in the queue wall time.
New continuous acquisition/evaluation worker time: mean 144.80s, range 128.84–161.86s; additional post-training controls/startup are included in the queue wall time.

Evidence: runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1/{request.json,status.json,summary.json,verification.json}, each consumer acquisition/checkpoints/evaluation arrays and per-command logs. seed-comparison.pdf, seed-comparison.titled.pdf and seed-comparison.csv were generated through analysis.figures.save_figure. The ten-seed comparison includes two retained historical seeds per condition; a future agent must not rerun those selectively. The requested replication is complete; no further training or architectural intervention has been launched.

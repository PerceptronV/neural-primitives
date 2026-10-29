

## 28 October 2026 — prospective fresh multi-seed ramped auxiliary grid

The user explicitly requests the entire architecture grid from scratch across multiple seeds, and confirms both positive cycle and negative contrastive losses should ramp together with three seeds per architecture. New namespace `runs/object-selection-20261028-fresh-ramped-contrastive-grid` uses `configs/object_selection/fresh_ramped_contrastive_grid.json` and SHA-bound recipe `fresh_ramped_contrastive.json`. The 21 architectures are the historical slots {4,8,16,32} × alphabets {2,4,8,16,32}, excluding 4×2, plus 32×64 and the latest 3×4. Seeds {0,1,2} each receive a completely fresh encoder, decoder, Adam and sampler. Each architecture/seed has a matched fresh task-only branch: 63 pairs, 126 runs, 24,000 updates each, 3,024,000 optimiser updates and 387,072,000 record visits in total. No warm checkpoint, recovery, reused result or inherited training cost; old stopped warm grid stays stopped.

Both scalar auxiliary weights use \(\lambda(t)=0.1[0.01+0.99(t-1)/23{,}999]\), rising linearly from 0.001 at update one to 0.1 at update 24,000. Existing expected mean-token cycle CE and candidate-index contrastive CE (temperature 0.1) are unchanged. Retain shared candidate encoder, detached goal hard tokens, differentiable decoder selection weights, per-module combined auxiliary-gradient clipping to half the task norm, and global clip 1. Batch128, hard softmax STE, per-slot LayerNorm scale1, Adam LR1e-3 with600-step warmup/cosine to1e-4 remain fixed. No scalar-loss cap, half-run delay or optimiser reset. This recipe is uncalibrated fixed maximum0.1; it does not reuse the older loss-calibrated warm-ramp method.

`RampedContrastiveCycleObjective` extends the opt-in contrastive objective with the paired ramp. `cycle_experiment.py` accepts `contrastive_linear_ramp` and now honours the declared nonnegative integer seed instead of overriding it to zero. Encoder, resident decoder and sampler use their existing seed namespaces with that seed. Diagnostic batches keep their predeclared diagnostic seed to remain comparable. Pair runner, OOD evaluator, disentanglement analyser and comparison reporter now propagate/check actual saved seeds; evaluator metadata records per-run seeds and common seed when applicable. Existing seed0 paths remain seed0. This is necessary: the previous fresh worker and OOD evaluator explicitly forced/required seed0, so relabelling output folders would not have produced independent trials.

`scripts/run_selection_fresh_cycle_grid.py` owns the new immutable campaign. It verifies all63 fresh initial identities before launch and checks distinct producer/consumer hashes and sampler seeds across each cell's three seeds. Two bounded workers each own one GPU, running a complete pair and its full ID/OOD/code analysis before the next pair. Each cell/seed receives an independent audit of fresh initial hashes, full sampler replay, Adam age, unchanged source/corpus/checkpoints, complete ordered evaluation arrays, all24k ramp weights and48k module clipping bounds. Expected low-accuracy/collapsed outcomes remain valid observed rows; process/audit failures are explicitly retained, not omitted or replaced. A provenance failure stops further scheduling. No OOD-based checkpoint selection, final test-ID inference, uploads or atlas overwrite.

Local `index.html` and `grid.json` update after every completed/failed pair, with per-seed ID/OOD results and architecture-level mean/sample SD across training seeds, paired OOD differences, planned/completed/failed counts and explicit partial status. Partial means must not be represented as completed three-seed estimates. Final OOD heatmaps use save_figure for two PDFs and CSV plus PNG. This is still exposed development data, not a confirmatory grid or a robust superiority claim based on best seeds. Numeric GPU trajectory variability remains acknowledged, and seed aggregation addresses but does not eliminate uncertainty.

Focused tests verify independent seeds, no inherited recipes, exact21-cell membership/exclusion, actual paired ramp weights/gradient clipping, diagnostic non-advancement and paired seed aggregation with failed/missing cases. Preflight runs the full test suite and four eight-update pairs: 3×4 seeds1/2,8×2 seed2 and32×64 seed1. This exercises nonzero seeds end-to-end, same-cell aggregation, binary and maximum-width paths, report source guards and independent state audits. Smoke cost64 new updates is separate. Commit source/config/log before production. Expected production wall time12–15hours on two GPUs based on recent measured pair costs; actual runtime depends on contention. No campaign is launched before preflight verification.


Preflight complete: ten focused tests passed4.01s and all313 integrated tests49.21s; lint/whitespace clean. All four nonzero-seed eight-update pairs completed without execution/audit failures in154.13s:3×4 seeds1/2,8×2 seed2,32×64 seed1. Actual saved encoder/decoder hashes and sampler namespaces differ between seeds1/2 and match independent fresh CPU reconstruction; metadata preserves the correct nonzero seed through full ID/OOD, code analysis and report. Independent state audits verify Adam8/fresh sampler for all eight models, all32 ramp rows,64 module clipping bounds, fixed endpoints and complete ordered outcomes. Both weights start0.001 and end0.1. Cross-seed mean/sample SD for the two3×4 pairs independently recomputes exactly; local HTML and plain/titled PDF/CSV/PNG outputs exist, with PNG inspected. Chance-level eight-update scores are execution-only evidence and remain retained.

Evidence: `runs/object-selection-20261028-fresh-ramped-contrastive-grid-preflight/verification.json`, each pair's `grid-audit.json`, and root `grid.json` SHA256 `697309601d1d979dc9e85591a3260e3eeba7df8bb8ee88ebab12cd88dcfd0361`. Smoke cost64 new updates is separate from3,024,000 production updates. No inherited training. Commit bound source/config/log before launching production. All previous runs and stopped queues remain unchanged. The live local grid reports means/SD across actual completed seeds and explicitly marks missing/failed runs; do not promote partial cells to full estimates.


Production launch verified28 October2026 at21:22:20 UTC from source commit `3fba470`. Root supervisor3396271 passed all63 architecture/seed initialisation audits, confirming independent producer/consumer hashes and sampler seeds within every architecture. First pairs:16×8 seed0 onCUDA0 (pair supervisor3396390, auxiliary worker3396562) and16×8 seed1 onCUDA1 (pair supervisor3396427, auxiliary worker3396609). Their saved initial files verify the actual distinct hashes/namespaces, initial Adam age0 and inherited updates0. Both GPU loops have finite losses and durable progress: seed0 at500/24,000, seed1 at500/24,000. These are early training updates, not completed ID/OOD results. Each pair subsequently trains its fresh task-only branch and performs complete evaluation/audit before the worker advances through the63-pair queue.

Launch provenance: `runs/object-selection-20261028-fresh-ramped-contrastive-grid-launch.json`. Live local report: `runs/object-selection-20261028-fresh-ramped-contrastive-grid/index.html`; durable ledger `grid.json` and `status.json`. No completed production pair at launch. The entire126-model campaign is authorised and queued; do not mistake the first two workers for the full scope. Estimated12–15hours, subject to contention. Do not edit bound scientific/queue/evaluation sources while this campaign runs; revalidate supervisor/child identities and ledger before any restart. Logs/documentation may be appended. Older stopped grids remain stopped; no checkpoint inheritance, uploads or original atlas changes.


## 29 October 2026, 06:06 UTC — interim grid status

The fresh ramped grid is still running under verified supervisor3396271. At this check44/63 matched seed pairs have completed full evaluation/audit (88 models),14/21 architectures have all three seeds, and there are zero execution/audit failures. Independent readback verified all44 saved audit flags/seeds and comparison hashes. Active pair supervisors326016/326028 own16×32 seed2 onCUDA0 and32×2 seed0 onCUDA1; both auxiliary branches have finished24k and their baseline workers359574/359562 are training (last observed1,400 updates). Root ledger updates after pair transitions, so its timestamp is older than live child progress; this alone is not a stalled supervisor. Rough remaining time3–4hours at measured throughput, not a guarantee.

Among completed three-seed architectures,16×8 has the best task-only mean OOD84.7656% (sampleSD3.1204points), versus ramped auxiliaries79.9154% (SD13.9445). The strongest positive mean difference among completed cells is8×8: auxiliary77.8320% (SD1.2197) versus task-only71.1589% (SD3.2716), paired mean+6.6732points. Its three individual OOD comparisons are78.2227/74.4141,78.8086/71.1914 and76.4648/67.8711 (auxiliary/task-only), so direction agrees in all three observed seeds; this is interim exploratory evidence, not a confirmed superiority claim.3×4 means are62.5% auxiliary versus60.0586% baseline.16×32 has only two completed seeds and must not be ranked as a full three-seed cell; all32-slot cells remain incomplete.

Zero process failures does not mean every model learned successfully. Four completed auxiliary runs have ID below80% (16×2 seed0:75.69%;4×32 seed2:61.80%;8×2 seed0:14.29%;8×2 seed2:73.39%); the task-only16×2 seed0 is75.02%. These outcomes remain included in the grid and seed means. No failed/collapsed trial was replaced or dropped. No restart, new job scope or bound-source change was made. Continue the authorised queue; live evidence remains root `grid.json`, `status.json` and local `index.html` under `runs/object-selection-20261028-fresh-ramped-contrastive-grid`.


## 29 October 2026 — full fresh ramped grid completed

The earlier live status is superseded. All 63 matched pairs (126 models, 21 architectures, seeds 0/1/2) completed 24,000 updates per model with zero execution/audit failures. Root status is complete with no active campaign jobs. Wall time 44,782.42 seconds (12.44 hours). Production cost is 3,024,000 optimiser updates and 387,072,000 record visits, with zero inherited updates; the 64 preflight updates remain separate. Poor/collapsed scientific outcomes remain in all aggregates.

Independent final readback checks every pair audit seed/update count and comparison SHA, zero inherited updates, exact saved split metrics, all 21 complete three-seed memberships, and all means/sample SDs/paired differences. Evidence: `runs/object-selection-20261029-best-ramped-code-conflicts/summary.json` (campaign_completion_verification); final grid SHA256 `65361056bda4fc338861413726d629dec81405c5bffbd351feb5473b1bb6b8a1`. This verifies saved audit bindings and aggregation; it does not repeat optimiser replay already performed by each pair audit.

Best three-seed mean OOD is task-only 32×64: 88.9974% (sample SD 6.3019 percentage points). Best auxiliary mean is 32×16: 85.3190% (SD 4.2346), versus its task-only 85.1888% (SD 3.0451). The auxiliaries improve the mean in 6/21 cells and lower it in 15/21. The strongest observed positive mean difference is 8×8: 77.8320% versus 71.1589%, +6.6732 points, positive in all three seeds. More independent seeds for this cell are an untried follow-up, not a launched experiment or a confirmed superiority result.

Best individual OOD endpoint in this sweep is ramped 16×8 seed 2: 969/1,024 (94.6289%) OOD and 5,816/5,824 (99.8626%) ID. Its other seeds reach 66.8945% and 78.2227% OOD, so the selected result is not consistently replicated. Best individual task-only endpoint is 16×32 seed 1: 966/1,024 (94.3359%). All these OOD results are exposed development comparisons, not a new held-out confirmation. The local grid remains `runs/object-selection-20261028-fresh-ramped-contrastive-grid/index.html`. No further training was launched.

| Slots × alphabet | Task-only OOD mean ± sample SD (%) | Ramped OOD mean ± sample SD (%) |
| --- | --- | --- |
| 3×4 | 60.06 ± 16.94 | 62.50 ± 6.45 |
| 4×4 | 65.43 ± 5.73 | 61.39 ± 13.62 |
| 4×8 | 71.00 ± 8.50 | 70.28 ± 3.63 |
| 4×16 | 64.68 ± 3.91 | 68.20 ± 10.01 |
| 4×32 | 68.72 ± 7.41 | 56.09 ± 20.90 |
| 8×2 | 63.74 ± 8.12 | 47.14 ± 28.68 |
| 8×4 | 70.77 ± 17.88 | 72.79 ± 13.26 |
| 8×8 | 71.16 ± 3.27 | 77.83 ± 1.22 |
| 8×16 | 72.69 ± 4.21 | 66.76 ± 9.53 |
| 8×32 | 76.76 ± 6.04 | 64.23 ± 17.04 |
| 16×2 | 62.24 ± 7.20 | 64.65 ± 8.69 |
| 16×4 | 76.89 ± 10.73 | 75.85 ± 1.62 |
| 16×8 | 84.77 ± 3.12 | 79.92 ± 13.94 |
| 16×16 | 83.82 ± 5.80 | 77.51 ± 4.78 |
| 16×32 | 87.83 ± 6.31 | 76.66 ± 3.45 |
| 32×2 | 73.37 ± 7.07 | 59.24 ± 39.16 |
| 32×4 | 84.44 ± 7.75 | 82.75 ± 4.25 |
| 32×8 | 87.53 ± 4.45 | 79.75 ± 10.32 |
| 32×16 | 85.19 ± 3.05 | 85.32 ± 4.23 |
| 32×32 | 84.90 ± 4.12 | 79.26 ± 5.27 |
| 32×64 | 89.00 ± 6.30 | 85.16 ± 2.99 |

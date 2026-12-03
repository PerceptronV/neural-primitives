# 3 December 2026 — OOD: hard versus soft programmes, with and without search

## Request and scope

The user requested whether hard programmes outperform soft programmes OOD, explicitly both with and without gradient search, and reconciliation with the NLI paper's discreteness ablation. Vocabulary reduction remains paused; no library search or training was resumed. Inspection found no live executable-dictionary worker and only the completed depth2 directory; the interrupted depth4 invocation did not leave a run directory.

Use both completed large search experiments: the original4x512100k G8→.5/D2→.5 checkpoint and the63k checkpoint selected for ID validation in the G8→.1/D2→.5 run. The latter's native evaluation temperatures are G≈.5060/D≈.8351. Both existing searches used the exact same1,000 OOD plus200 ID task identities, three queries each,8,192 starts,100 gradient steps/start. Model weights stay fixed; only latent embeddings are searched using three support pairs. Every evaluated query output is an argmax integer list. Interpreter states stay soft in all conditions.

Hard search means argmax of the programme selected using SOFT deterministic support NLL, with no hard-aware reselection or discrete search. Direct hard results are drawn from the corresponding full saved assessment at the same checkpoint/temperatures and matched by exact episode identity and original hard code. This is a paired inference intervention, not separate hard/soft training and not a free-continuous-latent control. The original512-way checkpoints are compared; the13-symbol rewrite is not inserted.

## Audited results

| Checkpoint | Direct soft OOD | Direct hard OOD | Searched soft OOD | Searched hard OOD |
| --- | ---: | ---: | ---: | ---: |
| Original warm100k |0/3000|0/3000|446/3000 (14.8667%)|284/3000 (9.4667%)|
| Colder-G run63k |0/3000|0/3000|625/3000 (20.8333%)|516/3000 (17.20%)|

The matched1,000-task subset is NOT the full10,000-task OOD set: e.g. the previously reported2/30,000 direct successes lie outside this selected subset. Both-zero on this subset is a floor result, not a statistical equivalence claim about unseen tasks or universal equivalence of outputs. Direct hard/soft output agreement is74.43% warm and95.07% cold despite both being wrong on every query.

Hardening searched programmes loses183 previously correct queries and gains21 for warm100k, net−162 (−5.40pp). For cold63k it loses128 and gains19, net−109 (−3.6333pp). Paired episode-cluster bootstrap95% intervals for HARD MINUS SOFT are[−6.8333,−4.0000]pp and[−5.0000,−2.3667]pp respectively (10,000 resamples, seed20261203; keep three within-task queries together). These are finite-task uncertainties conditional on the saved models/searches, not independent-training-seed evidence. Whole-output agreement between searched soft/hard modes is24.83% warm and38.27% cold, including wrong outputs.

ID comparison on the same200 tasks/600 queries: warm direct soft579/600 (96.5%), direct hard397/600 (66.1667%), searched soft586/600 (97.6667%), searched hard370/600 (61.6667%). Cold63k direct soft540/600 (90%), direct hard537/600 (89.5%), searched soft538/600 (89.6667%), searched hard480/600 (80%). Thus a good hard-ID checkpoint does not remove the post-search hardening penalty.

Keep the random-prior control: support-selected unoptimised candidates score250/3000 (8.3333%) warm OOD and695/3000 (23.1667%) cold OOD. Gradient search improves over direct induction in both, but the colder checkpoint's prior control exceeds its gradient-refined result. Do not describe all test-time search gains as uniquely due to gradients. Search selection retains the direct fallback but does not retain the best prior candidate as a final refined-search option; this is a known recipe limitation, not a demonstrated explanation for every failure.

## Paper interpretation

Primary source rechecked: https://arxiv.org/html/2604.18907v1 (sections3.2–3.4,4.1–4.3; Table4), and PDF Figure3/page7 at https://arxiv.org/pdf/2604.18907v1. Figure3 reports97% base versus1% without discrete programmes and5% without discrete interpreter layers. Section3.4 explicitly retains soft searched programmes; Table4 disables straight-through. Table1 Comp-I reports17% direct and91% gradient-search OOD. These establish a categorical-representation ablation, not an argmax-projection advantage.

Our soft mode still passes distributions over a finite learned codebook, not unconstrained latent vectors. Its embedding is a probability-weighted combination of codebook rows, whereas hard projection selects one row. Nonlinear recurrent D_theta need not preserve behaviour under that projection. Optimising/choosing a soft solution then projecting can worsen the support objective or output behaviour; the saved paired prediction changes show a real execution difference but do not establish a unique causal explanation for training failures. There is no contradiction between categorical training being helpful relative to a different architecture and post-search argmax being harmful within one trained model.

The paper comparison must remain separate from reproduction claims. Our custom canonical-depth2–4 composition sampler and implementation/search choices differ, and our best measured searched OOD is far below its reported result. The current analysis does not identify which difference explains the gap. A fair follow-up for representation learning would train matched categorical and free-continuous interfaces, holding recurrent architecture/data/compute/seeds fixed, and evaluate each both directly and with matched search. A separate hard-aware candidate selection/refinement condition would distinguish poor post-hoc projection from the capacity of discrete programmes. These are proposals, not launched jobs.

## Verification and artifacts

New `scripts/compare_nli_ood_hard_soft.py` is CPU-only cached-evidence analysis. For both runs, verify search checkpoint/source/data hashes; all2,400 task NPZ hashes; ordered task identities and matched subsets across models; all support/query arrays against original corpus; per-query correctness against retained records; and complete reconstructed totals against both terminal summaries. The missing direct-hard column is taken from saved full original assessments with original-ID codes (the compact artifact contains and exactly matches original predictions).

Additional verification checks all2,400 direct programme argmax codes against the saved full assessment, reconstructs all4,800 support-only prior/search selections, and confirms recorded query-target search costs are zero. All source weights remain untouched; no inference or training is launched. Initial lint on dictionary iteration was corrected to .items(), with identical numerical semantics; executed source is retained. Ruff and git diff checks pass; no integrated-test-suite claim.

Artifacts: `runs/nli-ood-hard-soft-comparison-20261203-v1/` contains summary.json, accuracy.csv, per-model/partition paired correctness and prediction NPZs, exact script snapshots, verification script/result and artifact hashes. Existing failed outputs stay in every denominator. The original historical search results are reused, not presented as a fresh independent OOD evaluation.

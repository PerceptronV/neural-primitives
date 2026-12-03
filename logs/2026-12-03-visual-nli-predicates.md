# 3 December 2026 — shared learned predicate execution for visual selection

## Prospective protocol

User authorises potentially publishable research in three directions within five hours; this direction transfers NLI's executable shared-symbol bias to shape selection. Parent agent coordinates resources and owns AGENTS/presentation/commits. GPU1 was made available by parent. Full study must finish by10:45UTC for audit/presentation before12:04UTC.

Hypothesis: interpreting each symbol with a shared learned predicate, rather than reading an entire message as one vector, improves generalisation to held-out shape combinations and makes interventions more reusable. Neither success nor novelty is assumed. The shared interpreter executes
\[
 \log p_\ell(i) = \log p_{\ell-1}(i) + f_\theta(v_i,E z_\ell)/(L\tau_D)-\log Z_\ell.
\]
This is a product of learned soft predicates, equivalent to summing log evidence. Commutativity/conjunction is architecturally supplied; this experiment does not claim learned control flow, recurrence as an isolated cause, or arbitrary logical expressivity.

Three matched-data/training arms: whole-message MLP (historical consumer form); shared learned symbol dictionary+predicate scorer; slot-specific dictionaries with the same predicate scorer. Shared/slot-specific start with repeated equal dictionary tensors and exactly the same function; then sharing constraints differ. G, candidate CNN and candidate-scoring initial tensors, sample order and Gumbel draw streams match within seed. Whole-message goal MLP has different parameters; counts and runtime will be reported, not an equal-capacity/FLOPs claim. All models start fresh and have independent G/D CNNs.

Config `configs/visual_nli/predicate_comparison_20261203.json` freezes3 independent seeds0/1/2,24,000 updates,batch128,4 programme slots,16 symbols,per-slot non-affine LayerNorm(eps1e-4),soft-Gumbel training,G temperature8→0.5,D output-state temperature2→0.5,exponential schedules; Adam1e-3,warmup600,cosine final0.1,clip1. There is no symbol/factor/trace supervision or auxiliary loss. Each predicted message is based only on the goal image; the consumer sees only candidate images and code. The predicate reader does not see factor names or labels.

Train on unchanged original64-category train_fit records. The8 corner categories remain absent from fitting. Every1,000 updates assess full old ID under deterministic hard and soft programmes, retaining all ages but selecting none. Fixed final24k evaluates old ID/OOD and the new32,256-record all2016-pair bidirectional protocol from `shape-teachability-information-20261203-v3`, which includes reverse ID-target queries on OOD boards. Hard programme is primary; soft is secondary and deployment gaps are explicit. No-code/shuffled-code controls at final. All evaluated assets were previously exposed in development, so this is independent model-seed replication on a development benchmark, not a sealed new benchmark.

Final analyses will inspect symbol predicate response tables, code collisions, training-only fitted semantic edits and fixed evaluation interventions, preserving all failures. Evaluation metadata may label factors for analysis but cannot enter model fitting or programme inference. Three full model seeds allow seed-level descriptive intervals; repeated views and boards must not be treated as independent semantic combinations.

Primary literature: NLI https://arxiv.org/html/2604.18907v1 motivates shared interpretable transitions; Neural Module Networks https://openaccess.thecvf.com/content_cvpr_2016/html/Andreas_Neural_Module_Networks_CVPR_2016_paper.html and End-to-End Module Networks https://openaccess.thecvf.com/content_ICCV_2017/papers/Hu_Learning_to_Reason_ICCV_2017_paper.pdf already study modular visual reasoning. Emergent Communication of Generalizations https://arxiv.org/abs/2106.02668 specifically studies abstraction beyond single-object reference. Do not claim the general idea of visual modularity or emergent predicates is novel. Potential contribution would be the controlled semantic-sharing result, robust disambiguation protocol and causal analysis.

Implementation and resource/gradient guards precede full launch. No result exists at registration. If a run fails or primary hard accuracy is poor, retain it and report it; no outcome-based schedule changes or silent continuous deployment.

## Independent confirmation registered before outcomes

Before any new training outcome, register nuisance seed family2026120309,64 categories×8 views×2 image roles=1024 real MuJoCo images. Seed is `seed_for('visual-nli-confirmation',2026120309,role,view)`: independent across goal/candidate roles and views, deliberately identical across categories within role/view. This matches yaw/background/light draws for counterfactual factors while retaining the native camera scale, object geometry/height and renderer. No training image is reused. Map the existing all2016-pair,both-direction board category/position/view allocation to these new images, preserving32256 records. All9 predeclared fixed-final models receive this evaluation without fitting or selection. This is new nuisance/image confirmation, not new semantic-family holdouts. Root approved this design before outcomes. Model labels cannot influence rendering or allocation. Preserve per-image seed ledger, source/data hashes and all failures.

## Initial preflight failure and runtime correction

Three focused model tests passed: paired common initial tensors/shared mathematical function, commutative accumulated-state trace and finite parameter gradients/hard one-hot interface. The first64-update preflight in v1 failed before data loading or optimisation because reset_peak_memory_stats was called before CUDA initialisation. Preserve v1/traceback; initialise the selected device before resetting counters in immutable v2. No model/schedule/data change. Full launch uses the frozen-source working directory; the initial v1 command imported byte-identical root source but no training occurred.

## Full launch and analysis registration

At07:19UTC immutable v2 passed all three64-update preflights with identical within-seed generator/CNN/scoring initial tensors, sample-order hashes and first64 Gumbel-draw hashes. Supervisor1749983 launched all nine fixed24k jobs on GPU1 from its frozen source working directory, sharing with the independently authorised NLI seed1 replication. Peak preflight CUDA allocation was792MiB. Generator has52,096 parameters in every arm; interpreter whole68,673,shared61,377,slot-specific64,449. At1,200 full updates runtime was27.8s; this is throughput evidence, not an outcome or equal-compute claim.

The new1024-image real-render bank completed in26.9s. Manifest SHA256 `667414d6c73b869cac5a7c4bfd34cea69725a3c66e3accea4dc240964cc74359`. Independent bank audit checks hashes, all2016pairs/both directions, correct labels/roles,16distinct nuisance seeds disjoint from every original image seed, and64categories for each role/view. A native-render montage visually confirms real shape/size differences and matched nuisance draws. No images or categories were removed.

Analysis module `experiments/visual_nli/analysis.py` adds fixed overwrite rules fitted only to original train_fit images and even-parity ID contexts, evaluated on the previously declared disjoint odd contexts. It generalises the earlier4-symbol exhaustive protocol to16symbols using exact sparse enumeration of every compatible fixed overwrite. Rules maximise exact target-code match over all source×target view pairs, weighting contexts equally; ties prefer fewer writes then lexicographic order. A guard compares this optimisation against exhaustive search on random small instances. All4 focused guards pass. This is supervised analysis fitting, not neural training or factor-labelled programme inference; report actual-target-code and matched-write random controls alongside edits.

For shared interpreters, additionally compute bag-of-symbols collision ceilings: ordered code collisions alone miss anagrams that the commutative D cannot distinguish. Analyse symbol-predicate response variance on the independently rendered balanced64-category bank, subtracting symbol-independent visual preference. Factor main effects and interaction residuals describe learned responses; the supplied compositional architecture itself is not an emergent grammar result. Report all16 symbols and all seeds, retaining unused/degenerate symbols. The new analysis does not change frozen worker code.

## Prospective fourth arm: pooled shared embeddings

At07:26UTC, before any full24k primary-model outcome, root approved three additional independent fixed-final seeds for a stronger mechanistic control. Shared execution identifies permutations of programme slots: at most \(\binom{19}{4}=3,876\) hard-code bags versus65,536ordered4×16codes. The slot-specific arm therefore couples untying to order sensitivity. Add `pooled`: exactly the shared dictionary/CNN/scorer tensors and parameter count, but average symbol embeddings **before** the nonlinear scorer instead of averaging per-symbol nonlinear scores. Both are permutation-invariant and have the same hard-code bag capacity. The scorer position relative to averaging differs. Generator, temperatures, task data, streams, budget and final selection remain identical. This tests additive predicate execution against pooled shared representation, without claiming it isolates every optimisation consequence.

Config `configs/visual_nli/pooled_control_20261203.json` binds three seeds0/1/2 and24k updates. The original nine-model queue remains immutable. Preserve all twelve endpoints; evaluate the same independent image bank for all twelve. Extension namespace `runs/visual-nli-pooled-20261203-v1`; a new initial-function test checks exact shared/pooled parameter identity, permutation invariance and distinct general functions. No outcome-driven selection or dropping of arms.

Chronology precision: the fourth-arm proposal and parent approval preceded inspection of any final outcome. The config was written07:26:51UTC; the first whole-message final summary was created07:26:35UTC,16seconds earlier while implementation was being written. Thus “before any full outcome” above means before reading outcomes, not that no result file yet existed. No final accuracy was consulted in choosing or implementing this control. All original arms continue unchanged.

Pooled preflight completed64updates in19.3s and independently matched the shared arm's entire initial state hashes/parameter counts, sampler hash and first64noise hash. All5focused guards pass. Supervisor1778903 launched the three pooled seeds at07:28UTC, coexisting with the original queue and NLI replication. Parent/primitive agent confirmed resource margin. The pooled namespace references the exact same independently generated confirmation bank, not regenerated images.

## Prospective common-consumer acquisition bridge

Root approved a distinct follow-up before completing the architectural comparison: freeze **every** one of the twelve final generators, train the **same ordinary whole-message D** from scratch for8,192updates, and repeat for3paired consumer seeds. This is36crossed G/D cells, not9independent language seeds per arm. No teacher or checkpoint is selected. New consumer includes fresh CNN, goal MLP, scorer and Adam; no interpreter weights or state are inherited. Generator codes are deterministic argmax, cached without gradients; G stays frozen. The same consumer seed gives exactly the same initial parameters and sampling stream across all generator arms/seeds.

`configs/visual_nli/fresh_consumer_20261203.json` registers batch128, Adam1e-3, warmup256, cosine final0.1, clip1, fixedDtemperature0.5. Fixed validation ages0,128,256,512,1024,2048,4096,8192; plot against examples seen, retaining repeated draws and separately counting canonical examples. Primary final hard accuracy on complete bidirectional and independent matched-nuisance banks; original ID learning curves and normalised AUC secondary. Retain all36endpoints and crossed-seed variation. A512-update complete-evaluation preflight must establish runtime before launch. Full queue waits for both source campaigns and NLI seed1 to releaseGPU1, then uses two small workers. Deadline evidence11:15UTC. This tests whether the training interpreter shaped more teachable **codes**, beyond resident architectural advantage; it remains development research, not a new semantic-family benchmark.

## Explicit adaptive hard-forward follow-up

The first shared seed0 endpoint scored85.25%hard versus96.14%soft ID accuracy; its ordered hard-code collision ceiling is87.96%. Whole seed0 scored97.41%hard ID. This motivates, but does not prove, exploitation of relaxed programme information. Root authorised an **adaptive** follow-up, not a revision of the registered comparison: shared versus pooled, three seeds each, identical24k recipe/data/temperatures/initialisation/noise streams, with exact hard categorical programmes in the training forward pass and the relaxed softmax derivative in the backward pass. The only intended recipe change is this programme channel. Evaluation remains deterministic argmax/no noise.

`hard_forward_channel(q)` returns `one_hot(argmax(q)) + (q - q.detach())`, ensuring exact one-hot forward values while keeping the soft derivative. At fixed logits and identical Gumbel draws, positive temperature does not change the sampled hard argmax; annealing affects gradients and therefore the optimisation trajectory, rather than the instantaneous hard draw. A guard checks exact forward values, derivative equality and temperature-invariant ranks.

Config `configs/visual_nli/hard_forward_20261203.json`, namespace `runs/visual-nli-hard-forward-20261203-v1`. A512-update preflight/source freeze is required. One sequential worker may useGPU0 only after the meta agent confirms its parent24k job exited; meta jobs retain priority. All6mustfinish10:45 and existing36acquisitions11:15; otherwise retain as an unlaunched proposal. No additional36acquisitions are planned for this adaptive extension. Parent approved this resource policy; no existing run is altered.

Common-D acquisition preflight completed512updates plus all final evaluations in54.85s while sharingGPU1 with three jobs,766MiB peak. It verified unchangedG, freshAdam age512, and complete outcome arrays. Conservative36-cell/two-worker extrapolation is84min. Gated supervisor1813513 waits for both original teacher campaigns and NLI seed1PID1746741 before launching; all36cells remain mandatory.

## Hidden normalisation/noise confound — mathematical diagnostic

Inspection confirms our visual and original NLI producers use non-affine per-slot LayerNorm before **unit-scale** Gumbel perturbation, with positive temperature dividing the perturbed scores. Let normalised logits have zero mean and variance at most1. For vocabulary \(V\), the largest logit satisfies \(a\le\sqrt{V-1}\). Jensen gives
\[
\sum_{j\ne i}\exp(x_j-a)\ge(V-1)\exp\left(-\frac{Va}{V-1}\right),\qquad
p_{\max}\le\left[1+(V-1)\exp\left(-\frac{V}{\sqrt{V-1}}\right)\right]^{-1}.
\]
The bound is tight at one logit \(\sqrt{V-1}\), all others \(-1/\sqrt{V-1}\), in the zero-epsilon limit. LayerNorm epsilon only reduces attainable variance. The Gumbel-max categorical probability is softmax of these logits **without** the relaxation temperature, so annealing does not change hard sampling entropy at fixed logits.

AtV16 the maximum agreement of one noisy sampled symbol with its noiseless modal symbol is80.5829%; all4independent slots can agree with their modal programme at most42.1669%. AtV512 these upper bounds are99.9999926% and99.9999702%. This is **not a task-accuracy bound**: synonymous/redundant codes and a robust interpreter can execute the same function after symbol changes. It does identify a vocabulary-dependent channel-noise confound, not merely a vocabulary-capacity intervention. It does not prove the cause of historical4×16failure versus4×512success.

`experiments/visual_nli/noise_bound.py` verifies the tight construction and200,000MonteCarlo draws perV=2,4,8,16,32,64,128,256,512. Every sampled argmax was identical attemperature8 versus0.1; frequencies were within6binomial standard errors of the exact bound. Evidence `runs/visual-nli-noise-bound-20261203-v1/` includes proof,PDF/CSV/PNG and explicit limitations. Its early actual-checkpoint table covers only the3completed seed0models at that time, not the final12. Direct-logit checks/all12 temperature-frequency curves are prepared in `noise_actual.py` for final completion.

The fixed-position edit diagnostic is supplemented with single symbol replacements \(A\to B\) applied at every slot, fitted on the same training-image/even ID contexts. `symbol_edits.py` reports **both** ordered-code and bag-code calibration criteria for every arm, with source-symbol-preserving random replacements and all held-out odd contexts. Neither criterion is selected by evaluation outcomes. This avoids treating arbitrary slot order in a commutative language as evidence against reusable semantics.

Related-work precision: the Gumbel-max and relaxed-temperature equations are established in Jang et al., [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/html/1611.01144v5), equations1–2. Scaled Gumbel noise with normalised logits is already studied in Kim2023, [Deep Stochastic Logic Gate Networks](https://ieeexplore.ieee.org/abstract/document/10301592), DOI10.1109/ACCESS.2023.3328622. Hard-forward Gumbel straight-through training to reduce a discretisation gap is explicit in the NeurIPS2025 paper [Mind the Gap](https://tik-old.ee.ethz.ch/file/61e52d89e494edc4f8fc2980aa7886dd/gumbellogic.pdf). Neither noise scaling nor STE is a novel method here. The candidate analytical contribution is the precise vocabulary-dependent reliability restriction induced by **our** fixed logit LayerNorm and its impact on interface ablations; novelty requires broader review. The normalisation was imported from our cube recipe, not established here as a paper-NLI design choice.

## Diagnostics and follow-ups deliberately kept separate

The same-board hard-code ceiling is an empirical oracle bound on the declared queries, not a guarantee that the chosen D can attain it. For common whole-message fresh consumers use ordered-code ceilings even when their source G was trained with a bag interpreter: the new D can in principle exploit programme order. Native shared/pooled interpreters instead use bag-code equivalence. `ceilings.py` decomposes hard error into observed ambiguity \(1-B\) and residual \(B-A\), with3independent generator means and consumer initialisations averaged within G. Never interpret9consumer cells per arm or all36cells as36independent languages.

An unlaunched strengthening would query **all seven candidates as goals** on each board rather than only the designated pair. This could expose residual board-specific target priors and tighten empirical collision bounds, but it changes the evaluation distribution and is not silently substituted for the registered32,256-query benchmark. Another unlaunched diagnostic is a common unambiguous-query intersection across all generators; it would require explicit conditional reporting alongside complete primary outcomes, not removal of difficult rows.

The frozen extras queue `runs/visual-nli-extras-20261203-v1/` (PID1849268) waits for complete banks, then runs all18native symbol/ceiling diagnostics, the6adaptive hard-forward comparison, all12direct-logit temperature-invariance analysis, and the36fresh-consumer ceiling decomposition. These are analysis jobs, not additional training or checkpoint selection. The original analysis queue remains separate and unchanged.

Cross-domain corroboration from the parent agent's independent CPU audit: `runs/nli-sampling-reliability-20261203-v1/` evaluates1024training supports without query labels. Reported expected unit-Gumbel four-slot modal agreement is73.18%/88.34% for warm512best/final,75.32%/91.41% for cold512best/final, and11.04%/22.51% for warm16best/final. Final16noiselesstemperature0.5peak is93.69%, while unit-Gumbel modal-symbol agreement is68.61%; scaling noise to0.5at fixed logits raises whole-programme agreement to76.54%. These parent-audited values concern programme identity, not task accuracy, and are not evidence of a training intervention's outcome. Source script `scripts/audit_nli_sampling_reliability.py` and the parent's verification ledger carry the exact provenance.

## Retained pooled-seed2 failure and complete-bank diagnosis

Pooled seed2 completed all24kupdates and every evaluation. It stayed near chance from the start (highest recorded ID hard14.66%,soft14.49%; finalhard14.29%). At16k and24k, deterministic spread128training candidates have exactlyzero activations after the third CNN ReLU. A complete finite-bank audit confirms the24k third-ReLU output is exactlyzero on **all3,200original and512independent confirmation candidate images**. Downstream CNN output is the same nonzero bias-derived64vector for every candidate. Earlier layers still vary; all weights are finite. This explains the final perception-invariant state, but does **not** prove the initial cause of non-learning, which preceded complete deadness. No restart, architecture change or seed removal occurred.

The final generator also emits one hard code across the complete old/new bidirectional banks. Fixed-overwrite exact target-code agreement is therefore100%, while edit-task accuracy is17.01%, identical to source/no-edit/random controls. A consistency-only score can reward collapsed representations; task competence, information and successful causal edits must remain alongside it. This is not evidence that this failed language acquired perfect semantics.

Complete pooled-arm independent hard accuracies are87.93%,92.59%,14.26%; allthree retained. Saved-checkpoint and complete-bank diagnostic scripts/results/hashes are under `runs/visual-nli-extras-20261203-v1/{pooled-collapse-audit.py,pooled-collapse-full-bank.py,pooled-seed2-collapse-audit.json,pooled-seed2-full-bank-collapse.json,diagnostic-source-hashes.json}`. The predeclared36fresh-consumer study still includes this generator. Use neutral “modal programme agreement” for noisy symbol changes; without behavioural evaluation, a changed symbol is not necessarily semantic corruption.

## Correction: ancillary sealed-image inference and immediate guard

A source audit at08:15UTC found that `analysis.encode_all` encoded **every** image in the original manifest, including448sealed `test_id` goals and448sealed candidates, even though those unused array entries were not consumed by calibration, task metrics or model updates. This occurred in the whole-seed0/shared-seed0 analysis smokes and pooled0/1/2 ancillary analyses. The complete-bank pooled-seed2 collapse audit also included448sealed candidates in its aggregate. These images must not be described as untouched. Their transient per-image encodings were not persisted; existing aggregate diagnostics are retained, not deleted.

The main training/evaluation paths, all calibration rule fits and all reported task metrics use only declared train_fit/val_id/test_ood/bidirectional/new-bank indices. An explicit image-index intersection audit found zero sealed indices in those training and evaluation rows, including both source/target goals of edit trials. No protected encodings influenced rules, model updates, checkpoint/model selection or the already-frozen training settings. The test-ID task accuracy was not computed. This narrows the consequence but does not erase the no-test-ID-inference violation.

Immediately verified and stopped only the two **waiting analysis supervisors**1788350 and1849268; no training, NLI or36-acquisition worker was stopped or changed. Their prior statuses/commands are preserved in analysis-interruption.json. Added `permitted_diagnostic_indices` before any encoder call; test-ID arrays stay sentinel/zero, and unknown partitions fail. A recording-model guard tests that protected pixels never reach either G or D, including unused caches.

Original pooled ancillary outputs are archived with hashes under `runs/visual-nli-extras-20261203-v1/before-sealed-index-guard/`; `sealed-exposure-audit.json` enumerates exposure contexts and verifies unaffected fitting/task rows. Rerun ancillary analyses under a new source binding and compare permitted predictions/rules. Replace the presentation's complete-bank collapse claim with the independently rechecked **2,752permitted original candidates plus512new candidates**; retain the older3,200-image aggregate solely as disclosed history. Task-accuracy and noise-bound figures do not depend on protected encodings; causal-edit/symbol figures will receive guarded rerun provenance.

### 08:25 UTC: guarded recheck and slot-order transfer caveat

The guarded pooled rerun reproduced all 24 archived scientific JSON, NPZ and CSV
files exactly (the new exclusion flag is the only verification-field addition).
See `runs/visual-nli-extras-20261203-v2/guarded-rerun-verification.json`.
The permitted-bank collapse audit confirms zero third-ReLU activation and a single
final candidate feature vector for all 2,752 permitted original candidates and all
512 independent candidates, with unchanged model parameters. This replaces the
presentation's earlier whole-bank aggregate; the earlier protected-image inference
and all artifacts remain disclosed and retained.

The common fresh whole-message interpreter can read slot order that native shared
and pooled interpreters ignore. This is a valid fixed-interface acquisition test,
but a gain can use formerly invisible information. `order_information.py` therefore
reports both ordered and bag same-board oracle ceilings, the native ceiling, and
whether fresh accuracy exceeds it. Exceeding the bag ceiling demonstrates reliance
on slot order on these observed boards; staying below does not establish invariance.
No training, examples or endpoint selection changes. This supplementary analysis is
prepared before any fresh acquisition result exists; three D seeds are averaged
within each of the three independent G seeds.

Additional verified prior: Tang and Ellis, *From Perception to Programs: Regularize,
Overparameterize, and Amortize* (ICML 2023),
<https://proceedings.mlr.press/v202/tang23c.html>, already jointly learns continuous
perception and discrete symbolic computation through relaxations. The perception–
program connection itself is not a novelty claim. Our narrower evidence concerns
matched shared/pooled controls, deployment discreteness, new consumer acquisition,
and the vocabulary-dependent normalisation/noise constraint.

### 08:25 UTC: complete-stream and code-diversity audits prepared

`audit_streams.py` independently compares all 13 saved checkpoints in each of the
18 fixed final models: dedicated noise RNG state, sampler RNG/order/offset,
accumulated sampling hashes, and exact Adam update counts. This strengthens the
first-64-draw pairing audit without changing any training source.
`code_statistics.py` measures label-free hard-code diversity on the 512 independent
goal images with equal image weighting: repeated slots, symbol entropy, ordered
and bag code entropy, and conditional slot-order entropy. The shared additive
interpreter can encourage redundant slot use; these descriptive quantities test
that possibility without calling redundancy a task error or assigning factors to
slots. Both audits are prepared before complete all-seed result inspection and
will preserve every seed, including the collapsed pooled model.

### 08:26 UTC: normalised-logit prior narrows the theoretical novelty

Wei et al., *Mitigating Neural Network Overconfidence with Logit Normalization*
(ICML 2022), <https://proceedings.mlr.press/v162/wei22d.html>, Proposition 3.3 and
Appendix C already derive a class-count-dependent cross-entropy lower bound
\(\log[1+(K-1)e^{-2/\tau}]\) for unit-L2 logits scaled by \(1/\tau\), and discuss
optimisation difficulty from that bound. Our centred unit-variance bound is tight
and materially sharper for this constraint; the general fact that normalisation
limits softmax confidence is established prior, not a new finding.
The anonymous ICLR2023 *NormSoftmax* manuscript, Equation 9,
<https://openreview.net/references/pdf?id=9dghs27pz>, explicitly relates zero-mean
variance normalisation to LogitNorm at \(\tau=K^{-1/2}\). Its finite cap changes
semantics; the equivalence is stated for the unbounded-cap variant. The specific
application here is the interaction with unit Gumbel noise and vocabulary
ablations, not invention of normalised logits or temperature/noise separation.
No claim of priority follows from this bounded literature search.

### 08:29 UTC: bounded frozen noisy-validation protocol

Root approved a CPU-only readout to separate modal code disagreement from task
impact. Before complete all-seed inspection, the request in
`runs/visual-nli-noisy-validation-20261203-v1/request.json` fixes 1,024 new-bank rows:
two per each of 512 goal images, selected by a namespace-plus-row-ID hash without
using targets or outcomes. All 18 final models receive the same eight Gumbel draws
per goal (one programme reused on its two boards), draw seed 2026120317. Compare
noiseless soft, noiseless hard/MAP, noisy soft, noisy hard at endpoint temperatures
0.5/0.5. Twelve original models trained with noisy-soft forwards, six adaptive
models with noisy-hard forwards. Cache only new-bank logits and candidate features;
parameters and direct/cached inference equivalence are checked.

Uncertainty is a paired bootstrap over 64 goal categories, retaining all eight
views, two boards and eight draws within each category (2,000 replicates, seed
2026120318). All three independently trained seeds remain separate. These intervals
describe finite input/noise variation conditional on a fitted model; they do not
turn repeated draws into independent training replicates or establish training
causality. `noisy_validation.py` preserves all predictions, NLL and exact draws.

### 08:37 UTC: prospective repetition/noise hypothesis

Root and visual worker independently propose that independently sampled slots may
act as a finite histogram of a soft code distribution. If several slots share a
modal symbol, deterministic MAP can erase submodal information while noisy hard
samples retain it through counts. Before inspecting the queued task-noise results,
we predict that noisy-hard may outperform MAP-hard especially for programmes whose
four MAP symbols are identical; this is not guaranteed. Retain the full aggregate
and stratify the paired difference by that pre-outcome code property. Also compute
mean pairwise Jensen–Shannon divergence between the four deterministic slot
distributions on all 512 permitted independent goals: equal argmax is weaker than
equal distributions. This is a diagnostic of information use, not an intervention
establishing the cause of training convergence. No additional training.

### 08:41 UTC: all 18 resident models and frozen-noise diagnostics complete

All 12 original fixed endpoints, all six adaptive hard-forward endpoints and their
independent-bank assessments completed. The guarded ancillary queues passed;
`full-stream-audit.json` independently verifies 234 saved checkpoints (13 per
model), matching noise/sampler states within each seed and exact Adam counts.
On the independent image bank, hard accuracy mean ± between-G sample SD is whole
94.10 ± 1.33%, slot-specific 94.31 ± 1.99%, shared 82.59 ± 0.62%, pooled
64.93 ± 43.94%. The pooled failed seed remains included. Shared soft accuracy is
93.08 ± 1.57%: a reproducible 10.48 percentage-point hardening gap. Old OOD hard
means are 67.90%, 76.92%, 64.91%, 53.84% respectively, with substantial seed
variation and prior development exposure. There is no shared-dictionary hard
competence win. Same-capacity pooled comparison is unstable because of its retained
failure; untied comparison changes order information and parameter count.

The shared adaptive hard-forward changes improve new-bank hard accuracy in all
three paired seeds by [5.03, 3.33, 4.83] points, mean 4.40 points, to
[87.63, 86.54, 86.81]%. They remain below whole-message competence. OOD effects
[+12.50, −15.92, +11.72] points are not consistently positive. Pooled hard-forward
new-bank values are [89.54, 88.83, 90.41]%; the large mean gain primarily reflects
avoiding the failed relaxed seed, not a gain in every seed. All endpoints and raw
contrasts appear in `hard-forward-followup.json`.

Repeated hard symbols are a concrete correlate: original shared models emit four
identical MAP symbols on [78.52, 84.96, 73.83]% of new goals; their mean distinct
symbols per programme are only [1.217, 1.158, 1.277]. Whole-message corresponding
repeat rates are [0, 3.13, 0]%, with about 3.45–3.70 distinct symbols. Shared
hard-code entropy is 4.23–4.50 bits, versus whole 5.52–5.63 bits. Shared and pooled
have identical ordered/bag empirical entropies on these goals, so extra slot-order
information is not observed there. The shared ID same-board oracle ceiling is
87.81%, compared with 95.23% soft accuracy: at least 7.42 points of its 10.32-point
ID hardening loss cannot be repaired by any deterministic hard-code interpreter
on those observed inputs. On new bidirectional boards the ceiling is 97.50%, so
most of that accuracy deficit is residual rather than unavoidable code ambiguity.
These are empirical conditional bounds, not guaranteed achievable accuracies.

The prospective noisy-hard rescue hypothesis failed: all three relaxed shared
models perform worse with noisy hard programmes than MAP hard programmes, by
[5.03, 4.33, 5.58] points overall and [2.92, 2.66, 2.31] on repeated-MAP goals.
Non-repeated goals lose [12.73, 13.80, 14.79] points. Shared hard-forward repeated
strata lose only [0.65, 0.62, 0.43] points, still no positive rescue. The smaller
conditional damage is compatible with redundancy but does not establish why the
models learned it. Shared noiseless slot JS divergence is only
[0.0477, 0.0225, 0.0418] bits versus whole [0.9205, 0.8340, 0.9170]: distributions
are nearly repeated, not just their argmax. Shared noisy-soft accuracy remains
[89.23, 89.95, 87.40]%, above MAP-hard [82.32, 83.01, 81.45]%; preserving soft
amplitudes matters in this frozen counterfactual. Exact draws, predictions, NLL,
category-paired bootstrap intervals and failed prospective prediction are retained
under `runs/visual-nli-noisy-validation-20261203-v1/`. None of this isolates a
causal effect of noise during training.

The code-level symmetry is explanatory context, not a causal result: pooled
scoring depends only on the mean slot embedding and therefore supplies identical
loss gradients to each programme-slot distribution before G's separate softmax
Jacobians/noise. Shared additive scoring has equal such gradients when slot
embeddings coincide. Distinct slots in the actual training computation need not
have identical gradients. No noise-removal or symmetry-breaking training was run.

All primary/ancillary figures have PDF, titled PDF, CSV and PNG counterparts.
`predicate_report.py` received a layout-only colourbar repair after visual review;
its scientific values are unchanged. `supplementary-source-audit.json` binds that
rerender and the separate prospective strata/JS analysis. Complete fresh-D
acquisition remains queued behind the independent NLI replication; no fresh-D
result is claimed here.

### 08:43 UTC: D-side gradient identity guard

A double-precision numerical guard now checks that pooled D gives identical
loss gradients to all q slots for arbitrary slot distributions, and shared D does
so when the slot distributions are equal. It freezes D parameters and differentiates
only its input q; this does not assert equal gradients after separate G softmax
Jacobians/noise or establish a causal explanation for learning. All eight focused
visual guards pass (0.88 seconds). No bound training implementation changed.

### 08:47 UTC: redundancy/noise prior and unlaunched causal control

Vital, Sardinha and Melo, *Implicit Repair with Reinforcement Learning in Emergent
Communication* (AAMAS2025), <https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2115.pdf>,
report noise-induced redundancy in a referential communication game. In contrast,
Klamra, Keur and Alhama (IJCNLP2025),
<https://aclanthology.org/2025.ijcnlp-long.168/>, find that erasure/deletion noise does
not increase redundancy and can improve compositionality. Noise-induced redundancy
is therefore neither a new claim nor a universal effect. Our candidate mechanism
is narrower: shared additive interpreter symmetry plus this specific normalised
Gumbel interface and its hardening gap.

An unlaunched next causal control was suggested to root: shared/pooled hard-forward
training with noise amplitude zero, retaining identical consumed random draws,
all three seeds and every other recipe choice. This would separate deterministic
architectural symmetry from adaptation to noisy slots. It competes with remaining
GPU work, so no new job or approval is implied; the original36 fresh-D cells and
independent audits remain priority.

### 08:50 UTC: zero-noise hard-forward control approved conditionally

Root approved preparing shared/pooled × three seeds with Gumbel amplitude zero,
otherwise exactly the previous hard-forward recipe. `run.py` now accepts optional
`gumbel_noise_scale` (default1 follows the identical old path); every random draw
is still consumed and hashed, then multiplied by the declared scale. Nonfinite
or negative scales fail. The new config is
`configs/visual_nli/noiseless_hard_forward_20261203.json`, with immutable prepared
source at `runs/visual-nli-noiseless-hard-forward-20261203-v1`. All eight focused
guards pass0.83s. No previous running source snapshot changed.

Full launch is conditional: first complete all36 primary fresh-D cells, then a
GPU1 resource preflight and conservative full-six-plus-audits ETA must fit11:30UTC.
If it cannot, retain the proposed but unlaunched comparison; do not shorten its
24k budget or omit a seed. This adaptive experiment tests contribution of training
noise to repetition/hard competence. It is not a new claim that noise can induce
redundancy and will not establish transferable semantics on its own. No new fresh
consumer acquisitions are added for these six models.

### 08:54 UTC: deferred two-worker deadline gate registered

Root approved two GPU1 workers only after all36 primary acquisitions finish.
`noise_control.py` runs paired512-update shared/pooled preflights, checks inherited
initialisation/draw hashes, and projects three24k waves from the slower measured
median update time with25% margin,60seconds overhead/wave and8minutes of audits.
It refuses full launch if completion would exceed11:30UTC and also waits for an
explicit recorded ETA notification to root before starting the first full wave.
No preflight state is inherited. `noise_training_report.py` compares all six
endpoints with unit-noise STE, verifies all13 saved RNG/sampler states per pair,
and reports accuracy/repetition/slot-JS contrasts with every seed retained.
Training and postprocessing sources have separate immutable bindings. Only the
waiting supervisor has launched; its PID/command are in `gate-launch.json`.

### 08:56 UTC: optional postprocessor layout rebinding before execution

Seed colours in the planned noise-comparison plot were made consistent across
both arms. The original report source/postprocessing binding are retained. The
postprocessor was first edited while gate2012547 was waiting; recognising that
its startup check had used the previous binding, we stopped that verified waiting
gate before any optional preflight or training and rechecked the new binding under
replacement waiting supervisor2016670. Exact old process identity and
interruption reason are in `gate-interruption-before-preflight.json`; original
launch/log remain. Training source/config and all primary jobs are unchanged.

### 09:08 UTC: fresh-D mechanistic prediction before shared acquisition outcomes

The first two whole-G fresh-D cells completed in102.36/102.20seconds, each8192
updates with G unchanged; no shared-G acquisition result has been inspected.
The shared hard-code ceiling is high on new bidirectional boards (97.50%) but low
on original ID boards (87.81%). We therefore predict that a fresh D trained on
hard codes may recover some shared-G bidirectional competence by learning each
collided code as a set of possible categories, while original ID remains bounded.
This is an interpretation to test against all predeclared cells, not a change to
training/evaluation or evidence that an arbitrary decoder attains the oracle.
The fixed same-D acquisition remains primary; no seed selection is permitted.

### 09:12 UTC: connection to the earlier library-compression question

The user previously distinguished a large nominal programme vocabulary from a
small number of actually emitted hard symbols. The normalised-Gumbel bound makes
this distinction experimentally consequential: post-hoc lossless dictionary
compression of emitted hard codes preserves the trained predictor, whereas
shrinking the logit dimension changes attainable stochastic concentration under
unit-variance normalisation. An overcomplete logit space may supply useful norm
geometry while the used hard library stays small. This links earlier symbol-use
penalties/compression ideas to the vocabulary/noise confound; it is a hypothesis
about optimisation, not a demonstrated cause of earlier small-vocabulary failure.
A future matched vocabulary × noise/normalisation study would be needed.

### 09:19 UTC: supplementary fresh-D context readout prepared

After the first complete Gseed0 set, `acquisition_context.py` was prepared to
report every fixed cell on ID-goal/ID-board, ID-goal/OOD-containing-board, OOD-goal
and both-target-directions groups. It only reads existing predictions and evaluator
sidecars, preserves the full aggregate and averages D seeds within each G. This
is a supplementary diagnostic, not a new primary endpoint or neural fitting. The
first shared-Gseed0 cells show partial new-bank recovery (83.70–85.45% versus
resident82.60%) and approach their ID hard-code ceiling; all other Gseeds are
still running, so no aggregate conclusion is drawn from that prefix.

The existing noisy counterfactual also cautions against using modal agreement as
a task bound: whole-model four-symbol exact agreement is only15.89–20.92%, while
noisy-hard task accuracy is80.42–84.90%. Shared exact agreement10.23–12.08% coexists
with75.87–78.67% task accuracy. Changed codes can remain behaviourally adequate on
these boards; this is not proof of global synonymy or context-independent meaning.

### 09:30 UTC: unchanged symbol-edit probe planned for optional endpoints

If the optional zero-noise six-run campaign passes its resource gate, apply the
already implemented position-free A→B symbol-substitution probe to all six final
models as well as its queued fixed-overwrite analysis. Fit/evaluation partitions
and rule classes remain exactly those of the original18-model diagnostics. This
is declared before any optional preflight or endpoint, adds no neural fitting,
and fits within the reserved eight-minute audit window. It will run from the
existing frozen postprocessing snapshot without modifying the waiting supervisor.

### 09:34 UTC: frozen-noise baseline and historical alphabet clarification

All36,864 deterministic CPU baseline predictions (18models ×2conditions ×1024
selected rows) exactly match the saved full-bank GPU predictions; maximum NLL
roundoff difference is5.08e−5. `audit-cpu-gpu-baseline.py` and its source hash are
retained beside `cpu-gpu-baseline-audit.json` in the noisy-validation namespace.
Root also clarified the historical NLI compression evidence:512 nominal symbols
to16 active hard symbols had75k exact predictions;13 refers to a rewrite-based
executable dictionary with one ID regression, not the emitted alphabet. The
nominal-versus-active-vocabulary hypothesis above does not depend on substituting
those different counts.

### 09:47 UTC: all36 fresh consumers complete; numerical tie exception retained

All36 fixed8192-update acquisitions completed and the original verification passed:
G frozen, fresh D/CNN/Adam, paired initialisation and full sample streams, no missing
cells. New-bank means (three independent G seeds; three D seeds averaged within G)
are whole93.760%, slot-specific93.717%, shared83.998%, pooled65.400%. Shared improves
only1.406pp relative to its resident D on this bank; ID reaches87.693%, near its code
ceiling. In the supplementary new-bank context split, shared ID-target/ID-board
accuracy rises84.516→87.266%, while OOD-target accuracy falls69.982→60.494%. This is
not an acquisition or OOD advantage and is not a compute-matched continuation.
The collapsed pooled Gseed2 remains near chance with fresh D, as expected from its
constant hard code. Every failed seed remains in the aggregate.

Two ancillary ceiling supervisors failed their strict ideal-deterministic bound
assertion. Investigation found only pooled Gseed2/Dseeds1,2 old-ID accuracies exceed
the832/5824 oracle ceiling by one/two correct rows. Saved GPU predictions vary
within seven groups of exactly identical candidate-image IDs and hard codes in
each cell; the scores are effectively tied (NLL≈ln7). Frozen CPU float32 and
float64-head replays both give exactly832/5824, as does evaluating one representative
per identical-input group. This is consistent with numerical argmax variation,
not recovered information from the constant code. The original primary arrays and
accuracies are untouched. `numerical-tie-audit.json` and its exact script are retained
in the fresh-consumer root; failed supervisor ledgers/logs are retained. Revised
ancillary reports explicitly require that audit for these exceptions, retain the
signed residuals and do not interpret the tiny bag-ceiling excess as reliance on
slot order. No other consumer×partition ceiling violation was found. Sources and
hashes are in `ancillary-source/` and `ancillary-binding.json`.

The zero-noise adaptive intervention passed its paired512-update gate (16.61/16.47s,
790.46MiB each), including identical initial tensors and first64 consumed-noise
hashes versus unit-noise controls. The conservative three-wave projection including
audits was37.6min, finishing by10:16UTC. Parent was notified before releasing the
six full24k runs at09:38. Intermediate shared-seed0 hard-ID competence is promising,
but no endpoint, OOD or all-seed conclusion is drawn before the fixed final results.

A saved-array layout check further localises all near-tie prediction variation to
the final192-row evaluation batch versus the preceding256-row batches: within each
batch-size class identical board/code inputs give identical predictions. There
are17/13 changed predictions, with net1/2 extra correct rows. The exact script,
source/prediction hashes and witnesses are retained in
`numerical-tie-batch-layout-audit.json`; this remains an ancillary diagnosis and
changes no reported primary accuracy.

### 09:53 UTC: requested frozen category-information report

Parent requested category information alongside repetition and distinct symbols
for all six zero-noise endpoints. The existing code-statistics helper is label-free;
`noise_category_report.py` reuses its entropy calculation but explicitly reads
only evaluator-side category metadata and the already saved new-bank hard codes.
It reports empirical plug-in \(I(C;Z)\), \(H(Z\mid C)\), \(H(C\mid Z)\), and
majority-category oracle accuracy for both ordered programmes and bags, equally
weighting64 categories×8 goal views. These are finite-bank descriptive statistics,
not held-out decoding or evidence of invariant semantics. Synthetic perfect,
constant and nuisance-code entropy identities passed before running the report.
All12 matched unit/zero-noise STE models will be retained; no neural fitting or
additional training is authorised or performed. The source is separate from the
immutable running training/postprocessing snapshot.

### 10:04 UTC: all six zero-noise endpoints and frozen probes complete

All six fixed24k zero-noise hard-forward runs completed. The paired report verifies
identical initial parameters, full sample order, consumed-noise hashes and all13
saved RNG/sampler checkpoints against the unit-noise STE controls; Adam ages are
exact. All new-bank assessments, guarded overwrite analysis, unchanged A→B symbol
substitutions and empirical category-information reports completed. The first
background launch of the final ancillary supervisor disappeared before writing
status; its empty log/absent-process observation is retained in
`final-frozen-audits-launch.json`. The identical replacement (PID2196016, execution
session53306) completed normally. Training supervisor2016670 was unaffected.

Means across the three independent G/D training seeds:

| Architecture | Noise | Hard ID | Hard old OOD | Hard new bank | Four identical symbols | Distinct symbols/programme | Empirical category–bag MI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | 1 | 89.612% | 67.676% | 86.993% | 71.549% | 1.285 | 4.334 bits |
| Shared | 0 | 99.971% | 67.611% | 96.665% | 11.263% | 2.217 | 5.814 bits |
| Pooled | 1 | 91.335% | 70.443% | 89.594% | 66.341% | 1.337 | 4.492 bits |
| Pooled | 0 | 99.674% | 68.848% | 96.687% | 12.956% | 2.179 | 5.668 bits |

All six paired noise-removal comparisons improve ID/new-bank hard competence and
reduce repetition. Shared zero-noise hard-ID seeds are99.966/100/99.948%; its
new-bank seeds are96.664/96.794/96.537%. This is a substantial competence repair.
However, old-OOD changes have mixed signs and the mean does not improve. A retained
saved-array context decomposition (`audit-noise-context.py` with source hash and
`noise-context-audit.json`) confirms new-bank gains are dominated by ID targets:
shared ID-target/ID-board89.030→99.926%, ID-target/OOD-board88.960→98.940%, OOD-target
72.793→74.719%. The last group's paired seed changes are−5.98/+8.06/+3.70pp. Pooled
OOD-target mean77.943→77.670%, also mixed signs. New images are not new semantic
families, and this intervention is adaptive development, not a new confirmatory
benchmark.

The simpler interchangeable-component hypothesis remains unsupported. On the
unchanged held-context A→B symbol-substitution probe, shared bag-calibrated target
selection is5.599/7.422/2.734%, versus random3.277/4.488/2.956%; pooled is
10.851/6.293/6.424%, versus5.477/5.126/3.872%. Fixed-overwrite shared performance is
13.759/16.276/15.495%, while supplying the target G code yields94.705/94.141/94.661%
over the same trials (ID positive control≈100%). These restricted code-equality-
fitted probe families do not rule out every possible abstraction, but repaired
competence clearly does not establish portable factor edits, control flow or
higher-order grammar.

Final figure sources are `noise-training-comparison.json`,
`noise-category-information.json`, `symbol-substitution-summary.json`, and
per-model `edits.json` in `runs/visual-nli-noiseless-hard-forward-20261203-v1/`.
Figures `noise-training-accuracy`, `noise-training-repetition`,
`noise-category-information`, `symbol-substitutions`, and `causal-edits` each have
plain/titled PDFs, CSV and PNG. The main accuracy, category-information and
substitution PNGs were visually inspected. All primary predictions/failures are
retained, including the collapsed earlier pooled seed. No additional training
was launched.

Narrow publication interpretation: a learned interface's normalisation/noise and
deployment choices can alter its hard-code information and competence without
producing reusable semantics. The paired intervention establishes a contribution
of noise within this normalised recipe, not that the analytical bound alone is
the cause. Noise-induced redundancy, module execution, STE and normalised-logit
confidence limits have prior art; none is a standalone novelty claim. No whole-
message zero-noise control was trained, so architecture superiority is not shown.
The shared mechanism is commutative predicate-score accumulation, not a learned
loop. The earlier prospective noisy-hard rescue hypothesis failed and remains in
the record. A stronger next claim would need matched whole-message/noise controls,
independent tasks and successful held-context component interventions; these are
unlaunched future work, not omitted conditions filled by interpretation.

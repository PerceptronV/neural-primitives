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

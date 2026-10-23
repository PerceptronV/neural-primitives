`experiments.interventions` runs frozen-interface controls with matched consumer
initialisations and data order. `symbolic(checkpoint, data_dir, output, config,
final=False)` loads and verifies a symbolic checkpoint and invokes fresh-consumer
acquisition. Its configuration declares `training`, `learner_seeds` and a list of
`conditions`, each with `kind`, optional `name` and `seed`. Final learner seeds
must be distinct from training and development namespaces. The generic
`run_acquisition_interventions` accepts either symbolic or manipulation records.

Supported conditions are:

- `identity`: unchanged hard programs.
- `rename`: one consistent vocabulary bijection. The symbolic reserved skip ID
  stays fixed because its architectural semantics are not exchangeable with
  ordinary token embeddings. Manipulation symbols have no reserved skip ID.
- `whole_program`: a bijection over distinct programs in the frozen training
  catalogue. Variable-length NEO programs are permuted within active-length
  groups, retaining their masks and declared channel dimensions. Unseen query
  codes are recorded as coverage failures; they are neither fitted nor dropped.
- `swap_slots`: exchanges two slots where both are active, retaining prefix masks.
- `remove_slot`: replaces one slot with a fixed symbol. This is a constant-slot
  information ablation, with the original dimensions and length retained.
- `no_code`: one constant code and one full-length mask for every input. Unlike
  replacing token values alone, this also removes NEO's length information.
- `random`: fixed-length IID hard tokens from a deterministic hash of producer
  evidence and the declared control seed. It is a stable arbitrary evidence map,
  not a collision-free information-preserving transformation.
- `shuffle_codes`: permutes code assignments among unique training evidence
  records. Unseen evidence deterministically samples from that same fixed training
  catalogue by hash. This changes the association with intent; collisions and
  extrapolation behaviour are part of the control. `shuffle_known` instead fails
  on unseen evidence.

All catalogues are fitted to `train_fit` evidence only. Query targets never fit a
map. Programs, masks, alphabet and length bounds are checked. The recoding
specification and training catalogue digest contribute to the exported producer
hash, so an acquired consumer cannot silently be attributed to another recoding.
The output retains catalogue coverage, failed conditions, seeds, every completed
learning curve, consumer checkpoints and supported-operation FLOPs. A condition
with incomplete coverage is not successful evidence merely because the suite
finished. Whole-code conclusions apply only to the finite covered set.

`physical(checkpoint, manifest, training_directory, validation_directory, output,
config)` supports `mode: resident` for a frozen-pair causal intervention and
`mode: acquisition` for fresh ACT learning with closed-loop evaluation at each
checkpoint. The default scene split is `val_id`; final splits must be explicitly
selected. It binds the policy checkpoint, scene declaration, demonstration
collections and fit normalisation. Each condition uses the same predeclared
scenes and independent full-frame exemplar seeds. Resident intervention evaluates
an existing policy's response to altered codes; acquisition asks how a new policy
learns those codes. These are different estimands. Whole-code physical coverage is
checked on all declared exemplar inputs before resident rollout.

`collect_factor_probes(producer, manifest, output, partition='val_id', renderings=4,
seed=0, probe_path=None, training_families=None)` renders multiple independent RGB
views with the real MuJoCo exemplar renderer, preserving fixed camera scale. It
records code IDs, image hashes, rendering seeds, categories and scene identities.
The learned producer receives RGB only; factor labels are evaluator metadata.
Training/development data select slot-to-factor tables. When there are fewer
slots than factors, independently selected slots may be reused, so a holistic
one-slot code remains analysable. Final ID/OOD evaluation requires a previously
saved probe, the same frozen producer and scene declaration, and disjoint final
record identities. The saved probe is applied unchanged.

These diagnostics report augmentation agreement, category collisions and factor
prediction. They do not establish that factorisation caused acquisition gains.
Tests cover reversible recoding, variable lengths, unknown-code failures, paired
seeds, fixed masks, checkpoint workflows and frozen probe use. The physical
intervention orchestration test uses a mocked rollout; it is not evidence of
physical policy competence. Novel mechanisms and cross-modality extensions remain
deferred as declared in SPEC.

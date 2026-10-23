The manipulation representation controls are constructed by
`models.manipulation.factory.build_manipulation_pair`. The default
`learned_exemplar` uses the trained bottleneck producer. `direct_exemplar` supplies
all 64 CNN spatial tokens, each of width 256, through a continuous interface.
`privileged_oracle` supplies the three four-valued ground-truth factors and is an
explicit upper bound. Its adapter requires `oracle_factors`; primary records and
the ordinary adapter supply only RGB exemplars. `frozen_vq` uses a separately
pretrained, permanently frozen VQ producer and the ordinary independent ACT
consumer. The aliases `learned`, `direct`, `oracle` and `vq` are accepted.

The frozen VQ baseline is a generic reconstruction representation. A randomly
initialised CNN maps a full RGB128 exemplar to \(L\) latent vectors. Each is
assigned to the nearest of \(V\) learned codebook entries. A decoder reconstructs
the image from these vectors. Its declared objective is
\[
\mathcal L=\operatorname{MSE}(\widehat x,x)
+\operatorname{MSE}(e,\operatorname{sg}(z))
+\beta\operatorname{MSE}(z,\operatorname{sg}(e)),
\]
where \(z\) is the encoder output, \(e\) is its selected code vector and
\(\beta=0.25\) by default. Reconstruction uses an identity straight-through
estimator for the encoder. The codebook is an optimiser parameter, with no EMA
mutation. No category factors, actions or success rewards enter this objective.
The corpus consists of successful expert episodes because that is the shared
policy data allocation; success labels select the corpus, not a loss target.

`experiments.representation.train(config, train_directory, validation_directory,
output)` uses the policy runner's checksum-verified scene allocation.
`pretrain_records` also accepts an existing lazy `DemonstrationRecords` allocation
for tests and internal workflows. Only `train_fit` is accepted. It reads the
`exemplar` archive key, chooses the first episode per scene family, and deduplicates
identical RGB hashes. It never calls behavioural-cloning batches or reads scene,
state or action arrays. Input RGB is divided by 255, with no fitted image
statistics. The checkpoint includes the policy normalisation provenance for
binding to subsequent policy runs, selected family/file/pixel hashes, the exact
loss weights, fixed update budget, measured supported-operation FLOPs and the
initial and final model hashes. Selection is the final fixed-budget update; no
validation score selects representation weights.

`load_frozen` verifies the checkpoint weight hash and can bind scene declaration,
training collection, fit families and allocation seed. `FrozenProducer` keeps the
entire encoder, codebook and reconstruction decoder in evaluation mode with all
parameters frozen. Its output contains only hard one-hot IDs and the active-slot
mask. Its reconstruction decoder is retained for provenance and never given to
the consumer. The factory accepts either a checkpoint path or the embedded
checkpoint payload, allowing policy reload without the original file. The
policy must record and count representation pretraining compute separately.

A frozen or oracle producer cannot be optimised by the explicit acquisition
objective; both controls remain valid for training or evaluating independent
consumers. Architecture tests establish finite encoder/codebook/decoder gradients,
hard export, state immutability, provenance rejection and checkpoint round trips.
These tests are not evidence of category separation or physical competence; no
full representation campaign has been run here.

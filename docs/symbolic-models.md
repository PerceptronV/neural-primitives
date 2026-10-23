# Symbolic model implementation

The symbolic package implements the proposal's typed sequence extensions. It does not reproduce either paper's published experiments. Shared modules supply mathematical attention, typed-observation embeddings, consumer-owned control embeddings and three executor forms. `SymbolicConfig` records every architectural choice; the factories are exported from `language_regularisation.models.symbolic`.

```python
from language_regularisation.models.symbolic import SymbolicConfig, build_symbolic_pair
config = SymbolicConfig(observation_vocab=110, max_observation_length=64)
producer, independent_consumer = build_symbolic_pair('nli', config)
program = producer(support_x, support_y)       # long tensors: B,S,T
logits = independent_consumer(query_x, program)  # B,T,observation_vocab
```

The actual observation vocabulary and padding identifier come from the data serializer. The example's vocabulary size is illustrative. Seq-v1 uses two encoder layers by default; set `encoder_layers=4` for DeepCoder. The shared benchmark defaults use width 128, eight heads, feed-forward width 512, two executor layers, 64 controls and at most 16 slots. A no-op is vocabulary entry zero, already included in the 64-symbol total. There is no EOS symbol: NLI exports all slots; NEO exports a support-selected prefix mask. Thus the NEO stopping length is part of the declared channel, and its capacity must include the length convention.

## Implemented families

NLI embeds each support input/output pair with shared observation embeddings, type markers and sinusoidal positions. Learned slot queries are prepended to each pair before a Transformer encoder. Slot representations are averaged across supports before applying the output head. This preserves support-permutation invariance and follows the paper's pre-head pooling, rather than averaging candidate programs. Query inputs and targets are absent from the producer API.

The `workspace` consumer retains an encoded input bank and a separate mutable bank, each of shape $T\times d$. Each token conditions a shared two-layer Transformer transition; state tokens self-attend and cross-attend to the retained input and control. This supplies sufficient fixed workspace for initial arguments and intermediate working values without source-program traces. Both adapted NLI and NEO use this same consumer. The extra input bank is an explicit extension of NLI's categorical state, and its memory and computation belong in resource accounting.

The `categorical` consumer is a separately labelled paper-shaped NLI control. Each recurrent state is a distribution over observation tokens. A transition re-embeds the distribution, predicts a candidate distribution, then mixes it with the previous state using the skip probability. Primary hard controls remain hard at the producer boundary; intermediate state is soft by default. `categorical_state='hard'` applies a hard-forward surrogate between steps. `channel='relaxed', sample_relaxed=True` enables relaxed Gumbel sampling in the producer and categorical executor during training; evaluation remains soft. These flags are explicit and are never called a hard channel. All-skip codes leave the input distribution unchanged.

The `whole` consumer cross-attends to all position-labelled program slots in one decoding pass. It has no sequential operator or no-op interpretation. Its execution work differs from a recurrent consumer's $L$ passes; the runner must report this difference and choose any compute-matching settings before comparisons.

`channel='continuous'` creates unrestricted real control vectors and a smooth linear conditioning projection. It has no categorical selector or discrete operator bank. Its dimension is not an information-rate match to the hard channel. Effective rate and capacity controls require separate experimental conditions.

The raw-specification baseline is `make_direct_predictor(config)`, whose forward arguments are `(support_x, support_y, query_x)`. It directly attends to the full grouped evidence and deliberately bypasses the Program bottleneck. It never receives the query target. This is a different information path, explicitly reported as an unbottlenecked conditional predictor.

## NEO ownership, induction and replay

`NEOProducer.reference` owns the complete resident workspace executor: input encoder, control embeddings, transition and output decoder. The programmer conditions on the current reference state and encoded support target, generates one control, and executes it before proposing the next control. Each prefix is scored using support reconstruction. Selection chooses the smallest loss multiplied by $\lambda^k$, with shortest exactly correct prefix taking priority. Ties select the earliest length. The default $\lambda=1$ adds no explicit length pressure.

For multiple supports, one candidate is induced per pair. Each candidate is replayed on every support input by the reference, and mean masked support NLL selects the winner. Ties use shorter code, then original support index. These operations are support-only. Diagnostics report the scores, selected support index, active lengths and reference transition-call count. They are not consumer inputs. Calls are counted per example for candidate scoring, even when execution is batched.

Grounding is the latent squared distance to a detached decode/encode round trip, averaged over the selected prefix. The live training state is not replaced. `hard_grounding=True` replaces intermediate states only during evaluation, including replay, and raises during training. The caller must declare this intervention. This typed workspace and grounding reduction are adaptations, not original-domain defaults.

The adaptation's default `detach_reference_state=False` lets query and acquisition gradients reach the reference trajectory through subsequent proposals. The source's `current.detach()` behaviour is available as `True`, but leaves no such gradient path. A pure NEO joint baseline must replay the support-derived program through `producer.reference` and optimise the shared parameters once. This trains the resident execution system with query task loss. Factory-created consumers are independent and are used for acquisition. A model in which an external consumer is trained while the detached reference receives no task signal is not a valid substitute for resident NEO training.

`producer.auxiliary_loss(program, objective='task_only')` returns zero. `grouped_with_grounding` adds the configured grounding term. `ungrouped_reconstruction` returns support reconstruction plus grounding and is the separate original-style objective control. The adapter has no VQ codebook objective: its categorical head is an explicit change from the released VQ architecture. Original NLI controls use `nli.objectives.leave_one_out` and `token_reuse_loss`; the latter implements Appendix H's expected unique-token count across batch and slots. They are not added to the pure joint objective.

## Frozen interfaces and derivatives

Call `.eval()` then `.export(support_x, support_y)` to obtain a detached Program containing only values, mask and channel. Hard values are one-hot. The consumer projects those symbols using its own newly initialised parameters. No reference embeddings, logits or states cross the boundary. A relaxed export remains labelled relaxed; it must not be assigned the hard channel's bit budget.

Every attention operation uses explicit matrix products, softmax and projections. There are no fused attention kernels, running statistics or forward-time buffer updates. This supports `torch.func.functional_call` with second derivatives through independently initialised consumers. Sinusoidal position tables are fixed buffers. Tests verify hard exports, deliberate probability leaks, parameter/storage independence, immutable forward execution, support selection ties, no-op behaviour, inactive suffixes, reference gradients and differentiable inner updates.

`guards.assert_independent` rejects shared parameter or buffer storage; `state_snapshot` and `assert_unchanged` detect mutation. These model tests establish implementation properties. They do not establish resident competence, learned compositionality, or an acquisition advantage. Those require the registered data and scientific gates.

A trained categorical consumer also accepts an explicitly labelled `relaxed` Program for secondary support-only search. Declaring the same probability vector `discrete` raises the hard-channel guard. Continuous Programs cannot use the categorical projection, and this secondary path does not change the hard producer's outputs or primary reporting condition.

The optional original-objective NEO control sets
`neo_quantizer: normalized_vq` and `neo_vq_commitment_weight: 0.25`. Its programmer
predicts a normalised vector. The codebook lives entirely under
`producer.reference.control`. Training samples categorical assignments from
negative normalised squared distances at the declared fixed temperature;
evaluation takes the nearest code. The internal reference trajectory receives
the quantised vector with an identity STE. Export and replay contain only hard
symbol IDs. The selected terminal step contributes the codebook MSE and weighted
commitment MSE to ungrouped reconstruction and configured grounding.

This option retains the benchmark adapter's reserved skip symbol, grouped
support-selection machinery and typed workspace. Its codebook uses optimiser
updates, as in the pinned source GridWorld quantiser, rather than the arithmetic
adapter's EMA. Temperature annealing, original domain architectures, losses and
training schedules are not reproduced. The categorical primary default remains
unchanged. The VQ option is restricted to the original-objective control; it must
not be labelled task-only or inserted into the primary acquisition-gradient
comparison. Independent replacement consumers always create their own embeddings.

The separate E6 condition uses
`make_reference_io_consumer_factory(producer, consumer_config)`. Each learner
starts with a detached, independently stored copy of the reference observation
embedding and affine output readout, including its bias. Those three tensors stay
frozen. Reference attention blocks, code embeddings, transitions and optimiser
state are not inherited; they are initialised afresh. Width, observation
vocabulary, padding, channel dimensions and maximum program length must match,
and this implementation requires the workspace consumer. The factory records the
source producer hash and the exact frozen tensor names and rejects a producer
changed after factory creation. This is explicitly labelled representation
inheritance, not complete consumer replacement.

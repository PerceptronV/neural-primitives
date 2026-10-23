# Shared implementation API

`common.interfaces.Program(values, mask, channel)` is the only transmitted object. Values have shape B,L,V for discrete or B,L,D for continuous; mask is bool B,L. Diagnostics never enter consumers. Consumers own embeddings. Producers subclass Producer; consumers subclass Consumer.

Symbolic producer `forward(support_x, support_y)` receives long tensors B,S,T and returns Program. Consumer `forward(query_x, program)` receives long B,T and returns logits B,T,observation_vocab. Tensor batches use keys support_x, support_y, query_x, query_y; metadata stays out of model inputs.

Manipulation producer `forward(exemplar)` receives B,3,128,128. Consumer `forward(scene, state, program)` receives B,3,128,128 and B,7, returns B,H,7. Tensor batch keys exemplar, scene, state, actions, valid_mask.

Domain adapters in training invoke these APIs; functional_call replaces consumer parameters for differentiable inner optimisation. Modules must support higher-order derivatives (disable fused attention paths if necessary) and must not mutate state in forward.

The separately labelled `compact_cvae` manipulation consumer extends the call to `forward(scene, state, program, actions=None, valid_mask=None)`. During training with action targets it returns `(predictions, mu, logvar)` for masked reconstruction plus KL; during evaluation it always returns `B,H,7` with zero latent and ignores targets. The adapter owns the KL coefficient. Posterior action targets are training supervision, never inference evidence. Factory-created consumers carry declared `execution` settings used by physical rollouts; temporal averaging aligns the current action endpoint and resets per scene. Exact meta-updates scope the math attention backend inside checkpoint recomputation as well as the forward objective.

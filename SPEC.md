# Learned symbolic interfaces as an objective for fast learning

*Research framework, three experimental programmes, and discussion record — 22 October 2026*

## 1. Scope and central question

Can a model turn its experience into a discrete interface through which independently initialised models learn useful behaviour more efficiently?

The proposal is to optimise the interface for the learning curves of replacement learners. A successful encoder–decoder partnership is insufficient: the interface should remain useful when the original decoder is discarded. The main empirical questions are whether this pressure produces reusable structure, whether discreteness or sequential execution contributes, and whether the benefits extend to unseen combinations or genuinely new mechanisms.

Three settings make different aspects of this question testable:

| Setting | What the code describes | What a replacement learner learns |
| --- | --- | --- |
| Visual-exemplar object manipulation | The requested colour–size–shape category | Scene-conditioned joint actions using the goal code |
| NLI extension | A transformation inferred from a specification of input–output examples | How to execute the generator's programs on query inputs |
| NEO extension | A transformation inferred through interleaved proposal and execution | How to replay the resulting programs with an independently learned executor |

The manipulation task uses a visual exemplar to encode intent and a separate scene image for action selection. The original strict image bottleneck is retained only as historical motivation; the current code describes the goal, not the complete scene.

**Benchmark decision, 22 October 2026.** Both the NLI and NEO extensions will use the same two domains: sequence transformations and DeepCoder integer-list programs. Section 9.6 is the authoritative data and evaluation specification. NEO's original grid, arithmetic and image experiments remain background, not additional core benchmarks. Section 5 specifies visual-exemplar manipulation with a YAM arm in MuJoCo, four colours, four sizes and four shapes, including a held-out eight-category corner and an alphabet/length sweep. Physical dimensions and control settings remain to be calibrated.

**Status.** This is an experimental framework, not a claim that its ingredients are novel. Statements about existing papers are cited. All experimental designs, proposed objectives and extensions below are proposals unless explicitly labelled as published results. No experiments have yet been run for this document. The code symbols have no supplied English meanings, operation labels or ground-truth program traces; the environment may nevertheless be generated using known factors or programs for evaluation.

## 2. The scientific motivation and constraints we want to preserve

The discussion began with three candidate properties of language: **discreteness, sequentiality and syntax**. The interest was not merely in giving a neural model another latent vector, but in whether a learned system of reusable expressions changes what the model can learn and generalise to.

The initial cube example asked whether a robot trained on cubes varying in colour and size could discover its own categories, use combinations of those categories to control behaviour, and succeed on unseen combinations. The three desired properties were:

1. The model discovers its own discrete abstraction while learning the task.
2. The abstraction supports combinations.
3. The invented interface contributes to generalisation, rather than merely naming clusters that already exist in a representation.

The subsequent objections sharpened the claim:

- **A discrete code is not automatically a language with useful syntax.** A decoder can treat an entire sequence as a lookup key.
- **Successful task execution does not establish reusable semantics.** A code can exploit the peculiarities of its original interpreter.
- **Categories alone are insufficient evidence.** Clustering in an autoencoder can arise without a useful system of compositional operations.
- **An arbitrarily powerful interpreter weakens purely architectural distinctions.** Many apparent language interfaces can implement the same bounded input–output functions.
- **A continuously embedded bank of discrete operations remains a discrete-choice system.** A continuous baseline should genuinely allow continuously varying controls, not simply soften a fixed operator choice.
- **Learning a code and training another model on it already has precedents.** The scientific target must specify which subsequent learning is improved and why.
- **Recombining supplied abstractions is not the core ambition.** The desired direction is learning useful operations or distinctions from experience. DreamCoder remains relevant, but its supplied executable starting primitives are a substantive difference [R13].
- **No language-capable initial model is required.** Train the core models from random initialisation; any pretrained perception component belongs in a separately labelled condition.
- **Avoid claiming that a handcrafted law has emerged when it was supplied as a loss.** Prefer broad behavioural tests and permit the learned representation to choose its own decomposition.

The latest refinement makes the functional claim explicit: a language is valuable here if it makes a specified population of new learners learn faster. This does not settle whether it has human-like syntax, nor whether it enables reflective theory revision. Those need additional evidence.

## 3. A general formalisation

### 3.1 Separate the generator's evidence from the executor's input

Let:

- \(u\in\mathcal U\): information available to the interface generator;
- \(v\in\mathcal V\): additional information independently available to the learner at execution;
- \(y\in\mathcal Y\): desired output;
- \(z\in\mathcal Z\): a message or program;
- \(q_\phi(z\mid u)\): the learned generator;
- \(p_\theta(y\mid v,z)\): the learner or interpreter.

The prediction model is

\[
p_{\phi,\theta}(y\mid u,v)
=\sum_{z\in\mathcal Z}q_\phi(z\mid u)p_\theta(y\mid v,z).
\]

For a hard deterministic interface this becomes

\[
z=G_\phi(u),\qquad \hat y=D_\theta(v,z).
\]

The strict factorisation is the special case \(\mathcal V=\{\varnothing\}\): all input-dependent information crosses the code. Conditional program execution retains a nontrivial query input \(v\).

For a vocabulary \(\mathcal A\) with \(V\) symbols and fixed length \(L\), set \(\mathcal Z=\mathcal A^L\). Variable-length programs use \(\bigcup_{\ell=0}^{L_{\max}}\mathcal A^\ell\), with an explicit stopping convention. Distinguish program length \(L\), learner updates \(K\), and physical control timesteps \(t\).

### 3.2 Specifications and task semantics

Let a task \(\tau\) specify a function \(f_\tau:\mathcal X\to\mathcal Y\), or a stochastic conditional distribution. A specification can be a finite collection

\[
S_\tau=\{(x_j,f_\tau(x_j))\}_{j=1}^{n}.
\]

Its logical interpretation is the set of compatible functions:

\[
\llbracket S_\tau\rrbracket
=\{f\in\mathcal F:\; f(x_j)=y_j\text{ for every }(x_j,y_j)\in S_\tau\}.
\]

An interpreter supplies semantics \(\mathcal I_\theta(z):\mathcal X\to\mathcal Y\). In the deterministic idealisation, fitting the specification requires

\[
\mathcal I_\theta(G_\phi(S_\tau))\in\llbracket S_\tau\rrbracket.
\]

But fitting \(S_\tau\) does not identify the intended function: several mechanisms can agree on a small specification. Generalisation must be tested on independent query examples and, where possible, designed disambiguating inputs. For noisy tasks replace exact satisfaction by likelihood or a tolerance criterion.

The task-conditioned factorisation is therefore

\[
M(S,x)=D_\theta(x,G_\phi(S)),
\]

not generally \(M(x)=D(G(x))\). In the current manipulation task, \(u=I_{\mathrm{exemplar}}\), \(v=(I_{\mathrm{scene},t},q_t)\), and \(y=a^\star_{t:t+H-1}\), an action chunk under the architecture in Section 5.1.1. The earlier strict scene-image factorisation is a historical special case, not the selected task.

### 3.3 A learner is more than its initial weights

Sample a learner configuration

\[
\omega=(a,\theta_0,o,\eta,\xi)\sim P_{\mathrm{learner}},
\]

where \(a\) denotes architecture, \(\theta_0\) initial weights, \(o\) optimiser, \(\eta\) its settings and \(\xi\) training randomness. Initially vary random initialisation and minibatch order while keeping the other components controlled. Later test architecture and optimiser transfer.

For an adaptation corpus \(\mathcal C^{\mathrm{adapt}}\), freeze \(\phi\) and update only the replacement learner:

\[
\theta_{k+1}
=U_\omega\!\left(\theta_k,
\nabla_{\theta_k}\mathcal L_{\mathrm{adapt}}(\theta_k;\phi,B_k)\right),
\]

\[
\mathcal L_{\mathrm{adapt}}
=\mathbb E_{(u,v,y)\in B_k,\;z\sim q_\phi(\cdot\mid u)}
[-\log p_{\theta_k}(y\mid v,z)].
\]

This accommodates classification, regression, behaviour cloning, diffusion losses or policy optimisation by changing the inner loss and update operator. Initialisation includes token embeddings and optimiser state; do not silently inherit the original interpreter's symbol embeddings in a from-scratch condition.

**Important correction to an overly simple per-task formulation:** a fresh program interpreter should normally learn across *many* task codes within its adaptation corpus. Training a powerful learner on only one task permits it to ignore a constant program and put that task into its weights. Present different codes on overlapping query-input distributions, and test code removal or swapping. A separate experiment can study acquiring one new mechanism after learning a base language.

### 3.4 The outer objective explicitly rewards a learning curve

Let \(\mathcal C=(\mathcal C^{\mathrm{adapt}},\mathcal C^{\mathrm{query}})\) be a sampled learning problem, potentially containing many task specifications. Define a non-negative task loss \(\mathcal R_Q(\theta;\phi,\mathcal C)\) on query data unavailable to the inner learner's updates. The objective is

\[
\boxed{
\min_\phi\;
\mathcal J(\phi)
=\mathbb E_{\mathcal C,\omega}
\left[
\sum_{k\in\mathcal B}w_k
\mathcal R_Q(\theta_k(\phi,\mathcal C,\omega);\phi,\mathcal C)
\right]
+\lambda\Omega(\phi).
}
\]

Here \(w_k\geq0\), \(\sum_kw_k=1\); \(\mathcal B\) is a declared set of training checkpoints. \(\Omega\) is optional channel cost, such as expected message length. It is not a compositionality score and is not required for the core test.

The endpoint version sets all weight on a small budget \(K\). The learning-curve version rewards useful performance throughout acquisition. A third option is the budget needed to attain a prespecified success level, with explicit censoring or penalty for learners that never attain it.

The source of fast-learning pressure is **performance under a limited learning budget**, not the word ‘validation’. A generator rewarded only with its mature, co-adapted decoder is optimising a partnership. A generator rewarded through independently trained replacement decoders is optimising an interface relative to a learner distribution.

Do not equate these budgets:

| Budget | What the experiment establishes |
| --- | --- |
| Number of distinct labelled examples or demonstrations | Sample efficiency |
| Number of updates at fixed batch size | Optimisation efficiency |
| Measured compute, including encoding and program execution | Computational efficiency |
| Measured elapsed time on specified hardware | Practical learning speed |

Report the full learning curve, initial performance and late performance. An area-under-curve gain alone does not distinguish a higher ceiling from faster convergence to the same ceiling. Avoid using raw improvement from step zero as the only reward: it could reward making initial performance deliberately poor.

This is related to meta-learning, but the principal outer variable is the **interface**, rather than only the learner's starting weights. MAML optimises an initialisation for adaptation [R6]; our primary condition samples fresh initialisations and optimises \(\phi\).

### 3.5 Random initialisation and data separation

The user's correction is essential: every outer evaluation should sample multiple learner initialisations, and fresh seeds should enter across outer iterations. A fixed set of seeds can itself become something the generator overfits to.

For comparing candidate interfaces, including final comparisons across training regimes, use common random numbers: the same independently sampled seed set, data order and tasks for all candidates in that comparison. The learners differ across replicates, while candidate scores are paired within a replicate. This controls noise without selecting one privileged initialisation.

Use three levels of separation:

1. **Within a task:** specification examples, inner-training targets and query targets have distinct roles. No query target is supplied to the generator for that query.
2. **Within outer optimisation:** sample acquisition corpora and query episodes from the allowed outer-training distribution. These query episodes are training signals for \(\phi\), even though they are held out from the inner learner.
3. **Final assessment:** reserve unseen learner seeds, task identities/combinations, scenes and designated distribution shifts. Use a separate development split for choosing budgets and hyperparameters.

Maintain strict combinations that no outer update or hyperparameter choice sees. If examples from an ‘OOD’ combination influence the outer reward, that combination is no longer held out from the full system.

### 3.6 What freezes and what is permitted to adapt

In Stage 2 acquisition measurements and Stage 4 inner trials, hold the generator parameters, vocabulary identities, tokenisation policy and any producer-side reference model fixed throughout each replacement-learner run. Only the declared consumer learns within that run. Preserve computational dependencies for Stage 4 meta-gradients; fully detach the producer for final evaluation. Stage 3 reset-only training is deliberately different: the producer continues to co-adapt during each consumer lifetime, and its frozen snapshots are evaluated using Stage 2. These regimes must not be conflated.

Three different studies should not be conflated:

- **Interface acquisition:** learn to interpret a frozen language from scratch.
- **Task induction:** infer a program for a new task using an already trained interpreter.
- **Mechanism acquisition:** learn a genuinely new operation after acquiring a base repertoire.

The first is the main new objective in this document. The second is part of the functional evaluation. The third preserves the broader cumulative-learning ambition, but requires its own adaptation protocol.

## 4. How to optimise the framework

### 4.1 Differentiating through the inner learner

For differentiable inner updates, backpropagate the query objective through the \(K\) updates. The chain includes how changing the code changes the learner's training gradients. The query generator also contributes a direct dependency where it produces query-side codes.

A discrete channel requires an estimator: relaxed categorical variables, straight-through estimators, or score-function gradients. Relaxations and straight-through updates are not exact derivatives of hard discrete execution. Evaluate actual hard token transmission separately; otherwise probability vectors can carry information beyond the declared finite channel. Short unrolls are a sensible initial implementation, with memory and truncation bias reported. MAML supplies an optimisation precedent, not a result about emergent languages [R6].

### 4.2 Black-box outer optimisation

Let \(C\) denote all sampled messages that influence the replacement learner and its evaluated predictions, including query messages if sampled. If \(\phi\) affects the score only through \(C\), then

\[
\nabla_\phi\mathbb E_{C\sim p_\phi}[R(C)]
=\mathbb E[(R(C)-b)\nabla_\phi\log p_\phi(C)].
\]

This allows the entire training run to be treated as a black box. If parameters also affect reward through a shared encoder or executor outside the sampled messages, this expression is incomplete: include those dependencies or freeze those components.

PPO is one possible outer policy-gradient optimiser [R8], not a synonym for this score-function identity. An implementation must define message-generation actions, conditioning information, rollout boundaries and delayed rewards. Do not treat each message as having an independent reward when its consequence is mediated by the learner's accumulated training. Deterministic generators can instead be searched by parameter perturbation and selection, or trained with a relaxed estimator.

The method need not backpropagate through a simulator or through inner optimisation. It still pays for training replacement learners, and a single delayed score over a long training history can have high variance. Training is not inherently non-differentiable; treating it as a black box is a design choice.

### 4.3 Reset training and iterated learning are indispensable comparisons

Li and Bowling periodically replace listeners with randomly initialised listeners while continuing speaker learning. They evaluate subsequent teaching speed and language structure. They also test listener populations; larger populations do not uniformly strengthen the effect, and reset scheduling matters [R3]. This is a particularly close, simpler baseline for our explicit outer objective.

Ren et al. alternate limited imitation of a previous speaker's language, listener preparation, communication-game training and transmission to a new generation. Their agents use attribute-based object representations. They do not optimise an outer PPO reward through the training of the next generation; transmission supplies an indirect learning pressure [R4].

Chaabouni et al. distinguish compositionality, generalisation and transmission, finding that compositionality can aid learning by new receivers without being necessary for the original agents' generalisation [R5]. Thus replacement-learner performance and OOD execution need separate measurements.

### 4.4 EMA and inherited learners

An optional inherited-prior condition starts local learners from a common checkpoint \(\bar\theta\), adapts them, then interpolates:

\[
\bar\theta\leftarrow(1-\beta)\bar\theta+
\beta\frac1m\sum_{j=1}^{m}\theta_j^K.
\]

This resembles the batched Reptile update [R7]. It develops a useful starting point; it does not itself supply a gradient for language learnability. Keep the checkpoint fixed during a comparison batch and update it afterwards.

This condition measures acquisition from an inherited prior. It cannot replace the independent-from-scratch condition. Small perturbations of a common EMA checkpoint also do not sample the same population as independent random initialisations. Averaging independently initialised learners is particularly problematic because their internal coordinates need not align.

Generator EMA is another possible stabiliser. It smooths the generator trajectory; it is not evidence that the resulting code is easier to learn. Report which parameters are averaged and which checkpoints generate training and evaluation messages.

### 4.5 Population search, selection and averaging

The proposed population variant maintains pairs \((\phi_i,\theta_i)\), permits local co-adaptation, and selects successful generators. Selection should use replacement-learner fitness, not only each generator's resident partner. Copy successful pairs to preserve viable partnerships while exploring new data orders, hyperparameters or controlled perturbations.

PBT supplies a precedent for copying stronger models and varying hyperparameters [R9]. Model soups support weight averaging among compatible descendants of a shared pretrained model [R10]. DiLoCo supports local training followed by aggregation of parameter changes [R11]. None establishes that independently invented symbol systems can be averaged successfully.

For example, two equally capable pairs can assign opposite meanings to symbols A and B. Their averaged weights can destroy both conventions. Averaging both generator and learner is not generally equivalent to ensembling their composed predictions. Distillation from several generators also requires care: incompatible symbol labels cannot simply be pooled as if they agree.

Test copy-and-perturb first. Treat averaging recent descendants of a shared checkpoint as an ablation, with immediate post-merge performance measured before repair training. Preserve multiple lineages to avoid conflating population search with repeated collapse to one individual.

Population communication also has relevant precedents beyond PBT: L2C learns adaptation across communication partners [R25], dynamic population meta-learning studies evolving partner populations with natural-language grounding [R26], and population heterogeneity can change emergent structure [R27]. These motivate controls; they do not imply that a larger population automatically solves our objective.

## 5. Application A: visual-exemplar object manipulation

### 5.1 Confirmed task and information flow

The task now supersedes the initial strict scene-to-action proposal. In MuJoCo, a YAM arm must select and lift the object specified by an independently rendered visual exemplar, among distractors. Objects vary over four colours, four physical sizes and four shapes: sphere, tetrahedron, cube and octahedron. There are \(4^3=64\) target categories.

\[
z=E_\phi(I_{\mathrm{exemplar}})\in\mathcal A^L,\qquad
\widehat{\mathbf a}_t=\pi_\theta(I_{\mathrm{scene},t},q_t,z)\in\mathbb R^{H\times7}.
\]

The scene image bypasses the goal bottleneck by design. The code need only preserve the requested object category; it need not encode its current position. The initial architecture includes joint positions and gripper state \(q_t\) as an explicit implementation default (Section 5.1.1). Freeze the exemplar code throughout a rollout. No exemplar features, hidden vectors or continuous residuals reach the policy alongside the code.

Here the policy predicts a normalised action chunk; its initial execution window is denormalised and sent to the controller (Sections 5.1.1 and 5.4).

A finite goal code does not restrict the policy to finitely many joint commands: continuously varying scene and robot observations remain available. The earlier finite-output argument applied to a strict code-only decoder and is not a limitation of this conditional architecture.

**Confirmed size definition:** physical size is the circumscribed diameter, defined as the diameter of the smallest enclosing sphere. Each of the four size levels uses the same diameter across spheres, regular tetrahedra, cubes and regular octahedra. The four numerical diameters remain to be chosen within the gripper's feasible range.

Render exemplars with fixed physical camera scale so size remains visible. Do not resize every object to the same bounding box. Pose, lighting and background can vary independently of the scene, while preserving enough evidence for category identification. Equal circumscribed diameter does not imply equal volume, projected area or required gripper opening; validate grasp feasibility separately for each shape–size pair.

I2RT supplies MuJoCo models and joint-position control for YAM [R35]. Pin the selected arm/gripper model and simulator versions when implementing; a source reference is not a verified grasping environment.

### 5.1.1 CNN producer and ACT-style consumer

The user's architectural starting point is CNNs and Action Chunking Transformers (ACT). The following dimensions and control settings are initial implementation defaults, rather than empirically validated hyperparameters. Train both visual networks from random initialisation; do not supply pretrained language or category labels.

| Component | Initial specification | Ownership |
| --- | --- | --- |
| Exemplar CNN | RGB 128×128; four 3×3 convolutions, stride 2, padding 1, channels 32/64/128/256; each followed by GroupNorm (8 groups) and GELU | Producer |
| Goal head | Adaptive average pooling to 4×4; flatten; MLP 4,096→256→\(L V\), GELU between linear layers; reshape to \(L\times V\) logits | Producer |
| Discrete channel | \(L\) categorical slots, \(V\) symbols per slot; hard forward values; no predefined colour/size/shape slots | Interface |
| Scene CNN | Separate CNN with the same convolutional specification; preserve the 8×8 feature grid as 64 tokens of width 256, with 2D positional encodings | Consumer |
| Goal embedding | Shared \(V\times256\) symbol table plus learned slot-position embeddings; append the resulting \(L\) tokens to scene tokens | Consumer |
| Robot state | Six measured joint positions and measured gripper opening, normalised using training statistics and linearly projected to one 256-dimensional token | Consumer |
| ACT-style policy | Transformer encoder: 4 layers; decoder: 4 layers; width 256, 8 attention heads, feedforward width 1,024, dropout 0.1; token-type embeddings distinguish scene, goal and robot state | Consumer |
| Action output | \(H=20\) learned temporal queries cross-attend to encoded observations/goals; linear head produces \(H\times7\) normalised joint-position/gripper targets | Consumer |

Use one fixed scene camera initially. The exemplar remains at a fixed physical rendering scale before resizing the full camera frame to the network resolution. Do not tightly crop and normalise each object's apparent size. The two CNNs share their architecture, **not their weights**: producer–consumer weight sharing would compromise the fresh-consumer experiment.

Initial control default: commands at 20 Hz; predict a one-second chunk, execute its first five commands (0.25 seconds), then reobserve and replan. MuJoCo physics runs at a separately calibrated finer timestep. Hold the goal code constant throughout the rollout. Do not initially use temporal ensembling or observation history; add either only as a declared, matched change across conditions. Verify that the chosen control rate, gains and chunk execution window support reliable expert and student grasps.

ACT originally trains a conditional variational autoencoder (CVAE): an action-sequence encoder supplies a continuous style latent during training; inference uses a zero prior-mean latent [R38]. **Our primary architecture is a deterministic ACT-style variant, omitting that posterior encoder and style latent.** Because demonstrated actions reveal the intended object, a training-time action-derived latent could carry goal information and reduce pressure to use our discrete channel. This is a possible confound, not a claim that the original ACT necessarily ignores conditioning. An otherwise matched CVAE-ACT variant is a separate ablation, evaluated with its inference-time prior convention. The goal code is not ACT's original style latent.

Implementation pointers: the [ACT project](https://tonyzhaozh.github.io/aloha/), paper and [official repository](https://github.com/tonyzhaozh/act) [R38]. Inspected snapshot: `742c753c0d4a5d87076c8f69e5628c79a8cc5488`. Relevant files are [`detr/models/detr_vae.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/detr/models/detr_vae.py) for the action queries, posterior and policy; [`detr/models/backbone.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/detr/models/backbone.py) for visual features; [`detr/models/transformer.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/detr/models/transformer.py) for attention; and [`policy.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/policy.py) for masked L1 and KL losses. Our single-arm dimensions, small CNNs, discrete conditioning and omission of the CVAE require explicit changes; this is not an unmodified run of the released bimanual implementation.

### 5.1.2 Gradients through the goal bottleneck

Start with a **categorical straight-through estimator (STE)**. For slot \(\ell\), let \(r_\ell\in\mathbb R^V\) be producer logits, \(p_\ell=\operatorname{softmax}(r_\ell/\tau)\), and \(h_\ell=\operatorname{onehot}(\arg\max_v r_{\ell v})\). Define

\[
\widetilde z_\ell
=p_\ell+\operatorname{stopgrad}(h_\ell-p_\ell),
\qquad
e_\ell=\widetilde z_\ell W_\theta+b_{\theta,\ell}.
\]

Forward execution uses exactly one symbol embedding; backward differentiation substitutes the softmax derivative for the unavailable argmax derivative. This is a biased surrogate gradient, not differentiation of the true hard categorical objective. The consumer owns both the symbol table \(W_\theta\) and slot-position embeddings \(b_{\theta,\ell}\); reset them with each fresh consumer.

Minimal implementation:

```python
p = torch.softmax(logits / temperature, dim=-1)  # [batch, L, V]
hard = F.one_hot(logits.argmax(-1), num_classes=V).to(p.dtype)
z_st = hard - p.detach() + p
goal_tokens = z_st @ symbol_embeddings + slot_embeddings
```

Use the matrix product during training: computing integer argmax indices and passing only those through an embedding lookup would disconnect the producer gradient. At evaluation, integer lookup is equivalent to the hard forward pass. No soft probabilities, logits or continuous exemplar features are supplied as additional policy inputs.

Begin with deterministic STE at \(\tau=1\). A declared temperature sweep or schedule to 0.5 may be tested; temperature changes the backward surrogate, not the deterministic hard argmax. Optional exploration ablation: add independent Gumbel noise to logits and apply hard-forward/soft-backward Gumbel–Softmax [R39]. Remove sampling noise for deterministic evaluation, and measure the resulting train–test discrepancy. Deterministic STE without noise should not be described as stochastic Gumbel–Softmax.

The task-only joint baseline backpropagates the behavioural-cloning loss through the policy and this surrogate into the exemplar producer. **STE alone supplies no fast-learning objective.** For the meta-trained condition, initialise each consumer independently and optimise query losses after prescribed inner learning steps. A differentiable implementation must retain the dependence of those inner updates on producer-generated codes; use functional unrolled updates with the required higher-order derivatives. With hard-forward STE, these remain surrogate meta-gradients; retaining the full unroll does not make them exact gradients of the hard discrete objective. Merely backpropagating a final query loss through a detached, already-trained consumer omits the effect of the producer on how that consumer learned.

“Freeze the producer within an acquisition trial” means that its parameter values are not updated by inner optimisation; its computational dependence must remain available when computing the outer gradient. For final evaluation, freeze and detach the producer completely, train fresh consumers on hard codes, and measure acquisition curves and closed-loop performance. If unrolling the visual policy is too costly, use a separately specified truncated/approximate meta-gradient or black-box outer estimator; report that approximation and its budget. A nondifferentiable rollout-success outer reward cannot be differentiated by STE alone.

Monitor per-slot symbol usage, full-code collisions, exemplar-augmentation agreement, goal-swap behaviour and acquisition curves. Do not silently add factor supervision or usage-balancing penalties: these introduce additional objectives. Hard forward communication prevents a soft-valued side channel, but neither STE nor \(4^3\) capacity guarantees compositional semantics.



### 5.2 Object factors and the held-out corner

Index colour, size and shape by \(c,s,h\in\{0,1,2,3\}\). Interpret the user's “2×2 corner” in this three-dimensional space as a **2×2×2 block**, holding out eight conjunctions:

\[
\mathcal T_{\mathrm{OOD}}
=\{2,3\}\times\{2,3\}\times\{2,3\},\qquad
\mathcal T_{\mathrm{train}}
=\{0,1,2,3\}^3\setminus\mathcal T_{\mathrm{OOD}}.
\]

Thus 56 categories are available for training and eight reserved for OOD. Fix and record the mapping of indices to actual colours/shapes before experiments. “Corner” is a bookkeeping metaphor for categorical axes, not an intrinsic ordering of shapes or colours.

The three complete factor lines through the reference category \((0,0,0)\) are

\[
\{(c,0,0)\}_c,\quad \{(0,s,0)\}_s,\quad \{(0,0,h)\}_h.
\]

Their union contains ten categories, all included in training. The other 46 training categories supply combinations. Every individual factor value and every pairwise conjunction occurs in training; only the eight designated triple conjunctions are absent. Sample all 56 training targets uniformly initially. The axis categories are guaranteed coverage, not a supplied interpretation of latent slots. A separate axis-oversampling/curriculum ablation can study their influence.

This is the dense split corresponding to the user's suggestion. A sparse training design containing only the factor lines and a few combinations would pose a different, harder problem and must specify which additional categories it includes.

Use fresh scenes and exemplars of the 56 categories for validation and ID tests. Keep all eight OOD categories out of model selection and outer rewards. Do not remove a second block for validation without changing the declared training-category count. Repeat the full experiment with alternative predeclared corner assignments to check that results do not depend on holding out unusually easy colours or difficult shapes.

Coverage makes compositional learning possible; it does not ensure the learner identifies our three factors. That remains an empirical question.

### 5.3 Scene sampling, quantities and unambiguous intent

Randomise object positions, pairwise arrangements, valid resting orientations, distances from the arm and distractor count. Sample physically stable, non-overlapping placements, then allow physics to settle before taking observations. Keep target location and reach difficulty balanced across categories. Do not use object-generation order, segmentation IDs, camera centring or target-specific rendering as hidden cues.

Every scene contains **exactly one object matching all three target attributes**. Repeated attributes and repeated non-target categories are allowed. No second object with the target's full colour–size–shape triple is allowed.

Recommended initial quantity distribution: 2–8 objects uniformly, including the target. For half of scenes with at least four objects, insert three hard distractors:

- same size and shape, different colour;
- same colour and shape, different size;
- same colour and size, different shape.

Choose valid categories from the permitted split and sample remaining distractors randomly. Balance the one-factor alternatives for scenes with fewer objects. Reject scenes with infeasible placement and record rejection rates by category/count. These counts and proportions are proposed defaults rather than user-specified numbers.

Reuse some scene layouts with different exemplar goals and corresponding expert trajectories, using only categories unique in that scene as targets. This tests whether changing the code actually changes the selected object.

**Strict composition protocol:** held-out triples appear nowhere in training or validation—not as exemplars, targets or distractors. Primary OOD scenes contain one held-out target and training-category distractors. Add a harder OOD test with other held-out categories as distractors, while retaining a unique target. A separate exposure-control condition may show held-out categories as training distractors but never request them; label it as novel-goal generalisation with prior visual exposure.

Use the same quantity/placement distribution for the primary composition comparison. Test unseen counts, denser clutter, camera shifts and workspace extrapolation separately so they do not confound composition. Partition by complete scene/trajectory family, including all paired goals and render variants, rather than randomly splitting individual video frames.

### 5.4 Demonstrations and behavioural cloning

The proposed first training method is behavioural cloning from a scripted expert. The expert may use true object identities, poses and sizes; the learned networks may not. Generate approach, grasp, close and lift motions using IK and collision checks, execute them through MuJoCo actuators/contact dynamics, and verify successful lifting. An IK solution or a teleported object is not a successful physical demonstration.

For polyhedra, grasp choice must account for the actual settled pose. Validate the expert independently for every shape–size pair before interpreting student failures. Record expert failures and filtering rates rather than silently obtaining an easy subset. Use consistent grasp/IK conventions where possible to avoid averaging incompatible valid trajectories. Begin with accessible separated objects; increase clutter after establishing reliable demonstrations.

The policy predicts chunks of six desired joint positions plus gripper opening. Section 5.1.1 fixes the initial architecture, 20 Hz command rate, 20-step prediction horizon and five-step execution window. Control gains and success thresholds still require calibration. Do not provide expert phase labels to the policy.

The dataset contains \((I_{\mathrm{exemplar}},I_{\mathrm{scene},t},q_t,a^\star_{t:t+H-1},m_t)\), where \(m_{t,h}\) marks valid, non-padded actions near trajectory ends. Use a masked L1 behavioural-cloning objective, following ACT's reconstruction-loss choice [R38], with each action coordinate normalised using training-set statistics:

\[
\mathcal L_{\mathrm{BC}}(\phi,\theta)=
\mathbb E_{\mathcal D}\left[
\frac{\sum_{h=0}^{H-1}m_{t,h}\sum_{j=1}^{7}
|\widehat a_{t,h,j}-\overline a^\star_{t+h,j}|}
{7\sum_{h=0}^{H-1}m_{t,h}}
\right],\qquad
\widehat a_t=\pi_\theta(I_{\mathrm{scene},t},q_t,E_\phi(I_{\mathrm{exemplar}})).
\]

The bar denotes normalised demonstration commands; denormalise predictions before execution. Only sample chunks with at least one valid action. The primary deterministic policy has no CVAE KL term. A distributional/CVAE variant must be declared separately, including its training-time information paths and inference convention (Section 5.1.1).

Fresh consumer policies train across many goals. Under the outer objective, hold the entire exemplar producer's parameter values fixed within each acquisition trial and reinitialise all consumer parameters: scene CNN, token embeddings, state projections, Transformer and action head. Preserve the producer's computational dependence for meta-gradients during outer training; detach it for final acquisition evaluation (Section 5.1.2).

Held-out BC loss supplies a cheap outer learning-curve signal; final evaluation measures closed-loop correct-object lift/retention. Also report wrong-object pickup, grasp failure after correct selection, and failure by shape/size/count. If off-demonstration states dominate errors, introduce a separately budgeted DAgger-style condition using the expert to label learner-visited states [R36]. Apply equal expert-interaction budgets across methods.

### 5.5 Alphabet and program-length sweep

The main sweep is \(V=|\mathcal A|\in\{4,8,16\}\) crossed with fixed \(L\in\{3,4,6\}\). This includes the user's requested smallest setting \(V=4,L=3\).

| Alphabet \(V\) | Length \(L\) | Possible codes \(V^L\) | Maximum fixed-length capacity |
| --- | --- | ---: | ---: |
| 4 | 3 | 64 | 6 bits |
| 4 | 4 | 256 | 8 bits |
| 4 | 6 | 4,096 | 12 bits |
| 8 | 3 | 512 | 9 bits |
| 8 | 4 | 4,096 | 12 bits |
| 8 | 6 | 262,144 | 18 bits |
| 16 | 3 | 4,096 | 12 bits |
| 16 | 4 | 65,536 | 16 bits |
| 16 | 6 | 16,777,216 | 24 bits |

At \(V=4,L=3\), the channel has exactly enough distinct messages to identify 64 categories. This counting argument assumes every pair of categories may need distinguishing when co-present in a scene and the code is the only goal information; it does not require all 64 objects to appear simultaneously. It concerns representational capacity, not guaranteed learnability or a lower bound on observed success under a restricted scene sampler.

Do not assign the three slots to colour, size and shape. A successful model could use a holistic permutation of 64 codewords. Analyse invariance across exemplar renderings, collisions between categories, factor predictability and counterfactual slot/subsequence edits. Choose any slot-to-factor analysis on training/development categories and freeze it before OOD evaluation. Six-bit capacity can permit factorisation but does not enforce it.

The codes are fixed length and hard at evaluation. No confidence vector, timing, variable stopping length or residual embedding supplies extra goal information. At minimum capacity, nuisance invariance may be particularly important: redundant codes for different views of one category consume distinctions needed elsewhere.

The 12-bit conditions \((4,6),(8,4),(16,3)\) compare tokenisation choices at equal code capacity. Optional additional 6-bit controls \((8,2)\) and \((64,1)\) compare the minimal condition with shorter or holistic codes; these are separately labelled controls outside the primary length range. Include an oracle factor code only as a privileged diagnostic ceiling.

A static goal sequence is not automatically an executable program. Compare whole-code conditioning and recurrent code consumption separately; do not claim procedural syntax solely because the goal has several tokens.

### 5.6 Evaluation suite and baselines

Follow the shared five-stage progression in Section 9.0. The suite below specifies measurements and follow-up analyses, not their execution order.

| Experiment | Protocol | Main interpretation |
| --- | --- | --- |
| C1: Policy acquisition | Frozen exemplar encoder; independently initialised policies; matched demonstrations | Learning curves for action prediction and closed-loop success |
| C2: Held-out corner | Eight unseen triples, with known individual values and pairings | Zero-demonstration goal composition given a visual exemplar |
| C3: Scene variation | New layouts, orientations and counts; extrapolation separately | Scene grounding versus goal-code invariance |
| C4: Intent intervention | Same scene, different exemplars; hard distractors | Whether the goal code causes appropriate target changes |
| C5: Code structure | Swap slots/subsequences; remove/shuffle codes; compare exemplar views | Systematic reuse beyond holistic category IDs |
| C6: Capacity sweep | Nine primary settings above plus matched-capacity controls | Role of bitrate, alphabet and sequence length |
| C7: New consumer | Change policy family; optionally robot embodiment with new demonstrations | Portability beyond one co-adapted policy |
| C8: New distinction | Introduce a new relevant factor or manipulation requirement | Whether the frozen goal code discarded needed information |

Primary controls: direct exemplar-conditioned policy; jointly trained discrete goal code; consumer-reset training; explicit acquisition objective; equally optimised continuous goal code; frozen generic/VQ representation; oracle category/factor input. Match scene access, demonstrations and consumer initialisation policy. Frozen shared scene perception is a separate condition, not complete consumer replacement.

**Required task-only joint baseline (C-Joint).** Jointly optimise the exemplar encoder and one persistent scene-conditioned policy using the demonstration action loss in Section 5.4. Do not reset the policy or reward acquisition by replacement policies during training. Select checkpoints using resident-policy ID validation performance, then freeze the exemplar encoder and evaluate both the resident policy and fresh policies trained under the common acquisition protocol. Report resident and replacement closed-loop success on the same ID/OOD scenes. Run this baseline at every primary alphabet/length setting; it isolates the fast-learning objective from simply learning a useful goal code. Section 9.0, Stage 2 defines the common comparison rules.

A new exemplar of a held-out category is goal input, not a demonstration of how to manipulate it. Call C2 generalisation without action demonstrations for that conjunction, not learning without any information about the goal.

COIN is the user's and co-authors' unpublished internal work, not public prior art [R12]. Its demonstration-conditioned concepts remain a useful comparator, but the primary interface here is explicitly a visual exemplar. Do not silently equate the two evidence modalities.

### 5.7 Decisions still needed before implementation

The factor counts, shapes, circumscribed-diameter size metric, exemplar goal interface, MuJoCo/YAM setting, scene variation and code sweep are specified. Sections 5.1.1–5.1.2 now set CNN/ACT-style architecture defaults, proprioceptive inputs, discrete-channel gradients, input resolution and initial control/chunk settings. Remaining physical settings are the four numerical diameters; four colours; exact arm/gripper revision; camera geometry and rendering; actuator gains; success thresholds; and demonstration counts. Validate the proposed control/chunk defaults against expert grasp feasibility before locking the experimental configuration.

**Discussion preserved.** The original image-to-code-to-joints factorisation motivated the investigation. The user subsequently clarified that the exemplar image expresses intent while a separate scene image conditions the policy, and expanded the cube task to four shapes and three factors. Earlier strict-bottleneck ideas remain historical alternatives, not the current experimental architecture.



## 6. Application B: NLI

### 6.1 Existing method: concise factual anchor

NLI induces a program from grouped input–output examples. Pairwise Transformer representations are mean-pooled by program position, then mapped to relaxed categorical tokens. A shared executor applies tokens sequentially, re-embedding intermediate categorical output distributions; a skip token permits no-ops. Training combines leave-one-out output likelihood with token-reuse regularisation. Test-time search optimises relaxed programs through the interpreter. Its custom OOD results improve markedly with gradient search: encoder-only scores are 0, 0 and 0.17, versus 0.99, 1 and 0.91 with search. It also evaluates DeepCoder. These are results for the learned interpreter, not replacement-interpreter acquisition [R1].

The pooling is over evidence representations, not arithmetic averaging of candidate programs. The practical inductor has fixed slots, while recurrent execution and search permit other lengths. Soft test-time programs require separate hard-discretisation checks [R1].

#### 6.1.1 Full method and implementation references

This document gives a research-level summary, **not a complete implementation specification**. Use [R1], [full PDF, pinned v1](https://arxiv.org/pdf/2604.18907v1), and [HTML, pinned v1](https://arxiv.org/html/2604.18907v1) for the original method:

| Implementation question | Exact paper location |
| --- | --- |
| Evidence, query and prediction interface | Section 2 |
| Training objective | Section 3.1, Equations 1–3 |
| Pair encoder, pooling, categorical program | Section 3.2 |
| Recurrent interpreter and skip behaviour | Section 3.3, Algorithm 1 |
| Gradient-based program search | Section 3.4 |
| Model, optimisation and search settings | Appendix C, Table 4 |
| Temperature ablation | Appendix D |
| Optional source-program supervision | Appendix E |
| Token-reuse regularisation details | Appendix H |

**Code status, checked 22 October 2026:** no official NLI implementation repository was verified in this search. The [OpenReview record](https://openreview.net/forum?id=NAORIWBaoO) is another publication entry point, not a verified code directory. Do not treat [clement-bonnet/lpn](https://github.com/clement-bonnet/lpn) as NLI: it implements the related *Searching Latent Program Spaces* model. Likewise, ExeDec in Section 9.6 supplies the benchmark, not the NLI architecture.

Until original code is obtained, label our implementation a **paper-based reimplementation** and record unresolved choices and deviations. The hard-channel, workspace and acquisition changes in this proposal are extensions, not claimed published defaults. No NLI source-directory or checkpoint availability is assumed.



### 6.2 Proposed extension: optimise the portability of the program interface

The generator sees \(u=S_\tau\), the consumer sees \(v=x\), and the target is \(y=f_\tau(x)\). Our proposed consumer family is

\[
s_0=H_{\theta}(x),\qquad
s_\ell=F_\theta(s_{\ell-1},z_\ell),\qquad
\hat y=O_\theta(s_L).
\]

This schematic defines the experimental family, not a substitute for reproducing the published implementation. Use both a faithful categorical-state implementation and a separately labelled unconstrained latent-workspace variant.

An outer episode freezes the inductor and generates codes for many specifications. An independently initialised interpreter learns from records \((x,z_\tau,y)\) spanning multiple transformations. It receives neither the specification nor the ground-truth source program. Token embeddings, shared executor and output mapping are reinitialised in the complete-replacement condition.

Evaluate two transfer stages:

1. **Learn the language:** measure how rapidly the interpreter learns executions of codes for an acquisition set of tasks.
2. **Use the learned language:** freeze that interpreter; generate codes from support examples of held-out task combinations; measure query execution with no interpreter weight updates.

The outer objective can include both stages, but final task combinations remain outside outer training. Report acquisition of familiar task meanings and transfer to unfamiliar compositions separately. Otherwise an apparent OOD learning-curve gain may reflect direct exposure to the nominal test tasks.

### 6.3 Keep language learning separate from program search

First evaluate feed-forward induction without search. Then permit a fixed budget of support-only program refinement using the replacement interpreter. Search changes the candidate program, not the frozen generator parameters or interpreter weights in this condition.

Track at least three costs: examples used to learn the interpreter, examples used to specify the new task, and compute spent searching its program. A good language might be easy to learn but hard to infer from examples, or the reverse. These are distinct results.

When using gradient refinement, compare hard sampled programs, hard projections of relaxed solutions, and the original relaxed execution. If only the relaxed solution works, describe it as a relaxed interface. Do not count the soft vector as \(L\log_2V\) bits.

### 6.4 NLI evaluation suite

Follow the shared five-stage progression in Section 9.0. The suite below specifies measurements and follow-up analyses, not their execution order.

| Experiment | Protocol | Primary measurement and interpretation |
| --- | --- | --- |
| N1: Interpreter acquisition | Freeze each inductor; reinitialise complete interpreters and train on multi-task execution records | Exact-match learning curves across fresh initialisations |
| N2: Held-out compositions | Withhold combinations of operations while retaining relevant components in other contexts | Query execution without updates to interpreter weights |
| N3: Length extrapolation | Increase required transformation depth; separately vary input/output sequence lengths | Performance versus program depth and execution compute; no conflation with longer observations |
| N4: Inference versus execution | Cross direct induction, sampling and gradient search with original versus replacement interpreters | Whether gains come from easier language acquisition, better inference or more search |
| N5: Semantic stability | Apply one token or subsequence across many valid contexts; compare different specifications of the same task | Behavioural agreement and reusable effects; allow synonymous programs |
| N6: Decoder form | Match channel and resource budgets for whole-program, recurrent and latent-workspace consumers | Whether sequential execution adds benefit beyond the code itself |
| N7: Learner transfer | Evaluate new architectures, widths, optimisers and learning rates after freezing the language | Robustness to the chosen consumer family |
| N8: New mechanism | Introduce an operation absent from the acquisition repertoire, initially only in isolation | Sample cost of learning it and using it with old operations; retention of old meanings |

For N8, declare the extension mechanism. Compare learning a new sequence over a fixed vocabulary, activating an unused token, and adding a token plus controlled interpreter updates. If the fixed language already expresses the new operation, this tests discovering a composition rather than acquiring an unavailable primitive. Evaluator-known source programs diagnose this distinction but are not learner supervision.

Use exact functional agreement over a suitably broad input set where exhaustive testing is feasible. Otherwise use extensive independent queries and report residual ambiguity. Different tokens need not correspond one-to-one with the simulator's hand-written operations to count as useful abstractions.

**Core NLI baselines:** original joint training; reset-only interpreter training; explicit outer learning-curve training; continuous program codes with the same recurrent computation; a monolithic discrete-bottleneck decoder; raw-specification in-context prediction; and matched-budget test-time training. Apply comparable search budgets to searchable baselines and report both training and inference compute.

**Required task-only joint baseline (N-Joint).** Jointly train the specification-to-program generator and one persistent interpreter solely on query-output prediction from support examples. Match the primary experiment's support count, data, hard-channel capacity and interpreter architecture. There is no replacement-interpreter reward, reset schedule or differentiation through acquisition. After checkpoint selection on resident-interpreter ID task accuracy, freeze the generator and measure both resident execution and fresh-interpreter learning curves, including OOD query execution. Keep the original-paper objective, with its token-reuse regularisation, as a separately labelled reproduction control rather than silently calling it the pure task-only baseline.

## 7. Application C: NEO

### 7.1 Existing method: concise factual anchor

NEO infers a program from one observation pair. Its programmer repeatedly selects a vector-quantised code from the current latent state and encoded target; a shared transition model executes the code before the next selection. Training uses target reconstruction, VQ loss and a state-grounding loss, with a length-selection criterion. Grounding encourages agreement with a decode–encode round trip; it is a regulariser, not an obligatory replacement of the live state. Transfer replays the inferred sequence on a new input without the query target. Domains include GridWorld, arithmetic factorisation and image editing. Its transfer and primitive-alignment analyses do not constitute a replacement-executor learning-curve experiment [R2].

#### 7.1.1 Full method and implementation references

The summary above refers to [R2], [full PDF, pinned v1](https://arxiv.org/pdf/2605.03413v1), and [HTML, pinned v1](https://arxiv.org/html/2605.03413v1). Read Section 3.1 for the probabilistic formulation; Sections 3.2–3.3 for programming and length selection; Sections 3.4–3.5 for implementation and inference; Appendix B for pseudocode; Appendix C for experiments; and Appendix F for architecture/hyperparameters. The [author project page](https://doojinbaek.github.io/publications/learning-to-theorize-the-world/) provides orientation.

**Official code is available:** [ahn-ml/learning-to-theorize](https://github.com/ahn-ml/learning-to-theorize) [R37]. The following paths were checked in the downloaded snapshot `a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10`; links are pinned to that commit:

| Component | Code or documentation |
| --- | --- |
| Shared rollout, loss assembly and explanation-length selection | [src/models/neo.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/neo.py) |
| Next-operation proposal | [src/models/theory_programmer.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/theory_programmer.py) |
| Latent state transition | [src/models/program_execution.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/program_execution.py) |
| Discrete action channel and EMA codebook | [src/models/quantizer.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/quantizer.py); [src/models/codebook_ema.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/codebook_ema.py) |
| Configuration types and task-specific implementations | [src/models/config.py](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/models/config.py); [src/tasks/](https://github.com/ahn-ml/learning-to-theorize/tree/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/src/tasks) |
| Generate data, pretrain, train and evaluate | [scripts/](https://github.com/ahn-ml/learning-to-theorize/tree/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/scripts) |
| Runtime installation | [environments/README.md](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/environments/README.md) |
| Full reproduction workflow and checkpoint requirements | [docs/reproduction.md](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/docs/reproduction.md) |
| Reported results and development caveats | [docs/results.md](https://github.com/ahn-ml/learning-to-theorize/blob/a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10/docs/results.md) |

The executable entry points are `scripts/generate_data.py`, `scripts/pretrain.py`, `scripts/train.py`, `scripts/evaluate.py` and `scripts/download_checkpoints.py`. Start with the pinned reproduction guide rather than inferring commands from this proposal. Source and documentation inspection does not mean the training runs have been reproduced here.

**Version boundary.** The paper's current release is [v4](https://arxiv.org/abs/2605.03413v4), while our historical summary uses v1. Do not assume that v1, v4 and the current code are identical. In particular, the inspected code exposes an evaluation-only `hard_grounding` option that actually decodes and re-encodes states between transitions. The release guide enables it for GridWorld/Arithmetic and disables it for ImageEditing; this is distinct from the training grounding regulariser described above. Declare the chosen setting in every replication or adaptation.

The release guide also identifies differences in observation pretraining, distributes observation weights rather than trained NEO checkpoints, and does not include implementations of paper baselines. Its results notes disclose OOD inspection during development. Preserve our independent validation/test rules instead of treating those reported runs as our untouched test evidence.

For our sequence/list extension, use these model components as a starting point and implement new task adapters. The repository's original domains are GridWorld, arithmetic and image editing; it does not supply our proposed DeepCoder/Seq-v1 integration or replacement-learner outer loop.



### 7.2 The generator depends on an executor: define the boundary carefully

An interleaved producer cannot generally be frozen by freezing only its next-token network. Its future decisions depend on states produced by its reference executor. Our proposed decomposition is

\[
\psi=(H_{\mathrm{ref}},Q_{\mathrm{ref}},F_{\mathrm{ref}},O_{\mathrm{ref}},\text{codebook},\text{stopping/selection rule}),
\]

\[
h_0=H_{\mathrm{ref}}(x_s),\quad
g=H_{\mathrm{ref}}(y_s),\quad
z_\ell=Q_{\mathrm{ref}}(h_{\ell-1},g),\quad
h_\ell=F_{\mathrm{ref}}(h_{\ell-1},z_\ell).
\]

Treat the full reference system as \(G_\psi(S)\). Include the reference output decoder \(O_{\mathrm{ref}}\) whenever length selection, candidate scoring or hard grounding uses decoded predictions. Freeze the complete producer throughout each acquisition trial; this boundary does not prohibit its updates between trials or during Stage 3 co-adaptation. Pass only the resulting discrete sequence to the replacement executor. The consumer evolves its own state:

\[
\tilde h_0=H_\theta(x_q),\qquad
\tilde h_\ell=F_\theta(\tilde h_{\ell-1},z_\ell),\qquad
\hat y_q=O_\theta(\tilde h_L).
\]

The consumer receives no reference hidden states, target embedding or reference token embeddings. Otherwise it inherits more than the claimed symbolic interface.

Replacing the executor *inside* the frozen programmer's inference loop is a different test. Its hidden coordinates may be incompatible with the programmer, even when the replacement can execute exported programs perfectly. Evaluate that stronger coupling question separately; do not interpret its failure as proof that the exported language is unlearnable.

### 7.3 Two acquisition-data protocols

**Protocol A: preserve ungrouped observation-pair training.** For each pair \((x,y)\), the reference produces \(z=G_\psi(\{(x,y)\})\). Train the replacement on \((x,z,y)\) and evaluate it on independent support/query pairs sharing a hidden transformation. This preserves minimal grouping in inner training. However, a code can encode target-instance information rather than a reusable transformation, so query transfer is essential.

**Protocol B: provide cross-instance grounding.** Infer \(z\) from a support pair, then train the replacement to execute it on additional inputs from that mechanism. This makes transfer supervision explicit and may improve acquisition, but adds same-mechanism grouping. It must be labelled as an additional supervision condition.

For either protocol, if the outer reward uses pairs known to share a mechanism, the complete training system receives that grouping through the reward. It is inaccurate to claim that the proposed meta-trained extension is entirely free of task grouping. Simulator knowledge used only for final evaluation is different from simulator knowledge used for outer optimisation.

### 7.4 NEO evaluation suite

Follow the shared five-stage progression in Section 9.0. The suite below specifies measurements and follow-up analyses, not their execution order.

| Experiment | Protocol | Primary measurement and interpretation |
| --- | --- | --- |
| E1: Executor acquisition | Freeze the complete reference producer; retrain independent executors on exported programs | Learning curves for reconstruction and cross-instance execution |
| E2: Support-pair transfer | Infer a code from one pair; replay it on multiple fresh inputs from the same mechanism | Instance-independent behaviour rather than target copying |
| E3: Combinations and depth | Withhold compositions and longer chains; test at controlled inference and execution budgets | Combinatorial and length generalisation separately |
| E4: Interleaved versus one-shot inference | Compare reference-state interleaving with a whole-program producer under matched information and compute | Whether adaptive decomposition helps induction or subsequent learnability |
| E5: Grounding and length pressure | Ablate state grounding and length penalties independently under the same outer objective | Whether these biases improve transfer, acquisition, both or neither |
| E6: Representation inheritance | Compare complete executor replacement with shared frozen perception and reinitialised transitions | Separate visual representation transfer from learning code semantics |
| E7: Cross-modality or rendering transfer | Export programs; train a new consumer on another renderer, symbolic state representation or modality | Whether operational meaning transfers after explicitly budgeted grounding |
| E8: New mechanism and stable reuse | Introduce a new operation, learn from isolated examples, then test compositions and old operations | Cumulative acquisition, interference and code stability |

Run E1–E5 on the shared sequence and DeepCoder benchmarks in Section 9.6. E8 is a later extension requiring a separately specified novel-mechanism and adaptation protocol, as for N8; it is not included in the initial benchmark claim. For E6, compare complete replacement against inheritance of the input/output embeddings; there is no visual encoder in the core benchmarks. Defer E7 and visual rendering to an optional extension. Record reference induction failure separately from consumer execution failure. Grounding for the adapted NEO uses decode–encode agreement in the common typed sequence representation; this is a domain adaptation, not a reproduction of NEO's published visual model.

Cross-modality transfer requires an alignment resource: demonstrations, paired examples or a known simulator mapping used to supply training targets. Arbitrary symbols do not identify their meaning to a new modality without evidence. Keep any such resource explicit and budgeted.

**Core NEO baselines:** original-style joint training; reset-only executors; explicit outer acquisition objective; continuous controls; whole-program discrete codes; no-grounding and no-length-penalty variants; and direct conditional prediction. For the strongest continuous control, let a transition network depend smoothly on a vector rather than select among a fixed bank of operations.

**Required task-only joint baseline (E-Joint).** Jointly train the interleaved programmer and its resident execution system on the same task-output objective and evidence protocol as the primary NEO extension. For the matched grouped-transfer experiment this means query-output prediction from a support-induced program; the original ungrouped reconstruction condition remains a separate control. No training score depends on a fresh executor's learning speed. At evaluation freeze the complete reference producer, including the reference executor required for interleaved induction, export hard programs, and train fresh consumers without copying reference weights or states. Report resident performance, reference induction cost and replacement acquisition separately. State-grounding and length penalties belong to explicitly matched auxiliary-loss ablations or the original-method control, not the pure task-only objective.

## 8. Shared ablations and interpretation

### 8.1 The original three tenets

Three binary factors have \(2^3=8\) combinations. A 3×3 display is not a complete factorial design. More importantly, ‘syntax’ needs an operational definition: every network has rules of computation, and a sequence alone does not imply a learned grammar.

Use the following three axes, reporting interactions rather than claiming perfect independence:

| Axis | Stronger constraint | Ablation | What must be controlled |
| --- | --- | --- | --- |
| Discreteness | Hard finite vocabulary | Unrestricted continuous code/control | Precision, noise, effective capacity, consumer size |
| Sequentiality | Ordered, shared iterative execution | Parallel whole-code decoder or permutation-invariant set consumer | Depth, FLOPs, parameter count, access to positions |
| Compositional rule of use | Explicit shared operator application, binding or composition mechanism | Consumer may interpret the entire code as one identifier | Whether computational structure was supplied; code length and information |

Concrete combinations include a continuous control sequence, a discrete unordered concept set, a continuous unordered set, an ordinary discrete program, and a fixed-length categorical task identifier. A continuous unordered set should genuinely lack order and categorical selection; representing a discrete operator bank by floating-point embeddings does not remove discreteness.

For the current programme, prioritise the crossed comparison **hard versus continuous interface × task-only joint, reset-only and explicit acquisition training** (two channel conditions by three training regimes). Add sequential versus whole-code execution in the symbolic settings. Treat emergence of syntax as an empirical analysis, not an assumed consequence of the channel design.

### 8.2 Why expressivity alone cannot decide the question

With fixed program length and arbitrary sufficiently rich models, a whole-program decoder and a recurrent executor with enough workspace can simulate one another. A recurrent state can store the original input, the program prefix and a step counter, then compute the whole decoder's result. Deterministic interleaved generation can likewise be compiled into a whole-program map when it receives no additional external information. These are mathematical observations about the chosen computational model, not learnability guarantees.

Restricting the state space changes the result. For example, with \(X=\{0,1,2\}\), one symbol A and length three, a decoder can implement \(D(x,AAA)=x+1\pmod3\). No single map \(F_A:X\to X\) has \(F_A^3\) equal to that three-cycle: \(F_A\) would have to be a permutation, and cubing a permutation of three elements gives the identity or a transposition. Extra workspace removes this particular obstruction.

For variable-length words, exact execution on the same state space imposes

\[
D(x,uv)=D(D(x,u),v),\qquad D(x,\epsilon)=x.
\]

An arbitrary whole-program decoder need not satisfy these identities. They concern representation of a prescribed family of functions, not a universal demand that every meaningful language be sequential.

Transformer universal-approximation results are relevant context but have domain and continuity assumptions [R24]. They do not establish equal sample complexity, optimisation behaviour or efficient extrapolation to arbitrary program lengths. The experiments therefore target inductive bias and learning cost, not a bare claim of greater expressivity.

### 8.3 Controls for what the language actually contributes

Use stable symbol renaming as a control: consistently permute token identities before retraining a fresh consumer. Under an exchangeable embedding initialisation, an arbitrary renaming should not systematically change learnability. In contrast, a bijection over *whole programs* can preserve task information while destroying reusable substructure. Compare learnability after such recoding, preserving collision-free assignments and the declared capacity; restrict claims to the finite program set covered by the experiment.

The contrast asks whether the organisation of the interface matters, beyond its information content. It does not prove that one token must mean ‘red’ or ‘move left’. Codes can be redundant, synonymous or distributed while still providing useful reuse.

The alternative paradigms raised earlier remain useful controls rather than additional main methods: declarative codes can specify energies whose sum is minimised, \(y^*=\arg\min_y\sum_j E_\theta(v,y,z_j)\) [R21]; production systems can bind reusable rules to different entities [R20]; sparse recurrent mechanisms can encourage modular dynamics [R30]; and object slots can structure perceptual input without requiring a textual code [R31]. Symbolic regression of a learned network is another route from experience to explicit expressions, but uses a supplied expression-search system rather than testing a freely learned interface's acquisition [R32]. These alternatives preserve the question of whether useful organisation requires an explicitly language-like channel.

Report token frequency, code entropy, length, behavioural intervention outcomes and semantic agreement. Topographic similarity and attribute probes are secondary diagnostics. Neither a visually appealing cluster plot nor a positive correlation establishes that compositional structure caused faster learning.

### 8.4 Consistency and reflective learning: retain the question without overclaiming

The earlier question was whether explicit commitments can expose errors in a model's own representations, with independent grounding preventing self-confirmation. The present framework provides independent *behavioural* tests through query outcomes and new learners. It does not automatically produce axioms, entailment or a system that revises its own theory after a contradiction.

Distinguish:

- **Predictive consistency:** the same task description supports correct behaviour across inputs.
- **Operational consistency:** a token or composition has stable behavioural effects across contexts and consumers after learning.
- **Formal consistency:** conclusions obey an explicit calculus or constraint theory.
- **Empirical adequacy:** the resulting predictions agree with independently obtained outcomes.

A neural interpreter can satisfy the first two without the third. A formally consistent theory can still fail the fourth. No familiar external natural language is logically necessary, but evidence, admissible operations and evaluation rules must be fixed somewhere outside the model's self-assessment.

Abductive learning supplies a related perception–reasoning correction loop [R22]. MetaAbd extends this towards joint neural learning and induction of recursive logic theories with predicate invention [R23]. These methods rely on supplied logical machinery. They inform the earlier bootstrapping question; they are not evidence that our replacement-learner objective produces an autonomous formal calculus.

## 9. Experimental execution and decision criteria

### 9.0 Shared five-stage experimental progression

**Execution order.** The following five stages are the organising protocol for all three cases: visual-exemplar manipulation, NLI and NEO. Earlier versions specified the individual comparisons and evaluation suites but did not assemble them into this explicit progression. The user's revised order combines task feasibility and initial discrete-interface learning into one validation stage. Sections 5–7 supply domain details; their numbered evaluation suites are diagnostic catalogues, not a competing execution order.

#### Stage 1 — Establish that the task is learnable with a discrete interface

Train a generator and persistent consumer jointly on task performance alone (C-Joint, N-Joint or E-Joint). Use actual hard codes at evaluation and the declared discrete estimator during training. Verify held-out ID task success and that the consumer uses the code. This establishes a functioning learned interface, not compositionality or fast acquisition.

For manipulation, first validate the physical expert across all shape–size pairs, then use oracle-factor and direct-exemplar policy controls to separate task/control failures from bottleneck failures. Start the learned channel at \(V=4,L=3\); verify goal swaps in identical scenes and distinguish target-selection errors from grasp failures. For NLI and NEO, validate exact execution and data splits, begin with Seq-v1, then repeat on DeepCoder. Infer codes from support evidence and test on separate query inputs; reconstructing the same target used for induction is insufficient. NEO additionally needs a verified exported-code replay path.

**Deliverable:** competent task-only generator–consumer pairs, their ID task scores and basic code-dependence checks. Choose checkpoints by resident-task validation, not replacement acquisition scores. If this stage fails, diagnose task/data/model/optimisation feasibility before attributing failure to the acquisition hypothesis.

#### Stage 2 — Freeze the interface and measure acquisition speed

Freeze the producer, discard the original consumer and train independently initialised replacements on matched multi-task records. Reset all declared consumer weights, symbol embeddings and optimiser state. For NEO, the frozen producer includes the reference executor needed for interleaved induction; do not transfer its states or weights into replacement consumers.

Measure held-out task performance against updates, distinct training examples and compute, extending curves beyond the short budgets intended for outer training. Manipulation requires closed-loop success as well as action loss; sequence/list tasks require exact outputs. Keep the language fixed throughout each acquisition run. This is evaluation of Stage 1, not an additional generator-training condition.

**Deliverable:** reference acquisition curves and variability across generator runs and fresh learners. These establish how teachable an ordinary jointly learned interface already is and calibrate meaningful inner budgets.

##### Task-only reference and common acquisition comparison

The task-only pair established in Stage 1 is the reference for Stage 2. For each setting, its training objective is

\[
\min_{\phi,\theta}\;\mathcal J_{\mathrm{joint}}(\phi,\theta)
=\mathbb E_{(u,v,y)\sim\mathcal D_{\mathrm{train}}}
\big[\ell_{\mathrm{task}}(D_\theta(v,G_\phi(u)),y)\big].
\]

The generator and interpreter co-adapt throughout training. The interpreter persists across updates; it is not replaced to create teaching pressure. There is no objective over its initialisation distribution, limited-budget acquisition performance, learning-curve area or fresh-consumer validation. Ordinary task validation and early stopping are allowed. For NEO the displayed composition abbreviates the coupled interleaved system; the reference execution dependencies must be included when computing training gradients and when freezing the producer later.

| Setting | Generator evidence | Resident learner input | Task-only training loss |
| --- | --- | --- | --- |
| C-Joint: object manipulation | Visual exemplar | Code, current scene and declared robot state | Behavioural-cloning action loss; closed-loop success validates task utility |
| N-Joint: NLI | Support I/O examples | Code and query input | Query-output negative log-likelihood, with matched support count |
| E-Joint: NEO | Support I/O evidence through interleaved induction | Exported code and query input in the grouped-transfer condition | Query-output loss under the same supervision as the acquisition-trained extension |

For the **pure task-only baseline**, omit additional semantic-consistency, token-reuse, description-length and acquisition regularisers. Hold the discrete-channel architecture and gradient estimator fixed where feasible. If a chosen VQ implementation requires a commitment/codebook auxiliary loss rather than a non-loss codebook update, report that variant explicitly as task training with quantiser stabilisation, and include the same stabilisation in its acquisition-trained comparator. Do not count a published method's entire regularised objective as literally task-only. A second matched-auxiliary-loss comparison can isolate the acquisition objective while retaining each method's original machinery.

After training, evaluate two distinct properties:

1. **Resident task competence:** the generator and its original interpreter solve ID/OOD tasks together, with declared inference/search budgets.
2. **Interface acquisition:** freeze the generator (the complete reference producer for NEO), discard the consumer, and train independently initialised replacements on the identical records, initialisation seeds, optimisers and budgets used for the proposed method. Measure their task performance throughout learning. These replacement scores never select or train the task-only baseline's generator.

The primary causal comparison is whether acquisition-trained generators yield faster replacement learning than task-only generators **at comparable mature-consumer task competence**, architecture and channel capacity. Report resident scores alongside acquisition curves; if one method has much better resident competence, do not attribute the entire acquisition gap to a more teachable language. Include a separate comparison matched on total training compute, because outer training can be more expensive. Match the available training corpus and information access: any data reserved as outer queries for the proposed method are still part of its training allocation, not free extra supervision. Track example reuse and actual compute rather than assuming equal step counts are fair.

A pure Stage 4 method need not retain a resident consumer. For a competence comparison available to every method, freeze each producer and train fresh assessment consumers to the same longer, predeclared budget; report their late performance alongside early acquisition curves. Report original resident scores additionally where a resident exists. Do not silently introduce resident co-training into the pure acquisition condition just to obtain this metric, or equate different long-run ceilings with faster acquisition of the same competence.

Implement the baseline as an explicit condition in every result table, not just an architectural reference in related work. It should answer: **does optimising for learning efficiency improve the interface beyond what emerges from jointly solving the tasks alone?**

#### Stage 3 — Add resets and observe the interface across learners

Continue generator learning while repeatedly replacing its consumer with an independently initialised learner. The generator persists and adapts using ordinary task gradients; there is no explicit objective differentiated through acquisition or reward over the learning curve. Specify each consumer's lifespan in updates and reset all its declared state. Start with one active consumer at a time; a staggered population is a separate extension. Use matched Stage-1 starting points where warm-starting and record their cost; retain a persistent-consumer continuation control. For NEO, the resettable consumer is the executor replaying exported codes, not the reference executor inside induction. Preserve the complete reference producer across resets and let it co-adapt through the declared task objective. Resetting its internal reference executor would be a different intervention. If the Stage-1 implementation ties reference and query-executor parameters, separate them at this branch before resetting the query consumer; apply the same separation in the persistent-consumer continuation control.

The user's question is whether the interface “changes softly as it iterates over many learners”. Treat gradual change as a hypothesis, not a guaranteed consequence of resets. Parameters can move smoothly while categorical outputs switch abruptly. On a fixed development probe set, record hard-code changes, token usage, collisions and resident task performance before/after resets. Where comparing symbol identities across checkpoints, report both raw changes and changes after a consistent vocabulary-label alignment; a mere global renaming need not be a semantic change. Periodically freeze snapshots and run the same fresh-consumer acquisition test from Stage 2. For the primary reset-only baseline, use resident ID task validation at a fixed consumer age for checkpoint selection; acquisition curves remain diagnostic rather than a selection objective. A variant selected for replacement acquisition is an additional, explicitly labelled source of acquisition pressure. Inspect whether changes yield better acquisition, merely different conventions, or unstable drift.

**Deliverable:** a reset-only baseline with acquisition curves and interface-evolution traces. This isolates pressure supplied by changing partners from an explicitly optimised rapid-acquisition objective. Generator EMA or explicit drift penalties are separately labelled interventions, not part of this baseline.

#### Stage 4 — Apply explicit rapid-acquisition objectives

Optimise the producer for the held-out performance of independently initialised consumers after limited training. Keep producer parameter values fixed within each trial; update them between trials. Use Stage 2 again for final evaluation. The initial objective is the weighted held-out learning-curve loss in Section 3.4, with the implementation options and estimator limitations in Section 4.

Vary how acquisition pressure is applied along separate axes rather than treating all choices as one method:

| Axis | Initial comparison and extensions | Question |
| --- | --- | --- |
| Scored learning horizon | Loss after one declared budget versus weighted losses at several checkpoints | Does pressure favour one training horizon or broader acquisition? |
| Available evidence | Fixed acquisition corpus versus varied, nested demonstration/example budgets | Does it improve optimisation speed, sample efficiency, or both? |
| Pressure strength | Pure acquisition objective versus a weighted mixture with resident task loss | What acquisition–competence trade-off is introduced? |
| Learner distribution | Independent random initialisations first; later vary architectures and optimisers | Is the interface teachable across seeds or only a narrow learner family? |
| Aggregation over learners | Mean performance first; later lower-tail/risk-sensitive scoring | Does the benefit hold for difficult initialisations? |
| Optimisation estimator | Short unrolled meta-gradients first where feasible; black-box scoring/selection as alternatives | Can the same declared acquisition objective be optimised reliably within budget? |

The last row changes the optimisation procedure, not the intended scientific target. EMA, inherited learner initialisations, population selection and weight averaging remain separate variants from Sections 4.4–4.5; they do not themselves constitute a rapid-acquisition objective. Do not begin with the full Cartesian product of these settings. Establish one working explicit-objective condition, then vary one pressure axis at a time against task-only and reset-only controls. Keep data access, channel architecture, initialisation protocols and total training costs explicit.

**Deliverable:** the central three-way comparison—task-only joint training, reset-only training and explicit acquisition training—at comparable task competence, with resource accounting and independent evaluation learners.

#### Stage 5 — Analyse successful or otherwise informative runs

Use the domain-specific suites (C1–C8, N1–N8, E1–E8) to explain interesting outcomes: held-out compositions, code interventions, semantic stability, capacity, continuous-channel controls, consumer transfer and, later, new mechanisms. Expand the alphabet/length sweep after establishing a working initial setting. In NLI/NEO, separate search improvements from execution and acquisition; in manipulation, separate goal recognition from scene grounding and control.

Prioritise expensive mechanistic analysis on informative runs, including failures and unexpectedly strong baselines. However, report predeclared core ID/OOD and acquisition results for every trained condition; do not retain only successful seeds. Keep exploratory analysis on development data where it guides further choices, and preserve final test splits for fixed comparisons. Negative results may identify whether reset exposure already suffices, continuous codes work equally well, or the chosen task provides no advantage for the proposed interface.

**Deliverable:** an explanation of which training pressure helped, which properties of the interface matter, and the limits of the result. A successful hard bottleneck alone is not evidence for syntax, compositionality or cumulative concept acquisition.

Stages describe experimental progression, not a requirement that every method inherit the preceding method's weights. State and match warm-start policies explicitly. Stage 2 is the common measurement protocol reused after Stages 3 and 4. The common outer loop below belongs to Stage 4; Stage 3 intentionally permits producer co-adaptation within a consumer lifetime.



### 9.1 A common outer loop for Stage 4

```text
Initialise a generator or reference producer without language pretraining.
Optionally warm-start it jointly with a resident consumer; record this cost.

For each outer iteration:
    Sample an acquisition corpus and separate outer-query episodes.
    Sample several fresh learner initialisations and training seeds.
    Freeze each candidate interface for the entire acquisition trial.
    For each learner:
        Reset all declared consumer parameters and optimiser state.
        Train on the encoded acquisition corpus under a fixed budget.
        Evaluate at declared checkpoints using independent query targets.
    Aggregate the learning-curve scores across learners and tasks.
    Update the generator using a valid meta-gradient, policy-gradient,
        or population-selection procedure.
    Apply optional EMA/population operations only at declared boundaries.

Freeze the selected interface.
Evaluate on untouched task splits and independently sampled test learners.
```

If the producer changes between outer iterations, regenerate cached codes or version them. Cache reuse across changing generators otherwise mixes incompatible languages. Within a trial, query evaluation must not update the learner's optimiser state, normalisation statistics or recurrent memory unless explicitly part of the protocol.

### 9.2 The first decisive comparison

Stages 1–4 above establish this comparison; Stage 2 supplies the acquisition measurement shared by every condition. For each application, compare the same channel architecture under:

1. **Task-only joint training:** jointly optimise the generator and one persistent resident consumer for solving the tasks, without any fast-learning constraint (C-Joint, N-Joint and E-Joint).
2. Consumer-reset training without an explicit through-learning outer objective.
3. Explicit replacement-learner learning-curve optimisation.

Then compare hard and continuous channels within each training regime. Use several independently trained generators per condition, not merely many consumers of one generator. Consumers are nested replicates, not independent replications of the entire training method.

A practical pilot can use a handful of replacement seeds per outer score and a larger independent seed set for final evaluation. Exact counts should follow a pilot variance estimate, not be presented as a power calculation. Pair candidates on task samples and learner seeds; report confidence intervals over generator runs and task families, plus failure rates and lower-tail learner performance.

### 9.3 Resource accounting

With \(P\) generator candidates, \(m\) learners per candidate, \(K\) inner updates and \(T\) outer iterations, the approximate number of consumer updates is \(TPmK\), plus producer optimisation and evaluation. For example, eight learners and twenty updates imply 160 consumer updates per outer iteration, not 160 complete trainings to convergence. This is bookkeeping, not a hardware runtime estimate.

Report total outer-training compute as well as the later savings for replacement learners. Include the cost of reference-program induction, image encoding, search and evaluation rollouts. Also report adaptation-only compute when the intended deployment amortises the producer. Parallelisation reduces elapsed time but not total work.

Use longer acquisition runs for final assessment than the cheapest outer-loop proxy. A gain that disappears outside the optimised budget range is a narrow result. Avoid comparing a cheap inner proxy against a costly baseline while omitting the proxy's outer-search cost.

### 9.4 Implementation artefacts to build

- A versioned task generator with separate outer-training, development and final-test splits.
- A generator interface that exports hard symbols and documents all side channels.
- Independent consumer factories that reset weights, embeddings, optimiser state and randomness.
- A common acquisition runner recording examples, updates, FLOPs estimates, elapsed time and query losses.
- Domain evaluators: exact sequence/list output comparison and closed-loop exemplar-conditioned object manipulation. Visual-editing evaluation is optional future work.
- Baselines with matched information access, data and declared resource budgets.
- Diagnostic scripts for symbol interventions, code permutations, hard/soft execution, parameter inheritance and population merges.
- Reproducible logs of producer versions, task definitions, data seeds and learner seeds.

The most consequential checks are against target leakage, undeclared parameter inheritance and accidental reuse of test combinations. These directly determine whether the measured quantity is language acquisition.

### 9.5 What would count as progress, and what would not

| Outcome | Defensible interpretation |
| --- | --- |
| New consumers learn faster than with a jointly learned interface | The outer pressure improved interface acquisition |
| Hard codes outperform equally optimised continuous codes | Evidence for discreteness under these capacity and learner controls |
| Both improve equally | Acquisition pressure matters; discreteness has not shown an additional benefit |
| Gains survive whole-program recoding | The measured advantage may not depend on the proposed compositional organisation |
| Gains survive architecture changes and unseen task combinations | Stronger evidence for reusable organisation beyond one consumer family |
| Only resident partners improve | Better co-adaptation; no demonstrated portability |
| Only soft programs work | A useful relaxed representation, not the claimed hard symbolic channel |
| New operations are acquired and reused without forgetting | Evidence towards cumulative mechanism learning, subject to extension controls |
| More compute explains the gain | An optimisation trade-off, not yet a data-efficiency advantage at matched resources |

Do not label a null result ‘language emergence failed’. It may show that continuous representations already provide the useful organisation, that the consumer architecture dominates, or that the task does not require the distinctions we hoped would appear.

### 9.6 Standardised sequence and DeepCoder protocol

**Status.** This is the initial **benchmark-v1** protocol. Numerical budgets are our experimental choices, not attributed to the papers. Source inspection and download checks are complete; adapted generators, manifests and training runs have not yet been implemented. Train each structural split separately: pooling their training sets could expose another split's withheld compositions.

#### 9.6.1 Downloads and provenance

| Resource | Location | Use |
| --- | --- | --- |
| NLI sequence description | [Appendix A.1](https://arxiv.org/html/2604.18907v1#A1) [R1] | Inspiration for shift/composition tasks. No verified release of the exact custom dataset/generator was located. Our explicit generator is **Seq-v1**, not an exact replication. |
| ExeDec | [Official repository](https://github.com/google-deepmind/exedec), commit `ef046ce2cc3fcd024e32f5dfe00e69700dac82ed` [R33] | DeepCoder DSL and structural partitions. This is the integer-list benchmark, not the similarly named coding model. |
| Released tests | `data/test_data/deepcoder/{EXPERIMENT}.jsonl` [R33] | Six files, locally verified to contain 1,000 tasks each, with three I/O pairs per task. Preserve unchanged. |
| Generation code | `tasks/deepcoder/dataset/run_data_generation.sh`, `run_data_generation.py` and `write_data.py` [R34] | Generate training/development and independent test data. Use whole-program records; exclude decomposition traces from model supervision. |

Download and pin:

~~~bash
git clone https://github.com/google-deepmind/exedec.git
git -C exedec checkout ef046ce2cc3fcd024e32f5dfe00e69700dac82ed
~~~

Test filenames use `NONE`, `LENGTH_GENERALIZATION`, `COMPOSE_DIFFERENT_CONCEPTS`, `SWITCH_CONCEPT_ORDER`, `COMPOSE_NEW_OP` and `ADD_OP_FUNCTIONALITY`.

Data generation requires NumPy, TensorFlow and `absl-py` in an isolated Python environment. Upstream model training additionally uses historical JAX/Flax dependencies; our data adapter need not adopt that stack [R33]. Record a dependency lockfile once tested. This **source-checked, unexecuted** command generates smoke data:

~~~bash
cd exedec
export PYTHONPATH="$(dirname "$PWD")"
python -m tasks.deepcoder.dataset.run_data_generation \
  --seed=4101 \
  --save_dir="$PWD/generated_smoke" \
  --num_processes=2 \
  --experiments=LENGTH_GENERALIZATION \
  --splits=train,valid,test \
  --num_shards_train=1 \
  --num_programs_per_search_train=10 \
  --num_searches_train=10 \
  --num_shards_test=1 \
  --num_programs_per_search_test=1 \
  --num_searches_test=10 \
  --max_program_arity=2 \
  --num_examples=6 \
  --deepcoder_max_list_length=5 \
  --deepcoder_max_int=50
~~~

The wrapper must generate until accepted counts below are reached after filtering. Requested search counts do not guarantee accepted sample counts. The upstream script's default smoke size and full-data switch are not our budgets.

#### 9.6.2 Seq-v1: exact semantics

Inputs are length-20 lists with entries independently uniform in \(\{0,\ldots,99\}\). Operations preserve length:

- \(R_k(x)_i=x_{(i+k)\bmod20}\): cyclic left rotation.
- \(V(x)_i=x_{19-i}\): reversal.
- \(I_c(x)_i=(x_i+c)\bmod100\): modular increment.
- \(P(x)\): swap adjacent positions \((0,1),(2,3),\ldots,(18,19)\).
- \(E(x)=[x_0,x_2,\ldots,x_{18},x_1,x_3,\ldots,x_{19}]\).
- \(H(x)\): reverse positions 0–4, leaving the rest fixed.
- \(T(x)\): reverse positions 15–19, leaving the rest fixed.

The composition library contains 23 generating operations: \(R_1,\ldots,R_9,V,I_1,\ldots,I_9,P,E,H,T\). These are evaluator definitions, not supplied neural operators. Models receive no operation labels, names or traces.

| Split | Training and ID development | Final structural OOD |
| --- | --- | --- |
| `SHIFT-L` | Rotations 1–5, balanced | Rotations 6–10, balanced |
| `SHIFT-P` | Rotations 7, 8, 9, balanced | Rotations 1, 2, 3, balanced |
| `COMPOSE` | Individual library operations | Functions with minimum generating depth 2, 3 or 4 |

Shift ranges follow NLI; the alphabet, complete library and sampling details are our choices [R1]. Every function has normal form \((\pi,c)\), where \(f(x)_i=(x_{\pi(i)}+c)\bmod100\). Enumerate normal forms through depth four, assign minimum generating depth and sample functions uniformly within depth buckets. Exclude identity and depth-one functions from composition OOD. Redundant long expressions must not count as deeper transformations.

Report order-sensitive cases separately: some permutations do not commute. ID validation/test reuse the small set of training functions with fresh inputs; call these new-instance tests. OOD reserves genuinely different normal forms. Variable observation length is deferred.

#### 9.6.3 DeepCoder domain and partitions

Use the pinned interpreter for semantics, invalid executions, arithmetic and input sampling. Configure at most two inputs, maximum input-list length five and integer bound 50. Preserve validity checks rather than clipping values. Scalar arguments and scalar outputs are allowed [R34].

Let \(A\) be first-order operations plus `Map`; \(B\) is the other higher-order operations.

| Experiment | Training/ID-development | Structural test |
| --- | --- | --- |
| `NONE` | 1–5 statements | Same structural distribution |
| `LENGTH_GENERALIZATION` | 1–4 statements | 5 statements |
| `COMPOSE_DIFFERENT_CONCEPTS` | 2–4 statements within \(A\) or within \(B\) | 2–4 statements using both |
| `SWITCH_CONCEPT_ORDER` | 2–4 statements: \(B\) then \(A\), upstream midpoint rule | \(A\) then \(B\) |
| `COMPOSE_NEW_OP` | 2–4 statements excluding `Scanl1`, plus isolated `Scanl1` examples | 2–4 statements containing `Scanl1` in composition |
| `ADD_OP_FUNCTIONALITY` | 1–4 statements; `Scanl1` uses subtraction/minimum | Contains `Scanl1` with addition, multiplication or maximum |

The sampling code, including rejection filters and the proportion of isolated `Scanl1` examples, is authoritative. Upstream `valid` uses training-side structural rules; the order direction above was verified in code [R34]. Source length need not equal minimal computational depth.

Canonicalise source-variable names for identifiers, preserving argument order. Serialize with type markers, argument separators, categorical integer tokens and an end marker. Distinguish scalars from one-element lists. Pad observations to 64 positions and mask padding in the loss. Reject/log overlength records rather than truncating them.

Permit a fixed neural workspace sufficient to retain initial arguments and working values, without source-intermediate supervision. Match workspace capacity across adapted NLI/NEO. Report original categorical-state NLI separately: a workspace change is an architectural extension, not evidence solely for interleaving.

#### 9.6.4 Train, validation and test

Counts are accepted **episodes**, not unique functions. Each generated episode has six distinct input tuples for one transformation: three supports and three independent queries.

| Partition, per structural split | Seq-v1 | DeepCoder | Use |
| --- | ---: | ---: | --- |
| `train_fit` | 90,000 | 180,000 | Warm-up and inner consumer updates |
| `train_outer_query` | 10,000 | 20,000 | Stage 4 outer objective; ordinary training allocation for task-only/reset-only controls |
| `val_id` | 5,000 | 5,000 | Hyperparameters, stopping, selection |
| `test_id` | 10,000 | 10,000 | Final new-instance performance |
| `test_ood` | 10,000 | 10,000 | Final structural OOD |
| `test_published` | Unavailable | 1,000 released records per split | Separate external evaluation |

Omit `test_ood` for `NONE`. Allocate composition OOD as 3,334/3,333/3,333 episodes at minimum depths 2/3/4. Scale-up studies retain final tests.

Derive RNG namespaces from `(version, domain, experiment, partition, shard, record)`, using base seeds 4101/4102/4103/4104/4105 for fit/outer-query/validation/ID-test/OOD-test. Save accepted manifests, generator SHA, dependency versions and checksums; seeds alone are insufficient.

1. Support/query inputs are distinct within episodes. Exclude repeated `(canonical function or program, input tuple)` pairs across partitions.
2. Outer queries are **training data for the generator**. In Stage 4, they do not enter inner consumer updates. Task-only and reset-only controls may use the same total training allocation for ordinary task updates; account for reuse and compute. Validation targets may select checkpoints/hyperparameters by the regime-specific ID rule, but never enter training gradients or training-time population/EMA updates. Final-test targets enter neither training nor model selection.
3. Reserve Seq-v1 OOD normal forms exactly. ID partitions may share training functions.
4. Exclude DeepCoder canonical source programs in structural final tests from training/development. Audit semantic overlap on 256 fixed typed probes, including invalid-execution markers; exclude detected equivalent training candidates when sufficient valid probes exist and report unresolved cases. Probe agreement is not a proof of equivalence.
5. Main ID tests intentionally allow familiar functions. An auxiliary unseen-source-program ID variant uses a 90/5/5 SHA-256 bucket assignment of canonical ASTs to train/development/test pools. Generate this separately, report achieved counts after deduplication, and do not conflate it with familiar-function acquisition.
6. Build final manifests first for exclusion audits, then keep them outside training/selection. Source programs are evaluator-only metadata.

Use ID validation for primary selection. There is **no OOD development split** in the main protocol. Tuning on OOD development compositions would require a distinct condition with disjoint final compositions.

The wrapper must explicitly map these project partition names to upstream semantics: fit, outer-query, validation and ID-test all use the training-side structural sampler, but independent seeds and manifests. Only structural OOD uses the upstream test-side sampler. Do not generate ID-test by blindly selecting upstream `split=test`. For DeepCoder, sample fresh valid inputs conditioned on each program when expanding an episode; reject and resample episodes with fewer than six distinct valid inputs. Record rejection rates to make any resulting distribution change visible.

#### 9.6.5 Match evidence and supervision

**Primary architecture comparison:** both systems receive the same single support pair and query examples. Choose support via a fixed random permutation independent of outputs and shared across methods. Train with cross-instance query supervision. NLI pools a singleton; NEO uses reference execution. Label the latter **NEO with grouped transfer supervision**, distinguishing it from original ungrouped training.

**Evidence-count comparison:** evaluate one and three supports. For three-support NEO, induce one candidate per pair, score candidates on all supports with the frozen reference executor, and select lowest support loss; break ties by shorter code, then support index. This is a candidate-selection wrapper, not native pooling. Include extra compute; query targets never select candidates.

**Original-objective controls:** retain NLI leave-one-out training and NEO ungrouped reconstruction. Compare objectives within architecture as well as architectures under matched supervision.

Released DeepCoder records have only three pairs. Evaluate three leave-one-out folds: two supports and one query per fold. Also report one-support evaluation with a deterministic support choice from the other two. Freeze weights and reset code-search state between folds. These exact-output scores are not directly interchangeable with ExeDec's source-program synthesis scores.

#### 9.6.6 Initial training settings and metrics

These defaults apply only to the Seq-v1/DeepCoder extensions, not the CNN–ACT manipulation architecture. They may be revised on `val_id` before any final tests:

The outer-trial budget and acquisition-based selection rule below apply to acquisition-trained conditions. Task-only joint baselines use resident-task validation for selection, as specified in Section 9.0, Stage 2; fresh-consumer acquisition is evaluation only for those baselines.

| Component | Initial setting |
| --- | --- |
| Model scale | Width 128; 8 heads; feed-forward width 512; 2 encoder layers for Seq-v1, 4 for DeepCoder; 2-layer shared executor |
| Interface | 64-symbol alphabet including any reserved control symbols; at most 16 slots; record the precise stop/no-op convention in configuration; hard evaluation separate from relaxations |
| Consumer optimiser | Adam; learning rate \(2\times10^{-4}\); batch 32 execution records; gradient norm limit 2; reset all weights, embeddings and optimiser state |
| Outer trial | Four independent consumers; 128 updates each; query checkpoints 8/32/128, equal weights |
| Initial outer budget | 2,000 iterations; report estimator from Section 4 and all training cost |
| Final acquisition checkpoints | 0, 8, 32, 128, 512, 2,048 updates |
| Replication | Five independently trained generators per method; ten fresh consumers each at final evaluation |
| Stage 4 gradient-based outer loss | Mean query-output negative log-likelihood at 8/32/128 updates; hard-forward surrogate gradients as declared |
| Stage 4 checkpoint selection | Mean `val_id` exact-output accuracy at 8/32/128 updates on development consumers |
| Primary inference | Hard-code induction, no search |
| Secondary inference | Support-only search with separately reported executor-call budgets |

Exact-output accuracy is an evaluation/selection statistic, not a differentiable loss. A black-box optimiser may instead use an accuracy reward, but must declare that change of outer objective. Task-only and reset-only checkpoint selection follows Stages 1–3, not the Stage 4 acquisition rule. The symbolic consumer budgets above do not specify the producer optimiser, reset period or manipulation acquisition budgets; those remain pilot choices to lock before final comparisons.

These are neither a power calculation nor a paper-replication configuration. Vocabulary entries are learned controls, not supplied DSL primitives. Match information, workspace, channel and resource budgets across controls; report interleaving's additional parameters and computation.

Measure sample efficiency separately using nested acquisition sets of 128, 512, 2,048 and 8,192 distinct execution records across multiple transformations, training each for ten passes. Fixed-data and fixed-update curves answer different questions. Pair methods on records, initialisation seeds and minibatch orders; reserve independent queries.

Report exact match per query, all-query success per episode, and accuracy against updates, distinct examples and compute. Exactness includes type, length and values; invalid predictions fail. Report structural splits separately before macro-averaging. Supplement with support fit, code length, token use, failure rates and total training/inference costs. Estimate uncertainty over generator runs, with consumers nested within them.

At acquisition checkpoints, evaluate OOD without updating interpreter weights on OOD tasks. Support-only code refinement is a separate inference condition. Replacement consumers always train across multiple functions.

#### 9.6.7 Implementation and boundaries

Build a shared data adapter, exact interpreters, typed serializers, deduplication/split audits and acquisition runner. Unit-check semantics, round trips and partition restrictions before training. Keep source programs and traces in an evaluator-only sidecar.

Archive `benchmark_config.yaml`, dependency lockfile, source SHA, counts, filtering reports, SHA-256 hashes, RNG namespaces and model seeds. Keep published tests untouched.

`COMPOSE_NEW_OP` does not test a wholly unknown mechanism: its operation has appeared in isolation. N8/E8 need a separately specified withheld mechanism and adaptation phase.

**Manipulation task.** Section 5 now specifies the exemplar-conditioned object task. Section 5.7 lists the remaining physical and control choices; do not reuse the earlier strict image-only factorisation as its architecture.


## 10. Relevant discussion record

The following preserves the questions and suggestions that motivated the framework. Short quotations retain the user's wording apart from obvious spelling corrections. The accompanying interpretations are the present synthesis, not quotations.

### 10.1 From abstraction to a learned interface

> ‘Revisit our initial three tenets of discreteness, sequentiality, and syntax. I want to perform an ablation study on the three.’

The original request included removing discreteness, sequentiality and both together, with standard language as the all-three case. Section 8 preserves that factorial ambition while making clear that three binary variables give eight configurations and that syntax needs a measurable definition.

> ‘Can a neural policy come up with its own language to describe variations in tasks?’

The motivating variations were cube colours and sizes, with unseen combinations used to test independently recombinable behavioural controls. The user wanted the abstraction and task policy to be learned together, with combinatorial structure providing a real benefit rather than an imposed annotation scheme.

> ‘I don't really see how we're adding anything scientifically beyond NLI and COIN.’

This objection remains active. Jointly discovering a latent goal interface, using demonstrations, or demonstrating held-out compositions is not sufficient positioning. The current distinction to investigate is optimisation and assessment of acquisition by replacement consumers, compared with reset-training and continuous-interface baselines. Even that belongs to an established teachability literature [R3–R5].

### 10.2 From learned representations to new knowledge

The discussion noted that models already learn without English or Python. Genie learns video and action representations without action annotations [R14]; V-JEPA 2 learns predictive visual representations and supports planning [R15]; LARP explicitly makes video tokenisation more suitable for downstream autoregressive modelling [R16]. The open research target is therefore not merely ‘invent tokens’.

The broader ambition was whether a learned language makes acquiring new concepts or mechanisms easier. The proposed visual-workbench experiment would first teach local transformations, then introduce a new operation such as propagating a change through a connected region, demonstrate it only in isolation, and test its use inside unfamiliar combinations. This is retained as N8/E8, with an explicit distinction between genuinely new operations and rediscovering a composition already expressible by the old vocabulary.

> ‘I am not interested in recombining existing abstractions into new ones. … I am interested in Transformers converting from learnt experience into a DSL.’

Accordingly, no source-operation names or program traces are supplied in the main experiments. Architectural biases remain allowed; their contribution is measured. A simulator's hand-written primitives are an evaluation scaffold, not a claim that the model has independently discovered the only correct decomposition.

### 10.3 What NLI and NEO actually buy

The user asked, step by step, what each model receives, emits, executes and minimises; why mean pooling makes sense; how each latent operation runs; whether input/output lengths are constrained; and what the most complex tested domains are. The key retained distinction is between task inference, intermediate execution and transfer to query inputs. A formalism should not silently assume arbitrary modalities or lengths merely because its functions have abstract names.

> ‘Do they actually establish task success, but not a consistent grammar?’

The present framework consequently separates task correctness, reusable token behaviour, formal grammar and learner portability. It does not deny the papers' generalisation results; it asks an additional question about what a new interpreter can acquire.

> ‘How is NLI different to an encoder–decoder Transformer with a discrete bottleneck?’

> ‘So is NEO basically \(F_C(F_B(F_A(x)))\) …? Oh, they also interleave encoding, right?’

These questions led to the expressivity analysis in Section 8 and the explicit producer boundary in Section 7. Whole-program decoding, recurrent execution and interleaved inference must be compared under fixed information and resource budgets. Architectural form alone does not establish a stronger language.

> ‘How can we formalise it in terms of a specification \(S\)?’

This led to \(M(S,x)=D(x,G(S))\) and the distinction between finite evidence and the set of functions it permits. It also exposed why the strict cube image bottleneck and the conditional program interface require different types.

### 10.4 Bottlenecks, categories and consistency

> ‘These works all constrain the system to generate something that is explicitly language-like. … Are there more subtle ways to get the benefit of language inside the inductive bias of an architecture?’

The discussion raised Webb's bottleneck work. Verified relevant references are the relational-bottleneck account [R17], Abstractors [R18] and ESBN [R19]. The exact second paper originally remembered as an ‘information bottleneck’ paper is not securely identified in the available record. The general information-bottleneck reference is Tishby, Pereira and Bialek [R28]; it should not be misattributed to Webb.

> ‘If you train an autoencoder on images, e.g. MNIST, object categories already emerge in the latent space, right? What would be the additional benefit?’

The additional benefit proposed here is measured through downstream learning, interventions and transfer. Cluster separation alone does not answer that question, and meaningful categories are not guaranteed by every reconstruction objective.

The wider discussion asked how abstraction and rules arise from task solving in natural language, mathematics and programming, and whether formalising intuition can expose discrepancies that revise intuition. It rejected a narrowly handcrafted consistency test and sought a broad commitment type whose content the model chooses.

> ‘Can a learner develop explicit commitments whose consequences expose errors in its own representations, while retaining enough independent grounding to distinguish improvement from self-confirmation?’

This remains a larger research question. The current framework studies acquisition and behavioural transfer, not the complete reflective cycle. Calling it merely ‘self-regularisation’ misses the independent learner and task outcomes; calling it emergent formal reasoning would overstate what is tested. Abductive methods [R22–R23] remain relevant context, not the main experimental proposal.

### 10.5 The optimisation questions that produced the current objective

> ‘How do they optimise the latent language over a non-differentiable process, e.g. training a new learner?’

The correction was that Ren et al.'s iterated-learning method does not optimise through future learners [R4]. A direct outer reward through a learner is a separate proposed variant. PPO is one possible estimator family, not a description of that paper's mechanism.

> ‘Could we have both inner and outer optimisation, and have the weights evolve according to some EMA?’

The framework permits both, while distinguishing a learned inherited prior from independent initialisation and distinguishing parameter smoothing from a learnability objective. The cost is the number and length of acquisition trials, not necessarily full convergence of every learner.

> ‘What if we spawn multiple generators, let each co-evolve with a learner, pick the few that work well, and then do some weight averaging?’

The population option is retained. Selecting a resident partnership alone rewards co-adaptation. Averaging faces coordinate and symbol-meaning incompatibilities. Copying and averaging are separate experimental choices, with PBT, model soups and DiLoCo supplying different precedents [R9–R11].

> ‘I still fail to see how that gives us an objective that encourages fast learning.’

This prompted the explicit finite-budget and learning-curve objectives. Mature held-out accuracy alone does not measure learning speed. Query success after controlled acquisition does.

> ‘Each original learner should also be initialised differently: otherwise you'd just be optimising for that particular initialisation.’

The final framework therefore averages over independently initialised learners, refreshes them across outer iterations, uses paired seed sets when comparing candidates, and reserves independent seeds for final assessment. Giving each generator one different resident partner is not enough.

## 11. Related literature and bibliography

The references below distinguish directly relevant precedents from adjacent approaches raised during the discussion. Links are to primary papers or proceedings where available. COIN is the user's and their co-authors' unpublished manuscript, provided for this discussion; it is listed as an internal reference without a public link or an invented author list.

### Main methods and acquisition pressure

**[R1]** Macfarlane, M. V., Bonnet, C., van Hoof, H. and Lelis, L. H. S. (2026). *Gradient-Based Program Synthesis with Neurally Interpreted Languages*. [Paper](https://arxiv.org/abs/2604.18907). Architectural starting point for the NLI extension.

**[R2]** Baek, D., Lee, G., Baek, J., Lee, H. and Ahn, S. (2026). *Learning to Theorize the World from Observation*. [Paper](https://arxiv.org/abs/2605.03413). Architectural starting point for the NEO extension. The architectural summary uses v1; Section 7.1.1 separately links the current v4 release and a pinned official implementation, with version differences stated.

**[R3]** Li, F. and Bowling, M. (2019). *Ease-of-Teaching and Language Structure from Emergent Communication*. NeurIPS. [Paper](https://proceedings.neurips.cc/paper/2019/file/b0cf188d74589db9b23d5d277238a929-Paper.pdf). Direct precedent for learner replacement as a pressure on language acquisition.

**[R4]** Ren, Y., Guo, S., Labeau, M., Cohen, S. B. and Kirby, S. (2020). *Compositional Languages Emerge in a Neural Iterated Learning Model*. ICLR. [Paper](https://arxiv.org/abs/2002.01365). Transmission-based pressure, distinct from direct outer optimisation through a learner.

**[R5]** Chaabouni, R., Kharitonov, E., Bouchacourt, D., Dupoux, E. and Baroni, M. (2020). *Compositionality and Generalization In Emergent Languages*. ACL. [Paper](https://aclanthology.org/2020.acl-main.407/). Motivates separating transmission, compositionality and original-pair generalisation.

### Optimisation and population mechanisms

**[R6]** Finn, C., Abbeel, P. and Levine, S. (2017). *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*. ICML. [Paper](https://proceedings.mlr.press/v70/finn17a.html).

**[R7]** Nichol, A., Achiam, J. and Schulman, J. (2018). *On First-Order Meta-Learning Algorithms*. [Paper](https://arxiv.org/abs/1803.02999). Reptile and first-order meta-learning; relevant to the inherited-initialisation variant.

**[R8]** Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. [Paper](https://arxiv.org/abs/1707.06347). An outer optimisation option, not evidence for the proposed language objective.

**[R9]** Jaderberg, M. et al. (2017). *Population Based Training of Neural Networks*. [Paper](https://arxiv.org/abs/1711.09846).

**[R10]** Wortsman, M. et al. (2022). *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. [Paper](https://arxiv.org/abs/2203.05482).

**[R11]** Douillard, A. et al. (2023; revised 2024). *DiLoCo: Distributed Low-Communication Training of Language Models*. [Paper](https://arxiv.org/abs/2311.08105).

### Task concepts, world models and downstream-friendly representations

**[R12]** The user and co-authors (2026). *Few-Shot Learning via Compositional Task Concepts* (COIN). **Unpublished internal manuscript**, supplied as `Coin.pdf`; especially Sections 3.1–3.2. The supplied review version is anonymised; the full author list is not specified here. Its continuous, additively composed task concepts are an important control and potential implementation base for the cube intent experiment. Reported performance is a manuscript claim, not independently reproduced here. No public link is available.

**[R13]** Ellis, K. et al. (2020 preprint). *DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning*. [Paper](https://arxiv.org/abs/2006.08381). Learns reusable symbolic libraries and search guidance, starting from supplied primitives. Relevant to cumulative abstraction, but not interchangeable with learning an unconstrained neural interface from observations.

**[R14]** Bruce, J. et al. (2024). *Genie: Generative Interactive Environments*. [Paper](https://arxiv.org/abs/2402.15391). Learned video tokenisation and latent actions from unlabelled video; a precedent against equating non-linguistic world learning with an unexplored direction.

**[R15]** Assran, M. et al. (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. [Paper](https://arxiv.org/abs/2506.09985). Predictive visual representations and subsequent action-conditioned planning; relevant continuous representation context.

**[R16]** Wang, H., Suri, S., Ren, Y., Chen, H. and Shrivastava, A. (2024; revised 2025). *LARP: Tokenizing Videos with a Learned Autoregressive Generative Prior*. [Paper](https://arxiv.org/abs/2410.21264). Shapes tokenisation for downstream autoregressive modelling. This is related to choosing representations for a consumer, but does not by itself establish our replacement-learner objective.

### Alternative architectural biases and composition mechanisms

**[R17]** Webb, T. W. et al. (2024). *The Relational Bottleneck as an Inductive Bias for Efficient Abstraction*. [Paper](https://arxiv.org/abs/2309.06629). An account of architectures that prioritise relations over object attributes; motivates testing less explicitly linguistic biases.

**[R18]** Altabaa, A., Webb, T., Cohen, J. and Lafferty, J. (2024). *Abstractors and relational cross-attention: An inductive bias for explicit relational reasoning in Transformers*. ICLR. [Paper](https://arxiv.org/abs/2304.00195). Earlier versions used the title *Abstractors: Transformer Modules for Symbolic Message Passing and Relational Reasoning*. Relevant to an architectural rather than external-language approach.

**[R19]** Webb, T. W., Sinha, I. and Cohen, J. D. (2021). *Emergent Symbols through Binding in External Memory*. ICLR. [Paper](https://arxiv.org/abs/2012.14601). Variable binding and indirection through external memory; an alternative route to reusable abstraction.

**[R20]** Goyal, A. et al. (2021). *Neural Production Systems: Learning Rule-Governed Visual Dynamics*. NeurIPS. [Paper](https://arxiv.org/abs/2103.01937). Learned rules bound to entities motivate relational and variable-binding tests beyond attribute combinations.

**[R21]** Du, Y., Li, S. and Mordatch, I. (2020). *Compositional Visual Generation and Inference with Energy Based Models*. NeurIPS. [Paper](https://arxiv.org/abs/2004.06030). Suggests a declarative alternative, composing learned energies and solving for outcomes. Its concept-conditioned distributions are not evidence that arbitrary concept semantics emerge without structure in the data.

### Consistency, induction and representational limits

**[R22]** Dai, W.-Z., Xu, Q., Yu, Y. and Zhou, Z.-H. (2019). *Bridging Machine Learning and Logical Reasoning by Abductive Learning*. NeurIPS. [Paper](https://proceedings.neurips.cc/paper/2019/file/9c19a2aa1d84e04b0bd4bc888792bd1e-Paper.pdf). Combines perceptual learning with logical correction and unknown-operation learning; the symbolic background is not absent.

**[R23]** Dai, W.-Z. and Muggleton, S. (2021). *Abductive Knowledge Induction From Raw Data*. IJCAI. [Paper](https://www.ijcai.org/proceedings/2021/0254.pdf). MetaAbd jointly learns perception and logic theories under supplied meta-interpretive machinery.

**[R24]** Yun, C., Bhojanapalli, S., Rawat, A. S., Reddi, S. J. and Kumar, S. (2020). *Are Transformers universal approximators of sequence-to-sequence functions?* ICLR. [Paper](https://arxiv.org/abs/1912.10077). Expressivity context; not a sample-complexity or unbounded-execution theorem.

### Further communication and representation precedents raised in the discussion

**[R25]** Lowe, R., Gupta, A., Foerster, J., Kiela, D. and Pineau, J. (2019). *Learning to Learn to Communicate*. Workshop paper. [Paper](https://openreview.net/pdf?id=rkxJrcHo2V). Learns a language-learning prior across partner protocols. The retrieved paper listing supports this positioning; this document does not claim a full replication-level comparison of its optimiser.

**[R26]** Gupta, A., Lanctot, M. and Lazaridou, A. (2021). *Dynamic population-based meta-learning for multi-agent communication with natural language*. NeurIPS. [Paper](https://proceedings.neurips.cc/paper/2021/file/8caa38721906c1a0bb95c80fab33a893-Paper.pdf). Population/meta-learning precedent with natural-language grounding, unlike the proposed from-scratch setting.

**[R27]** Rita, M., Strub, F., Grill, J.-B., Pietquin, O. and Dupoux, E. (2022). *On the role of population heterogeneity in emergent communication*. ICLR. [Primary publication page](https://research.google/pubs/on-the-role-of-population-heterogeneity-in-emergent-communication/). Heterogeneity in learning speed or capacity affects language structure; population size alone is an incomplete intervention.

**[R28]** Tishby, N., Pereira, F. C. and Bialek, W. (1999; arXiv 2000). *The information bottleneck method*. [Paper](https://arxiv.org/abs/physics/0004057). Compression of input information while retaining predictive relevance; a finite or low-dimensional channel does not automatically discover a compositional grammar.

**[R29]** Locatello, F. et al. (2020). *Weakly-Supervised Disentanglement Without Compromises*. ICML. [Paper](https://proceedings.mlr.press/v119/locatello20a.html). Paired observations sharing factors can support disentanglement. Such pairing is a source of structure even without individual factor names; include it explicitly if used in the cube task.

**[R30]** Goyal, A. et al. (2019; revised 2020). *Recurrent Independent Mechanisms*. [Paper](https://arxiv.org/abs/1909.10893). Sparse communication and selective updates among recurrent modules provide a modular alternative to a serial symbolic interface.

**[R31]** Locatello, F. et al. (2020). *Object-Centric Learning with Slot Attention*. NeurIPS. [Paper](https://arxiv.org/abs/2006.15055). Exchangeable object-centric slots are relevant to separating perceptual grouping from the later acquisition of a language.

**[R32]** Cranmer, M. et al. (2020). *Discovering Symbolic Models from Deep Learning with Inductive Biases*. NeurIPS. [Paper](https://arxiv.org/abs/2006.11287). Extracts symbolic relations from trained neural components using symbolic regression; relevant to the broader experience-to-formalism question.

Additional benchmark references for Section 9.6:

**[R33]** Shi, K., Hong, J., Deng, Y., Yin, P., Zaheer, M. and Sutton, C. (2024). *ExeDec: Execution Decomposition for Compositional Generalization in Neural Program Synthesis*. ICLR. [Paper](https://arxiv.org/abs/2307.13883); [official code and datasets](https://github.com/google-deepmind/exedec). Repository snapshot inspected: `ef046ce2cc3fcd024e32f5dfe00e69700dac82ed`. Dataset counts were checked from the downloaded JSONL files, not inferred from the README.

**[R34]** Google DeepMind, ExeDec implementation, same pinned snapshot: [generation script](https://github.com/google-deepmind/exedec/blob/ef046ce2cc3fcd024e32f5dfe00e69700dac82ed/tasks/deepcoder/dataset/run_data_generation.sh), [record generation](https://github.com/google-deepmind/exedec/blob/ef046ce2cc3fcd024e32f5dfe00e69700dac82ed/tasks/deepcoder/dataset/write_data.py), [structural sampling](https://github.com/google-deepmind/exedec/blob/ef046ce2cc3fcd024e32f5dfe00e69700dac82ed/tasks/deepcoder/sample_random.py), and [DSL semantics](https://github.com/google-deepmind/exedec/blob/ef046ce2cc3fcd024e32f5dfe00e69700dac82ed/tasks/deepcoder/deepcoder_dsl.py). These files were inspected locally to verify flags, split directions and defaults. Generation/training commands have not been executed.

**[R35]** I2RT Robotics. *YAM Arm Series*, official documentation. [Models and control interface](https://doc.i2rt.com/products/yam); [SDK/model repository](https://github.com/i2rt-robotics/i2rt). Supports the source availability and joint-control description; our grasping benchmark is a proposed implementation.

**[R36]** Ross, S., Gordon, G. and Bagnell, D. (2011). *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. AISTATS. [Paper](https://proceedings.mlr.press/v15/ross11a.html). DAgger provides the precedent for collecting expert labels on learner-visited states; it is an optional extension to the initial offline BC protocol.

**[R37]** Baek et al., official *Learning to Theorize* implementation. [Repository](https://github.com/ahn-ml/learning-to-theorize), inspected commit `a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10`. Section 7.1.1 maps components to pinned files and distinguishes the public release from the historical paper summary and our extensions.

**[R38]** Zhao, Kumar, Levine and Finn (2023). *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*. [Paper](https://arxiv.org/abs/2304.13705), [ACT/ALOHA project](https://tonyzhaozh.github.io/aloha/), [official ACT implementation](https://github.com/tonyzhaozh/act). Code inspected at commit `742c753c0d4a5d87076c8f69e5628c79a8cc5488`. Our deterministic, discrete-goal-conditioned single-arm variant is specified in Section 5.1.1.

**[R39]** Jang, Gu and Poole (2017). *Categorical Reparameterization with Gumbel-Softmax*. [Paper](https://arxiv.org/abs/1611.01144), especially Section 2.2 on the straight-through estimator. Section 5.1.2 distinguishes our deterministic softmax STE from its stochastic Gumbel–Softmax alternative.

## 12. Claims to keep separate in any eventual paper

1. We learned a finite code useful for a task.
2. The code is easier for fresh consumers to learn than the controls.
3. Its reusable organisation contributes causally to that advantage.
4. Discreteness contributes beyond an equally optimised continuous interface.
5. The advantage transfers to unseen combinations, consumer families or modalities.
6. The interface supports acquiring genuinely new mechanisms.
7. The system develops explicit commitments and revises its representations in response to their independently tested consequences.

These are distinct claims, not a strict implication chain: acquisition, discreteness and OOD transfer require different controlled comparisons. Claims about causal organisation, new mechanisms and reflective revision need evidence beyond task success. The immediate programme targets claims 2–5 across the cube, NLI and NEO settings, with claim 1 as a prerequisite and claims 6–7 retained as distinct extensions.


---

# Implementation pre-registration: 22 October 2026

**Kind:** experiment. **Status:** registered before implementation and model data.
**Project:** `language-regularisation` (Python package: `language_regularisation`). Sections 1–12 above are a byte-preserved copy of Vincent's source proposal; the additions below make the implementation contract explicit. The proposal's optional and later extensions remain optional/later, not silently asserted as implemented.

## Positioning

This experiment operationalises the ambition in [[& Waddle Research/Archive/- MLMP/Whitepaper|the MLMP whitepaper]]: learn useful primitives without supplied meanings, and test their contribution to efficient learning. It extends [[@ Chronology/2026/2026-10/2026-10-20 ChatGPT Emergent Language Discussion|the goal-interface proposal]] from joint task solving to acquisition by independently initialised consumers. [[& Experiments/neo-representation-bottlenecks/RESULTS|The earlier NEO experiment]] tested representations but failed its replication/transfer gate; its support-fitting failure motivates independent query execution and a competence gate here. This line uses newly released official NEO code as a reference and compares joint, reset-only and explicit acquisition training on shared tasks; it does not resume or reinterpret the earlier failed campaign.

## Hypotheses, nulls and decision rule

H1: at a matched channel, information allocation and mature-consumer competence, explicit acquisition training improves the weighted early exact-output accuracy (symbolic) or correct-object lift success (manipulation) of independently initialised consumers relative to task-only joint training and reset-only training. The presumed mechanism is pressure on the producer to make task distinctions reusable across consumer initialisations. H0: no reliable acquisition improvement; stronger resident competence or additional training compute can explain the observed gap.

H2: hard codes retain an acquisition or structural-generalisation advantage against equally optimised continuous controls. H0: continuous controls match or outperform hard codes. H3: any advantage depends on code organisation, and decreases under collision-free whole-program recoding more than under a global symbol permutation. H0: the organisation controls do not support this account. These hypotheses do not establish human-like syntax.

Report all seeds. Use paired comparisons and hierarchical bootstrap intervals over five generator runs, with ten consumers nested within each generator, separately by domain and split. H1 receives support only if the paired 95% interval for early accuracy difference is strictly positive against both baselines, the longer-run assessment accuracies differ by at most five percentage points, and the competence/code-use gates pass. Also report the total-compute-matched contrast; without it, describe an optimisation trade-off. No cross-domain universal conclusion follows from one passing split. Pilot runs calibrate budgets only on ID development; final tests remain sealed until configurations are locked.

## Gates

G0: invariant and deliberate-break tests pass; exact evaluators and split audits pass. G1: resident validation accuracy exceeds a code-removed control by at least ten percentage points, with at least 80% exact query accuracy for symbolic tasks. Manipulation additionally requires at least 90% physical expert success in every shape–size stratum, followed by at least 80% ID correct-object lift and retention under the learned policy. These are initial feasibility thresholds, not measured outcomes. Amendments before confirmatory runs must be dated in PLAN and logs. A failed G1 blocks scientific acquisition claims, not debugging.

## Explicit invariants

| ID | Invariant | Why it matters |
|---|---|---|
| I1 | Support/query inputs differ; model-facing records exclude programs, traces, category labels and query targets from producer input. | Prevents target/source leakage. |
| I2 | Strict held-out functions/categories never enter training, validation, selection or outer rewards; final manifests built first. | Preserves structural generalisation. |
| I3 | Hard-channel forward values are one-hot with declared vocabulary/length; no reference hidden states or soft side channel. | Defines what is transmitted. |
| I4 | Fresh consumers reset every parameter, embedding and optimiser state; seeds are independent, refreshed and paired between methods. | Measures acquisition rather than inheritance. |
| I5 | Producer values and buffers remain fixed within acquisition; all NEO reference components are producer-owned. Evaluation is detached and mutation-free. | Keeps a stable language. |
| I6 | Meta-gradients include the dependency through inner updates and use declared surrogate/optimiser semantics. | Implements the actual learning objective. |
| I7 | Joint has no acquisition/reset/auxiliary pressure; reset-only co-adapts the producer; outer queries never enter inner updates. | Separates causal conditions. |
| I8 | Typed sequence exactness includes type, length and values; malformed/overlength outputs fail. | Prevents false symbolic success. |
| I9 | Manipulation training scenes/exemplars exclude all eight triples, have one target, use fixed-scale exemplars and train-only normalisation. | Prevents visual and goal shortcuts. |
| I10 | Actions are real MuJoCo joint controls; success requires correct physical lift and retention; padding has no loss weight. | Prevents simulator and loss shortcuts. |
| I11 | Search and candidate selection use supports only; released tests are unchanged with fold-local search. | Prevents inference leakage. |
| I12 | Manifests/checkpoints carry hashes, seeds, costs and condition; failures/censoring remain in aggregates; every figure has PDF variants and CSV. | Makes results auditable. |

## Source preservation

Source SHA-256: `ce526fc97421aaafbf696697489618dce37f2e0a58edea8e093a2acbecc9ebe5`. The preservation test checks the complete source prefix against this digest. New implementation decisions belong in PLAN.md and dated logs.

## Dated development amendment — 23 October 2026: compact CVAE-ACT competence restart

After the complete original control failure (oracle 7/721; direct exemplar 0/721), the user explicitly requested stopping the continuation jobs, adopting useful architecture/training changes from the sibling `policy-surprise`, and restarting training. This amendment precedes the new full-budget development runs. It supersedes the deterministic/no-ensemble choice only for the separately labelled `compact_cvae` development recipe; historical `act` configurations retain their original behaviour.

The new goal-conditioned consumer uses a 24/48/64-channel CNN, 64 spatial scene tokens, width 128, two decoder layers, four attention heads, feed-forward width 512, zero dropout and an eight-command horizon. The exemplar encoder is independent of the scene encoder. Oracle factors remain privileged; learned/direct conditions still obtain goal evidence only from the exemplar. The training-only CVAE has two posterior layers and a 16-dimensional latent, with a masked action posterior and loss
\[
\mathcal L=\mathcal L_{\mathrm{masked\ L1}}+10\,\mathbb E_b\!\left[\sum_j D_{\mathrm{KL}}(q(z_j\mid a, o)\,\|\,\mathcal N(0,1))\right].
\]
Inference always uses \(z=0\), without actions or posterior sampling. Action-conditioned training can introduce a shortcut around the goal; this is a declared development trade-off. Goal dependence must still pass the original resident/no-code physical gate before acquisition claims. No evaluator labels enter non-oracle models, and MuJoCo, observations, action units, scene families and physical success criteria remain fixed.

The predeclared seed-0 scratch budget is 62,500 updates of 128 examples: 8,000,000 frame-start visits, approximately 5.77 passes over 1,385,600 successful training starts. This matches the approximate example-visit budget of the sibling's 400-epoch/20,000-frame recipe, not 400 epochs over this larger corpus. AdamW uses peak learning rate \(3\times10^{-4}\), 1,000 warmup updates, cosine decay to \(3\times10^{-5}\), weight decay \(10^{-4}\), and gradient clipping at 1. The final update is selected prospectively. There is no intermediate validation or best-checkpoint search; one demonstration validation and complete physical ID validation follow training. This differs deliberately from the sibling's physical checkpoint selection, following the user's request to train first and validate later.

Execution replans every 20 Hz command and averages predictions for the same current endpoint with weights \(\exp(-0.1\,\mathrm{age})\), retaining at most eight chunks and resetting history per episode. Physical assessment covers every one of the 721 declared ID goals exactly once, including failed-expert goals, using disjoint parallel shards. The unchanged 80% control gate governs progression; this restart does not establish acquisition evidence or open sealed final tests.

## 23 October 2026 prospective amendment: separate visual object selection

At the user's request, add a distinct experiment without replacing any manipulation experiment or result. Work stays on main in `experiments/object_selection/`; data/configuration/run identities are separate. I1–I7, I9's visual information boundaries, and I12 apply; physical-action invariant I10 continues to bind robotics and is not claimed for this selection task.

An independently rendered goal image specifies an exact colour/size/shape triple. A fresh consumer sees only the exported interface and four candidate images and predicts the target index. Exactly one candidate matches; each other candidate differs in one distinct factor. Render identities are disjoint between goal/candidate roles and all partitions. Category-independent nuisance seeds vary orientation, lighting and floor shade at the original fixed camera scale. Target indices are balanced, distractors shuffled; candidate scoring shares weights across positions. All eight held-out corner triples are excluded from every training/validation image, including distractors. Test OOD targets use those triples with candidates from the complete ontology. This controlled multiple-choice task does not establish physical competence.

Declare final partitions before generating pixels: train-fit 200 episodes/category and24 views/category/role; outer-query40 and8; ID validation20 and8; final ID20 and8; final OOD140 and8. The first four contain56 target categories, the last8. Roles have separate image banks within each partition; examples may reuse a partition's renders but never cross partitions. Distinct labelled examples canonicalise candidate identities and the matching image, ignoring candidate order and repeated goal specifications. Persist all failures and verify final corpus checksums before model use.

The learned interface is hard-forward straight-through \(V=4,L=3\), with separate fresh CNN producer and consumer. Oracle sends the three factor one-hots; direct sends a continuous64-dimensional visual embedding; capacity-matched continuous sends12 unconstrained values. These are explicitly different controls. The common CNN uses channels16/32/32, fixed full-frame128-to64 average downsampling and spatial4×4 pooling with a64-dimensional projection. The consumer scores each candidate from its visual features, a64-dimensional code projection and their elementwise product. No pretrained/frozen visual front end is inherited by an independent consumer.

Follow all five stages from §9.0 under `configs/object_selection/v1.json`. A separate seed-0 ID-only development pilot must reach80% exact selection and a ten-point identity/no-code gap for each declared control, with a full-budget exact-meta resource check. This pilot does not count towards the five generator runs (100–104) and ten nested paired final consumers (1000–1009). Stage1 uses6,000×128 Adam updates at1e-3, clip1, fixed final selection. Stage2 uses two independent development consumers to2,048 updates. Stage3 copies each Stage1 producer into persistent and reset continuations for16,384 updates; the reset consumer is fresh immediately and every1,024 updates. Persistent selection is final; reset selection uses resident ID accuracy only at age1,024. Trace raw/aligned code drift on fixed ID probes. Stage4 starts from the same Stage1 producer and performs128 outer iterations, four independent32-step learners each, batch16, exact differentiable Adam1e-3, equally weighted outer losses at1/8/32,64 outer-query records, producer Adam2e-4. Producer values stay fixed within each trial and no graph is detached. Final meta iteration is selected prospectively. No final test outcome selects weights.

Stage5 executes the complete core final ID/OOD acquisition curves for every trained generator/condition, including seeds failing competence. Fresh consumers train on fit only, use batch128 and the same architecture/Adam1e-3; checkpoints are0/1/8/32/128/512/1,024/2,048. Pair initialisations and data order across methods. Analyse the joint, persistent, reset, acquisition and continuous producers; include development no-code, unadapted slot/symbol/finite whole-code interventions and fit-only ridge factor probes. Finite-catalogue coverage is reported, never silently discard unseen codes. Use paired generator/nested-consumer bootstrap intervals, retaining all conditions and reporting late accuracy and competence gates alongside early acquisition. All figures have titled/untitled PDFs and CSVs.

The added consumer-update counts match across persistent/reset/meta, but their example visits and total compute do not; this initial comparison cannot by itself establish a total-compute-matched H1 result. Report actual costs including inherited joint training, probes and evaluation. A full capacity sweep, relearnt finite-code interventions, architecture transfer and compute-matched extension remain explicitly untried, not implied by completion of the five core stages. Keep every historical robotics gate and failure unchanged.

Before launch, clarify Stage3 snapshot diagnostics: at update0 and each4,096 updates, freeze both persistent/reset interfaces and train two additional fresh development consumers for512 updates, measuring32/128/512. These shorter snapshot curves diagnose evolution only; Stage2/final curves still extend to2,048. Their compute is additional and counted. Acquisition evaluation retains per-record predictions, targets and failures at every checkpoint in NPZ arrays, bound to the ordered evaluation record IDs.

## 23 October 2026 amendment: authorised longer selection training

After the learned selection interface scored625/1,120 ID with six observed codes, the user explicitly requested longer training. Continue that exact producer/resident-consumer checkpoint for **24,000 additional updates**, reaching30,000 total, in `runs/object-selection-20261023-longer-v1/` on main. Keep the corpus, hard-forward estimator, architecture, task-only loss, Adam learning rate1e-3, batch128 and clipping1 unchanged. Use a new seeded training order (seed1); the original checkpoint does not contain optimiser state, so Adam is necessarily freshly initialised. This is a weight warm start with inherited costs, not exact uninterrupted resumption or an isolated training-duration-only causal test.

Use the predeclared final update for full ID identity/no-code validation. Diagnostic code usage on a fixed1,120-record training-pool prefix at update0 and every1,000 updates neither selects checkpoints nor uses validation/OOD feedback. Save model, optimiser, sampler/RNG, seen-example ledger and costs every1,000 updates for potential later recovery. Keep the original failed run and all its costs unchanged; final tests stay unevaluated. Later stages remain conditional on competence and outstanding pilot/resource checks. Longer training tests one plausible remedy; do not claim a unique cause of code underuse or a guaranteed benefit.

Clarification before this continuation: nominal channel capacity is not the number of codes required by the candidate protocol. With only single-factor distractors, \(z(c,s,h)=(c+s+h)\bmod4\) changes for every target–distractor pair. Thus four properly organised codes suffice in principle, even across the full64-category ontology; this is a mathematical property, not a trained-model result. Six observed codes alone do not prove insufficient task information or uniquely diagnose collapse. Add training-only diagnostics for choice accuracy, independent goal/target-render code agreement and whether any distractor shares the goal's code. These diagnostics use existing training records and do not add loss terms or change selection.

## 23 October 2026 amendment: identity straight-through selection comparison

The user authorised trying an identity backward estimator after the gradient diagnosis. Keep the existing deterministic argmax/one-hot forward channel, CNN producer/consumer, task-only cross entropy, Adam LR \(10^{-3}\), batch128 and global clipping1. Compare the unchanged softmax surrogate to \(z=h+(a-\operatorname{sg}(a))\), with \(h=\operatorname{onehot}(\arg\max a)\). Parenthesised subtraction preserves exactly hard values for finite scores. The new derivative is identity with respect to scores; it is biased and is neither stochastic sampling nor NEO's normalised learned-vector quantiser. There is no auxiliary loss, score normalisation, noise, warmup or schedule.

Run three paired development seeds0/1/2 for6,000 updates each, from fresh parameters and Adam. Each pair shares initial producer/consumer tensors and minibatch order. The new namespace is `runs/object-selection-20261023-identity-ste-v1/`, with immutable per-condition/per-seed outputs. Register configuration in `configs/object_selection/identity_ste_v1.json`; retain all six outcomes, including failures. These are development replications, not the five-generator/ten-consumer acquisition campaign. Existing checkpoints/corpora remain unchanged.

Select the final update only and evaluate all1,120 ID-validation records with identity/no-code, retaining predictions and failures. The existing80% competence and ten-point code-use gates remain unchanged. Final ID/OOD outcomes and later stages stay unopened. A training-prefix code/collision probe and a fixed128-record gradient probe (seed231031, from training only) run every500 updates, including initialisation; neither selects checkpoints. Record score/code/parameter gradients, analytic estimator agreement, logit margins, implied clipping and code changes. Save Adam/sampler/RNG recovery every1,000 updates. Report paired seed differences and their range without treating repeated validation records across seeds as independent evidence. No rescue continuation or adaptive hyperparameter sweep is implied.

## 24 October 2026 amendment: warmup and decay for both estimators

The user requested one6,000-step run per gradient estimator, one on each GPU, and training-time measurements. Use two fresh seed0 runs sharing initial parameters and data order, with the unchanged hard-forward interface, architecture, task-only loss, Adam, batch128 and global clipping1. The only scientific recipe change from the previous seed0 pair is a shared learning-rate schedule:600 linear warmup updates to peak \(10^{-3}\), then cosine decay to \(10^{-4}\) at update6,000. At one-based update \(t\le600\), use \(\eta_t=10^{-3}t/600\); afterwards use \(10^{-3}[0.1+0.9(1+\cos(\pi(t-600)/5400))/2]\). Apply the rate before each optimiser update. Both producer and consumer use this schedule. No sampling, score normalisation or auxiliary loss is added.

Config: `configs/object_selection/warmup_decay_v1.json`. New namespace: `runs/object-selection-20261024-warmup-decay-v1/`; softmax on CUDA0 and identity on CUDA1. Preserve all previous runs. Keep final-only ID validation over all1,120 records, identity/no-code gates, every failure and existing training-only diagnostics/recovery. No final tests or later stages launch. Report training-loop time separately from total process wall time. This is a single development seed per estimator; historical constant-rate comparisons are descriptive and CUDA trajectories are not bitwise repeatable.

## 24 October 2026 amendment: longer schedules, then conditional exploration

The user authorised proposal1 and, unless perfect, proposal2 from the frozen failure audit, requesting a report after the latter. Run fresh softmax seeds0/1/2 for both6,000 and12,000 updates. Both retain600 linear warmup updates, peak learning rate \(10^{-3}\), cosine decay to \(10^{-4}\), batch128, Adam, clip1, task-only cross entropy and the existing independent CNNs/hard message. The longer budget stretches the cosine portion from5,400 to11,400 updates. Initial weights and minibatch order are paired across conditions. Final-only deterministic ID validation includes all1,120 records; historical seed0 results remain separate because CUDA trajectories are not bitwise reproducible.

Interpret perfect conservatively as all three12,000-step runs reaching1,120/1,120. Unless this holds, launch three fresh paired12,000-step runs with annealed hard Gumbel exploration. For training update \(t<9000\), use noise amplitude \(\alpha_t=[1+\cos(\pi(t-1)/8999)]/2\); for \(t\ge9000\), use zero. Draw independent \(g=-\log(-\log u)\), with float32 uniform values clamped to \([\epsilon,1-\epsilon]\), from an isolated seeded device RNG. Let \(a'=a+\alpha_t g\), \(p=\operatorname{softmax}(a')\) at temperature1, and \(z=\operatorname{onehot}(\arg\max a')-\operatorname{sg}(p)+p\). Both sampling and the softmax derivative use the perturbed logits. This remains a hard forward channel; it is not NLI's soft-message method. Evaluation and training-only diagnostic probes always use deterministic hard argmax. The final3,000 updates are noise-free consolidation. No auxiliary objective, factor labels, score normalisation or architecture change is authorised in this comparison.

Configs: `configs/object_selection/{schedule_6k,schedule_12k,gumbel_12k}_v1.json`. Queue: `scripts/run_selection_exploration.py`, fresh namespace `runs/object-selection-20261024-longer-exploration-v1/`, at most one job per GPU. Frozen source/config/corpus identities are checked before launches; complete results, paired initialisations/order, checkpoints and26 Adam states are audited. Save the independent exploration RNG alongside optimiser/sampler/global RNG recovery. Training-only probes every500 steps are deterministic and do not consume exploration randomness; recovery every1,000. The conditional decision is recorded after all six schedule runs, never based on an intermediate checkpoint. Keep all runs/failures. Final tests and five-stage progression remain unopened regardless of these development outcomes. Report all seeds, means/ranges and paired differences; do not claim precision from repeated validation images. No adaptive tuning or contrastive third proposal follows automatically.

## 24 October 2026 amendment: matched normalised-score noise sweep

The user authorised the proposed noise sweep first and requested an explanation of NEO normalisation afterwards. Run three fresh paired seeds0/1/2 for each of no noise, Gumbel and Gaussian. Every arm uses the same fixed categorical-score normalisation: per four-symbol slot, \(b_i=(a_i-\bar a)/\sqrt{\frac14\sum_j(a_j-\bar a)^2+10^{-4}}\), implemented as LayerNorm with no learned scale or bias. This preserves noise-free argmax in exact arithmetic and bounds individual transformed scores by \(\sqrt3\). It is a score-scale control, not the learned-vector VQ/commitment/EMA method used in NEO. No consumer architecture, auxiliary objective, factor supervision or visual pretraining is added.

All arms train for12,000 steps with600 linear warmup to1e-3, cosine decay to1e-4, batch128, Adam/clip1 and task-only cross entropy. No-noise uses hard argmax of \(b\) with softmax backward. Noisy arms use \(b'=b+\alpha_t\epsilon\), hard argmax forward and temperature1 softmax backward through the same perturbed scores. The amplitude is \(\alpha_t=[1+\cos(\pi(t-1)/8999)]/2\) for \(t<9000\), zero thereafter. Gumbel noise is standard (uniform draws clamped to floating-point epsilon); Gaussian noise is \(N(0,\pi^2/6)\), so per-score noise variances match before finite-precision truncation. Gumbel's common mean offset has no effect on ideal softmax/argmax. Equal variance does not imply equal choice probabilities. Each stochastic arm has an isolated, recoverable seeded device RNG; data order and initial parameters are paired, not the actual draws across different distributions.

Configs: `configs/object_selection/noise_{none,gumbel,gaussian}_v1.json`. Namespace: `runs/object-selection-20261024-normalised-noise-v1/`. Run `scripts/run_selection_exploration.py --noise-sweep` with at most one job per GPU, fresh output, unchanged bound sources/corpus/configs and no conditional early exit between arms. All nine outcomes are retained. Select only final checkpoints, assess all1,120 ID-validation records with identity/no-code, keep final tests and later scientific stages unopened. Training probes every500 updates are deterministic and measure both normalised-score and raw-head gradients; recovery every1,000 includes optimiser, data/noise/global RNG and schedule state. Report all seeds/means/ranges/paired differences; CUDA bitwise repeatability and reused-category uncertainty limitations remain. Old unnormalised runs remain separate historical controls, not directly isolated estimates of noise-family effects under this new parameterisation. No Gaussian or normalisation outcome exists at registration.


## 24 October 2026 amendment: normalisation without learning-rate scheduling

The user authorised an ablation of the successful normalised, no-noise selection recipe with no learning-rate scheduling. Run three fresh paired seeds 0/1/2 for 12,000 updates at constant Adam learning rate $10^{-3}$, equal to the scheduled recipe's peak. Omit `lr_schedule`; neither warmup nor decay is used. Keep fixed per-slot LayerNorm (epsilon $10^{-4}$, no affine parameters), hard argmax forward/softmax backward, temperature 1, no exploration noise, existing CNNs, task-only cross entropy, batch 128 and gradient clip 1. Initial weights, minibatch order, training probes and data partitions match the prior normalised no-noise runs. Adam moments remain adaptive; “constant” refers to its configured learning rate.

Config: `configs/object_selection/normalised_constant_v1.json`. Fresh namespace: `runs/object-selection-20261024-normalised-constant-v1/`; command `scripts/run_selection_exploration.py --constant-lr-ablation`, with at most one job per GPU. All three seeds run regardless of outcomes; final-only evaluation covers all 1,120 ID-validation records and no-code controls. Keep failed outcomes, diagnostics every 500 steps and recovery every 1,000. Final tests and later stages remain unopened. Compare all seeds, mean/range and paired differences with the completed `noise_none` runs (1113/1120/1078 correct). This isolates removing warmup and decay together at fixed peak rate; it does not separate their effects or match cumulative learning rate. CUDA non-bitwise trajectories and three-seed uncertainty remain limitations. No new result exists at registration.


## 24 October 2026 amendment: fixed normalised-score scale sweep

The user explicitly requested scales0.1,0.5,1 after discussing smaller normalised scores. Run nine fresh trials: all three scales with paired seeds0/1/2. For each four-symbol slot, let $b=\operatorname{LayerNorm}(a)$ with epsilon $10^{-4}$ and no affine parameters; send $h=\operatorname{onehot}(\arg\max sb)$ forward and use $p=\operatorname{softmax}(sb)$ in $h-\operatorname{sg}(p)+p$ backward. Fixed positive scale $s$ is0.1,0.5 or1; no gradient compensation is applied. Thus $\partial p/\partial b=s[\operatorname{diag}(p)-pp^\top]$: flatter probabilities compete with the smaller chain-rule factor. These scales correspond to relaxation temperatures10,2,1 relative to the normalised scores, with unchanged ideal hard winners for fixed weights and no sampling.

Use the recent constant-rate recipe:12,000 updates, Adam LR0.001 from beginning to end, batch128, clip1, task-only cross entropy, unchanged independent CNNs/hard three-by-four message, no noise, no auxiliary losses or visual pretraining. Pair initial parameters, minibatch order and diagnostic identities across scales. Re-run scale1 within this sweep; keep previous scale1 trials as historical evidence and acknowledge non-bitwise CUDA trajectories. Select the final checkpoint only and assess every1,120 ID-validation record with identity/no-code. Retain all outcomes regardless of competence, training probes every500 steps and recovery every1,000. Final tests and later stages remain unopened.

Configs `configs/object_selection/score_scale_{01,05,10}_v1.json`; namespace `runs/object-selection-20261024-score-scale-v1/`; command `scripts/run_selection_exploration.py --score-scale-sweep` with at most one job per GPU. Audit complete source/config/corpus/record/recovery identities and all seeds, including scaled score bounds $s\sqrt3$. Probes hook scores after scaling for the softmax derivative, retain raw-head gradients through LayerNorm and scale, and add probability confidence/entropy. Report means/ranges, paired changes and learning dynamics without interpreting more uniform relaxation as guaranteed stronger task gradients. Three reused development seeds do not establish a universal optimum or OOD performance. No result exists at registration.


## 24 October 2026 — selected resident recipe and Stage 2 status

The user selected score scale1 and requested the best observed learning schedule. Adopt `configs/object_selection/selected_resident_v1.json` for subsequent resident joint-training development: learned hard softmax STE, fixed slot LayerNorm epsilon $10^{-4}$, explicit score scale1, no noise, Adam/clip1/batch128,12,000 updates,600 linear warmup to $10^{-3}$ then cosine decay to $10^{-4}$. This is numerically the completed `noise_none_v1.json` recipe with explicit default scale and new descriptive labels. Do not change any old config or source-bound run. Its three-seed ID results1113/1120/1078 (mean98.54%, minimum96.25%) are the highest mean among the registered recent three-seed recipes, not proof of an optimal schedule. The constant-rate mean97.86% and scale sweep outcomes remain binding history. The choice uses development evidence only; no final test or new optimiser run is part of this adoption.

Stage audit: the original campaign and pilot still record `stopped_bad_result` at learned625/1120, correctly preserving that historical failure. The later development sweeps demonstrate resident competence/code dependence but do not run Stage2. No selection Stage2 consumer curves or exact-meta preflight artefact exists. Stage2 freezes the learned producer and trains wholly independent consumers, including fresh visual encoders, recording acquisition curves. The registered development assessment uses consumers2000/2001 through2,048 updates at checkpoints0/1/8/32/128/512/1024/2048; the five-generator/ten-consumer final comparison remains separate. The original continuous pilot and selection-specific exact-meta resource preflight remain pending. No replacement-consumer acquisition or OOD claim can be inferred from resident accuracy.

Runner gotcha: the tested schedule is implemented in `continue_training.train_more`, used by `experiments.object_selection.estimator_comparison`. The original five-stage `run.py` joint path uses `ordinary_training`, and `config_train` does not read `lr_schedule`; pointing that campaign at a schedule-bearing JSON would silently retain constant LR. Therefore the chosen resident config is explicitly for the tested development runner. Before a resumed campaign, wire and verify the intended stage-specific scheduling and remaining gates in a new protocol/run; do not merely relabel an old constant-rate run or assume resident scheduling has been validated for frozen-producer acquisition. Existing final partition boundaries remain intact.


## 24 October 2026 — full-choice selection experiment

The user requested distractors that eliminate the class-code sharing shortcut revealed by the code atlas. Add a separate `object-selection-full-choice-v1` corpus on main; retain the original four-way corpus, configs, results and local HTML unchanged. The original one-factor negatives were intended as hard visual comparisons but permit a four-code colouring; the new task explicitly demands identifying the complete category.

Each ID record presents one candidate from every one of the 56 ID colour–size–shape categories. Each candidate board (images **and order**) is paired with every available goal view of every allowed target category. The producer still receives only a goal image, and the consumer receives only its hard message and the candidate images. If two different categories share a code on any included goal views, the identical board and message require two incompatible answers. Therefore perfect deterministic ID selection requires disjoint observed code supports between categories and at least 56 messages. With 64 possible messages this is representable, but optimisation may still collapse or share codes and incur errors. Category-constant four-code solutions score at most $4/56$ on balanced ID boards; a no-code deterministic consumer scores $1/56$. This is a finite-corpus identifiability guarantee, not guaranteed learning or generalisation.

Preserve the eight held-out target combinations. Test OOD boards contain all 64 categories, with only the eight held-out categories used as targets. Their shared boards require eight distinct target-class messages for perfect OOD performance; they do not independently establish 64-way code injectivity across ID and OOD classes or force unseen classes to reserve unused messages. No final input is encoded or scored during dataset construction. Final-first allocation and separate images/render seeds per split/role remain intact.

Use seed 231026 and the original view budgets (24,8,8,8,8). Board budgets in train-fit, outer-query, val-ID, test-ID, test-OOD order are (160,5,3,3,18). Resulting record counts are (215040,2240,1344,1344,1152). Every board contains the full Cartesian product of target categories and goal views. The 160 fit boards provide 8960 distinct canonical labelled candidate sets, enough for the previously registered 8192-label maximum acquisition budget; the 24 goal renditions per labelled set are repetitions, not additional canonical labels. Board images/order are independently seeded and target-independent; all ID positions are balanced within every board. OOD target positions are randomised without adding ID targets to the held-out-target split.

Materialise `runs/object-selection-20261024-full-choice-v1/dataset/` using `PYTHONPATH=. uv run python -m experiments.object_selection.full_choice --source-dataset runs/object-selection-20261023-v1/dataset --output runs/object-selection-20261024-full-choice-v1/dataset`. Copy the original checksum-verified real MuJoCo RGB bank byte-for-byte, checking all image identities and render seeds. Retain original renderer/source provenance separately from new declaration sources and snapshot the new sources. This avoids redundant rendering and does not create synthetic substitute observations. The full-choice validator rejects missing goals/views/boards, board changes between goals, role leakage and incomplete candidate sets; the original four-way declaration remains the default.

Retain the selected scale-one, noise-free, normalised softmax STE and warmup/cosine recipe for subsequent development. This amendment sets up data only: no training, final evaluation or later stage is launched. Training now processes 56 candidate images per ID record instead of four, so old timings and resident competence cannot transfer. Benchmark resource use before training; do not silently reduce the batch, schedule, exact meta horizon or other method settings. The existing consumer supports variable candidate counts without changing its architecture. Old one-factor failure analysis and the frozen code atlas/grid describe only the original corpus; do not apply their assumptions to full-choice records. The campaign scheduling gotcha remains: use the tested continuation-based development runner, and explicitly repair/verify stage-specific scheduling before any five-stage campaign.


## 24 October 2026 — configurable pair-cover selection (supersedes full-choice adoption)

The user rejected the 56-candidate task and approved greedy pair coverage with one target and six distractors, then required candidate count to be configurable (at least two) and requested a check that sample budgets suffice for complete coverage. Keep the original four-way and full-choice corpora/configs/results intact on main. The new experiment is `object-selection-pair-cover-v1`; the intended generated corpus is `runs/object-selection-20261024-pair-cover-k7-v1/dataset/`. No training is part of this dataset-generation request.

`experiments/object_selection/pair_cover.py` exposes `candidate_count` (CLI `--candidate-count`, default7). It accepts integer counts from2 up to the smallest split's available category pool, currently56. It starts with all uncovered required unordered category pairs. Seed each block with a pair favouring less-used endpoint classes and seeded tie priorities. Greedily fill the remaining slots by maximum new uncovered edges, then least-used class, then seeded priority. Remove the block's covered edges and repeat until none remain. This is a deterministic seeded covering heuristic, not a proof of minimum cover size. Candidate count does not change the three-slot/four-symbol message capacity.

For each selected class block, choose one real candidate image per class, shuffle candidate order independently of target, and keep that exact image/order context fixed while asking for every included allowed target and every available goal view. For any two classes and any two of their allocated goal views, some identical candidate context therefore requires opposite answers. If those goals share a hard message, any deterministic decoder receiving only message/candidates must fail at least one example. Perfect ID selection requires disjoint cross-class code supports and at least56 codes. The guarantee does not force optimisation to succeed, one code per class, semantic factorisation, perfect unseen-view generalisation or a unique numerical encoding. Sparse pair coverage can penalise a particular alias in relatively few records; report actual collisions as well as accuracy.

ID splits cover all1540 class pairs. OOD keeps eight held-out target classes and64 possible candidate classes, covering all476 pairs with at least one held-out endpoint (28 held-out/held-out plus448 held-out/ID). Only held-out classes appear as OOD targets. This preserves final boundaries and tests all possible distractor types; it does not force64-class injectivity from training. No final images are passed to a model. Render seed231026, role/split identities and view budgets24/8/8/8/8 are unchanged.

Before materialisation, compute the exact record requirement of each generated greedy cover: sum the number of allowed targets on each block, multiplied by goal views per class. `--sample-budgets` optionally supplies five upper limits in train-fit/outer-query/val-ID/test-ID/test-OOD order. A budget below this complete-cover requirement raises a split-specific error with the required count. These are upper limits, not a request to pad to an arbitrary exact count; with no supplied budgets they equal the planned counts. The requirement is for this cover and all allocated goal views, not a claimed global optimum over possible covers. Record `minimum_coverage_records`, `planned_records`, `sample_budgets`, block/repeat counts and per-category frequencies. Full-record validation independently recomputes coverage and budget compliance, so falsely declaring completeness is rejected.

Train-fit also retains the registered8192 distinct canonical-label budget, adjustable with `--min-fit-labels`. Repeat the entire cover sufficiently many times, using different candidate-view assignments; do not count repeated goal views as new labels. A seeded affine permutation of the finite joint candidate-view index space ensures distinct candidate sets for repeats of each class block. Reject insufficient view capacity, and reject a sample budget that covers all pairs but cannot meet the distinct-label requirement. All other splits use one complete cover. Class frequencies are reported and need not be exactly equal; ID target positions are balanced on every board. OOD target positions are randomised.

Use `PYTHONPATH=. uv run python -m experiments.object_selection.pair_cover --source-dataset runs/object-selection-20261023-v1/dataset --output runs/object-selection-20261024-pair-cover-k7-v1/dataset --candidate-count 7`. `full_choice.materialise_from_bank` now provides the shared verified immutable bank copier; historical `full_choice.generate` wraps it with its unchanged declaration. The new copier verifies original checksums and identities, records original rendering provenance separately, copies rather than links the RGB bank, and snapshots declaration sources. No substitute renderer or image relabelling is introduced. The default four-way generator remains unchanged.

`configs/object_selection/pair_cover_resident_v1.json` retains the selected scale-one normalised/no-noise softmax STE and warmup/cosine numerical settings with separate experiment/condition labels. It is preparation, not a launched training run. Existing one-factor failure-analysis and atlas scripts remain specific to the old corpus. The original campaign schedule gotcha remains; use the tested schedule-aware development path if training is subsequently launched, and verify remaining five-stage prerequisites separately. Earlier 56-way adoption is superseded, while its data and evidence stay retained.


## 24 October 2026 — authorised pair-cover resident training

The user requested rerunning training on the completed seven-candidate full-pair-coverage corpus. Run three fresh development seeds0/1/2 with `configs/object_selection/pair_cover_resident_v1.json`:12,000 updates each, batch128, task-only Adam/clip1, three slots/four symbols, hard softmax STE, slot LayerNorm epsilon1e-4/no affine, score scale1, no exploration noise,600 linear warmup to1e-3 then cosine decay to1e-4. Keep all outcomes; do not warm-start historical four-choice weights or adapt the budget to intermediate accuracy. Each resident jointly trains on train-fit plus outer-query records, as in earlier resident sweeps; these partitions remain separate for later acquisition. Select the fixed final update only and assess all5656 ID-validation records with identity/no-code. Training-only gradient/collision probes every500 and exact recovery every1000 remain unchanged. No final ID/OOD model evaluation or later scientific stage is authorised by this rerun.

Use `scripts/run_selection_exploration.py --pair-cover-resident` with fresh output `runs/object-selection-20261024-pair-cover-resident-v1/` and dataset `runs/object-selection-20261024-pair-cover-k7-v1/dataset/`. This unconditional mode uses the existing source-bound two-GPU supervisor and complete validation/recovery/Adam audit. At most one worker per GPU; seed2 waits for a free slot. The two existing unrelated GPU jobs remain untouched. Inspect durable status and identities before any relaunch. The old campaign still ignores lr_schedule; this rerun uses the tested continuation-based scheduled development path.

Prelaunch inspection found a hard-coded four-candidate reshape in `continue_training.train_more`'s collision probe. It now derives candidate count from the actual batch, preserving the four-choice computation and optimisation. New two/seven-candidate regression tests exercise real optimiser updates, full gradient probes, recovery and independently recomputed collision metrics. No model architecture or optimiser algorithm changes. The corpus's recorded source snapshot remains its immutable generation provenance; training binds the current repaired sources separately. Before launching, perform25 real batch128 updates and full-batch gradient probes on each H100, using diagnostic seed19000 and the first25 rates of the production12k schedule, saving no usable model. Resource checks are not scientific accuracy measurements. Namespace `runs/object-selection-20261024-pair-cover-resident-v1-preflight/` retains script, source/corpus identities, timing, CUDA/host peaks and any failures. The preflight does not reduce the production budget or train on final data.


## 24 October 2026 — exact target balance, prospective dataset amendment

The user requires final target frequencies to differ by at most one and proposes repeated greedy search. Create a separate `object-selection-pair-cover-balanced-v1` corpus at `runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset/`, preserving all previous corpora, models and results. Keep seed231026, seven candidates (configurable2–56), original split/view allocations and the8192 canonical fit-label requirement. No new training or final model evaluation is part of this change.

`experiments/object_selection/balanced_cover.py` runs16 deterministic seeded greedy covers per split. Each retains every required pair and then adds complete candidate blocks until every allowed target has exactly the same block degree. For ID blocks, increase the common degree until the remaining deficits sum to a multiple of candidate count and no deficit exceeds the required number of added blocks; fill each block from the largest deficits. For OOD, balance only the eight allowed held-out targets, filling unused slots with ID distractors. Pair reuse breaks ties. Select among feasible balanced covers by target-label count, block count, maximum required-pair frequency, then sum of squared pair frequencies. This is a reproducible heuristic, not a globally minimum cover or a guarantee of uniform pair frequencies.

Pair every complete board with every allowed target and every allocated goal view. Repeating the entire balanced cover preserves exact equality after expansion. Repeated class blocks use disjoint candidate-view assignments to preserve canonical label uniqueness. Sample-budget minima include the added balancing blocks and all goal views; reject insufficient budgets before materialisation. The validator independently counts actual final targets and rejects a spread above one, checks declared block multiplicities, all pairs, complete shared candidate contexts and canonical labels. Old default generation remains unchanged; opt in with `--balance-targets --greedy-restarts 16`. The normal loader recognises the new schema. The existing `--pair-cover-resident` supervisor is bound to the older schema and needs an explicit new protocol/configuration before training this corpus.

Correction/clarification of the balance discussion: the previous training cover was already nearly balanced, with28 classes appearing12 times and28 appearing13 times. Its12 repeats and24 goal views amplified this to3456 versus3744 records per class. Outer-query targets had96/104/112 records and validation96/104/112. Thus the old construction encouraged balance but did not enforce the requested final-count invariant. No causal claim that this modest imbalance explains the observed code collisions is established. The new dataset enforces equality; its effect on learning remains unmeasured.


## 24 October 2026 — authorised balanced discrete/continuous comparison

The user requested the discrete and non-discrete models on the completed balanced corpus, one on each GPU, with results reported afterwards. Register one fresh paired development seed0 per model in `configs/object_selection/balanced_channel_comparison_v1.json`. Use `runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset/` and a new queue namespace `runs/object-selection-20261024-balanced-channel-comparison-v1/`. Discrete runs on CUDA0; continuous on CUDA1. Existing unrelated GPU processes and every previous corpus/model remain untouched.

Both models use the existing independent CNN producer and consumer, the same12-dimensional communication tensor, identical initial parameter values, seed/order, batch128, task-only Adam/clip1,12000 updates,600 warmup to1e-3 and cosine decay to1e-4, with no exploration. The discrete arm uses the selected three-slot/four-symbol hard softmax STE with fixed per-slot LayerNorm epsilon1e-4 and scale1. The existing continuous control passes12 unrestricted real-valued head outputs, without normalisation, softmax, argmax or a finite codebook. Thus this compares the selected discrete recipe with the existing continuous control, not an isolated quantisation-only ablation: channel normalisation and the gradient map differ as well. Real-valued communication is not restricted to64 messages. No factors/labels enter either producer or consumer.

Joint training uses fit plus outer-query records, as previous resident sweeps. Select update12000 only; evaluate all5824 balanced ID-validation records once, retaining identity and no-code predictions. No intermediate validation, final ID/OOD inference, replacement-consumer acquisition or additional seeds are authorised by this comparison. One seed cannot establish cross-initialisation robustness. All outcomes, failures and partial progress must be retained.

`estimator_comparison --condition continuous` exposes the existing model via the tested scheduled runner; default remains learned. Effective continuous configuration records no score normalisation. `continue_training.train_more` preserves continuous channel tags and omits symbol/collision statistics, which are undefined for this control. `ContinuousGradientProbe` measures actual finite channel/parameter gradients without changing optimiser gradients or inventing symbol identities. Validation preserves channel type and uses zero continuous communication for the no-code intervention. Regression tests forbid accessing Program.ids during continuous updates, probes and evaluation, compare probed/plain updates, verify recovery, and independently recompute predictions. Historical discrete computation and all previous output directories remain intact.

`scripts/run_selection_balanced_channels.py` binds sources/configuration/corpus, launches exactly the two registered jobs, and reuses complete terminal record/checkpoint/Adam/rate/probe audits. It verifies identical initial parameter hashes, diagnostic records and minibatch-order seeds; saves a summary and standard titled/untitled PDF plus data CSV. Inspect its durable status and worker identities before any restart. This run requires the balanced schema; the old pair-cover supervisor remains unchanged.


## 24 October 2026 — explicitly authorised frozen OOD evaluation

The user now requests “Validate on OOD”, superseding the previous unopened-OOD boundary for the two completed balanced seed0 checkpoints only. Evaluate the previously selected12000-update discrete and continuous checkpoints from `runs/object-selection-20261024-balanced-channel-comparison-v1/` on all1024 `test_ood` records in the balanced corpus. These contain128 records per each of eight held-out target combinations (yellow/green ×55/65mm ×cube/octahedron), with seven candidates. Keep final test-ID unopened to models. No training, adaptation, checkpoint reselection, extra seeds or acquisition stage is authorised.

Use the separate `scripts/evaluate_selection_ood.py` and new namespace `runs/object-selection-20261024-balanced-channel-ood-v1/`. The existing estimator-development validator keeps its ID-only guard. Verify model/source/corpus/checkpoint hashes and the selected update; run evaluation mode/inference mode only, retain every ordered prediction/target/channel output for identity and no-code, report all eight target classes, and recheck unchanged parameters and files afterwards. Learned evaluation uses CUDA0 and continuous usesCUDA1. Shared records are verified against the manifest; factors serve audit/stratification only and never enter either model. Preserve continuous channel type and omit undefined discrete code statistics. Both controls are single-seed descriptive OOD results; correlated views/boards are not independent seed replications. The selected discrete recipe and unrestricted continuous control still differ in normalisation as well as quantisation.

This first opening makes this OOD split observed evidence for any later method decisions; do not describe later tuning on these results as blind confirmatory assessment. Record results even if poor. Save standard titled/untitled PDFs and data CSV with analysis.figures.save_figure. The evaluator's Ruff checks pass; the257 integrated tests passed before the frozen training run, and no training/model/data source is changed for this evaluation.


## 24 October 2026 — authorised 24000-step discrete launch

The user explicitly requests “Launch24,000 steps for discrete” following the proposed longer-training comparison. Launch one fresh discrete seed0 run, not24000 additional warm-start updates, using the unchanged balanced dataset and `configs/object_selection/balanced_discrete_24k_v1.json`. Keep the completed12k discrete/continuous runs and OOD outcomes intact. The new namespace is `runs/object-selection-20261024-balanced-discrete-24k-v1/learned-seed0/`. Stay on main.

Keep hard softmax STE, three slots/four symbols, fixed slot LayerNorm epsilon1e-4, scale1, no noise, independent CNNs, task-only Adam/clip1, batch128 and seed0/minibatch order. Warm up600 updates to1e-3, then cosine decay over the longer budget to1e-4 at24000. Initialise fresh producer/consumer/Adam with the same parameter seeds as the12k comparison. This tests duration with a stretched learning-rate schedule; it does not isolate update count at an identical rate history. Joint training still uses fit plus outer-query only. Fixed final-update selection and end-only complete5824-record ID validation/no-code assessment remain unchanged; diagnostics every500 and recoveries every1000. No continuous model is retrained and no intermediate OOD result selects a checkpoint. The previous OOD split is already exposed; any subsequent OOD comparison is exploratory.

Use the existing `experiments.object_selection.estimator_comparison --condition learned --estimator softmax --seed 0 --device cuda:0`. CUDA0 has sufficient free memory despite unrelated workloads; leave processes584643/1108773/587652/1120695 untouched. Launch detached with durable stdout, request/config/source snapshots, status and recovery files; verify actual optimiser progress and matched initialisation after launch. The trained module sources exactly match the prior successful257-test training binding. Configuration checks verify that only duration, condition restriction and descriptive labels differ, and that the600/24000 rates equal1e-3/1e-4. No training implementation change or repeated integrated suite is required for this config-only launch. Check live process identity and durable status before any restart. Completion and resulting accuracy are pending.


## 24 October 2026 — restored-state continuation to48000 total updates

The user's “What if we just ran this more?!” is acted on as a request to continue the improving discrete run. Continue the completed24k seed0 checkpoint for24000 additional updates, reaching48000 total, preserving all previous outputs. The assistant stated this interpretation before implementation. New namespace: `runs/object-selection-20261024-balanced-discrete-48k-continuation-v1/learned-seed0/`; config: `configs/object_selection/balanced_discrete_48k_continuation_v1.json`. Keep the same balanced corpus, model, hard softmax STE, normalisation/scale, task-only objective, batch128 and gradient clip1. Continue at the parent's terminal learning rate1e-4 with no warmup or scheduler restart. No continuous run, new seed, acquisition or final-test evaluation is launched.

`train_more` now accepts optional verified recovery state, restoring Adam moments/step counts, minibatch permutation/offset/generator, seen canonical examples, and CPU/CUDA RNG. It rejects changed model parameters, sampler size/batch/seed, inherited update count and exploration-enabled recovery. The original no-recovery path remains unchanged. The caller is responsible for corpus/source/checkpoint identity; the new `experiments.object_selection.resume_training` entry point pins exact parent checkpoint/recovery hashes, complete parent status, identical checkpoint/recovery bindings, all parent Adam steps, corpus checksum and original source snapshots. It permits exactly the configured old-to-new hash transition for continue_training.py; all other previously bound sources must remain unchanged. New sources bind separately. This is an intentional audited source transition, not relabelling the old frozen run.

A new regression compares four uninterrupted constant-rate updates against two plus two restored updates and requires identical producer/consumer parameters, every Adam state tensor, final sampler state/offset and seen examples. It also rejects mismatched weights, inherited counts and sampler dimensions. The focused recovery test passed in3.73s; integrated checks are pending at registration. New state restoration uses the existing recovery payload rather than inventing symbol IDs or resetting Adam.

Select cumulative update48000 only and run the existing full5824-record ID identity/no-code validation. Probes/recoveries stay every500/1000 additional updates. Expected final Adam step is48000, but this segment has49 probes and24000 new optimiser updates; generic fresh-run audits assuming probe count from cumulative budget must be adjusted accordingly. Preserve inherited costs separately. The24k OOD assessment remains unrun and the earlier12k OOD split is already observed; no OOD improvement follows from ID gains. Inspect live process and durable status before restart. Historical checkpoint source checks may require their retained snapshots after this audited trainer change; do not silently bypass provenance checks.


## 24 October2026 — authorised longer-checkpoint OOD followed by sampling experiment

The user requests OOD results, then informative sampling (proposal1). First evaluate the frozen24k and48k discrete seed0 checkpoints on all1024 balanced test-OOD records, with no adaptation, no-code controls and every outcome retained. Use scripts/evaluate_selection_longer_ood.py and a new runs/object-selection-20261024-longer-ood-v1 namespace. Verify each original source snapshot and unchanged inference/model/data sources; record the24k-to-current continue_training.py recovery-support difference explicitly as a non-inference change. This does not waive model/data provenance. No test-ID inference. OOD has already been exposed and subsequent method development is exploratory.

After these outcomes, implement a separately labelled balanced50% uniform/50% high-loss training-board/view sampler with shared differentiable candidate features within each update, and compare against matched uniform grouped-board sampling from the same48k model/Adam state. Pin the training budget and sampling details before either arm launches. Mine training records only, never validation/OOD. Preserve all earlier datasets/results. No64-code enumeration or teacher objective is authorised.


Sampling protocol fixed before launch —24 October2026: both arms resume the48k discrete weights and Adam moments/step counts, then run6240 additional updates at1e-4 (total54240), clip1, task CE only. Use18 boards/update and all7 allowed target queries per board (126 queries/update); both arms share this batch change and candidate-feature reuse. Final target frequencies are exactly14040 queries per each56 ID classes (786240 total). The sampler traverses shuffled complete balanced104-block covers. Fit/outer cover frequencies follow original record mass (36:1); separate schedule and sample RNG streams ensure identical target-class sequences despite different selected images. Candidate order varies by stored board, so queries are sorted by task identity within each board; no labels enter producer/consumer.

Uniform chooses board instances and goal views uniformly within each scheduled partition/class block. Priority flips one fair coin per board: uniform selection for the entire board/query set, or loss-proportional candidate-board and per-target goal-view selection, with additive1e-3 smoothing. This preserves a genuine50% fully uniform component. Score boards by mean per-record CE; score goal views by their corresponding record CE. Refresh all215488 fit+outer record losses at segment start and every1000 updates, in both arms to match mining overhead. No validation/OOD data enters priorities. Target/class-block frequencies remain fixed; this arm prioritises difficult views/contexts within those class combinations rather than increasing the frequency of particular class pairs.

`board_sampling.py` computes the candidate CNN once per selected board within the current differentiable graph. `score_features` reproduces the existing consumer without adding or changing model parameters. Mining uses ephemeral inference features for training image IDs only; only loss scores persist across updates, never stale trainable features. Tests verify grouped versus repeated forward outputs and all parameter gradients, cached-miner versus direct record losses, target balance, prioritisation probability and exact sampler-state recovery. `hard_board_training.py` is a separate source-bound restored-Adam runner; existing training/evaluation implementations remain unchanged. Recovery format balanced-board-recovery-v1 includes priority scores and both sampler RNGs, explicitly differs from the ordinary BatchSchedule recovery format, and must not be passed to resume_training without an appropriate adapter.

Use config balanced_hard_sampling_v1.json, new namespace runs/object-selection-20261024-balanced-hard-sampling-v1, uniformCUDA0 and priorityCUDA1. All prior checkpoints remain frozen. Select final54240 only; evaluate all5824 ID-validation records and then all1024 already exposed OOD records for both final models, retaining identity/no-code and every failure. No checkpoint selection on intermediate/OOD outcomes. Compare accuracy, exact class balance, sampled losses, shared initialisation, Adam steps, complete trials, mining cost and wall time. One seed and the same exposed OOD split limit the conclusion. A small real-data feature-sharing/miner preflight precedes launch. Earlier OOD request completed first:24k716/1024=69.9219%,48k733/1024=71.5820% (12k725/1024=70.8008%); no-code136/1024 and216/1024 respectively. These outcomes motivated no alteration to the fixed sampling arm beyond the pre-existing proposal.


## 24 October 2026 — four-slot capacity experiment, prospective

The user requests four slots instead of three to test whether extra degrees of freedom improve performance, with possible later compression. Run one fresh learned seed0 model for24000 updates using configs/object_selection/balanced_discrete_slots4_24k_v1.json and the unchanged balanced k7 corpus. New namespace: runs/object-selection-20261024-balanced-discrete-slots4-24k-v1/learned-seed0. Preserve every existing run and stay on main.

Change only slot count3→4 and descriptive configuration fields relative to balanced_discrete_24k_v1.json: alphabet4, hard softmax STE, fixed slot LayerNorm epsilon1e-4/no affine, score scale1, no exploration, independent CNNs, task CE, Adam/clip1, uniform128-record batches, warmup600 to1e-3 and cosine decay to1e-4 at24000. Fit plus outer-query remain the only training pool. Same initialisation/sampler seeds, but changed producer-head and consumer-input shapes mean complete parameter initialisation cannot be identical. The channel grows from64 messages/6bits to256 messages/8bits; this is additional capacity, not demonstrated compression. Existing model/diagnostic/evaluator code supports the parameterised slot count; no training implementation change is planned.

Select the final update only, evaluate all5824 ID-validation records and then all1024 already exposed OOD records with identity/no-code controls. Compare against the retained three-slot24k model (ID5554/5824=95.3640%, OOD716/1024=69.9219%). No intermediate OOD selection, final test-ID inference, replacement-consumer acquisition, extra seed, or compression is included. This is a single-seed exploratory capacity comparison; correlated records do not establish cross-seed uncertainty. Check a real-RGB four-slot forward/backward and the gradient estimator before launch. Verify final Adam steps, finite probes, actual targets and record order, source/corpus/checkpoint bindings and four-slot hard channel outputs. Keep previous failures. Training/evaluation results remain pending.


## 25 October 2026 — Stage 2 four-slot acquisition, prospective

The user authorises Stage 2 after the four-slot resident comparison and proposes a later multi-age decoder objective. Freeze the completed four-slot seed0 producer from runs/object-selection-20261024-balanced-discrete-slots4-24k-v1/learned-seed0, checkpoint SHA25670a7df283e5ea8115651808303adb7043605c11d48ee1c03dbda321c68be94fd. Run two wholly fresh development consumers (labels2000/2001, seeds derived by selection-evaluation-consumer/generator0/label), one per GPU, for2048 updates. Every decoder weight, including its CNN and code projection, and Adam state starts fresh. Neither the resident decoder nor its optimiser is inherited. Preserve the producer numerically and detach its outputs throughout acquisition.

Use configs/object_selection/stage2_slots4_v1.json and scripts/run_selection_stage2.py, which wraps the existing acquire engine without changing it. Keep the original Stage2 development recipe: train-fit only (209664 records), uniform batch128, fresh Adam at constant1e-3 and clip1; this acquisition recipe is deliberately distinct from the resident warmup/cosine schedule. Evaluate the complete5824-record val_id partition at0/1/8/32/128/512/1024/2048 updates. Add checkpoints at rounded10% increments of2048 to retain the user's proposed decoder ages; the union has16 evaluation checkpoints. Save full independent decoder weights and complete ordered predictions/targets at every point. Snapshot metadata includes exact updates, nominal age mapping, initialisation seed, producer identity, model config and source/corpus binding. Snapshots omit optimiser state and are not resumable training recoveries. They are fixed evaluators for possible later experiments, not retained autograd graphs.

The new namespace is runs/object-selection-20261025-stage2-slots4-v1. No checkpoint is selected using acquisition results; report all curves and failures. No OOD or final test-ID inference occurs in this initial Stage2 development measurement; the earlier resident OOD outcomes remain exposed history. Two decoder seeds under one producer quantify limited decoder variability only, not the five-generator/ten-consumer confirmatory comparison. Record inherited resident costs separately; evaluation and snapshot overhead count in current acquisition costs. No Stage3 generator optimisation or full Stage4 exact-meta run is included.

New test tests/selection/test_stage2.py verifies an unchanged four-slot producer/no producer gradients, independently seeded initial decoder, actual decoder learning, complete target-bound trials, replayable snapshot metadata and percentage checkpoint coverage. Existing acquisition contract tests cover full consumer replacement and partition boundaries. The first focused-test invocation omitted required PYTHONPATH=. and failed during collection with ModuleNotFoundError for experiments.object_selection; no tests or model updates ran in that failed invocation. Retain this environment mistake; rerun using the documented prefix. Ruff checks pass. Production launch follows successful checks and prospective registration.

The proposed multi-age gradient method remains untried. With fixed decoder snapshots D_j, a possible surrogate is the weighted sum of task losses on D_j(G_phi(goal), candidates), with gradients through the current hard-forward STE producer but decoder weights treated as constants. It may favour compatibility across learner ages; it does not include the effect of changing the code on how those decoders would have learned. A full acquisition objective instead retains/recomputes the dependence of each decoder state on producer parameters through training. Ordinary saved state_dict checkpoints alone do not preserve that graph. Any future generator update must use training/outer-query records, never these val_id results or test data. Zero-age random-decoder gradients can be noisy; stale snapshots can preserve obsolete code conventions; age weighting, decoder-seed averaging and refresh policy must be declared before a trial. Average/weight losses rather than silently multiplying step size by snapshot count. Gradients can be accumulated snapshot by snapshot before one encoder optimiser step without retaining every snapshot's forward graph simultaneously. In ordinary Stage3, resets create new errors and thus new encoder gradients; this does not guarantee their quality or prevent cancellation/saturation. A snapshot-ensemble objective is an additional labelled intervention, not the unchanged reset-only baseline.


## 25 October 2026 — authorised ordinary Stage 3 reset comparison, prospective

The user explicitly requests ignoring the multi-age decoder snapshot idea and proceeding with Stage3. That proposed objective is cancelled for this run; retain the existing Stage2 evidence without loading its age snapshots into any objective. Run the ordinary task-only reset baseline versus a persistent-decoder continuation from the same completed four-slot seed0 Stage1 producer (checkpoint SHA25670a7df283e5ea8115651808303adb7043605c11d48ee1c03dbda321c68be94fd). Use the unchanged balanced k7 corpus and a new runs/object-selection-20261025-stage3-slots4-v1 namespace on main. Preserve every prior run.

Use scripts/run_selection_stage3.py with configs/object_selection/stage3_slots4_v1.json. Each arm adds16384 joint task updates, batch128, constant Adam1e-3, clip1, uniform pooled train-fit plus outer-query records, identical generator seed0/task-order seed. Both start fresh Adam rather than importing Stage1 moments, so producer optimiser initialisation is matched. Persistent retains the Stage1 decoder weights; reset replaces it immediately with seed_for(selection-reset-initial,0), then replaces all decoder weights/CNN/code projection and Adam state every1024 updates using the shared reset seed scheme. Producer weights and Adam moments continue across those internal resets. This is16 decoder lifetimes,15 internal replacements plus the initial replacement. Keep hard softmax STE, four slots/alphabet4, slot LayerNorm epsilon1e-4/no affine, scale1, and task CE only. No snapshot-ensemble gradients, explicit acquisition objective, meta-gradients, EMA or semantic auxiliary losses.

This reuses the original Stage3 constant-rate protocol explicitly rather than silently inheriting the resident warmup/cosine schedule. Stage2 showed both independent decoders above95% by the observed410 checkpoint and approximately99% by1024, making the original1024 lifetime a defensible first development choice. This does not guarantee stable joint co-adaptation or optimal reset timing. Persistent checkpoint selection is fixed final16384; reset selection is best full5824-record resident ID accuracy at exactly age1024, earliest tie, as registered originally. All16 reset candidate checkpoints and their per-record outcomes remain saved, including terminal16384 even if an earlier checkpoint is selected. Acquisition curves cannot influence selection. Initial inherited costs and added updates are separate; total producer task updates reach40384, although a selected reset checkpoint may be earlier.

Record a fixed class-balanced224-record ID probe (four records per56 categories), hard codes, collisions, token usage and raw/global-vocabulary-aligned drift. The shared engine records reset before/after probes; resetting the decoder alone must not change producer codes. Sample finite encoder gradient norms after clipping every100 updates and at lifetime boundaries. Preserve complete ordered validation targets/predictions at each selection event using adapter-only audit IDs; model inputs remain pixels and codes. This instrumentation must be numerically equivalent to the uninstrumented shared engine.

At producer updates0/4096/8192/12288/16384, freeze the current producer and run two independent512-update acquisition diagnostics (consumer labels3000/3001; checkpoints32/128/512). These are the original producer-evolution diagnostics, not the cancelled multi-age decoder objective. They use fit only, have separately recorded costs and never affect updates/selection. Only final diagnostic-consumer weights are saved; no new decoder-age bank is created. After selection, evaluate complete ID identity/no-code competence and two full2048-update Stage2 acquisition curves, paired with the existing labels2000/2001, initialisation seeds, fit sampler, Adam1e-3, batch128 and baseline checkpoints0/1/8/32/128/512/1024/2048. Compare these curves against the completed pre-Stage3 baseline. The earlier Stage2 had additional age checkpoints; deterministic evaluation does not update its models, but its extra evaluation cost means wall-clock budgets differ. Report actual costs and late competence alongside early acquisition.

This is one generator seed and two assessment decoders per arm, not a replicated confirmatory campaign. No OOD or final test-ID inference, continuous-channel acquisition, Stage4 optimisation or compression is included. All negative results remain retained. Shared training/model code is unchanged; the new wrapper binds its own source/config and parent/corpus identities. Saved model configuration records the actual constant-rate continuation budget plus inherited joint updates. Selection checkpoints are model snapshots, not optimiser/sampler recovery files; do not treat them as exact resumptions.

Tests: tests/selection/test_stage3.py verifies bit-identical producer/consumer updates and selection versus the shared ordinary engine for both regimes, complete resident targets and snapshot diagnostic coverage. A new test in tests/training/test_reset_procedure.py verifies encoder Adam moment continuity and step counts1..6 while consumer steps restart1,2 across each reset. Eight focused tests passed in6.35s. Initial Ruff inspection flagged loop-variable captures in acquisition callbacks; explicitly binding each recorder/consumer label fixed it before tests or launch. No production model was affected. The full integrated suite and final configuration checks precede launch.


## 25 October 2026 — authorised Stage 4 final-loss meta-training, prospective

The user explicitly requests Stage4 after the completed ordinary Stage3 comparison. Start from the same competent four-slot Stage1 seed0 producer, not the degraded reset producer: runs/object-selection-20261024-balanced-discrete-slots4-24k-v1/learned-seed0, SHA25670a7df283e5ea8115651808303adb7043605c11d48ee1c03dbda321c68be94fd. Inherit producer weights and recorded joint-training cost only; no resident decoder, inner optimiser or outer Adam moments are inherited. Preserve earlier experiments on main.

Use configs/object_selection/stage4_final_loss_slots4_v1.json and scripts/run_selection_stage4.py. Run128 encoder/outer updates. Each iteration creates four independently initialised complete decoders, trains each for32 differentiable Adam updates at1e-3 on train-fit with batch16 and clip1, and evaluates64 sampled train-outer-query records. Optimise the mean query CE after the final32nd inner step only. This is an explicit prospective amendment to the original1/8/32 weighted-curve objective: use checkpoint[32] to honour the user's decision to leave the multi-age idea out. No saved decoder-age bank, intermediate-age loss averaging, resident co-training, semantic auxiliary loss, or Stage3 reset-trained warm start is included. Keep four slots/alphabet4, hard-forward softmax STE, fixed slot LayerNorm epsilon1e-4/no affine, scale1.

The existing meta_objective retains all higher-order dependencies through functional Adam moments, inner gradient clipping and every decoder update; producer numerical values stay fixed within each trial, but are not detached from the graph. Accumulate one replica's outer gradient at a time and use non-reentrant activation recomputation. Update the producer using fresh Adam2e-4 with clip1 between trials. Learner/query seeds follow the shared outer-learner/outer-query namespaces with generator seed0. The unroll is exact for the declared surrogate computation; hard discrete argmax still uses the approximate straight-through estimator. Never silently shorten the horizon, detach decoder training, or substitute a first-order estimator to pass resource limits.

Before production, run a separate no-optimiser full4×32 real-data meta-gradient preflight on the inherited producer. Use the shared bounded_process monitor:16GiB sampled summed host RSS and300s wall bound; CUDA peak allocated/reserved memory is recorded separately and is not included in RSS. Namespace runs/object-selection-20261025-stage4-final-loss-slots4-preflight-v1. Preserve failed/censored results. Require complete backward, finite nonzero encoder gradients, unchanged producer weights, identical source/config/corpus binding and full requested update count. This preflight saves no trained policy. Production is a fresh process loading the original parent, never inheriting preflight gradients. The production namespace is runs/object-selection-20261025-stage4-final-loss-slots4-v1.

Select only outer update128, with no intermediate validation/acquisition selection. Per-iteration losses, learner seeds, query counts, finite gradient norms after clipping, encoder parameter changes, supported-operation FLOPs and wall time are durable. latest.pt every8 outer updates is explicitly a non-resumable producer snapshot, not optimiser recovery. The final checkpoint has no resident consumer. Finite-gradient hooks reject non-finite replica gradients before an outer optimiser step. After meta-training, freeze the encoder and run the same two2048-update Stage2 assessment decoders (labels2000/2001), train-fit batch128/Adam1e-3/clip1 and checkpoints0/1/8/32/128/512/1024/2048. Save all ordered5824-record ID outcomes and final decoder weights; assess identity/no-code for both final decoders. Their late scores supply competence without adding a resident-training objective. Compare the same checkpoint grid with original Stage2 and both Stage3 arms, retaining all failures. No OOD/test-ID inference or Stage5 final campaign is included.

The128×4×32 budget entails16384 inner decoder updates but only262144 inner example visits, versus Stage3's16384×128=2097152 joint example visits; higher-order computation also differs. Equal nominal update counts do not establish compute matching. Report actual training/preflight/assessment costs and inherited joint cost separately. One generator seed and two final decoders remain development evidence, not a five-generator/ten-consumer confirmation. Previously observed cross-GPU trajectory variability means matched seeds/initial weights do not imply bitwise identical learning curves.

New test tests/selection/test_stage4.py covers unchanged real-model preflight weights/nonzero gradients, final-only query checkpoints, producer changes through the meta-training path, correct inner/outer counts, producer-only final checkpoint and rejection of multi-age objectives. Six focused Stage4/acquisition tests passed in4.65s; Ruff and whitespace checks pass. The full integrated suite and real-data resource check remain pending at registration. Existing training/model modules and earlier source bindings are unchanged; the new wrapper additionally binds scripts/run_selection_stage3.py for its standard frozen acquisition helper.


## 25 October 2026 — authorised longer Stage 4 inner horizon, prospective

The user authorises a longer inner training horizon and asks whether it risks OOM. Compare 128 versus 32 inner Adam updates, retaining four independently initialised decoders per outer iteration, batch 16, final-only query loss, 64 train-outer-query records, 128 outer encoder updates, inner LR 1e-3, producer LR 2e-4 and clipping 1. Start again from the original competent four-slot Stage 1 producer, not the degraded 32-step meta-trained endpoint. Keep the original generator/learner/sampler seeds, corpus, model, softmax STE, LayerNorm scale 1 and final two 2,048-step paired ID acquisition evaluations. No multi-age snapshot objective, OOD/test-ID inference or Stage 5 is authorised by this trial. Preserve earlier outcomes on main.

Use the unchanged scripts/run_selection_stage4.py with configs/object_selection/stage4_final_loss_h128_slots4_v1.json. The only scientific treatment change is the inner horizon/final checkpoint from 32 to 128; names and the resource-check wall allowance change accordingly. Motivation: reward performance after more decoder learning and test whether the early-learning/late-competence tradeoff improves. This is a hypothesis, not a promised benefit. The inner budget becomes 65,536 updates and 1,048,576 example visits, four times the 32-step meta run; compute is not matched. Assessment batch 128 still differs from inner batch 16. Inherited Stage 1 costs remain separate.

New preflight namespace: runs/object-selection-20261025-stage4-final-loss-h128-slots4-preflight-v1. Require one full four-decoder, 128-step higher-order backward with unchanged producer weights, finite nonzero gradients and all source/config/corpus bindings. No outer optimiser update occurs in preflight. Monitor sampled summed host RSS at 16 GiB, wall time at 600 seconds and sample interval 0.5 seconds; CUDA allocated/reserved peaks are separate measurements, not host RSS. The prior 32-step preflight used 5.83 GiB peak CUDA allocation, and both 80 GB H100 GPUs are idle. Increased memory and runtime are expected, but no 128-step feasibility claim is made until measured. Retain any OOM, timeout or censored attempt; never detach higher-order terms or silently shorten the unroll. Existing sequential replica gradient accumulation and activation recomputation remain enabled.

If the full preflight passes, launch the fixed 128-outer-update run on CUDA0 in runs/object-selection-20261025-stage4-final-loss-h128-slots4-v1/meta-seed0 and verify finite progress. Select final outer update 128 without validation feedback. Preserve complete acquisition curves and controls; compare original, 32-step and 128-step meta-trained producers at the common checkpoint grid, including late competence. Existing latest.pt is a producer snapshot without optimiser recovery and must not be resumed implicitly. This is one producer seed/two assessment decoders, exploratory development evidence. All 266 integrated tests previously passed; no shared scientific code changes in this configuration-only trial.


## 25 October 2026 — authorised continuous-latent Stage 4 comparison, prospective

The user requests the same meta-learning experiment with continuous latents. Run a separately labelled 16-real-value channel (shape 4 by 4), matching the decoder input width and CNN/MLP parameter shapes of the four-slot discrete condition. The existing SelectionProducer continuous condition sends raw head outputs: no softmax, quantisation, straight-through estimator, exploration noise or slot LayerNorm. Therefore this tests the established continuous-channel alternative, not quantisation alone; normalisation and channel information capacity differ. Do not convert the degraded discrete meta endpoint or silently reuse the old 12-value/12k continuous parent.

First train a new continuous seed0 resident pair for 24,000 updates with the same batch128, Adam, clip1, warmup600, peak1e-3/cosine-final1e-4 schedule, balanced corpus and sampler namespaces as the discrete 16-value parent. Select the fixed final update and retain all ID identity/no-code records. Require the existing 80% competence/ten-point code-gap finite gate. The new config is configs/object_selection/continuous_d16_24k_v1.json. Namespace runs/object-selection-20261025-stage4-continuous-h128-d16-v1/resident-seed0. This necessary parent-training cost is additional and reported separately.

Then use configs/object_selection/stage4_continuous_h128_d16_v1.json and the separate scripts/run_selection_stage4_continuous.py. Match the latest discrete experiment: 128 outer updates, four independent decoders per iteration, 128 differentiable Adam inner updates, batch16, LR1e-3, clip1, 64 train-outer-query records and final-inner-step-only query loss. Producer Adam2e-4/clip1; complete higher-order dependencies, sequential replica gradients and activation recomputation. Only the parent producer is inherited, never resident decoder weights or optimiser moments. Fixed final outer128 selection; no multi-age snapshots, semantic labels or validation feedback in the objective. Total meta budget is 65,536 decoder updates and 1,048,576 inner example visits. Continuous differentiation has no discrete straight-through approximation, though ordinary network piecewise derivatives remain.

The complete four-by-128 no-optimiser preflight must finish with finite nonzero encoder gradients and unchanged parent weights. Use the existing 16GiB sampled host-RSS/600-second bounds; record CUDA allocated/reserved peaks separately. Failure stops the queue without detaching derivatives or shortening the horizon. Resolve the parent checkpoint SHA256 into a new ignored resolved-meta-config.json only after competent parent completion; the prospective template deliberately has a null parent hash. Both preflight and production use that identical immutable resolved configuration and verify all parent/source/corpus bindings. Preflight outputs are under the new root/preflight; meta outputs under root/meta-seed0.

Before and after meta-training, freeze the respective continuous producer and train two complete fresh decoders for 2,048 updates, batch128/Adam1e-3, labels2000/2001 and the same initialisation/sampler namespaces/checkpoints as the discrete assessments. Save all ordered 5,824-record validation outcomes and terminal decoder weights. Baseline acquisition results are diagnostic only, never selection or optimisation inputs. The existing Stage3 acquisition helper uses a factory named learned, but its SelectionConsumer is exactly the same architecture/forward computation as continuous at matching shapes; the supplied producer controls the actual continuous channel. A regression test checks raw continuous values, full meta-backward/update, preserved producer during baseline acquisition, and identical before/after decoder initial hashes. Final continuous code_usage is null by design; never report categorical unique-code counts for raw real vectors.

scripts/run_selection_continuous_campaign.py provides the durable source-bound queue: resident training and gate, resolved parent binding, bounded preflight, baseline acquisition, meta-training and final acquisition/identity/no-code controls. Any phase failure stops and retains partial output. Shared scientific modules and historical scripts remain unchanged, preserving older run bindings. The supervisor snapshots and verifies its own source, both new configs/wrapper, the acquisition helper and all existing scientific sources before/after child phases. Keep main and preserve all earlier runs. latest.pt remains a non-resumable producer snapshot. One producer seed/two assessment decoders, ID development only; no OOD/test-ID inference or Stage5 campaign. Compare continuous before/after and both discrete horizons, including costs and late competence. Hypothesis: removing quantisation may avoid surrogate-gradient/code-collision difficulties, but a benefit is not established and a continuous channel has greater information capacity.


## 25 October 2026 — authorised Stage 4 OOD check, prospective

The user requests “Check OOD”. Evaluate continuous and discrete four-slot interfaces before and after the completed 128-step Stage4 meta-training. Each uses its two already trained 2,048-update assessment decoders (labels2000/2001), not its resident decoder or a random untrained decoder. Fixed checkpoint paths are declared in configs/object_selection/stage4_ood_v1.json; scripts/evaluate_selection_meta_ood.py verifies their producer/decoder hashes, training age, seed and source/corpus bindings. No optimisation, support adaptation or checkpoint reselection occurs. Evaluate all 1,024 test_ood records, 128 for each of eight held-out yellow/green ×55/65mm ×cube/octahedron combinations, saving ordered identity/no-code predictions and per-category counts for every decoder. Only test_ood receives inference; test_id remains unevaluated.

Use the new namespace runs/object-selection-20261025-stage4-ood-v1. Retain all failures. Report individual/mean decoder scores and ranges, with one producer seed/two decoders and previously exposed OOD history clearly stated; ranges are not confidence intervals. Continuous raw latents differ in normalisation and information capacity from discrete codes, so do not attribute differences solely to quantisation. New OOD evidence supersedes the prior unevaluated status only for these declared frozen pairs. No new training or Stage5 campaign is implied. Figures use analysis.figures.save_figure with plain/titled PDFs and CSV.


## 26 October 2026 — return to discrete Stage 2; decoder-budget diagnostic

The user directs a return to Stage2 to obtain high discrete validation accuracy before any more meta-learning. No Stage3/4/5 optimisation is included. The original discrete parent already has 99.7596% resident ID validation and its two replacement decoders reach mean99.0900% ID after2,048 updates, versus mean47.3633% OOD. Clarification of whether “validation” prioritises ID perfection or OOD generalisation was requested. Independently, first isolate whether the replacement decoder training budget is limiting performance: train the same two initial decoder seeds2000/2001 to8,192 updates with the original frozen four-slot discrete Stage1 producer. This diagnostic is useful for either objective and does not change the representation.

Use unchanged scripts/run_selection_stage2.py and configs/object_selection/stage2_slots4_8192_v1.json. Same parent SHA25670a7df283e5ea8115651808303adb7043605c11d48ee1c03dbda321c68be94fd, same balanced corpus, batch128, fresh Adam1e-3/clip1, initialisation and sampler namespaces. No inherited decoder weights/optimiser; retrain from the same initial states so the full long trajectory is measured. Preserve checkpoints0/1/8/32/128/512/1024/2048/4096/8192 plus the existing runner's nominal age snapshots; snapshots remain diagnostic artefacts, never a multi-age gradient objective. Fixed final8192 assessment, no validation-selected endpoint. Record complete5,824-row ID outcomes at every checkpoint and finite frozen-producer/hash guards. Each decoder uses1,048,576 example visits; report the fourfold cost relative to the2,048 baseline. GPU0/1 for paired seeds; no change in bound scientific source. Prior cross-worker non-bitwise trajectory variation remains a limitation, and differences at step2048 must be reported rather than discarded.

Namespace runs/object-selection-20261026-stage2-slots4-8192-v1, with separate consumer-2000/2001 outputs. Hypothesis: additional decoder learning improves late ID accuracy; alternatively the same errors persist or constant-rate training oscillates. Neither outcome proves an encoder limitation or establishes ultimate convergence. Test-ID stays unevaluated. OOD outcomes are not used for optimiser updates or checkpoint selection; any subsequent evaluation must retain all outcomes and be labelled exploratory because this OOD set has already been exposed. Potential later interventions include decoder LR decay and producer/code-consistency diagnostics; no further meta-learning is authorised by this return. All prior runs and their negative results remain preserved on main. Configuration-only change uses the previously verified runner; latest full integrated suite is267 passing tests.


## 26 October 2026 — requested perfectly disentangled oracle, prospective

The user explicitly asks to put shape in channel1, colour in channel2 and size in channel3, train only the selection decoder, and test OOD. Implement a separately labelled privileged control in scripts/run_selection_factor_oracle.py with ShapeColourSizeOracle. The corpus stores goal factors as colour/size/shape; the fixed oracle permutes indices[2,0,1] before one-hot encoding. Values have shape(batch,3,4), exactly one hard symbol per slot and all slots active. Shape vocabulary follows sphere/tetrahedron/cube/octahedron; colour red/blue/yellow/green; size35/45/55/65mm. All64 combinations have unique codes (six nominal bits). No parameters, learned encoder, softmax/STE, noise or language optimisation exist. A fixed factor-order buffer binds the oracle's semantic order into its module hash.

Only this explicitly privileged oracle receives true goal-factor metadata. Candidate input stays RGB images; candidate factors and target position are not supplied to the decoder. The decoder remains the existing SelectionConsumer CNN/MLP architecture with three slots/alphabet4, so the first code projection receives12 values rather than the learned four-slot baseline's16. This changes256 parameters and precludes matching every initial weight exactly; use the same decoder seed/sampler namespaces2000/2001 and report this limitation. No factor-specific decoder heads, candidate-label supervision, auxiliary losses or inherited weights are introduced. This tests whether decoder/perception/training can generalise with a perfectly informative factor message; it does not isolate all architectural effects or make an oracle outcome achievable without semantic supervision.

Use configs/object_selection/stage2_shape_colour_size_oracle_v1.json. Independently initialise two complete decoders (one per GPU), train on train_fit only for8,192 updates with batch128/Adam1e-3/clip1, and retain the same ID checkpoint/nominal-age grid as the longer discrete Stage2 diagnostic. Fixed OOD/ID identity and no-code evaluations at2,048 and8,192, both performed after training finishes; never select an endpoint using these results. Report each decoder and their mean against the matched discrete decoder-budget results. Existing frozen-model controls and earlier resident results remain separate. No goal image encoder is trained or used; all training cost belongs to the new decoders, with no inherited encoder-training cost. Test-ID inference remains forbidden in this control. OOD is the already exposed1,024-record development partition with eight categories ×128 records; no OOD optimisation/adaptation.

New namespace runs/object-selection-20261026-stage2-shape-colour-size-oracle-v1. Preserve every earlier run and any failure on main. Requests bind all scientific sources, the new wrapper, config and unchanged Stage2 checkpoint-grid helper. Save ordered ID predictions and decoder checkpoints at every declared age; evaluation saves ordered identity/no-code predictions, per-category counts and the actual shape-colour-size codes, with module hashes unchanged. No more meta-learning is included. Two focused tests passed in3.91s: exact slot order/64 distinct combinations, no parameters, no target/goal-image shortcut, finite decoder gradients, actual decoder-only training, unchanged oracle, retained OOD controls and rejection of test-ID evaluation. Ruff passes. Full integrated checks precede launch.

Expectation: if this oracle has high OOD, the existing decoder can use perfect factors and the learned interface/compatibility becomes a stronger suspect; if OOD remains poor, the candidate-image perception, decoder architecture or training recipe can be limiting even with an exact message. Neither direction alone proves a unique cause. This is a diagnostic control, not a claim that a learned representation already discovered disentanglement.


## 26 October 2026 — oracle error diagnosis and continuous8,192-step comparison, prospective

The user asks why the oracle is not universally100% and whether continuous is better after8,192 decoder updates. One oracle seed already achieved100% OOD; the other failed48/1,024. Read-only retained-prediction diagnosis shows six distinct wrong candidate-board selections, each repeated across eight goal views. Because the oracle factor code is identical for those views, these are not48 independent message failures. Wrong-factor patterns:24 size+shape,8 colour-only,8 shape-only,8 colour+size. True codes remain exact; this locates errors downstream in candidate-image/code matching, without separating visual recognition from learned scoring. The other decoder solves all six boards. No inherent decoder capacity ceiling or universal convergence guarantee follows. Evidence: oracle root/error-diagnosis-20261026.json. No additional oracle training is launched.

Run two complete replacement decoders on the frozen original pre-meta continuous16-value producer to8,192 updates. The previous continuous OOD96.0449% result used2,048 decoder updates, so its8,192 result was unmeasured. Parent is runs/object-selection-20261025-stage4-continuous-h128-d16-v1/resident-seed0, not the meta-trained endpoint. Use scripts/run_selection_stage2_continuous.py and configs/object_selection/stage2_continuous_d16_8192_v1.json, wrapping the unchanged Stage2 measure function. The helper factory name learned constructs the same16-input SelectionConsumer architecture; the supplied producer emits actual raw continuous values, with no softmax/quantisation/STE/LayerNorm. Assertions require the continuous parent and no score normalisation. Initial producer/checkpoint/source/corpus identities are bound.

Match the longer discrete and oracle decoder budgets: labels2000/2001, actual seed namespaces, fresh Adam1e-3/clip1, batch128, train-fit only,8,192 updates, complete ID curves and saved decoder checkpoints. Keep the producer frozen and leave meta-learning inactive. Select no checkpoint from validation. After both runs complete, evaluate the fixed2,048 and8,192 snapshots on all1,024 OOD records with identity/no-code controls, using configs/object_selection/stage2_continuous_d16_8192_ood_at{2048,8192}_v1.json. Within-trajectory2,048 is declared now to account for earlier same-seed non-bitwise training variability. Test-ID remains unevaluated. No OOD training/adaptation occurs.

New namespace runs/object-selection-20261026-stage2-continuous-d16-8192-v1; preserve every previous outcome and any failure. Use one GPU per seed. The continuous and learned-discrete decoders have16-input projections; oracle has12 inputs and256 fewer parameters, so the comparison is not architecture/semantic-supervision identical. Continuous inherits its24,000-update encoder-training cost; oracle has privileged true factors and no encoder-training cost. Report mean/individual results and training costs; two decoder seeds cannot establish robust small superiority. A dedicated regression checks genuine continuous values, actual decoder updates, saved-age/config labels and unchanged producer with no gradients. No existing scientific source or old wrapper changes.


## 26 October 2026 — oracle and continuous decoder-seed replication, prospective

The user requests more seeds for both the perfect factor oracle and continuous interface. Add decoder labels 2002–2009 to each condition, retaining the completed 2000/2001 outcomes unchanged: ten decoder seeds per fixed interface. The oracle remains exact shape/colour/size (three four-way slots); continuous remains the original frozen pre-meta 16-value producer. This measures decoder-initialisation/training variability conditional on one corpus and one continuous encoder, not encoder-seed or dataset uncertainty.

Use configs/object_selection/stage2_seed_replication_v1.json and its two condition configs, with scripts/run_selection_seed_replication.py supervising two GPU lanes. Each condition has four new seeds per GPU; both conditions for each seed use the same GPU, and condition order alternates across seed pairs. All decoders receive 8,192 fresh Adam updates, batch 128, constant LR 1e-3, clip 1, train_fit only. Fixed ID/OOD comparisons at 2,048 and 8,192; no endpoint selection, producer update, meta-learning or OOD adaptation. Report every seed, mean, sample standard deviation, range and number of perfect OOD decoders. The earlier two-seed means of 97.6563% oracle and 97.3633% continuous motivate replication, not a predicted ranking. OOD is already exposed development data; test-ID stays unevaluated.

New namespace: runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1. Preserve old runs and every new failure. The queue verifies source/config/corpus and historical checkpoint bindings, retains per-command logs and lane status, stops new launches on failure and does not silently resume or replace seeds. scripts/evaluate_selection_seed_ood.py is a separate evaluator with explicit seed declarations (including singleton evaluation), preserving the historical evaluator and its audit hashes. Its regression rejects duplicate, empty or malformed seed declarations. The queue's terminal audit requires all twenty complete acquisitions, distinct initial decoder hashes within each condition, all ID snapshots, exact factor codes and ordered OOD identity/no-code predictions before aggregation. Figures use analysis.figures.save_figure (plain/titled PDFs and CSV).

Additional budget: sixteen new decoders, 131,072 updates and 16,777,216 training record visits. Retained decoder costs and the continuous parent's 24,000-update inherited cost remain separate; oracle has privileged semantic supervision and a 12-input projection, continuous has 16 inputs. No scientific source or existing runner changes. Full checks precede launch; jobs have not yet launched at this amendment.


## 26 October 2026 — discrete disentanglement analysis and eight-slot capacity run, prospective

The user requests measurement of learned-discrete disentanglement, then an increase to eight slots. Preserve both requests and all earlier evidence on main. The analysed reference is the original pre-meta four-slot seed0/24,000-update producer, whose replacement-decoder OOD mean was54.3945% at8,192 updates. Measure slot–factor associations, factor recoverability using train-fit-only probes, category/view consistency and code collisions on ID and the already exposed OOD partition. Analyse unique goal images with equal category weighting rather than treating repeated boards/views as independent observations; disclose sample sizes and separate descriptive associations from out-of-sample probes. Factor labels are analysis-only, never additional task-model inputs or supervision. No test-ID inference or optimisation of the task models.

The separate eight-slot run uses configs/object_selection/balanced_discrete_slots8_24k_v1.json and scripts/run_selection_slots8.py. Only slot count4→8 and descriptive fields differ from the retained four-slot configuration: alphabet4, deterministic hard softmax STE, slot LayerNorm/no affine/eps1e-4, scale1, fresh seed0 producer/consumer/Adam, batch128, 24,000 updates, warmup600/peak1e-3/cosine final1e-4, clip1, unchanged balanced k7 corpus and fit+outer training pool. Capacity increases256→65,536 messages (8→16 nominal bits); the consumer receives32 one-hot values instead of16. Parameter shapes and initial weights differ, so this is a capacity experiment, not an identical-initialisation comparison. No noise, compression or meta-learning.

Namespace runs/object-selection-20261026-balanced-discrete-slots8-24k-v1; preserve original four-slot namespace. The durable supervisor trains on CUDA0, assesses the fixed-final resident on complete ID/OOD identity/no-code controls, then trains two wholly fresh replacement decoders2000/2001 with the encoder frozen, one per GPU. scripts/run_selection_stage2_slots8.py reuses the existing Stage2 measure function and verifies declared eight-slot parent/config/checkpoint bindings. Decoder recipe:8,192 updates, batch128, fresh Adam1e-3/clip1, train_fit only; fixed OOD ages2,048/8,192 through the explicit-seed evaluator. Parent hash is generated only after its completed checkpoint exists and retained in the immutable Stage2 config. No performance-based endpoint selection. All failures/partial outputs remain retained and block progression; no implicit restart. Other GPU workloads are present and are not modified.

The queue checks source bindings before/after commands, records child PIDs/logs, verifies parent module hashes and complete decoder ID trials/snapshots, and produces a terminal summary. Use the same disentanglement analysis for the eight-slot endpoint when available. One encoder seed and two decoder seeds are exploratory; compare with four-slot71.0938% resident OOD and54.3945% replacement OOD without implying cross-generator certainty. Expected benefit: additional capacity may reduce information loss, but it need not force factor alignment or prevent OOD collisions. Existing scientific model/data/training source remains unchanged. Preflight/tests and launch status follow below.


## 26 October 2026 — eight slots with eight symbols, prospective

The user supersedes the unlaunched16-slot suggestion with8 slots and alphabet8. No16-slot experiment was launched. Preserve the completed8×4 and4×4 runs and remain on main. Use configs/object_selection/balanced_discrete_slots8_alphabet8_24k_v1.json. Only alphabet4→8 and descriptive fields differ from8×4. Nominal capacity changes4^8=65,536 messages/16bits to8^8=16,777,216 messages/24bits; flattened hard-code input grows32→64 values. Producer-head/consumer-projection shapes and initial weights change; this is not an isolated information-capacity intervention with identical parameterisation.

Keep fresh generator seed0, unchanged balanced k7 dataset, hard deterministic softmax STE, per-slot LayerNorm eps1e-4/no affine/scale1 across the now8 symbols, no noise, batch128,24,000 Adam updates, clip1, warmup600/peak1e-3/cosine final1e-4. Train fit+outer only and assess fixed-final resident ID/OOD. Then freeze the producer and train two independently initialised replacement decoders2000/2001 for8,192 fresh Adam1e-3 updates, batch128/clip1, fit-only; fixed OOD ages2,048/8,192, no selection or adaptation. Final test-ID remains uninferred. No meta-learning or compression. Repeat the existing factor-alignment/collision analysis and preserve all failures.

scripts/run_selection_capacity.py generalises the completed capacity queue via --config/--output/--joint-device while preserving the historical runner. It binds source/config/corpus, records children and logs, checks successful parent completion and module hashes, creates a hash-bound replacement config, and verifies all declared ID snapshots before completion. scripts/run_selection_stage2_capacity.py verifies parent slot/alphabet dimensions against the declared config and reuses unchanged Stage2 measure. Both new wrappers preserve earlier scripts. The analysis HTML palette extends to symbols0–7 with the original0–3 colours unchanged; object factors still each have4 values, independent of latent alphabet size. Historical analyses retain their original source copies. No existing scientific model/data/training source changes.

Namespace runs/object-selection-20261026-balanced-discrete-slots8-alphabet8-24k-v1. Joint training will use CUDA1, which was idle at inspection; replacement decoders use one GPU each. Other workloads are retained. Reference8×4 resident OOD81.7383%, replacement OOD71.5332% at8,192. This is one encoder seed/two decoder seeds on exposed OOD development data; more capacity may help but need not produce factor alignment. Preflight checks and launch evidence follow; no result is implied by the configuration.


## 26 October 2026 — eight binary slots, prospective

The user requests8 slots×2 symbols. Run a fresh seed0 experiment with configs/object_selection/balanced_discrete_slots8_alphabet2_24k_v1.json and the existing capacity queue. Preserve all earlier runs on main. Only alphabet4→2 and descriptive config fields differ from8×4. Capacity is2^8=256 messages/8bits, equal to4×4; flattened input16 and producer/consumer parameter shapes also match4×4. Logit grouping and slot LayerNorm dimensions differ, so learning dynamics are not identical.

Retain the balanced k7 corpus, deterministic hard softmax STE, slot LayerNorm eps1e-4/no affine/scale1, no noise, batch128,24,000 fresh Adam updates on fit+outer, clip1,600-update warmup/peak1e-3/cosine final1e-4. Binary LayerNorm can make score magnitudes nearly constant when score gaps exceed epsilon's scale; gradient conditioning is a possible confound. Do not silently alter normalisation. Check finite nonzero real-image gradients and retain all gradient probes.

Evaluate fixed-final resident ID/OOD, then freeze the encoder and train replacement decoders2000/2001 for8,192 updates, fresh Adam1e-3/batch128/clip1, fit only. Retain fixed OOD ages2,048/8,192 and the same factor/collision analysis. No checkpoint selection, OOD adaptation, test-ID inference, meta-learning or compression. One encoder seed/two decoder seeds are exploratory. Reference final replacement OOD:4×4 54.3945%,8×4 71.5332%,8×8 66.7969%.

Namespace runs/object-selection-20261026-balanced-discrete-slots8-alphabet2-24k-v1. Joint training uses idle CUDA1; decoders use both GPUs. Other workloads are retained. The queue now records actual requested dimensions in its authorisation string and resolves config paths relative to the repository before source copying, supporting absolute in-repository paths. Prior runs retain original script snapshots. No scientific model/data/training source changes. Preflight and launch evidence follow.


## 29 October 2026 — simplified selection ontology (prospective)

The user requests three visibly distinct levels per axis and confirms the upper corner plus its three immediate neighbours. The new selection-only grid is \(\{\mathrm{sphere},\mathrm{tetrahedron},\mathrm{cube}\}\times\{\mathrm{red},\mathrm{green},\mathrm{blue}\}\times\{\mathrm{small},\mathrm{medium},\mathrm{large}\}\). Small/medium/large have circumscribed diameters 35/50/65 mm at the existing fixed camera scale. Exactly four combinations are OOD: blue large cube (corner), blue large tetrahedron, green large cube, and blue medium cube. All other 23 combinations are ID. Both goal and candidate renders of these four categories are absent from fit, outer-query, ID-validation and final-ID allocations; OOD boards draw candidates from all 27 categories and targets only from the four held-out combinations.

`experiments/object_selection/ontology.py` owns the versioned selection ontology and its explicit physical render mapping; `grid3.py` declares/renders it using `configs/object_selection/grid3_data_v1.json`. Dense sidecars remain ordered (colour, size, shape), with levels 0/1/2; the shared MuJoCo renderer's colour indices are separately mapped to 0/3/1. Robotics categories, physical settings and all historical 64-category datasets remain unchanged. The new schema is `object-selection-grid3-pair-cover-balanced-v1`; validation checks every allocated image, including unused images, against the exact registered ontology, split, seed and rendering parameters.

Retain seven-candidate balanced pair-cover boards, all required competing pairs, every declared goal view and at least 8,192 distinct canonical fit labels. Dataset seed 291026; split views 24/8/8/8/8; 16 seeded cover searches. The declaration contains 2,640 real RGB renders and 201,152 records: 197,064 fit, 1,288 outer-query, 1,288 validation-ID, 1,288 final-ID and 224 OOD. Target counts within each split are exactly equal. The old four-choice single-factor-negative constructor cannot initialise this ontology: for blue small cube, both size alternatives are held out. The new image allocation therefore feeds the existing pair-cover algorithm directly, without weakening the holdout.

This is a new development corpus, not new evidence of acquisition or competence. No training architecture, optimiser budget, auxiliary objective, inherited state or scientific gate is changed by this dataset request. No old queue is restarted. Old atlas/geometry scripts that hard-code four levels and historical names are not compatible with dense grid3 labels; adapt their ontology-aware presentation before using them on new runs. The current request implements and verifies the dataset, not another architecture sweep. Motivation, checks, retained implementation failures and remaining work are in `logs/2026-10-29-selection-grid3.md`.


## 29 October 2026 — grid3 16×8 ramped auxiliary training (prospective)

The user authorises starting training on the new 27-category dataset with 16 slots × 8 symbols and ramped positive cycle plus contrastive losses. This is one fresh seed-0 development run, with no task-only baseline or expanded sweep. `configs/object_selection/grid3_ramped16x8_v1.json` binds the completed grid3 corpus checksum. Root namespace `runs/object-selection-20261029-grid3-ramped16x8-v1`; preflight namespace ends `-preflight`. Random encoder/decoder, fresh Adam and task sampler; inherited updates zero.

Retain the established recipe: 24,000 updates, batch128, Adam peak LR0.001,600-step warmup/cosine to0.0001, hard softmax STE and per-slot LayerNorm scale1. Both auxiliary coefficients follow \(\lambda(t)=0.1[0.01+0.99(t-1)/23999]\), from0.001 to0.1; contrastive temperature0.1. Expected mean-token cycle loss uses differentiable decoder choices and detached goal hard tokens, with the same encoder for candidate images. Clip the combined weighted auxiliary gradient separately per encoder/decoder to half the task norm, then global clip1. No loss calibration, inherited checkpoint or OOD-driven stopping. Cost:24,000 new optimiser updates/3,072,000 record visits; eight smoke updates are separate.

The existing `scripts/run_selection_cycle_consistency.py` now accepts `--dataset` and validates optional recipe corpus binding. Declared modes are `["expected"]`. Queue: training/end-only ID validation; complete fixed-endpoint OOD identity/no-code assessment; frozen code analysis; audited report. Sealed final-ID records are not inferred. Source/config/corpus bindings remain frozen while queued. Missing or failed outcomes remain retained; do not replace runs based on accuracy.

Evaluation no longer assumes1,024 OOD records/eight classes: it checks exact ordered manifest records and the ontology's complete balanced target set. The frozen analyser derives labels/holdout/combined category count from the ontology, uses three-class fit-only probes for grid3, and retains old four-class behaviour for legacy corpora. Its combined description key is `balanced_all27`; legacy remains `balanced_all64`. Single-mode reports omit paired baseline differences and do not import the old64-category reference accuracy. Historical specialised four-level geometry/hard-sampling runners remain outside this adaptation.

Preflight requires focused and integrated tests plus an eight-update full pipeline on the real new dataset before committing/launching production. Expected effect: establish whether this simpler ontology can be acquired by the requested model; no directional accuracy claim. One seed and four held-out categories limit uncertainty assessment. No robotics change or old queue restart. Full chronology: `logs/2026-10-29-grid3-ramped-training.md`.


## 29 October 2026 — grid3 continuous128 control (prospective)

The user requests a continuous version after the grid3 ramped16×8 endpoint. The stated working choice is the established task-only continuous control, matching the discrete model's128 scalar output tensor entries (16×8), seed0 and24,000 updates. The optional question offered retaining auxiliaries only after defining a new continuous objective; no such objective is adopted. Continuous values are unrestricted real numbers: no quantisation, STE, slot normalisation, symbol CE, cycle or contrastive losses. This compares complete recipes, not an isolated quantisation effect;128 floats do not match the discrete channel's48-bit maximum information capacity. Update/record counts match, not total computation.

`configs/object_selection/grid3_continuous128_v1.json` binds the same completed27-category corpus and previous discrete summary. Fresh independent training uses matching initial parameter hashes/layer shapes and seed0 task-order namespace; no learned weights/Adam state inherited. Adam24,000×128, peakLR0.001,600-step warmup/cosine to0.0001, global clip1, fixed final checkpoint and end-only ID validation. Exactly1,288 ID-validation and224 OOD records with identity/no-code conditions; all failures retained, sealed final-ID not inferred. Single seed and four OOD categories remain exploratory.

`scripts/run_selection_grid3_continuous.py` queues the existing `estimator_comparison` continuous trainer, endpoint OOD evaluator and a terminal audit of exact fresh hashes, matching discrete initialisation, sampler replay, Adam ages, checkpoint/recovery equality, complete ordered outcomes and genuine continuous saved values. `evaluate_selection_longer_ood.py` now explicitly accepts learned or continuous checkpoints, checks the actual channel, and stores continuous values without symbol IDs. Categorical code statistics are null for continuous runs. No discrete atlas or old four-level geometry analysis is applied. Root `runs/object-selection-20261029-grid3-continuous128-v1`; preflight suffix `-preflight`. Source/config/corpus remain frozen while queued; no replacement-decoder/meta-training/sweep or old-run restart.

Preflight: focused continuous/no-symbol guards, integrated suite and a complete eight-update GPU pipeline before commit/production. Expected effect is unestablished; the model may or may not generalise better. A continuous cycle/contrastive definition and a discrete task-only matched comparison remain untried. Chronology: `logs/2026-10-29-grid3-continuous128.md`.


## 29 October 2026 — continuous128 6,400-update comparison (prospective)

The user requests trying only6,400 updates after inspecting the continuous training curves. New `configs/object_selection/grid3_continuous128_6400_v1.json` and namespace `runs/object-selection-20261029-grid3-continuous128-6400-v1` use a fresh seed-0 encoder/decoder/Adam/sampler, the same grid3 corpus,128 unrestricted real values, task CE only, batch128 and global clip1. Fixed final6,400 updates cost819,200 record visits. All1,288 ID-validation and224 OOD identity/no-code outcomes remain queued; no final-ID inference or omitted failures.

The declared warmup remains600 updates, peakLR0.001 and finalLR0.0001. The existing cosine schedule uses the new6,400-update total, as stated to the user before launch. This is a shorter-budget recipe, not the exact6,400-step prefix of the24,000-update trajectory: learning rates differ after warmup. No warm start, recovery inheritance or saved-checkpoint reselection. Preserve the old100% ID/82.14% OOD endpoint and all its artifacts. The comparison is one seed/four OOD categories, with no established direction expected; it tests whether this shorter recipe is sufficient following near-zero training diagnostics.

No Python source changes. Reuse `scripts/run_selection_grid3_continuous.py` and its terminal fresh-state/sampler/Adam/outcome audit. Its historical discrete-reference fields remain descriptive; the new config also binds the completed24k continuous summary for the duration comparison. Configuration, corpus/reference checksums and warmup/final LR boundaries are verified. Previous329-test suite and successful eight-update pipeline remain applicable; a duplicate smoke/full-suite run is unnecessary for this budget-only configuration. The500-update diagnostic interval remains fixed:13 records cover0..6,000, while final checkpoint/recovery/ID/OOD are at6,400. Do not label the6,000 diagnostic as6,400 or apply the previous24k-specific annotated plot unchanged.

No active training/GPU processes were found before launch. Commit config/protocol/log before starting. Do not edit bound source during the queue. Full chronology: `logs/2026-10-29-continuous6400.md`; unrelated `thoughts.md` remains untouched.


## 29 October 2026 — discrete16×8 6,400-update comparison (prospective)

The user says "Try discrete" after the completed6,400-update continuous run. The stated interpretation is the prior discrete16×8 ramped cycle/contrastive recipe with the same shortened6,400-update budget, fresh seed0 and no inherited state. New config `configs/object_selection/grid3_ramped16x8_6400_v1.json`; namespace `runs/object-selection-20261029-grid3-ramped16x8-6400-v1`. Keep batch128, fixed grid3 corpus, hard softmax STE, per-slot LayerNorm scale1, contrastive temperature0.1, combined auxiliary-gradient clipping per encoder/decoder to half the task norm, global clip1 and the same fixed diagnostic records/seed231031.

Adam has600-update warmup, peakLR0.001 and cosine decay to0.0001 at6,400. Both positive cycle and contrastive coefficients ramp linearly0.001→0.1 across6,400 updates, \(\lambda(t)=0.1[0.01+0.99(t-1)/6399]\). Duration, cosine horizon and ramp speed differ from the24k recipe; this is not an exact truncation. The continuous6,400 recipe additionally differs in quantisation, normalisation and auxiliaries. Fixed final selection; complete1,288 ID-validation/224 OOD identity/no-code outcomes, frozen hard-code analysis and report are queued. No final-ID inference or filtering. Cost819,200 record visits; one seed/four OOD categories remain exploratory.

No Python source change. Existing cycle queue/report supports a6,400 endpoint while preserving13 diagnostics at0..6,000; the final checkpoint and6,400-row auxiliary-gradient ledger establish the actual endpoint. Reuse the existing independent grid3 ramp audit after completion. Configuration, dataset/reference hashes, fresh model construction, initial ramp weight and600/6,400 LR boundaries pass. Previous329-test suite and full eight-update pipeline remain applicable; no redundant test campaign/smoke is needed for the config-only budget change. Commit config/protocol/log before production and freeze bound source during the queue.

Motivation is to test whether the shorter discrete recipe benefits as the continuous recipe did. No favourable outcome is assumed; retain every failure and do not promote a new default from one seed. No active training/GPU job was found. Previous discrete24k (100% ID/46.43% OOD), continuous24k (100%/82.14%) and continuous6,400 (100%/91.96%) remain unchanged. Full chronology: `logs/2026-10-29-discrete6400.md`; unrelated `thoughts.md` remains untouched.


## 29 October 2026 — discrete OOD loss window (prospective)

The user requests OOD validation every100 updates from5,000 through6,400 for the latest discrete16×8 ramped-loss recipe. Only its final checkpoint survives, so replay seed0 from fresh state with identical optimisation, data order, 6,400-update cosine/ramp horizons and fixed endpoint. New runner `scripts/run_selection_grid3_ood_window.py` and config `configs/object_selection/grid3_ramped16x8_6400_ood_window_v1.json` retain recovery snapshots every100 updates; evaluate the15 requested ages after training on all224 OOD and1,288 ID-validation records. The OOD task loss is mean cross-entropy in nats, excluding training auxiliaries. No OOD gradient, checkpoint selection or final-ID inference. Preserve the original187/224 endpoint and all failures.

The runner checks optimisation equality, initial hashes, archived source/config/corpus bindings, each snapshot's Adam age, learning rate and independently replayed sampler, complete per-record losses, unchanged evaluation weights and final checkpoint equality. Compare final parameters against the original and label numerical replay differences explicitly; do not present a non-identical repeat as the original intermediate trajectory. Figures use save_figure with two PDFs and data CSV. Namespace `runs/object-selection-20261029-grid3-discrete-ood-window-v1`; bounded eight-update pipeline preflight remains separately labelled. Motivation is to observe late OOD loss behaviour; no trend is assumed, and one seed/four categories does not establish uncertainty across runs. Existing snapshot/evaluation guards are reused with new window/recipe guards. Source remains frozen during each run. Chronology: `logs/2026-10-29-discrete-ood-window.md`.


## 29 October 2026 — full discrete OOD curve (prospective)

The user extends the requested curve to every 100 updates from 0 through 6,400. Evaluate all 64 retained recovery snapshots from the completed discrete replay, plus the seeded initial models reconstructed at update 0. Both reconstructed parameter hashes must exactly equal its recorded initial-verification hashes; reject mismatches. No retraining is needed or authorised by this evaluation-only extension. The realised replay remains distinct from the original discrete endpoint (186 versus187 OOD correct); preserve both histories.

`scripts/run_selection_grid3_ood_window.py` now accepts `--evaluate-existing RUN --curve-start 0`, with the existing config and a new output directory. It retains all full ID-validation/OOD predictions and losses at 65 ages, verifies source/corpus/configuration/snapshot identities, Adam age/LR/sampler and unchanged evaluation weights, and exports plain/titled PDFs plus CSV. No final-ID inference, OOD gradient, checkpoint reselection or additional optimiser steps. The update-0 row records the initial-verification digest rather than pretending an archived recovery snapshot exists. Sparse axis ticks keep the longer curve legible.

New guards cover the zero-inclusive 65-point window, negative starts/invalid intervals and rejection of mismatching initial model hashes. All 10 focused curve, evaluation and recovery tests passed in5.31seconds; Ruff passed. Existing333-test full verification remains applicable to unchanged training packages. New namespace `runs/object-selection-20261029-grid3-discrete-ood-full-v1`; old run and plot remain untouched. Motivation is to see early OOD dynamics and locate the late-window observations within the complete trajectory; no favourable trend is assumed. Results remain one seed/four OOD categories.


## 30 October 2026 — full discrete grid with OOD selection (prospective)

The user requests the full discrete latent grid, explicitly chooses seeds0/1/2 and then shortens every run to5,000 optimiser updates. Scope:21 architectures (slots4/8/16/32 × alphabet2/4/8/16/32 excluding the previously ruled-out4×2, plus3×4 and32×64),63 fresh runs on the existing grid3 corpus. Only the ramped cycle/contrastive discrete method is requested; no continuous or task-only paired branches. New recipe/grid configs are `configs/object_selection/grid3_discrete_5000_ood_{recipe,grid}_v1.json`. Total315,000 fresh updates/40,320,000 training record visits, plus separately labelled preflight.

Keep batch128, hard softmax STE, slot LayerNorm scale1,600-update warmup/peakLR0.001/finalLR0.0001, auxiliary clipping at0.5×task gradient per module and global clip1. Cosine and paired0.001→0.1 cycle/contrastive ramps finish at5,000. This is a new shorter schedule, not an exact prefix of6,400. Same23 ID/four OOD categories, same bound corpus, independent fresh model/Adam/sampler for each seed. No inherited checkpoints or reused outcomes.

New `scripts/run_selection_grid3_discrete_grid.py` runs bounded workers on CUDA0/1, one trainer per GPU. Each worker evaluates immutable saved snapshots in a separate process from the trainer, so OOD labels/metrics never enter gradient updates, training RNG or batch order. Track0,100,…,5,000:51 complete measurements on224 OOD and1,288 ID-validation records per run. Store all trial arrays and50 recovery snapshots, plus atomic `latest.pt` (latest evaluated age), `best-ood-accuracy.pt` (highest OOD correct count, earliest age on ties), and training's latest full-state `training/recovery.pt`. The original final `training/checkpoint.pt` remains separate. Update0 uses exact recorded initial hashes.

The user explicitly authorises OOD checkpoint selection. These four held-out categories and the dataset partition historically named `test_ood` now serve as OOD development validation for this campaign. Selected OOD scores are not an unbiased held-out generalisation estimate. Preserve previous fixed-endpoint results and their chronology. No final-ID inference and no category/failure exclusion. Report both latest and best, with the ID accuracy at each, for every seed; aggregate complete seeds with mean/sample SD. Every run still trains the full5,000 updates regardless of its best age. No new scientific gate or architecture choice is claimed from these development scores.

Worker checks cover initial hashes, snapshot provenance/Adam/LR/sampler, complete ordered trial arrays, unchanged evaluation models, all ramp weights and module gradient bounds, earliest-best selection, independently re-evaluated saved best weights, and latest/final checkpoint equality. Supervisor freezes source/config/corpus bindings, retains failed jobs and partial results, and refuses a complete aggregate if any job fails. SIGTERM handlers stop owned trainer processes and retain partial evidence. No training package or robotics source changes. New tests cover grid/seed/budget drift, accuracy rather than loss selection, earliest ties, unequal-set rejection, persistent latest/best and evaluation state preservation.

Preflight will run3×4 and32×64 on both GPUs for8 updates with0/4/8 measurements using real data, before the authorised full campaign. Namespace `runs/object-selection-20261030-grid3-discrete-ood-grid-v1`; do not duplicate jobs. Chronology `logs/2026-10-30-discrete-ood-grid.md`. Unrelated `thoughts.md` stays untouched.


## 30 October 2026 — correction: OOD pair coverage is not full disambiguation

The user questioned the shared ID/OOD messages. A source and actual-record audit confirms a gap in the grid3 evaluation guarantee. `pair_cover.declare` uses all27 categories as the OOD candidate pool but only the four held-out categories as allowed OOD targets; `validate_pair_cover` checks complete goal coverage only for those allowed targets. The existing grid3 tests verify this weaker declared property. Earlier references to complete pair coverage must not be interpreted as bidirectional disambiguation across all27 categories. No claim of global category-unique codes follows from100% on the current OOD split.

Actual records: training has1,173 unique ordered pixel boards, all253 ID-ID category pairs present and tested in both target directions; ID validation has23 boards and the same253/253 bidirectional pairs. OOD has11 boards covering all98 pairs involving an OOD category (92 ID-OOD plus6 OOD-OOD), but only6/98 are tested in both directions. Every one of the92 ID-OOD pairs lacks the ID-target query on that identical OOD board. ID validation uses different boards without OOD candidates. Co-occurrence alone therefore does not force different messages for an ID/OOD pair. Training remains free of OOD images, as intended; this is an evaluation-design limitation, not evidence that held-out pixels leaked into training.

For the selected16×8 seed0 update2,600 model, grouping actual records by identical ordered candidate-image IDs and identical hard goal code gives the irreducible error count
\(E_{\min}=\sum_{(B,z)}[n(B,z)-\max_y n(B,z,y)]\).
ID validation has16 unavoidable errors out of1,288 (actual30 errors); its97.6708% ID score is not perfect. The current OOD-only target set has0 unavoidable errors and actual0/224 errors. Thus its100% OOD result is valid for the declared224 tasks but cannot certify complete27-category disambiguation.

A frozen-model counterfactual verifies the gap directly. Existing OOD board `test_ood/pair-cover/7` contains both green large cube (position1, zero-based) and green medium sphere (position5). Its registered cube query `test_ood/pair-cover/7/c1s2h2/4` shares code `0 4 1 6 0 0 1 5 7 0 0 4 5 1 1 7` with ID-validation goal `val_id/pair-cover/6/c1s1h0/7`. Keeping that exact board and replacing only the goal image with this ID example yields bitwise identical hard codes and decoder score vectors; both queries select the cube. The registered OOD query succeeds; the missing reverse ID query fails. This single counterfactual combines an existing ID-validation goal image with an OOD board and is not a new corpus accuracy estimate. No model/dataset changes, fitting or final-ID inference occurred.

Evidence: `runs/object-selection-20261030-grid3-disambiguation-audit-v1/{audit.json,counterfactual.npz}`. Reproducible diagnostic script `runs/audit_selection_grid3_disambiguation.py`, SHA256 `f3d2df2654431995609df4843bcceee093857c1040ae25e6ca1ff4d76970b9b1`; exact checkpoint SHA256 remains `3f1be06f2187fd5e0b3a1ce0f7b9337721b95884ec56d4dd5b011fa6afb1dbca`. Full original corpus validation passed, exposing the insufficiency of the declared guard rather than a corrupted dataset. All previous grid results and losses remain retained with this interpretation correction.

A stronger evaluation must include both target directions on identical candidate boards for every category pair, including ID queries on boards with OOD candidates, with all declared goal views. Global disambiguation and code collisions should be checked explicitly; perfect paired-query success would require disjoint observed code sets across categories, while view-invariant one-code-per-category remains a separate property. A repair requires a separately versioned evaluation and direct regression guards, retaining original results; no such repair/retraining was launched in response to this diagnostic question. The previous338 passing tests do not establish this stronger guarantee. Preserve this limitation in future reports until a new protocol is implemented and verified.


## 3 November 2026 — authorised single-GPU categorical LM pilot

The user authorises three300M-token models run serially on one H100, reserving the other GPU, and explicitly requests disposable data under home rather than the persistent `~/vincent-in-georgia` tree. This is a separate exploratory language-modelling experiment, not a confirmatory acquisition or OOD result. Order: hard categorical, soft categorical, ordinary parameter-matched continuous; seed0 throughout. No extra same-width control, model-size grid, multi-seed campaign or acquisition training is launched.

Configuration `configs/discrete_lm/pilot_300m.json`:12 blocks, width448,7 heads of64, corrected token-axis RoPE (base1e6), RMSNorm, SwiGLU FF1792, no dropout, untied vocabulary embeddings50,304, context1,024. Hard and soft variants each have122,153,920 trainable parameters and448 slots×8 symbols after every complete block; slot LayerNorm epsilon1e-4, temperature1, hard deterministic argmax/softmax STE or soft probabilities respectively. The ordinary continuous model has FF4181 and122,148,544 parameters,5,376 fewer (0.0044%); the wider FF reallocates the categorical projections' budget. All variants use standard single-output-projection attention, not the sibling's extra multi-head output projection. There is no continuous activation skip around a categorical boundary. Categorical probabilities/normalisation use FP32 with BF16 matrix operations. Hard slot indices remain arbitrary labels; no semantic-factor supervision or code uniqueness claim.

Data: public pretokenised GPT-2 FineWeb (`kjj0/fineweb10B-gpt2`, immutable revision889765ea1f903759787add96995d81171b632d0c), not FineWeb-Edu. Four100M-token training shards plus one100M-token validation shard are checksum/header/token-range verified. The fourth training shard supplies the final one-token lookahead without repetition. Data and manifest live at `/home/ubuntu/language-regularisation-data/fineweb10B-gpt2`, outside persistent storage; each run copies manifest checksums/provenance, not the corpus. All models use exactly the same first300,000,000 target positions in the concatenated training stream, with context reset each1,024-token sequence and standard causal attention across any document boundaries within a sequence. GPT-2 end-of-text markers remain in the stream. The first1,048,576 validation target positions are development validation; remaining validation data is unused. This subset is not the speedrun's full validation target and is not labelled OOD.

Training: fresh seed0 initialisation; fused AdamW, betas(0.9,0.95), eps1e-8, weight decay0.1 on matrices/embeddings and0 on norm vectors, peak LR6e-4,40-update linear warmup then cosine to6e-5 at update573, gradient clipping1. Global batch524,288 target tokens, microbatch16 sequences and32 accumulated microsteps on one GPU; exact final remainder is target-masked, with loss weighted by actual target count. There are573 updates for300M targets. torch.compile and BF16 are enabled. Task-only next-token cross-entropy; no cycle, contrastive, entropy or commitment auxiliary losses. Hard/soft initial parameter tensors match exactly; ordinary-model parameter allocation differs.

Validation at update0, every50 and573 records cross-entropy, perplexity and next-token accuracy; checkpoint selection is minimum development loss, earliest exact tie. Save best weights and latest complete model/Adam/RNG/token-cursor state at each evaluation. Recovery into a new output directory requires identical source/config/corpus. Per-update train loss, global pre-clip gradient norm, LR, throughput and peak CUDA allocation; per-block/boundary/input/output gradient norms every10 updates plus first/final. A fixed eight-sequence development probe records slot usage, empirical modal entropy, soft-probability entropy/confidence and modal-code churn at validation ages. For soft models these modal codes are diagnostics, not transmitted hard states. Figure exports use shared save_figure (plain/titled PDFs and CSV).

Execution: serial supervisor snapshots its experiment source, launches one worker at a time with only GPU0 UUID GPU-05a79d74-5dc9-0c31-ab89-4fb6ce5e279e visible, verifies complete budgets/source/checkpoint hashes and stops on failure. GPU1 UUID GPU-56feab46-0cb2-c004-f96d-cbf569729df0 stays outside every worker's visibility. A local advisory lock prevents duplicate pilot supervisors. Production namespace `runs/discrete-lm-20261103-pilot300m-v1`; separate three-update-per-variant preflight under `runs/discrete-lm-20261103-preflight-v1` is never a warm start. Compilation caches stay under `/home/ubuntu/.cache/language-regularisation-lm`. Inspect durable status and live command identities before any restart. No successful preflight or optimiser progress is claimed at this registration.

## Dated development amendment — 3 November 2026: categorical NLI with cube code training

The user requests the paper's categorical interpreter, leave-one-out/reuse objective,512-symbol vocabulary and100,000-update/batch512 training scale, while explicitly retaining the visual selection experiment's normalised hard straight-through code recipe. Program logits use fixed per-slot LayerNorm after projection, epsilon $10^{-4}$, unit scale and temperature; no Gumbel sampling or annealing. The interpreter re-embeds soft categorical output distributions between its four transitions. This is a declared code-training intervention, not a full original-method reproduction.

For four-pair specifications, sequence NLL sums the20 output positions and averages specifications/folds. Appendix-H expected unique symbols is computed over all512 specifications and four slots for each fold, averaged across folds, with coefficient $10^{-5}$. The efficient pair encoder must match explicit leave-one-out loss/gradients and exclude the predicted pair exactly. Adam at $2\times10^{-4}$ and clip2 are declared implementation choices; no source code has verified unresolved details. Seed0 is development only.

A new compact Seq-v2 corpus retains exact Seq-v1 semantics, with2M training specifications,5k validation and10k each final ID/OOD, final-first generation and exact canonical-function/input disjointness. Every observation is a fixed20-integer list encoded as value+1, with0 unused; source/witness labels remain evaluator-only. Preserve all historical corpora/failures. Full budget uses source snapshots/recovery and queues complete final assessments with every outcome retained; no checkpoint selection or interpretation is fitted on final outcomes. The exact prospective configuration and chronology are `configs/nli_paper_control/compose_normalised_hard_v1.json` and `logs/2026-11-03-nli-paper-control.md`.


## 3 November 2026 — authorised soft Gumbel/annealing follow-up

After the completed hard-STE collapse, the user requested replacing straight-through with Gumbel/annealing. New configuration `configs/nli_paper_control/compose_normalised_gumbel_v2.json` retains post-head slot LayerNorm, four slots/512 symbols, categorical interpreter, all-fold sequence-NLL/reuse1e-5, Adam/LR2e-4/clip2, seed0 and100,000×512 budget. It reuses the checksum-bound two-million-specification compact Seq-v2 corpus unchanged and starts from fresh parameters, not the collapsed checkpoint. Normalisation is a retained user-requested extension; original code/data fidelity remains unverified.

Primary source https://arxiv.org/html/2604.18907v1, Table4 **Compose-I** specifies soft Gumbel samples (`hard=False`) in both producer and interpreter, with exponential annealing over100,000 updates, producer8→0.5 and interpreter2→0.5. Do not substitute the20,000-update Shift-L/Shift-P defaults. AppendixD describes a linear Shift-L ablation; this run follows the exponential Compose-I table explicitly. At update (u), use (f=min(1,max(0,u-1)/(100000-1))), (	au_e=8(0.5/8)^f), (	au_d=2(0.5/2)^f). First update uses exact starts; update100,000 reaches exact endpoints. No hard-forward STE occurs in training. Noise is added before temperature division by the existing tested Gumbel function; interpreter samples each recurrent transition. Normalisation precedes producer sampling only, as in the preceding control.

The isolated model factory accepts this optional schedule and maintains separate immutable producer/interpreter configs; no shared `src/` module is changed. Absolute-update temperatures are recorded in progress, validation and checkpoint metadata and reconstructed after recovery, alongside existing CPU/CUDA RNG/Adam/sampler restoration. The token-reuse statistic retains the prior noise-free temperature-scaled probability definition; this is held fixed, not a new regularisation ablation. Existing hard-control behaviour and historical source snapshots remain preserved.

Declared evaluation resolution: deterministic soft probabilities at the current respective temperatures, with no Gumbel draws/search. The final primary assessment uses0.5 in both modules. Native/no-code/shuffled outcomes and transmitted program vectors are saved; a secondary `hard_code` condition projects the program only, leaving the interpreter unchanged. Report argmax code IDs/atlas as modal diagnostics of soft vectors, never as the transmitted discrete messages or finite-bit abstractions. All query failures and ordered IDs remain retained. Assessment does not consume training RNG. Exact test-time sampling conventions of the original implementation remain unverified.

Five additional guards (14 total NLI tests passed in4.08s) cover exponential endpoints/geometric midpoint, exact soft-sample forward/gradient equivalence, separate temperatures and no STE in all sampled transitions, deterministic evaluation without RNG changes, rejected incompatible channels and exact stochastic recovery. The first lint pass found one import-order issue, corrected before launch. Planned namespace `runs/nli-paper-gumbel-20261103-v2/`, GPU1 UUID56feab46-0cb2-c004-f96d-cbf569729df0. Both GPUs were idle at inspection; only GPU1 is authorised here. Full suite and a20-update full-batch GPU/recovery preflight precede fresh long training. Preflight retains the100k schedule duration; it does not compress annealing to20 updates or establish competence. No preflight or long run has launched at this registration. Old negative outcomes remain binding. The expectation is that gradual stochastic relaxation may improve optimisation; it is an untested hypothesis, not a promised repair.


## 3 November 2026 — authorised support-only latent search pilot

The user authorised trying gradient search on the completed seed0 Gumbel checkpoint. New `experiments/nli_paper_control/search.py` implements support-only pre-head embedding optimisation; `search_run.py` owns source snapshots, GPU locking, immutable checkpoint/corpus binding, fixed task subsets, per-task evidence, readback, figures and stopped-run prefix recovery. Existing training/model/shared sources are unchanged. `configs/nli_paper_control/search_gumbel_v1.json` binds final100k checkpoint SHA256 `17d39ca7b7927dc909bc38248671e814fb9e92aacb80e8233f1550504ffbc6e3` and the existing compact Seq-v2 corpus. No retraining or search on query targets is authorised or implemented.

Paper §3.4/Table4 (https://arxiv.org/html/2604.18907v1) specifies8,192 Gaussian starts around the inferred embeddings, standard deviation7.5,100 gradient steps for Compose-I. The pilot preserves those counts per task, in fixed512-start chunks. Starts and Gumbel streams use deterministic task/chunk seeds; chunk size is part of the method binding. Search changes only latent embeddings; all network weights/flags/modes/temperature configs are restored and hashes verified, even on errors. Soft Gumbel is enabled in both modules during optimisation. Each candidate has one sampled program shared by its three supports; interpreter noise is sampled per execution. Candidate losses sum20 output positions and average three supports, then sum across independent candidates, avoiding chunk-dependent gradient scaling. No clipping or token-reuse penalty is applied during search.

Declared resolutions not verified from official source: Adam LR0.1, one Monte Carlo draw per update, exponential temperatures8→0.5 and2→0.5 over100search steps, final deterministic soft scoring/execution. The original post-head LayerNorm remains. No unreported grid or hyperparameter adjustment uses OOD outcomes. The encoder's direct program remains a candidate outside the8,192Gaussian-start budget. Primary searched inference chooses the lowest deterministic support NLL among direct and final optimised candidates; strict comparisons preserve earliest ties. Matched sampling-only baseline uses the same initial candidates without optimisation plus direct. Save every initial/final support score and chosen index, not only successes. Hard projection of the chosen searched program is secondary. The paper's prior-search implementation is not asserted identical to this matched Gaussian baseline.

Uniform fixed subsets are selected from record indices before inference using seed20261103 and partition-separated RNG:16 final-ID tasks and32 final-OOD tasks, three queries each. This bounded pilot tests the full per-task search budget, not the full10k-task test corpora. No source/function labels enter selection or optimisation. Query inputs/targets are accessed only after `search_support` returns frozen selected programs; its API accepts only support pairs. Report finite counts and the small single-checkpoint/search-seed scope; these are not the published benchmark or confirmatory uncertainty estimates. Complete full-corpus evaluation is not launched as a side effect.

CLI: `python -m experiments.nli_paper_control.search_run launch --config configs/nli_paper_control/search_gumbel_v1.json --output NEW_RUN`. `--preflight` uses two fixed validation tasks and512starts each but all100updates; source/data/checkpoint identities remain bound. `--resume-from STOPPED_RUN` creates a new directory, requires absent parent and identical config/source/corpus/task selection, verifies and copies every complete task prefix. An incomplete current task is retained as censored and recomputed from its deterministic seed; no optimiser state is inherited across independent search tasks. Do not resume from a complete run. Planned namespace `runs/nli-gradient-search-20261103-v1/` on free GPU1 only; inspect live jobs before launch. Both GPUs were idle at initial inspection.

Five search guards cover frozen weights and mode/config/RNG restoration, repeatability, independent candidate gradients, fixed label-free subsets, complete prediction accounting, support-only candidate minima, rejected altered evidence and non-mutating secondary hard projection. Initial lint exposed loop closures (bound explicitly) and formatting, fixed. One initial test captured RNG before generating its test inputs, producing a test-only false failure; the snapshot was moved immediately before search. No search outcome exists at registration. CPU suite and GPU resource/direct-output readback precede the48-task pilot. Search may recover compositions despite poor direct induction; this remains a hypothesis.


## 3 November 2026 — authorised larger gradient-search evaluation

The user requested a larger evaluation after the completed48-task pilot. New `configs/nli_paper_control/search_gumbel_large_v2.json` declares1,000held-out composition tasks and200familiar tasks (3,000OOD/600ID query outputs), uniformly sampled without replacement from the existing10k-task partitions after excluding all32OOD/16ID pilot tasks. Selection seed20261104 is separate from unchanged search seed20261103; task/chunk seeds,8,192starts,100gradient updates,512-start chunks, Gaussian std7.5, Adam0.1, temperature schedules, support-only candidate selection and the fixed final100k checkpoint are unchanged. The exclusion source `pilot/selection.json` is checksum-bound and all listed identities must exactly match config exclusions. No outcome filtering, hyperparameter tuning, model retraining or changed search budget is introduced.

`search_run.select_tasks` now accepts explicit partition order, selection seed and excluded IDs, rejecting duplicates/foreign or out-of-range exclusions and insufficient remaining tasks rather than silently shrinking counts. Composition tasks run first, followed by familiar tasks. Gotcha: provenance JSON serialisation sorts object keys, so dict insertion order cannot specify task order across launcher/worker; explicit `partition_order` survives serialisation. The old pilot task list is reproduced exactly with its original config. `--preflight` resets test-only order/exclusions/provenance when choosing two validation tasks. Summary/figure labels now describe fixed evaluation subsets without calling every run small. Frozen search, model and data code are unchanged.

Six additional guard cases check disjoint selection, seed independence, order through sorted-JSON round trips and rejection of invalid exclusions/counts. All11 search tests pass in2.98s. Direct inspection of the full new manifest verifies1,200unique tasks, zero pilot overlap and exact search-recipe equality. The previous complete371-test result is historical until the expanded integrated run finishes. This change needs no new resource preflight: the per-task computation/512-start memory footprint is unchanged and the previous pilot completed48full-budget tasks, with tested per-task recovery. Planned output `runs/nli-gradient-search-20261103-v2/large/`, GPU1 UUID56feab46-0cb2-c004-f96d-cbf569729df0 only. Both GPUs are idle; the old worker is absent and exited0. Do not restart the pilot or allocate GPU0 for this request.

The pilot measured30.69seconds/task, projecting10.23GPU-hours for1,200tasks; allow about10–11hours including overhead. This is a larger fixed-subset evaluation of one checkpoint/search seed, not all20k test tasks or cross-training-seed replication. All four conditions, candidate scores and failures remain retained; atomic per-task progress/recovery and final verification/figures are inherited unchanged. Registration precedes launch; no larger-evaluation outcome exists yet. Read live request/status before any resumption.


## 14 November 2026 — separate self-play development amendment

At the user's request, add a small program-generating self-play experiment based on [Self-Play Pretraining with Zero Data](https://arxiv.org/html/2609.30063v1). This uses the existing continuous causal Transformer architecture with independent generator/learner initialisations, a replaceable executor initially implementing the paper's modified Brainfuck, and the paper's learner/generator objectives. It investigates learned curricula and does not replace the primary learned-interface acquisition experiment or change I1–I12.

The supplied configuration is a development example with reduced context, batch and execution limits; no confirmatory data or full training campaign is authorised by this implementation request. Optimiser/schedule defaults not specified by the paper are identified in PLAN and the experiment README. Neural interpreter training and any ensuing semantics/inheritance changes remain future design choices. Preserve all outputs including zero-filled and resource-limited cases, independent seeds and full costs. Implementation verification cannot establish transfer, ICL or scientific reproduction.


## 22 November 2026 — exploratory shape annealing amendment

The user authorises a fresh grid3 16×8 comparison with genuine soft forward messages, exponential temperature2→0.1 over4,000 updates, then1,000 hard straight-through consolidation updates. Three seeds each have a matched always-hard control. Auxiliary losses retain detached hard goal targets, their established ramp and gradient clipping. Primary results use hard messages at the fixed5,000-update endpoint; OOD-selected best checkpoints are descriptive development results. Existing missing reverse ID/OOD queries remain a known evaluation limitation. No confirmatory claim or change to the original independent-consumer programme. Full method and planned costs are in `logs/2026-11-22-shape-soft-to-hard.md`.


## 22 November 2026 — exploratory continuous warm-up amendment

At user request, double the successful grid3 continuous architecture budget to12,800 updates and start discretisation after5,120. Three fresh prefixes fork exact model/Adam/sampler states into continuous controls and delayed-annealing arms. Raw128-value messages gradually blend into softmax values with temperature2→0.1 through11,520, followed by1,280 hard-token updates. Preserve task-only CE, no logit normalisation, original neural layers and batch/Adam recipe; the cosine horizon follows the doubled budget. Fixed-endpoint native-control versus hard-annealed accuracy is primary; exposed OOD selection is secondary. No confirmatory claim or evaluation-coverage repair. See `logs/2026-11-22-continuous-delayed-annealing.md` for formula, inherited-cost accounting, checks and limitations.

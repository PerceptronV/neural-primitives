# 3 December 2026 — research synthesis: learning pressure and reusable semantics

The user requested a critical review of all experiments, hidden promising results,
publication directions, the original acquisition/meta-learning idea, and transfer
between list programmes and visual shape selection. This is a research recommendation,
not an adopted protocol or authorisation to launch another campaign. No model,
dataset, evaluation, current worker or paused vocabulary goal was changed.

## Assessment of progress

The work establishes functioning experimental machinery, several competent resident
models, and a number of meaningful negative results. It does not establish that the
learned interfaces have reusable grammar or that explicit acquisition optimisation
improves generalisation. Many experiments answer different questions: resident
accuracy, hardening fidelity, OOD inference, search, vocabulary size, perceptual
geometry and replacement-consumer acquisition. A paper needs an intervention and
measured consequence linking these, rather than treating all as evidence for
"discrete representations are better".

The central proposed question is: does optimising G_phi for learning by independent
D_theta produce reusable operations, at preserved task competence, rather than
merely producing messages that are easier to distinguish or less informative?
This returns to SPEC's original objective and extends it with behavioural tests.

## Evidence worth retaining

- Controlled lists: warm 4x512 final ID soft accuracy96.96%, hard66.6133%; cold
  generator's63k checkpoint has hard ID90.9167%. These are distinct checkpoints
  and schedules, not a matched causal comparison. On the fixed1000-task OOD
  search subset, both checkpoints have0/3000 direct soft/hard successes. Search
  soft/hard is14.8667/9.4667% warm and20.8333/17.20% cold. The hard condition
  projects a programme selected by soft support loss. This is neither hard-aware
  search nor a trained continuous-interface control. See
  logs/2026-12-03-nli-ood-hard-soft-comparison.md.
- The cold63k model's active16-symbol hard interface can be compacted from512
  without changing75,000 saved query predictions. Executable substitutions reduce
  the interpreter library to13 including skip, preserving validation90.18% and
  losing one ID query. This keeps a16-symbol generator plus rewrite table; it is
  not a13-symbol trained model or universally proven equivalence. Small16-symbol
  training was weaker under the tried recipes. This suggests a distinction between
  capacity useful for discovery and capacity needed for execution, not yet a
  controlled overparameterisation result. See logs/2026-12-01-nli-vocabulary-pruning.md
  and logs/2026-12-01-nli-frozen-basis.md.
- Actual discrete shape meta-training WAS run. Original frozen-interface fresh
  decoders average22.2098% at32 updates and99.0900% at2048;32-step meta gives
  29.3183% and95.2438%. The128-step version gives24.2102% and95.1751%.
  The32-step run reduces full-ID message diversity63 to48. Longer horizon
  alone did not repair the loss. Training inner batch16 and assessment batch128
  differ, and only one producer/two assessment decoders were used. Ordinary reset
  training also improved early learning but harmed later accuracy and introduced
  code collisions. These are useful signs of a possible learning-speed/information
  trade-off; they do not establish its mechanism. See RESULTS.md,25October Stage2–4.
- Shape meta OOD: discrete47.3633 to52.2949%; continuous96.0449 to90.7227%,
  each conditional on one producer and two replacement decoders. Continuous
  acquisition AUC did not improve clearly. Hence there is no established overall
  meta-learning win. See logs/2026-10-25-selection-stage4-ood.md.
- Shape geometry is an unusually well-replicated lead. Across five new continuous
  encoders, mean global size-direction alignment0.2899 rises to0.8650 when
  conditioned on colour. All reproduce the red/yellow versus blue/green grouping.
  Global size edits average37.7344% intended-target selection, colour-conditioned
  edits71.4844%, improving every seed. Yet replacement-decoder OOD means range
  83.7891–94.0918%, below historical seed0's97.5293% mean. Coordinates need
  not be factorised for a transformation to be reusable; geometry is not invariant
  to arbitrary nonlinear reparameterisation, and render statistics may explain
  the grouping. See RESULTS.md,27October geometry/independent encoders.
- The grid3 selected100% OOD model aliases an ID and OOD goal. The actual
  evaluation omits reverse ID-target queries on OOD boards for all92 ID–OOD
  category pairs. The counterfactual identical-board test gives identical code
  and scores for different targets. Preserve the valid original224-task result,
  but it does not certify full disambiguation. This is a lesson about evaluation
  constraints shared with programme testing. See logs/2026-10-30-disambiguation-gap.md.
- The MLMP/Brainfuck hybrid achieved high scores using a substantial structured
  inference procedure. The neural-only24k checkpoint gives MLMP21.19% with three
  supports and27.78% with4099, Brainfuck4.22/4.44%. These architectures/training
  differ, so the comparison does not isolate search. The operator probe's best
  filter-to-count edit largely emits[1]:154 of156 correct outputs are singleton1,
  with only2/304 multi-match inputs solved. Always[1] scores208/512. This is
  a particularly useful warning that a successful-looking intervention need not
  transfer an operator. See logs/2026-11-29-{neural-only-matched-test,operator-intervention}.md.
- NLI late same-code inconsistency persists under sharper output evaluation.
  Absolute rankings depend on probe-bank choice; the continuation comparison
  supports an association with joint cooling, not a universal hardness law or
  established generator code-change barrier. Frozen-code behavioural probes and
  cross-checkpoint G/D swaps are reusable tools. See the2December consistency,
  sharpness and reuse/dynamics logs.

## Recommended main paper: learning pressure selects executable structure

Working question/title: *What Makes a Learned Language Easy to Learn? Acquisition
Pressure and Reusable Computation*. This is a hypothesis-driven paper, not a current
positive claim. The interesting outcome is a change in executable organisation,
not just fewer symbols or a better short-horizon score.

Let theta_k(phi,xi,A) be a completely new interpreter after k updates using codes
from a fixed G_phi on an inner task/example set A; xi determines independent
initialisation and training randomness. A proposed objective is

    J(phi) = E_{xi,A,Q}[sum_k w_k L_Q(D_{theta_k(phi,xi,A)}(x,G_phi(S)))],

with a separately specified long-budget competence constraint and independent
assessment of information loss. Each interpreter learns MANY tasks within its
lifetime. Within-lifetime G parameters stay fixed, while outer differentiation
can pass through the code values and learning updates. Sampled learning ages can
estimate a declared learning-curve objective; do not silently detach gradients or
replace exact meta-learning with a different surrogate. Resource preflight remains
necessary, especially for the symbolic implementation.

Potential predictions (not established):

1. Extremely short learning pressure can favour coarse distinctions and perceptual
   shortcuts. Intermediate, cross-task learning pressure might favour shared
   operations; long budgets might permit arbitrary whole-task lookup codes.
   Expect a possible non-monotone relationship, not "more meta is better".
2. Acquiring a language on a subset of task combinations, then being evaluated on
   withheld combinations, creates stronger pressure for reuse than simply fitting
   all task IDs faster. Meta-development splits must remain separate from final
   sealed task families. Outer supervision is ordinary I/O, never source programmes.
3. Learner architecture may select different useful decompositions. Sequential
   interpreters might favour executable subroutines; parallel readers may favour
   attribute descriptions. Test transfer to a held-out interpreter architecture
   before claiming generally teachable rather than learner-specific codes.
4. Factorised coordinates are not required. A context-sensitive neural operation
   may implement the same semantic change across many states. Evaluate its action,
   selectivity and compositions rather than demanding one attribute per coordinate.

The existing32/128-step shape results argue AGAINST simply repeating meta-training
with a longer horizon. Match learning examples/batches and use longer-budget
competence plus semantic distinctions as explicit safeguards. A constraint or
auxiliary loss is an additional method choice, not a demonstrated repair. Compare
joint training, reset-only training, explicit through-learning optimisation, and
continuous interfaces. A stop-through-learning control can distinguish the outer
objective's ordinary code gradient from sensitivity to the learner's updates.
Record total cost; equal outer steps or parameters do not ensure equal compute.

## A decisive small programme before a larger campaign

1. Frozen-interface acquisition screening using existing list and shape checkpoints.
   Include pre/post-meta shape interfaces, categorical and continuous, and the
   compact list model. Use multiple fresh interpreters with matched sample budgets,
   then evaluate both familiar tasks and unseen combinations. Separate learner
   initialisation variation from generator-training variation.
2. Calibrate the test with an explicitly privileged compositional code and an
   injective whole-message-scrambled code of matched length/usage distribution.
   Simple global alphabet renaming is a negative control, not a way to destroy
   compositional structure. If the experiment cannot detect this reference gap,
   redesign the learner/data budget before meta-training.
3. Audit what was made easier: exact code collisions on distinguishing contexts,
   full-budget accuracy, branch/count strata, and a high-capacity decoder diagnostic.
   A non-exhaustive failure to decode is not proof of missing information; witnessed
   conflicting targets under identical (x,z) give actual information-loss evidence.
4. Then one predeclared meta-training comparison, replicated across generator seeds,
   with nested fresh interpreter seeds, fixed final/ID-only selection and a new
   sealed structural test. Keep a scalar acquisition endpoint and causal reuse
   endpoint primary; do not select from dozens of temperatures/architectures OOD.
5. A successful paper needs better acquisition at preserved competence AND stronger
   held-out edit/recombination results. If learning improves without reusable
   behaviour, report learnability rather than grammar. If only early acquisition
   improves through information loss, that is a different, potentially useful
   mechanism paper requiring replication and matched controls.

## Transfer from programmes to shapes

First repair the visual bidirectional evaluation in a new version, retaining all
old records. On identical boards test both targets for every relevant pair.
Use existing rendering to make nuisance-matched counterfactuals (colour, size,
shape separately), plus unseen camera/light/colour combinations. Do not count
repeated boards as independent semantic cases.

Transfer programme interventions: fit a code edit or small operator on training
contexts; freeze it; test a new colour/shape combination and unseen boards. Measure
intended target change AND preservation of other factors, including branch-balanced
and constant-output controls. Test sequential edits and relevant order relations.
Separate G's inferred code quality from D's ability to execute a supplied code.
Use same-board/same-code D-checkpoint consistency to diagnose semantic drift,
keeping consistency distinct from correctness. Account for permissible code renaming
and never compare raw symbols across independent languages as if labels were aligned.

A more ambitious second domain is VISUAL PROGRAMME induction: present demonstrations
of selecting/filtering/counting objects, infer z, execute it on a new object set.
For example, learn a predicate used both to select matching objects and to count
matches; test a frozen operator edit on unseen predicates and mixed-match scenes.
A shared recurrent executor can update soft selection states, while generic
perception and output heads handle images. Do not supply slot meanings such as
colour/filter/count. This makes the abstraction question common to integer lists
and visual objects, while remaining separate from robot motor control. Generic
runtime/scaffolding must be declared; success within a fixed unroll does not prove
an unbounded loop was invented. First demonstrate shallow reuse; nesting comes later.

Full randomly initialised perception remains the primary replacement experiment.
A frozen-perception auxiliary control can isolate interface acquisition from vision,
but must be labelled inherited perception, not substituted silently. Physical
robotics currently lacks adequate student competence and should not be a dependency
for this paper.

## Other promising, narrower papers

A. **Discover wide, execute small.** Compare a wide-trained/compacted interpreter
with a directly trained small one, and an expanded-but-effective-small optimisation
control. Match task accuracy, seeds and cost and test OOD. Current13/16-symbol
results motivate this; larger head parameterisation, exploration and normalisation
are confounds. Minimise acquisition burden rather than just vocabulary cardinality:
a smaller dictionary with long expansions can be harder to learn or execute.
DreamCoder/Stitch address related library objectives, so novelty would require the
learned neural semantics and measured discovery/execution trade-off.

B. **Semantic drift as an optimisation problem.** Starting from one competent full
recovery, hold or cool G and D with the missing hold/hold continuation; add limited
G-frozen/D-frozen diagnostics. Test whether a behaviour-preserving update or
counterexample replay rescues accuracy. A small calibration-only translation between
old/new codes can help separate relabelling from lost behaviours. A correlation
between confidence, drift and accuracy is insufficient. Avoid freezing all historical
behaviour: that also freezes mistakes and may prevent useful new primitives.

C. **Context-sensitive abstractions.** The replicated colour-conditioned geometry
suggests reusable transformations need not be global linear directions. Test a
small learned nonlinear edit against global/conditional linear edits on completely
new contexts, controlling capacity and manifold mismatch. Extend the same criterion
to list operators. Low-level RGB explanations must be tested using counterfactual
renders; apparent-size/colour shortcuts must not be relabelled semantic discovery.

D. **Separate inference from executable knowledge.** The list search and hybrid MLMP
results motivate a common matrix: direct G, support-only code search, independent
D acquisition, causal code edits. High task performance in any single cell is not
evidence for all the others. A benchmark/analysis contribution needs robust results
across systems and a task family beyond this custom list sampler.

Priority recommendation: pursue the acquisition/structure question with a frozen
screening experiment first; use the two domains to test the same hypothesis. Treat
A–D as mechanisms or alternatives, not four simultaneous projects. Do not extend
vocabulary sweeps, Brainfuck, robotics and full NEO benchmarking merely to increase
experiment count. NEO can later test architectural generality after competence and
one decisive result exist.

## Position against primary literature

- Li and Bowling, NeurIPS2019, *Ease-of-Teaching and Language Structure from
  Emergent Communication*, already connect listener replacement, learnability and
  structure: https://arxiv.org/abs/1906.02403 . General "teaching creates structure"
  is not a new claim.
- Rita et al., NeurIPS2022, separate information and co-adaptation losses and study
  generalisation: https://papers.nips.cc/paper/2022/file/093b08a7ad6e6dd8d34b9cc86bb5f07c-Paper-Conference.pdf .
  A diagnosis of co-adaptation alone is not novel either.
- *Learning to Learn to Communicate* meta-trains agents to adapt to communication
  populations: https://openreview.net/pdf?id=Skgi2oSIdH . Distinguish changing the
  learner's initialisation from changing a language for wholly fresh learners.
- NLI: https://arxiv.org/html/2604.18907v1 . Its searched soft execution and
  categorical architectural ablation are not proof that hard projection helps.
  Our custom-data failure is not a refutation or faithful replication.
- NEO: https://arxiv.org/abs/2605.03413 (currentv4). Learned executable primitives
  and recombination are already part of its claim; the proposed distinguishing
  contribution is how acquisition pressure changes causal reuse and transfer.
- DreamCoder: https://arxiv.org/abs/2006.08381 ; Stitch:
  https://arxiv.org/abs/2211.16605 . Reusable symbolic libraries already have a rich
  literature. I/O-only learning of neural execution semantics plus independent
  acquisition/interventions would need to be demonstrated, not inferred from size.

This is a targeted novelty check, not an exhaustive literature review. No claim
of priority or a publishable positive result follows from it.

## Scope and current work

The paired categorical/continuous jobs remain untouched. At the read-only status
check they reported26,500/26,800 of100,000 updates, respectively; final direct and
searched outcomes were pending. Do not use these prefixes as evidence for a winner.
No new GPU workload was launched. Research recommendations above require their own
prospective protocol if adopted; this memo does not change SPEC/PLAN or revive the
paused minimum-vocabulary goal. Review-only verification is reading the cited logs,
RESULTS/SPEC/PLAN/verification, primary literature and git diff; no new test-suite,
training, significance or figure claim is made.

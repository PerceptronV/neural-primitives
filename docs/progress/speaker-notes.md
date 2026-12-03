# Learning Neurally-Interpreted Programmatic Primitives

Seven-minute speaking script.

## 0:00–0:03  ·  Learning Neurally-Interpreted Programmatic Primitives

We train a model to invent instructions for transforming lists.

## 0:03–0:05  ·  Problem and Motivation

Start with examples.

## 0:05–0:18  ·  Learning list primitives from input–output pairs

These pairs show the same two-place rotation. The model sees the lists, invents an instruction and applies it to another input.

## 0:18–0:37  ·  Aside: a common formalism

The generator reads a specification. In our experiment that means three input–output pairs. It emits four symbols. The interpreter sees the query and those symbols, and the loss scores its output list. Neither network sees a program label.

## 0:37–0:56  ·  You’d expect to have…

The generator proposes the whole program at once. The interpreter reads one symbol per step and reuses the same transition. Each step can therefore change the state that the next instruction receives.

## 0:56–1:15  ·  Ways to extend NLI, concretely?

The proposed extensions include separating an operation from its argument, giving useful sequences names, and testing acquisition with a new interpreter. We study the latter two by intervening on the state and changing the learner.

## 1:15–1:27  ·  Three experiments on the learned language

We choose one symbol per slot, execute individual symbols to identify operations, then change the training conditions and track their meanings.

## 1:27–1:29  ·  Hardening

First, hardening.

## 1:29–1:42  ·  Hardening program slots and list positions

The program has three slots over four symbols. The list has four positions over three integers. Hardening picks a maximum in each column, giving B, D, A and the list two, zero, one, two.

## 1:42–2:03  ·  Validation accuracy at the end of training (%)

G is the generator and D is the interpreter. Each arrow gives the final training temperature. Read across a row to evaluate the same weights. At G 0.1 and D 0.5, hardening the program preserves 71.13 percent accuracy. Hardening the state as well brings it down to 49.87 percent.

## 2:03–2:12  ·  Hard programs reach 90.18% at 63k updates

At 63k, hardening the program costs only 0.32 percentage points with relaxed states.

## 2:12–2:24  ·  Validation accuracy during annealing

All four modes lose accuracy late in training as both temperatures fall. The markers show where we measured the three hardening modes.

## 2:24–2:26  ·  Interpretation

Now, interpretation.

## 2:26–2:43  ·  Two learnt instructions

Here are two instructions on the same query. Symbol 17 reverses the list. Symbol 56 adds five to each integer on these one-hot inputs. Both operations match every uniform test list. Relaxed states keep accuracy high while the hard program lets us name the instruction.

## 2:43–3:06  ·  Symbol 56 adds five or rotates left by two

Both states display the same list. Above, each entry puts all its mass on one integer. Below, we move less than one percent to the value three, chosen from the tail naturally left by prefix 433. The same hard symbol now rotates the list instead of adding five. This switch held across all 1,024 fresh lists.

## 3:06–3:19  ·  Program [433, 56] rotates a list left by two

Follow the highlighted pair. Symbol 433 preserves the argmax list. Symbol 56 then moves the first two values to the end. Both examples execute the learned symbols with relaxed states.

## 3:19–3:46  ·  Symbol 80 responds to values at other positions

On one-hot lists, 80 adds one. A value-three tail revealed context dependence in 445 of 2,048 surrounding-list replacements. Here only input eleven changes. Repeating that exact edit changes output five in 77 percent of pairs. Sometimes it tracks input eleven, and which value we put there matters.

## 3:46–4:06  ·  A 13-symbol executable library

Twelve active symbols plus skip suffice to execute the rewritten programs. For example, symbol 189 rotates left three positions. Using it twice replaces symbol 18, which rotates left six. We applied all three substitutions before running the frozen interpreter. Every validation output matched the original, and one previously correct familiar-test answer changed.

## 4:06–4:26  ·  A phrasebook shortens seed 0’s programs

Exact integer programming selected phrases from ten thousand generated symbol sequences. Repeated skips account for much of the shortening. Removing skips first makes active phrases visible. With eight extra entries the fit selects 433 followed by 56, the same rotation we identified by execution.

## 4:26–4:46  ·  Accuracy after phrase-boundary hardening

Each validation and familiar-test task has one labelled operation. Its supervised boundary is at the end of the inferred program. Hardening there preserves the final argmax. On validation this gives 90.18 percent, compared with 90.10 percent at the learned boundaries with eight extra phrases.

## 4:46–5:12  ·  Hardening between operations preserves accuracy

Join any two of the 21 competent operations. Hardening between complete operations preserves over 99.8 percent accuracy in both seeds. Hardening every symbol breaks many compositions. We supplied the component programs. Direct inference on held-out compositions solved just two of thirty thousand queries.

## 5:12–5:32  ·  Program meaning across interpreter checkpoints

Both axes are interpreter checkpoints. We execute the same hard program on the same input at each checkpoint and compare the entire output list. Agreement is 85 percent between 60k and 70k, and 52 percent between 80k and 90k. A match counts even when both outputs are wrong.

## 5:32–5:34  ·  Perturbation

Finally, perturbation.

## 5:34–5:49  ·  Left rotations in NLI and our first seed

The paper reports tokens for shifts by one and two. Our seed uses a single instruction for one place. For two, a prefix changes what the next instruction does.

## 5:49–6:11  ·  Two seeds encode the same operations differently

The second seed uses one token for rotate-two, and repeats 31 for add-five. After the first 31, probability is split between plus two and plus three. Hardening that state drops exact accuracy from 1,021 out of 1,024 to zero.

## 6:11–6:36  ·  Meta-training with a fresh interpreter each episode

In the list pilot, a fresh interpreter takes four SGD steps. The generator reads three examples per task. On eight separate queries we average the negative log probability of the correct integer over all 160 positions, differentiating through all four updates to train the generator.

## 6:36–7:00  ·  Generator codes during meta-training

Start two meta-training streams from the same list generator. Across 32 outer episodes, add-five always keeps its original program. A few rotate-two examples switch. In stream B, rotate-one takes the parent’s pair-swap phrase. After four learner updates all 16 fresh interpreters remain at zero exact accuracy.

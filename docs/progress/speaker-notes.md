# Learn Neurally-Interpreted Programmatic Primitives

Seven-minute speaking script.

## 0:00–0:03  ·  Learn Neurally-Interpreted Programmatic Primitives

We train a model to invent instructions for transforming lists.

## 0:03–0:05  ·  Problem and Motivation

Start with examples.

## 0:05–0:23  ·  Inferring a rotation from input–output examples

Suppose a model sees these two examples of rotating a list. We want it to invent an instruction it can use on another input. We learn from input–output pairs alone, then harden the programme, interpret its symbols and perturb the system to see which behaviours survive.

## 0:23–0:46  ·  The NLI generator and recurrent interpreter

In NLI, the generator reads examples and proposes a programme. We give it three example pairs. The interpreter takes a new list and runs the same learned transition for each symbol in turn. Only the answers supervise training. The original talk asked whether a useful sequence of symbols could become a library entry. Where would we put its boundaries?

## 0:46–0:48  ·  Hardening

First, hardening.

## 0:48–1:21  ·  Validation accuracy after hardening

Each row fixes the weights. Columns harden the programme, the state after each instruction, or both. With only the generator cooled, programme projection preserves 71 percent accuracy. Hardening each list position then costs 21 points. The parent had 100k updates and its continuations had 200k. We interpret a separate from-scratch run that retained 90.18 percent validation accuracy with hard programmes and soft states.

## 1:21–1:23  ·  Interpretation

Now, interpretation.

## 1:23–1:59  ·  Symbol 56 adds five or rotates left by two

Here is a real input. Each position in the upper state puts all its probability on the displayed integer. Below, we move less than one percent to the value three. Every argmax stays the same. Now execute hard symbol 56. Above, it adds five. Below, it rotates the list left by two. We chose three because the learned prefix 433 naturally puts mass there. This small edit reproduced the rotation on all 1,024 fresh lists.

## 1:59–2:24  ·  Probability tails affect untagged positions

The blue curve follows positions that received no tail themselves. When half the list is tagged, 93 percent of those positions output the rotated value, counting cases where rotation and addition disagree. The two curves almost coincide. The tail can affect positions elsewhere in the list.

## 2:24–2:52  ·  Symbol 80 responds to values at other positions

Symbol 80 adds one on every ordinary test list. With the same tail, it gets harder to describe. Here we change only position eleven, from 59 to 57. At position five, the input stays 35, yet the output changes from 36 to 57. Across 2,048 pairs with resampled context, 445 focal answers changed. We can demonstrate nonlocal dependence. Its full rule remains open.

## 2:52–3:16  ·  Compact dictionary entries with and without a prefix

Our smallest exact dictionary has sixteen entries. Each expands to one original symbol under our tie-break. Take compact entry five. Alone, it adds two. Following entry thirteen, it swaps adjacent pairs. Entry three similarly changes from adding five to rotating by two. Both skip slots survive decompression.

## 3:16–3:42  ·  Rotation rewrites on uniform and binary lists

Now let the dictionary change the symbols themselves. Rotate-six becomes two rotate-threes. Rotate-nine becomes eight then one. Both rewrites agree perfectly on uniform lists. Restrict inputs to zero and 99, though, and the two implementations of rotate-nine agree on only 24 of 256 lists. The replacement actually gets more right. Their equivalence depends on the input distribution.

## 3:42–4:11  ·  Hardening between operations preserves accuracy

Join any two of the 21 individually competent operations. Hardening only between them preserves over 99.8 percent accuracy in both seeds. Doing it after every symbol breaks many compositions. We supplied the two programmes. Asked to infer held-out compositions directly, the first generator solved just two of thirty thousand queries.

## 4:11–4:37  ·  Phrase boundaries inferred from execution

Hide the operation names. After each candidate phrase, harden the state and run a bank of continuations. Keep phrases with at least 99 percent average output agreement. This keeps 433 and 56 together. Coverage reaches 100 and 87 percent on the two samples. Unseen continuations remain an open test.

## 4:37–5:02  ·  Programme agreement across task examples

Compare two sets of examples for the same task. At ten thousand updates the generator always agrees, even across different tasks. At 63k, agreement is 99 percent within tasks and half a percent across tasks. The generator now distinguishes operations. The interpreter can still drift. For fixed inputs and codes, whole-output agreement between neighbouring checkpoints falls from 85 percent to 52.

## 5:02–5:04  ·  Perturbation

Finally, perturbation.

## 5:04–5:32  ·  Two seeds encode the same rotations differently

In its Shift-L experiment, NLI reports a symbol for a two-place rotation. Our first seed uses a prefix and 56 for that shift. Our second uses a single symbol, 144. For adding five, the second seed uses 31 twice. Its intermediate state puts almost all mass on plus two and plus three. Projecting it to one integer drops exact accuracy from 1,021 out of 1,024 to zero.

## 5:32–5:57  ·  Meta-training with a fresh interpreter each episode

Now we change the learning pressure. Each outer episode starts with a fresh interpreter. It takes K gradient steps on examples encoded by the generator. We score it on separate queries, then differentiate that loss through the K updates to change the generator. Does a generator under this pressure choose different programmes for familiar operations?

## 5:57–6:33  ·  Programme assignments during list meta-training

We started two short runs from the same generator. Add-five kept its original code on every example. A few rotate-two examples switched away. In stream B, the most frequent rotate-one programme even became the phrase the original interpreter reads as pair swap. Did that make the language easier to learn? Across 16 paired fresh interpreters, all three generators still gave zero exact accuracy after four learner updates. The pilot shows reassignment. Any acquisition benefit remains unresolved.

## 6:33–7:00  ·  Early acquisition gains reverse in shape selection

Shape selection gives us a longer test. A generator describes a target to an interpreter choosing among seven candidates. For both parent generators, meta-training helped new interpreters at 32 updates. At 16,384, both advantages reversed. On lists, our clearest reusable unit was a whole operation. The next test is whether a new interpreter can acquire those phrases and use them in unfamiliar compositions.

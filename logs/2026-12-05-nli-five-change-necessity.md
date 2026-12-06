# Three architecture changes recover early Comp-I accuracy

## Architecture that reached the author benchmark

Across all 32 combinations of five changes, the following three together were the unique smallest set that reached the author model's pooled exact-list accuracy on both evaluation banks at 6,000 updates.

1. **Interpreter instruction injection.** Add the current instruction embedding to every embedded list position before self-attention. The instruction can then affect which positions the interpreter reads.
2. **Generator symbol scoring.** Apply learned LayerNorm to each pooled program-slot representation, then project it to symbol logits. All 16 configurations that kept the original post-projection normalisation scored zero exact lists on both banks.
3. **Generator example encoder.** Encode each demonstration as one sequence of program slots, input values and output values with continuous sinusoidal positions. The tested lab block also removes input/output type vectors and uses pre-LayerNorm, ReLU and PyTorch's attention initialisation.

Use separate generator and interpreter list-value embeddings and the original interpreter initialisation to reproduce the highest-scoring configuration (\(11010\)). Across three seeds it scored **25.52%** on the original familiar queries and **29.30%** on the balanced familiar queries. The author reference scored **22.74%** and **24.70%**, respectively. These measurements cover early learning of six single operations.

**Generator attention initialisation and positions.** With shared value embeddings, scaling the local encoder's initial query, key and value weights by \(\sqrt{1.5}\) and zeroing the query, key, value and attention-output projection biases raised balanced accuracy from 0.33% to 22.61%. In a separate comparison with matched starting weights, continuous positions together with removal of the type vectors added 12.03 percentage points on average. Whether the smaller initialisation edit suffices with separate embeddings remains open. [Encoder ablations and per-seed results](2026-12-05-nli-example-encoder-ablation.md)

## Implementation details for the three-change model

The compact pilot has four program slots, 32 instruction symbols, width 64, four attention heads and a feed-forward width of 128. Both the generator and the interpreter use one Transformer layer.

- **Interpreter.** At each step, embed the current list-value distribution at each position, add its sinusoidal position vector and add the current instruction embedding. Feed that sum to self-attention. The original interpreter supplied the instruction through a separate cross-attention layer with a single key after list self-attention.
- **Symbol head.** Average the slot representations across the four demonstration pairs. For each slot, normalise its 64 features with trainable scale and bias, then apply the linear projection to 32 symbol scores. The original head applied fixed LayerNorm across the 32 scores after projection.
- **Example encoder.** For each demonstration, concatenate four learned slot vectors, ten input embeddings and ten output embeddings. Their sinusoidal positions run from 0 to 23. The first input and first output therefore occupy positions 4 and 14. The original encoder restarted positions at zero for both lists and added separate input/output type vectors. Both encoders read out the four slot rows and pool corresponding rows across demonstrations.

The two optional switches are distinct. Sharing value embeddings makes the interpreter use the generator's list-value table and changes its initial scale. The interpreter initialisation switch increases the starting instruction-embedding scale by a factor of 50, scales its self-attention query, key and value weights by \(\sqrt{1.5}\), and zeros the attention projection biases. The highest-scoring model used the original settings for both. [Model definitions](../scripts/nli_cumulative_smoke.py) · [Five-switch experiment](../scripts/nli_five_change_ablation.py)

## Motivation

The cumulative architecture experiment reached 127/576 exact query lists with its first four changes and 48/576 with all five. That ordering cannot show whether earlier changes were required for the fourth one to work. The generator attention-initialisation follow-up established an improvement conditional on the first three changes. This experiment crosses the five original changes themselves.

## Design and interpretation

Test all 32 subsets from scratch with the same three paired training seeds, 16,384 training specifications, four supports, a fresh query per episode, and 6,000 updates on the original 32,000-update learning-rate and temperature clocks. The input domain is six familiar operations on length-ten permutations of the digits 0–9. Whole-list accuracy requires all ten positions to match. G infers its program from the supports and D executes it directly using relaxed intermediate states. The primary bank contains 192 shared queries per seed. A second, previously generated bank contains 1,536 queries per seed, equally divided among the six operations.

In order, the five bits denote (A) adding D's current instruction before self-attention, (B) using trainable LayerNorm before G's symbol head, (C) tying D's value embedding to G's unit-scale table, (D) replacing the full G example encoder with the lab-style block, and (E) aligning D's instruction-embedding and attention initialisation. Each is the original intervention including its bundled changes. In the data files the fourth bit denotes the generator encoder; the letter is a switch identifier, not the interpreter.

The original lab benchmark is 131/576 at 6,000 updates, from 48, 22 and 61 correct queries. We use that observed score as a descriptive threshold. A switch is required *among the tested configurations for this threshold* if at least one subset reaches it and every such subset contains the switch. A minimal sufficient set reaches the threshold and has no proper subset reaching it. We also compare each removal starting both from the previous best cumulative configuration (11110) and from the full configuration (11111). Removing a switch from one configuration measures a conditional effect. For the balanced bank, compare with the author's own performance on those queries. Preserve the per-seed results, all weak runs and the distinction between the two evaluation banks. This is an early development benchmark on three training seeds.

## Controls and provenance

Each new arm uses the original cumulative training loop with an independently selectable model constructor. The five cumulative subsets reuse 15 archived checkpoints after verifying the original training code, dataset digest, seed identities, sampled and deterministic forward paths, and saved predictions. The other 27 subsets train 81 new models from scratch on the same schedule. The all-off cell is a fresh run of the local pilot. Initial weights, features, program logits, sampled programs, interpreter outputs, loss, gradients and random-generator state were compared against the historical code for each cumulative configuration and the unmodified pilot for all-off. The latter cases matter because earlier cumulative experiments always injected instructions, and the original local cross-attention also has to work with the four other switches.

The previous 32k pilot retained the author's 6k scores but only its final weights. The three author reference models were retrained to 6k on the original 32k clock. All nine intermediate comparisons (2k, 4k and 6k for each seed) matched the archived losses and exact scores. On the balanced 1,536-query bank the author models scored 392, 209 and 537 correct, or 1,138/4,608 (24.70%). On the original bank they scored 131/576 (22.74%). Every configuration is compared to the author on the corresponding bank. The balanced bank was fixed before this experiment and has previously been used in the within-encoder ablation.

The independent scorer recounts the original GPU predictions and evaluates every saved checkpoint on the balanced bank using the same CPU inference path. It retains per-operation results and individual predictions. Outputs are under `runs/nli-five-change-ablation-20261205-v1/evaluation` and the recovered author reference under `runs/nli-five-change-author-reference-20261205-v1`.

## Results

The same combination was uniquely minimal on each bank and was the highest-scoring configuration on both. It injects the instruction before D attention, moves G normalisation before the symbol head and replaces the G example encoder. It retains separate value embeddings and the original interpreter initialisation. All single changes and the original architecture scored zero on both banks. The best pair, the G scoring head and encoder together, reached only 7/576 and 93/4,608. Adding both optional changes to the winning triple gave 48/576 and 420/4,608.

| Architecture | Correct out of 576 | Correct out of 4,608 |
|---|---:|---:|
| Author model | 131 (22.74%) | 1138 (24.70%) |
| Three required changes | 147 (25.52%) | 1350 (29.30%) |
| Also align D initialisation | 131 (22.74%) | 1147 (24.89%) |
| Also share value embeddings | 127 (22.05%) | 1204 (26.13%) |
| All five changes | 48 (8.33%) | 420 (9.11%) |

| Change omitted | Best remaining configuration | Original | Balanced |
|---|---|---:|---:|
| Early D instruction injection | 01011 | 39/576 (6.77%) | 376/4,608 (8.16%) |
| Pre-head G normalisation | All 16 scored zero | 0/576 (0.00%) | 0/4,608 (0.00%) |
| Shared value embedding | 11010 | 147/576 (25.52%) | 1350/4,608 (29.30%) |
| Lab G example encoder | 11001 | 60/576 (10.42%) | 529/4,608 (11.48%) |
| Lab D initialisation | 11010 | 147/576 (25.52%) | 1350/4,608 (29.30%) |

The winning triple scored 28, 55 and 64 on the original bank and 222, 545 and 583 on the balanced bank. Seed 0 was below the author on both. The triple solved 549/768 shifts, 383/768 reversals and 418/768 adjacent swaps on the balanced bank, with zero exact lists for interleave, deinterleave and half swap. The author had 572, 112, 352, 73, 0 and 29 correct respectively. Equal or higher aggregate accuracy can conceal substantial differences by operation.

The original full G encoder change bundles positional coding, type vectors, Transformer settings, attention implementation and initialisation. The separate [encoder study](2026-12-05-nli-example-encoder-ablation.md) showed that targeting only the local G attention initialisation can recover much of the early performance on a different background. This grid identifies a minimal set among five specified switches. Applying that narrower initialisation edit with independent value tables remains untested here. Longer training and held-out compositions are outside this comparison.

All six worker processes exited successfully. All 96 configuration-seed prediction arrays and three author reruns were recounted. The NLI control suite passed 102 tests. Full machine-readable counts are in the run’s evaluation/accuracy.csv and evaluation/fresh_by_function.csv. The report and heatmap use scripts/nli_five_change_report.py and scripts/nli_five_change_figure.py. The full comparison is scripts/nli_five_change_ablation.py.

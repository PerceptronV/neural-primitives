# NLI implementation research, 22 October 2026

Paper: https://arxiv.org/html/2604.18907v1 (CC BY 4.0).
No official NLI source repository was verified. Paper has no code URL; current title/arXiv searches found publication entries, and OpenReview returned a browser challenge. Do not mistake clement-bonnet/lpn for NLI.

Implementation: pairwise Transformer outputs program slots; mean-pool across examples before shared logits head. Dedicated skip token. Original uses relaxed Gumbel sampling, without straight-through, in producer AND intermediate execution. Interpreter repeatedly transforms categorical outputs and re-embeds them; skip probability gates previous/candidate distributions. Search optimises continuous pre-head slot embeddings, starting from Gaussian perturbations around induction, with frozen networks and support likelihood; published final execution stays soft.

Table 4: width 128, 8 heads, FFN 512, 2 encoder layers (DeepCoder 4), 2 executor layers, sinusoidal positions, gradient clip 2, vocabulary 512. Program length 10 for shifts, 4 for composition/DeepCoder. LR 2e-4. 100k batches (DeepCoder 200k). Producer temperature 8→0.5; executor 2→0.5. Exponential anneal over 20k shift, 100k composition, 200k DeepCoder batches. Token-reuse weight 1e-5. Search: 100 steps, 1024 starts (composition 8192), perturbation SD 7.5.

Discrepancies to declare: Appendix D calls its schedule linear; Table 4 calls it exponential. Eq.3 groups positions differently from Appendix H's expected unique-token count. Choose Appendix H's product over batch AND positions explicitly. Exact pair token formatting, Transformer token insertion/readout and search LR/optimiser require documented choices; no code confirms these. New hard channel and latent workspace are extensions.

## Source availability update, 5 December 2026

The co-author lab now provides a [PyTorch NLI implementation](https://github.com/lelis-research/neural-language-interpreter/tree/2edac827b21bfa02513bc9445aa3eba76dddf9cc). We archived this revision under runs/nli-author-source-20261205. Existing runs used our paper-based implementation. The released Comp-I configuration differs from the published description and includes no trained weights or result logs linking it to Table 1. The [dated audit](../../logs/2026-12-05-nli-source-audit.md) records the data, training, architecture and search differences and the evidence about our performance gap.

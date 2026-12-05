# 5 December 2026 — Neural Primitives manuscript

Initialised an empty manuscript in the author's writings repository at commit 62eada2 on base. The Grokking Capacity revised NeurIPS source supplied the 2026 main/final style, package and theorem setup, author details and general writing guide. The blank manuscript compiled with pdflatex. Only the paper directory is populated in the writings checkout.

To populate the tracked paper link in a fresh language-regularisation checkout, run from the project root:

```sh
git clone --filter=blob:none --single-branch --branch base --no-checkout https://github.com/PerceptronV/writings.git docs/.writings
git -C docs/.writings sparse-checkout set --no-cone '/papers/2026 Neural Primitives/'
git -C docs/.writings checkout base
```

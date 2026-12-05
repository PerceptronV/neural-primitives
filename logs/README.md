# Research logs

## NLI architecture findings · 5 December 2026

**For early learning of familiar list operations, the smallest tested combination that reached the author reference on both evaluation sets had three changes.** Add the instruction to each list position before the interpreter's self-attention, apply learned LayerNorm before the generator's symbol head, and use the lab-style generator example encoder. Separate list-value embeddings and the original interpreter initialisation worked together in this configuration.

- [Five-change ablation and implementation details](2026-12-05-nli-five-change-necessity.md) covers all 32 combinations over three seeds. At 6,000 updates the three-change model scored **29.30%** exact-list accuracy on the balanced familiar queries. The author model scored **24.70%**.
- [Generator encoder ablations](2026-12-05-nli-example-encoder-ablation.md) isolate attention initialisation and positional encoding. The smaller initialisation-only edit was tested with shared value embeddings. Its performance with separate embeddings remains an open question.

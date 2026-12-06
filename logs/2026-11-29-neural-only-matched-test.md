# Direct neural program induction on the frozen matched test

The user asked how much exact accuracy survives without hand-written search.
The rotation interpreter requires a generator to choose addresses, starts and
instruction strings. For a working search-free comparison, use the existing
24,000-update multiview Transformer checkpoint (seed 724113). It emits 12
discrete instructions by argmax and executes three neural interpreter steps.
Both generator and interpreter differ from the fitted-rule system. This
comparison estimates the performance of the available neural model. It does
not identify the isolated causal contribution of search.

Test the frozen checkpoint once at three supports, three plus eight native
examples, and three plus 4,096 native examples. Training used 3, 7 or 11
supports. The largest evaluation is extrapolation in context size. Use the
same 512 Brainfuck and 1,142 MLMP programs, both quartets per program and all
four folds. The scorer checks every original saved bank hash, omits the query
pair, and uses the original hard forward path under bfloat16 autocast.

| Supports | Brainfuck exact out of 4,096 | MLMP exact out of 9,136 |
| ---: | ---: | ---: |
| 3 | 173 (4.22%) | 1,936 (21.19%) |
| 11 | 186 (4.54%) | 2,446 (26.77%) |
| 4,099 | 182 (4.44%) | 2,538 (27.78%) |

At 4,099 supports MLMP novel inputs scored 1,732/7,582 (22.84%); all Brainfuck
inputs were novel. The hybrid previously scored 4,071/4,096 and 9,071/9,136
on these same queries and contexts. The two frozen checkpoints had different
architectures and training. No further training or selection used these scores.

Evidence is in runs/matched-nli-neural-only-20261129/ including evaluate.py,
per-query predicted token sequences, verify.py and verification.json. Both
workers returned zero. An initial readback saw the MLMP ledger still growing;
after completion the independent EOS-based scorer reconciled every identity
and count against the frozen test. Checkpoint SHA-256
ce5c4ae0f0df23bcf3298d56fca203361b25b3c9ff6212025a8a654197f28b9c.

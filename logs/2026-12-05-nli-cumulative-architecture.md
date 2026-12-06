# 5 December 2026 — ordered architecture smoke

We test which of five requested cumulative edits recovers the lab implementation's early single-operation acquisition under the earlier compact Comp-I pilot. Every stage starts from scratch on the same 16,384 training specifications, using seeds 0, 1 and 2 and the original minibatch and 32,000-update annealing/LR clocks. The fast endpoint chosen before stage 0 is 6,000 updates, the first logged checkpoint at which all three reference seeds solve at least 20 familiar query lists. The single stopping metric is pooled direct, noise-free relaxed execution on the same 192 held-out specifications. The lab scores 48, 22 and 61 (131/576) and the original local model scores 0, 0 and 0. We stop the ordered series after the first stage with at least 131 matches. This is a descriptive early training comparison over a reused development bank. The 32k accuracy and composition search have no role in the stopping rule.

The successive changes are (0) add instruction vectors before D self-attention and remove its single-key cross-attention, (1) learned width-wise normalisation before G's vocabulary projection, (2) tie D's list-value embedding to G's independently initialised unit-scale value table, (3) reproduce G's full learned-slot/example encoder, including continuous positions, pre-normalisation and ReLU, and (4) align the remaining D embedding and attention initialisation. The padded local observation vocabulary, recurrent probability floor and remaining local D block architecture carry through to every stage. Stage 2 intentionally gives G and D a shared parameter for the matched joint-learning experiment.

The initial driver is archived as `runs/nli-cumulative-smoke-20261205-v1/launch-source.py`. While stages 0 and 1 were running, stage 4's pending initialisation was expanded to match the lab multi-head attention's packed Xavier Q/K/V scale and zero projection biases as well as the unit-scale instruction embeddings. Shared list-value initialisation is already aligned at stage 2. This changed no active or earlier stage's behaviour. The final script is `scripts/nli_cumulative_smoke.py`. Per-stage per-seed prediction arrays, direct exact counts at 2k/4k/6k, training losses and checkpoint weights live under the run directory. The driver recounts exact query matches against the original corpus before each stop decision.

## Results at 6,000 updates

| Cumulative condition | Seed 0 | Seed 1 | Seed 2 | Pooled exact |
|---|---:|---:|---:|---:|
| Original local | 0 | 0 | 0 | 0/576 |
| 0. Add instruction before D attention | 0 | 0 | 0 | 0/576 |
| 1. Also use lab G symbol scoring | 0 | 4 | 0 | 4/576 |
| 2. Also share list-value embeddings | 2 | 0 | 0 | 2/576 |
| 3. Also use lab G example encoding | 76 | 23 | 28 | 127/576 |
| 4. Also align D initialisation | 1 | 0 | 47 | 48/576 |
| Pinned author-lab reference | 48 | 22 | 61 | 131/576 |

Each seed saw the same 192 held-out familiar queries. All five stages finished; none crossed the prespecified reference count. Stage 3 came closest at 22.05% versus 22.74%, with sizeable between-seed differences. Stage 4 reached 8.33%. These are conditional effects of changes applied cumulatively. The smoke does not establish final-training or OOD performance, independent effects of the encoder components, or equivalence between stage 3 and the lab. CPU checkpoint reloads reproduced all 15 final whole-list counts. The 95-test native NLI suite passed, including nine targeted mechanism/initialisation checks in tests/nli_paper_control/test_cumulative_smoke.py.

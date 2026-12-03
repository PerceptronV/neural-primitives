# Learning Neurally-Interpreted Programmatic Primitives

A seven-minute research talk on learning programmatic primitives from list input–output examples. The PDF has four bookmarks. PowerPoint contains the same part-opening slides and a timed script in its speaker notes.

**[Presentation PDF](presentation.pdf) · [Editable PowerPoint](presentation.pptx) · [Timed script](speaker-notes.md) · [Slide overview](previews/contact-sheet.png)**

## Outline and slide numbers

| Part | Outline item | Slide |
|---|---|---:|
| **Problem and Motivation** | Part opening | 2 |
| | Learn neurally-interpreted primitives from task data alone | 3 |
| | Prior work — NLI formalism, architecture and future work | 4 formalism · 5 architecture · 6 future work |
| | Hardening, interpretation and perturbation | 7 |
| **Hardening** | Part opening | 8 |
| | Program hardening versus state hardening | 9 |
| | Four training schedules and four validation modes | 10 |
| | Selected checkpoint and accuracy during annealing | 11–12 |
| **Interpretation** | Part opening | 13 |
| | Qualitative examples of interpreted primitives | 14 |
| | Execution of a hard program on a relaxed state, with two traced examples | 15–16 |
| | A context-dependent primitive with an unresolved rule | 17 |
| | Interpretation of entries in the compressed phrasebook | 18 |
| | Quantitative interpretation of composition and phrase boundaries | 19 |
| | Language coherence across episodes during training | 20 |
| **Perturbation** | Part opening | 21 |
| | Comparison with primitives reported in the NLI paper | 22 |
| | Comparison of primitives across independent training seeds | 23 |
| | Meta-learning objective with a fresh interpreter | 24 |
| | Known primitives across meta-learning episodes and additional acquisition results | 25–26 |

## Reading the evidence

**Hardening.** The table uses the completed 4×512 factorial experiment. The baseline is the 100k-update parent. Each other row adds 100k updates. Within a row, all four conditions share weights and the same 15,000 validation queries. The interpretation study uses a separate from-scratch run with generator temperature 8→0.1 and interpreter temperature 2→0.5. At its selected 63k checkpoint, validation exact accuracy was 90.50% relaxed program / relaxed state, 90.18% hard program / relaxed state and 71.61% with hard states under either program mode. Familiar-test hard program / relaxed state accuracy was 27,275/30,000. We chose this extensively probed checkpoint for the causal analysis. A separate reuse-penalty run peaked at 90.49% with 17 active validation symbols. [Hardening experiment](../../runs/nli-hardening-factorial-20261116-v1/figures-20261117-v2/final-validation.json) · [Matched 63k validation](../../runs/nli-4x512-gen01-int05-20261117-v1/figures-four-accuracy-20261117-v1/four-validation-accuracies.csv)

**Tail probabilities.** Symbol 56 adds five on one-hot inputs. Injecting the calibrated value-3 tail produces a two-place rotation even though every input argmax remains the same. With ten of twenty positions tagged, 9,460/10,129 untagged positions follow rotation where rotation and addition disagree. Symbol 80 has a partially understood response to the same intervention. Paired contexts change 445/2,048 focal answers. In the displayed single-coordinate witness, changing position 11 from 59 to 57 changes the output at position 5 from 36 to 57. All 13 sets of original-checkpoint predictions agree exactly with the compact executor. [Mechanistic diagnostics](../../logs/2026-12-03-primitive-semantics.md)

**Three dictionary questions.** The certified minimum for exact reconstruction of 29 observed four-slot programs is 16 entries. The fitted dictionary selects 16 singletons under its tie-break. Fresh experiments map every entry on 1,024 uniform lists and 256 binary lists. A separate interpreter-level rewrite search retains 13 symbols including skip. Replacing original 134 by [202, 318] agrees on 1,024/1,024 uniform lists and 24/256 binary lists. The fixed phrase-boundary screen asks a third question about how much subsequent execution changes when the state is projected after a phrase. Its dictionary covers 10,000/10,000 and 8,695/10,000 sampled training episodes. Its calibration continuations are drawn from each model’s training vocabulary. [Full compact phrasebook with counts](assets/talk/phrasebook.csv) · [Exact dictionary certificate](../../runs/nli-minimum-phrase-vocabulary-20261202-v1/rank-certificate.json) · [Executable rewrite audit](../../runs/primitive-semantics-executable-phrasebook-20261203-v1/independent-score-audit.json) · [Boundary discovery](../../runs/primitive-semantics-boundary-discovery-20261203-v1/summary.json)

**Composition and coherence.** The composition experiment supplies the two inferred component programs before testing execution. Boundary accuracy is above 99.8% on the 441 pairs of individually competent operations in each seed. Across all 529 pairs it is 83.73% and 83.64%. Direct generator inference in seed 0 solves 2/30,000 held-out composition queries. The coherence plot compares exact four-slot programs between different specifications, with different-operation pairs as a control. Interpreter consistency uses a separate fixed bank of 2,121 input/program pairs and temperature 1. The same-query, same-code comparisons include wrong answers that agree. [Composition audit](semantic-replication-audit.json) · [Episode agreement](assets/talk/episode-agreement.csv) · [Interpreter consistency](../../logs/2026-12-02-nli-output-consistency.md)

**Perturbation.** The paper comparison uses the authors’ Shift-L example in Figure 2 and Appendix G. The two local seeds were independently trained, under the same schedule, with checkpoint selection on seed 0 and a prospectively fixed evaluation step on seed 1. The exploratory list meta-learning test uses two streams from one parent generator. Both streams reproduce bitwise. All 16 paired held-out fresh interpreters achieve zero exact accuracy after four SGD steps in every condition. The longer seven-way shape-selection study supplies the acquisition comparison across two parent generators. Slide 26 shows absolute accuracy over all nine measured ages for each parent. Lines average the three paired interpreter seeds and shading spans their range. For the first parent, the comparison averages its two meta-training streams before subtracting the paired baseline. [NLI paper](https://arxiv.org/html/2604.18907v1) · [List replay and held-out learners](../../runs/meta-structure-nli-quick-audit-20261203-v1/report-v2/verification.json) · [Shape acquisition measurements](assets/talk/acquisition.csv)

## Rebuild

The presentation builder reads the original PDF and PowerPoint in `docs/NLI/` to reuse three complete pages. Regenerating the figures and verifying their original measurements require the cluster run archives. The four talk plots each include plain and titled vector PDFs and a data CSV. Slides 4, 5 and 6 preserve the full original pages. The source PowerPoint has hidden slides, so the builder matches visible PDF pages to their native PowerPoint positions. EB Garamond accompanies the PDF assets under its OFL licence. The editable deck uses Garamond.

```sh
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/make_talk_figures.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/build.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/verify_release.py
```

The release check covers the PDF and PowerPoint, every page title, every embedded note, four part openings, seven-minute timing, one slide per outline item, the three original pages, the sixteen hardening cells and the cited causal results. Earlier experiments and their audit ledgers remain available. The previous 82-page presentation is at commit `d70c8a0`. [Release verification](release-verification.json) · [Dated research record](../../logs/2026-12-03-seven-minute-talk.md)

# Learn Neurally-Interpreted Programmatic Primitives

A seven-minute research talk on learning programmatic primitives from list input–output examples. The PDF has four bookmarks. PowerPoint contains the same part-opening slides and a timed script in its speaker notes.

**[Presentation PDF](presentation.pdf) · [Editable PowerPoint](presentation.pptx) · [Timed script](speaker-notes.md) · [Slide overview](previews/contact-sheet.png)**

| Part | Pages | Question |
|---|---|---|
| 1. Problem and Motivation | 2–4 | Can a generator propose a sequence of instructions that an interpreter can run on a fresh input? |
| 2. Hardening | 5–6 | How much accuracy survives taking the argmax of the programme or the interpreter state? |
| 3. Interpretation | 7–15 | Which operations do individual tokens and compressed phrases perform? Where can we safely harden a state? |
| 4. Perturbation | 16–20 | Which behaviours recur across seeds, and which programme assignments change when the interpreter must learn from scratch? |

## Reading the evidence

**Hardening.** The table uses the completed 4×512 factorial experiment. The baseline is the 100k-update parent. Each other row adds 100k updates. Within a row, all four conditions share weights and the same 15,000 validation queries. The interpretation study uses a separate from-scratch run with generator temperature 8→0.1 and interpreter temperature 2→0.5. At its selected 63k checkpoint, validation exact accuracy was 90.50% soft/soft, 90.18% hard/soft and 71.61% with hard states under either programme mode. Familiar-test hard/soft accuracy was 27,275/30,000. We chose this extensively probed checkpoint for the causal analysis. A separate reuse-penalty run peaked at 90.49% with 17 active validation symbols. [Hardening experiment](../../runs/nli-hardening-factorial-20261116-v1/figures-20261117-v2/final-validation.json) · [Matched 63k validation](../../runs/nli-4x512-gen01-int05-20261117-v1/figures-four-accuracy-20261117-v1/four-validation-accuracies.csv)

**Tail probabilities.** Symbol 56 adds five on one-hot inputs. Injecting the calibrated value-3 tail produces a two-place rotation even though every input argmax remains the same. With ten of twenty positions tagged, 9,460/10,129 untagged positions follow rotation where rotation and addition disagree. Symbol 80 has a partially understood response to the same intervention. Paired contexts change 445/2,048 focal answers. In the displayed single-coordinate witness, changing position 11 from 59 to 57 changes the output at position 5 from 36 to 57. All 13 sets of original-checkpoint predictions agree exactly with the compact executor. [Mechanistic diagnostics](../../logs/2026-12-03-primitive-semantics.md)

**Three dictionary questions.** The certified minimum for exact reconstruction of 29 observed four-slot programmes is 16 entries. The fitted dictionary selects 16 singletons under its tie-break. Fresh experiments map every entry on 1,024 uniform lists and 256 binary lists. A separate interpreter-level rewrite search retains 13 symbols including skip. Replacing original 134 by [202, 318] agrees on 1,024/1,024 uniform lists and 24/256 binary lists. The fixed phrase-boundary screen asks a third question about how much subsequent execution changes when the state is projected after a phrase. Its dictionary covers 10,000/10,000 and 8,695/10,000 sampled training episodes. Its calibration continuations are drawn from each model’s training vocabulary. [Full compact phrasebook with counts](assets/talk/phrasebook.csv) · [Exact dictionary certificate](../../runs/nli-minimum-phrase-vocabulary-20261202-v1/rank-certificate.json) · [Executable rewrite audit](../../runs/primitive-semantics-executable-phrasebook-20261203-v1/independent-score-audit.json) · [Boundary discovery](../../runs/primitive-semantics-boundary-discovery-20261203-v1/summary.json)

**Composition and coherence.** The composition experiment supplies the two inferred component programmes before testing execution. Boundary accuracy is above 99.8% on the 441 pairs of individually competent operations in each seed. Across all 529 pairs it is 83.73% and 83.64%. Direct generator inference in seed 0 solves 2/30,000 held-out composition queries. The coherence plot compares exact four-slot programmes between different specifications, with different-operation pairs as a control. Interpreter consistency uses a separate fixed bank of 2,121 input/programme pairs and temperature 1. The same-query, same-code comparisons include wrong answers that agree. [Composition audit](semantic-replication-audit.json) · [Episode agreement](assets/talk/episode-agreement.csv) · [Interpreter consistency](../../logs/2026-12-02-nli-output-consistency.md)

**Perturbation.** The paper comparison uses the authors’ Shift-L example in Figure 2 and Appendix G. The two local seeds were independently trained, under the same schedule, with checkpoint selection on seed 0 and a prospectively fixed evaluation step on seed 1. The exploratory list meta-learning test uses two streams from one parent generator. Both streams reproduce bitwise. All 16 paired held-out fresh interpreters achieve zero exact accuracy after four SGD steps in every condition. The longer seven-way shape-selection study supplies the acquisition comparison across two parent generators. Points on the final plot are paired fresh interpreter seeds. For the first parent, each point averages its two meta-training streams before subtracting the paired baseline. [NLI paper](https://arxiv.org/html/2604.18907v1) · [List replay and held-out learners](../../runs/meta-structure-nli-quick-audit-20261203-v1/report-v2/verification.json) · [Shape acquisition measurements](assets/talk/acquisition.csv)

## Rebuild

The committed assets suffice to render the talk. Regenerating the figures and verifying their original measurements require the cluster run archives. The three new scientific plots each include plain and titled vector PDFs and a data CSV. The source diagrams are cropped from the reference talk’s formalism, recurrent architecture and future-work slides. EB Garamond accompanies the PDF assets under its OFL licence. The editable deck uses Garamond.

```sh
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/make_talk_figures.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/build.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/verify_release.py
```

The release check covers the PDF and PowerPoint, every page title, every embedded note, four part openings, seven-minute timing, the sixteen hardening cells and the cited causal results. Earlier experiments and their audit ledgers remain available. The previous 82-page presentation is at commit `d70c8a0`. [Release verification](release-verification.json) · [Dated research record](../../logs/2026-12-03-seven-minute-talk.md)

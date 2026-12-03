The requested seven-minute talk follows hardening, interpretation and perturbation. The presentation revision began at 14:34 UTC with a 45-minute limit. Use the completed four-schedule experiment as measured, including its unequal training ages. Reuse the user's NLI formalism, execution diagram and library question.

Before outcomes, register a small exploratory list meta-learning diagnostic. Begin with the selected 63k generator, train through four SGD steps of a newly initialised NLI interpreter per outer episode, use separate train_fit and train_outer_query batches, hard programme forward with a soft straight-through derivative, deterministic soft states, fixed checkpoint temperatures. Use 32 outer episodes, batch 8, two independent streams, inner LR 0.01 and outer Adam LR 0.0001, clipping outer gradient to 1. Assess at 0, 8, 16 and 32 on the first 32 validation episodes per atomic task with the original frozen interpreter. Record all 23 tasks, show I5 and R2 as illustrative arithmetic and permutation primitives selected before outcomes. This measures reassignment by the generator in a short run. The more substantial two-parent visual acquisition study supplies evidence about early and final acquisition. No endpoint selection. A separate saved-array diagnostic counts exact-code agreement between different specifications of the same function, with different-function agreement as a collapse control.

Frozen interpretation follow-up. Token 80 after a calibrated value-3 tag has poor exact-list fit to global increment 1. Fit a modal response by input value and by (position, input value) on 4,096 independent uniform lists and assess both on 2,048 new lists. Independently replace the 19 other values on each test list, holding one designated position/value fixed, cycling positions. Compare native bare versus tagged states, with the same frozen symbol and same paired lists. This tests whether any single-position lookup can be exact. Include all failures. The 63k compact hard executor is verified against the original model on the existing assessment and uses original symbol IDs.

## Observations and independent checks

The 4×4 validation table uses the completed 100k parent and its three separately annealed 100k continuations. The mechanistic probes use the from-scratch G 8→0.1, D 2→0.5 model at its selected 63k checkpoint. At matched validation episodes, soft/soft, hard/soft, soft/hard and hard/hard score 90.50%, 90.18%, 71.61% and 71.61%. A stronger-reuse run reached 90.49% with 17 validation symbols. We keep the established 16-symbol interpretation bank for comparison across perturbations and seeds.

**State intervention.** On 1,024 uniform lists, the calibrated value-3 tail (mass 0.0068608816) switches single symbol 56 from increment-five to rotate-left-two while preserving the argmax at every input position. A follow-up injects that tail at 0, 1, 5, 10, 15, 19 or 20 random positions per list, using nested subsets and seed 2026120372. At ten tagged positions, 9,460/10,129 untagged and 9,533/10,141 tagged positions follow rotation where it differs from addition. At five tags, 482 lists are entirely addition, 175 entirely rotation and 367 mixed or other. The position-level curves retain the latter cases. With 19 tagged positions all 1,024 lists rotate. See runs/seven-minute-partial-tag-20261203-v1.

**Context-dependent symbol.** Seed 2026120371 gives 4,096 fit and 2,048 held-out lists. Untagged 80 increments all 2,048 exactly. For the tagged state, a fixed increment fits 42/2,048 exact lists, and a modal position-by-value lookup fits 84. Replacing surrounding values while holding one position and its value fixed changes 445/2,048 focal outputs under the tag and 0/2,048 without it. In the first such pair, changing only position 11 from 59 to 57 suffices to change the tagged position-5 output from 36 to 57, with its input fixed at 35 (one-based indexing). All 211 counterfactuals and all 13 full-checkpoint replays are independently rescored. Evidence is in runs/seven-minute-token80-20261203-v1 and runs/primitive-semantics-seven-minute-audit-20261203-v1. Scripts are scripts/talk_nli_{context_probe,partial_tag}.py and scripts/primitive_semantics_talk_audit.py.

**Fitted codebook and executable phrases.** The phrasebook request led to two additional frozen checks. First, we decoded the exact fitted 16-entry codebook, verified its count-rank certificate from the 10,000-specification bank, and tested every original symbol on fresh uniform and binary lists. Compact IDs 3/5 expand to 56/84. With compact 13 (original 433) before them and skip slots retained, the first rotates left two on 1,024/1,024 and the second swaps pairs on 1,022/1,024 uniform lists. Reversing the non-skip order changes the operation. Second, we executed the saved 13-symbol joint-library mapping. Original 18 and [189,189] both realise rotation by six on 1,024 uniform and 256 binary lists. Original 134 and [202,318] both realise rotation by nine on the 1,024 uniform lists, but agree on only 24 binary lists. Correct binary answers increase from 17/256 to 158/256. This is input-specific equivalence, and the complete frozen library loses one previously correct familiar-test query. See runs/primitive-semantics-{phrasebook,executable-phrasebook}-20261203-v1, the corresponding scripts/primitive_semantics_{phrasebook,executable_phrasebook}.py, and the dated primitive-semantics log. Coverage of the separate safe-boundary dictionary remains conditional on its finite continuation bank.

**Coherence.** The saved 512 training specification indices are matched against both the input and target tensors. All distinct unordered pairs are retained. At 10k all programmes are identical. At 63k, 5,522/5,564 same-operation pairs and 650/125,252 different-operation pairs have identical four-slot codes. The accompanying interpreter drift statistic uses a fixed bank of 2,121 input/code pairs at interpreter temperature 1. Adjacent 60k/70k and 80k/90k whole-output agreement is 85.38% and 52.15%. Neither measure uses task correctness for scoring. The finite dataset is an exploratory probe. Pair counts share episodes and must not be treated as independent error bars.

**List meta-learning.** Seeds 7160 and 7161 completed 32 outer episodes. On the stratified 736 validation specifications, 20 and 56 programmes changed. Increment-five retained its original programme for 32/32 specifications in both streams at 0, 8, 16 and 32 episodes. Rotate-two retained 32/29/29/29 and 32/31/28/28. The modal assignment changed for 0/23 and 1/23 tasks. The second stream reassigned rotate-one to the parent's pair-swap phrase. The frozen original interpreter falls from 669/736 to 652/736 and 618/736 respectively. The two streams replay bitwise, with the same final generator hashes and full loss/gradient histories. In the independent held-out check, 16 paired fresh interpreters each take four SGD steps with matched initialisations and minibatches. On 128 held-out query lists, all endpoints score 0% exact accuracy. Mean four-step NLL differs from the original by −0.000016 and +0.000015 nats. This short-horizon experiment detects code movement and cannot establish an acquisition benefit. Its 96 prediction arrays and the one-ULP audit correction are retained. See runs/seven-minute-nli-meta-20261203-v1, runs/meta-structure-nli-quick-audit-20261203-v1, scripts/talk_nli_meta_probe.py and scripts/meta_structure_nli_quick_{audit,report}.py.

**Longer acquisition.** The seven-way shape study supplies the longer-horizon contrast missing from the list pilot. Across two independently trained parents, mean paired accuracy changes are +10.54/+2.61 percentage points at 32 learner updates and −2.47/−8.48 at 16,384. The figure shows all three paired learners per parent. More independent generators and genuinely new operation families would be needed to support a general claim about emergent syntax.

## Presentation and release

The current PDF and PowerPoint have a cover, four explicit part-opening slides and 15 content slides. Dividers use the original NLI talk's white background, centred part number and smaller part name. The hard-programme/soft-state mechanism opens Interpretation. The reference diagrams from slides 11, 14 and 37 are preserved as vector crops. The original reference deck and prior 82-slide release remain available. The presentation builder emits identically ordered speaker notes and a 7:00 timeline. Three scientific plots are stored as plain and titled vector PDFs with underlying CSVs. docs/progress/assets/talk/phrasebook.csv contains all per-entry successes and failures.

docs/progress/verify_release.py checks the exported pages, bookmarks, PowerPoint text and notes, timing, scientific denominators, and source results highlighted in the talk. The changed part order and the additional phrasebook interventions were included before release. For a subsequent study, fit boundaries on the existing continuation bank and evaluate unseen continuations prospectively, then compare fresh interpreters at a horizon where exact list accuracy leaves the floor. No further training campaign was launched.

Final release verification passed for 20 PDF pages, 20 editable slides with embedded notes, four part bookmarks and 891 scripted words in 420 seconds. All 23 existing tests in tests/nli_paper_control/{test_hardening,test_phrase_dictionary,test_compression,test_dynamics}.py passed. The rendered contact sheet was inspected after the part dividers and executable phrasebook were added.

## Editorial revision — direct titles and leaner slide copy

The user requested declarative titles and identified the motivation slide’s repeated statement. Renamed the talk “Learn Neurally-Interpreted Programmatic Primitives”, replaced question headings, removed the cover subtitle and the motivation slide’s repeated explanation and roadmap, and trimmed duplicate text elsewhere. Both list pairs remain visible. Updated the speaker notes and export metadata. The release check binds both export titles and rejects question headings. Rebuilt and checked all 20 pages, four parts and the seven-minute timing, then inspected the rendered layouts.


## Exact outline and native reuse

The user specified one slide per outline bullet and separate, unchanged formalism, architecture and future-work slides. The current deck has a cover, four section pages, fifteen authored content slides and the three original pages replacing the prior-work bullet. The sixteen content bullets are assigned to distinct pages in the supplied order. Hardening definitions, the training-by-validation table and the selected-checkpoint result now have separate slides. A fresh saved query illustrates reversal and addition before the soft-state tail experiment. The paper and independent-seed comparisons have separate pages. Compressed rewrites and supporting acquisition outcomes share their respective outline slides. The figure assets and underlying run ledgers remain available.

The PDF source pages 11/14/37 correspond to native PowerPoint positions 12/15/42. All three original pages retain their own visual wording and page dimensions, including the original future-work question heading. Their imported PDF renders match the source at 1× and 2×. Both formats retain the talk's separate speaker notes or script, as applicable. The 23-slide release passes the outline, four-part, 420-second, empirical and original-slide fidelity checks. The first saved uniform probe and both displayed outputs were checked directly against the retained predictions. This is a presentation revision using existing evidence.

## Roadmap arrows and computing terminology

Slide 7 now connects hardening to interpretation and interpretation to perturbation with two downward arrows. The updated deck and speaker notes use “program” and “programs” throughout. The PDF, editable PowerPoint, previews and accompanying outline were regenerated and checked.

## Visual example of hardening

Removed the four-position illustration caption from slide 3. Slide 9 now gives two side-by-side toy probability grids. Each of three program slots has a distribution over four symbols, and each of three list positions has a distribution over four integers. Each column sums to 100%. The highlighted maxima and arrows lead to B, D, A and 2, 0, 1 respectively. The matching speaker note identifies the state projection after an interpreter step. The two rendered slides were visually inspected, and the 23-page release checks passed.

## Independent grid shapes and explicit validation conditions

The slide 9 toy program has four symbols and three slots, while the list has three possible integers at four positions. Both sets of columns sum to 100%. Slide 10 labels the training rows by the final G and D temperatures, names the program and state mode in each column and omits the requested footer. The slide 11 checkpoint table reports all four validation settings, including relaxed program / hard state at 71.61%. Authored slides and speaking notes use relaxed/hard terminology. The release verifier checks each checkpoint row label and cell against the saved 63k results. All three slide layouts were visually inspected.

## Endpoint versus selected checkpoint

Clarified on slides 10–11 which run and update produced each hard-program / relaxed-state result. The continuation from the 100k baseline reached 71.13% at its 200k endpoint. The separately trained model reached 90.18% at the selected 63k checkpoint, with actual temperatures 0.5060 and 0.8351, and 57.81% at 100k. Values were read from the original factorial and from-scratch validation records.

## Relaxed-state checkpoint comparison

Slide 11 now compares the two program modes at fixed relaxed interpreter state. Removed the two hard-state rows from this slide at the user’s request. The release check verifies the displayed pair against the 63k validation record.

## Primitive labels on slide 13

Each symbol ID now precedes its observed action with a colon. Both output rows show separate applications to the same one-hot input.

## Slide 10 caption edit

Removed the blue sentence about the separate 63k run from the temperature comparison slide at the user’s request. Slide 11 presents that result.

## Slide 11 schedule layout

Placed the generator and interpreter annealing schedules on separate lines and removed “From-scratch run” from the footer.

## Slide 13 title

Shortened the heading to “Two learnt instructions”. The labelled examples give the two operations.

## Presentation title

Changed the opening word of the cover title to “Learning” and synchronised the release title check and deck documentation.

## From-scratch accuracy and temperature trajectories

Inserted slide 12 after the 63k checkpoint table. The four series use the recorded exact validation accuracies for the 4×512 seed-0 run. Generator and interpreter temperatures come directly from its progress log at update 1 and each plotted validation update. Hardening modes have markers at their measured checkpoints. The revised hardening segment retains its time allocation.

## Slide 15 probability-mass wording

Named the probability mass left on value 3 and placed the injection result on its own line. Removed the partial-tagging sentence and model footer from the slide.

## Symbol 80 paired list example

Slide 16 shows both complete saved input and argmax output lists from the single-position edit. It identifies the one-step program [80], the injected tail, the edited input position, and the focal output. The deck verifier compares all 80 displayed values with the saved counterfactual arrays. The aggregate count comes from the separate paired-context assay.

## Slide 12 footer

Removed the evaluation-frequency caption below the accuracy and annealing plot at the user’s request.

## Executing [433, 56] on two lists

Inserted slide 16 immediately after the value-3 intervention. It shows the first two saved uniform inputs, the per-position argmax after 433, and the final argmax after 56, using the relaxed-state phrasebook probe. Highlighting tracks the two entries that wrap to the end. The release check verifies all 120 cells against the saved prediction arrays.

## Symbol 80 replication on slide 17

Retained the two full list traces and updated the slide to show how often the same single-position edit recurs, its one-hot control, and how matching varies with the source value in 128 other backgrounds. The original whole-context assay is distinguished in the notes. The release check reads the saved single-edit and sweep arrays.

## Explicit list meta-objective and seed-1 intermediate state

Removed the seven marked captions, including both lines on slide 20. Slide 24 now gives the list pilot’s mean token NLL on eight new 20-position queries and its outer expectation after four differentiable inner steps, following scripts/talk_nli_meta_probe.py. Slide 23 illustrates the state after the first 31 with input 10 and connects its probability mass on 12 and 13 to the measured double-31 result and argmax control.

## Shape acquisition curves across learner ages

Slide 26 compares the original and meta-trained generators for each of the two shape-selection parents at all nine measured learner ages. Lines are paired-seed means with learner ranges. The 32- and 16,384-update contrasts are checked against the earlier acquisition table. Slide 25 retains the separate list pilot. Removed the indicated sentence explaining the first mixture weight on slide 23.

## Complete 13-symbol executable library

Replaced the selected codebook examples on slide 18 with the complete retained vocabulary (12 non-skip instructions and skip), standalone behaviours and all three executable rewrites. The validation and familiar-test counts measure prediction agreement with the original. On slide 19 an example marks the distinction between a library symbol and a complete operation in the supplied composition.

## Fixed-program checkpoint heatmap

Slide 20 now shows the original fixed-bank interpreter consistency heatmap instead of generator code agreement across task examples. Each cell compares complete output lists on the same 2,121 input/program pairs. The release verifier checks the embedded source PDF against the archived figure.

## Phrase sequences as slide 18 row labels

Replaced alias notation with the actual executed sequences. The table includes all 13 singleton instructions and the two distinct multi-symbol replacements. The identical single-symbol expansion for 437 shares the existing [433] row. The verifier checks the displayed phrase set and both composed rotation labels.

## Final shape-selection slide removed

Removed the shape-selection acquisition slide and its narration. The deck now ends with the list meta-learning pilot. Redistributed the 19 seconds in the timed script to retain the seven-minute slot.

## Boundary construction and generator-code counts

Slide 19 now shows the prespecified join between two separately identified task-modal programs and marks the exact projection in the example. Slide 25 identifies the two runs, fixed 32 validation specifications per operation, and generator update counts. The rotate-one example now reports the actual 31/32 frequency, and the distinct fresh-interpreter comparison names all three generator conditions.

## Full four-slot programs on slide 25

Show the emitted hard programs, including skip slots, and the number of fixed specifications producing each one at every measured outer update. Add-five is shared by both runs; each rotate-two run shows all three observed programs. The release check compares every displayed program and frequency against the saved per-specification codes. The rotate-one example also retains its four slots.

## Seed label on the executable phrase table

Slide 18 now identifies the displayed 13-symbol library as seed 0 in the title. Removed the sentence about joining programs from slide 19.

## Source of [433, 56] on slide 18

Included the rotate-left-two program in the seed-0 table and identified its source. The 20-entry label-free execution-boundary dictionary selected [433, 56] as a single phrase from observed programs and rejected [433] alone. The 13-symbol rewrite vocabulary retains both symbols; its replacement map did not propose this sequence.

## Slide 25 caption edit

Removed the table preamble about the 32 specifications and four slots, and the sentence about rotate-left-one in run B.

## Slide 25 checkpoint-column heading

Centred the requested group heading “Number of input/outputs matched” over the four update columns. The counts give the number of fixed I/O specifications for which the generator emits the program in that row.

## Slide 18 uses the compression dictionary

The previous table mixed entries from the executable rewrite and boundary-discovery experiments. The requested compression table now shows the 16 actual expansions in the saved minimum-cardinality dictionary, each a singleton. Its 29 calibration program types retain all four slots including skips. The rank-16 certificate proves the lower bound. The saved witness [433, 0, 0, 56] illustrates how four entries reconstruct a program. The release check compares all displayed expansions to the fitted dictionary. No model or dictionary was refitted.

## Calibration counts and the 13-symbol rewrite

Slide 18 now gives the denominator for the 29 distinct four-slot sequences emitted by the frozen generator across 10,000 calibration specifications. The speaker notes explain how the separate 13-symbol library rewrites instructions and report the measured output agreement. The table remains the exact reconstruction dictionary.

## Slide 18 now presents only the 13-symbol executable library

At the user's request, replaced the compression dictionary and its narration with the twelve retained active instructions plus skip, the three substitutions, and original-versus-rewritten output agreement from the seed-0 depth-two rewrite experiment. The release check compares the rendered inventory, all three substitutions and both agreement counts with the saved run.

## Slide 18 places substitutions beside their actions

Moved all three executable rewrites into the table rows alongside their observed actions on uniform one-hot lists. The release check reads each rendered substitution and the action in its adjacent cell.

## Slide 18 title

Retitled slide 18 “A 13-symbol executable library” at the author’s request.

## Slide 18 distinguishes retained symbols from replaced IDs

The previous inventory gave three replaced IDs their own rows, making sixteen rows under a thirteen-symbol title. The table now lists each retained ID once and shows the substitutions in an adjacent column. The verifier checks all thirteen entries against the executable library.

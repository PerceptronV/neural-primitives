# Research progress presentation

Completed presentation for the three investigations authorised on 3 December 2026: meta-learning and language structure, NLI-inspired visual interfaces, and the semantics of learned programme components. It contains a 47-slide main talk and 35-slide appendix, with completed results, failed hypotheses, causal controls and close prior work.

- `presentation.pdf`: portable vector PDF with embedded EB Garamond.
- `presentation.pptx`: editable text, with equations and figures as image assets; uses Garamond to match the reference deck.
- `previews/contact-sheet.png`: visual layout overview; individual slide previews are alongside it.
- `slides.py` and `storyline.json`: canonical slide cells and explicit main-talk/appendix order. The builder rejects missing or duplicated cells.
- `slide-manifest.json`: titles, source captions and speaker notes, including detailed limitations.
- `references.json`: primary literature and the limits it places on novelty claims.
- `assets/figures/`: every scientific figure has a plain PDF, titled PDF and data CSV. PNG previews are additional.
- `*-audit.json` and `*-figure-provenance.json`: independent saved-prediction checks and source hashes.

The user-owned reference `../NLI/` was not changed. EB Garamond is bundled under its OFL licence in `assets/fonts/`; Microsoft Garamond is not redistributed. Use the PDF when Garamond is unavailable in the presentation application.

## Research judgement

The strongest potential paper lead is **where a learned programme admits a faithful discrete execution boundary**. Two NLI seeds reach similar task competence but use different continuous internal protocols. Causal interventions demonstrate that an argmax list can omit information needed for future execution. On matched inputs, hardening at complete operation boundaries preserves over 99.8% accuracy for the 441 competent operation pairs; hardening after every token falls to roughly 58–66%. A separate unlabelled finite-continuation procedure identifies safe phrase boundaries with 100% and 86.95% training-code coverage. Neither the particular control flag nor every phrase transfers across seeds.

The visual study supplies a clean competence repair and a useful negative semantic result. Within the same hard-forward recipe, removing generator Gumbel noise raises shared-interpreter hard ID accuracy from 89.61% to 99.97% and new-render accuracy from 86.99% to 96.67%. All three paired seeds improve, but mean old OOD accuracy stays approximately 67.6%, and simple symbol substitutions remain weak. Repeated-symbol messages decrease and category information increases despite fewer observed active IDs. This supports a channel-design mechanism, not learned grammar or architecture superiority.

The meta-learning study supports a diagnosis rather than a successful new method. Unconstrained short-horizon meta-learning improves early acquisition across two parents while losing distinctions and final accuracy. Exact lossless recoding separates organisation from information; learning such a recoding gives no reliable early improvement and reduces final OOD accuracy by 27.41 and 9.34 percentage points. All outcomes are retained.

These are plausible ingredients for a focused mechanistic paper. A broader claim needs new task families, more independent training seeds, prespecified unseen-continuation tests and comparison with causal-abstraction/library methods. Prior work already establishes teachability optimisation, neural libraries, lossless recoding and state discretisation; those generic ideas are not claimed as novel here.

## Evidence and limitations

The new work includes 24 visual resident models, 36 visual fresh-interpreter assessments, 51 meta-learning/recoding fresh-interpreter assessments, and an independent NLI training seed plus frozen causal diagnostics. Nested interpreter seeds are not independent generator replications.

The root audits reconstruct saved predictions against declared manifests; they do not independently rerun training. The meta audit covers all 45 primary/random-recoding cells and 1,215 partition metrics. The learned-recoding audit adds six learned cells and checks all 486 comparative partition metrics, paired initialisation/order and exact empirical information preservation. Visual audits cover all resident channels, all 36 fresh interpreters, the six paired noise interventions and their held-context edits. The matched-input NLI composition comparison is distinguished from earlier probe banks.

Important limits are retained in the deck and run ledgers:

- These are exploratory development studies. New visual renders change nuisance seeds, not the structural task family; earlier OOD combinations have already informed development.
- An ancillary visual diagnostic transiently encoded 448 withheld goal images and 448 withheld candidate images before its partition guard was repaired. No such rows entered training, fitting, selection or task metrics. Corrected diagnostics reproduce the results. Do not describe that original partition as untouched.
- Two collapsed, chance-level visual consumers exceed an ideal deterministic-input collision ceiling by one/two correct rows because near-tied GPU argmaxes varied with batch shape. Fixed-group CPU replay restores the bound. Original scores and signed residuals remain unchanged.
- The original NLI checkpoint was selected at 63k; the independent seed was assessed at a prespecified 63k. Two seeds support state-abstraction failure, not the prevalence of one particular internal protocol.
- Macro composition uses evaluator-known operations. Unlabelled boundary discovery has a separate fixed criterion, failures and coverage; neither establishes universal contextual equivalence or minimum vocabulary. A known-family support solver solves the current list benchmark exactly.
- Shared visual execution is commutative by construction. Ordered-message capacity, parameter counts and compute are separate controls. There is no zero-noise whole-message control and no fresh-consumer extension of the zero-noise intervention.
- The exact-information meta intervention is a finite 256-entry permutation learned through a 65,536-parameter assignment table. It is neither a scalable grammar learner nor a vocabulary compressor. Its hard forward is exact; its straight-through gradient is a surrogate.
- The optional full NLI half-noise run was not launched. Its standalone preflight measured 18.535 updates/s; the fixed 5% runtime margin plus 300-second overhead projected 11:40:38 UTC, beyond the predeclared 11:30 completion gate. All three preflights are retained without usable trained weights.

The latest root focused guard selection passed 21 tests. This is not a claim to rerun the full repository suite. All newly launched training and assessment workers have exited.

## Rebuild

The PDF/PPTX and committed figure assets are standalone. Regenerating scientific figures and audits requires the retained cluster `runs/` evidence. Python needs NumPy, Matplotlib, Pillow, PyMuPDF, reportlab and python-pptx; the development host keeps presentation-only packages in `/tmp/progress-presentation-deps`.

From the repository root:

```sh
PYTHONPATH=src python docs/progress/make_figures.py
python docs/progress/sync_results.py
PYTHONPATH=src python docs/progress/make_new_figures.py
PYTHONPATH=src python docs/progress/make_visual_figures.py
python docs/progress/audit_evidence.py
python docs/progress/audit_visual_evidence.py
python docs/progress/audit_meta_evidence.py
python docs/progress/audit_semantic_replication.py
python docs/progress/audit_visual_acquisition.py
python docs/progress/audit_learned_recoding.py
python docs/progress/audit_visual_noise_training.py
PYTHONPATH=src python docs/progress/make_meta_figures.py
PYTHONPATH=src python docs/progress/make_replication_figures.py
PYTHONPATH=src python docs/progress/make_visual_acquisition_figures.py
PYTHONPATH=src python docs/progress/make_learned_recoding_figures.py
PYTHONPATH=src python docs/progress/make_visual_noise_figures.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/build.py
PYTHONPATH=/tmp/progress-presentation-deps:src python docs/progress/verify_release.py
```

Scientific plots use `language_regularisation.analysis.figures.save_figure`. These commands do not launch model training or evaluation; audits read already-saved arrays. The optional `--partial` mode in the primary meta audit is only for interim diagnosis; the final deck uses complete audits.

`release-verification.json` binds the final PDF/PPTX, all 82 slide titles, 51 declared speaker-note pages, seven complete audit ledgers and 59 scientific CSVs with paired PDFs. Local `.gitattributes` marks presentation artefacts as binary for meaningful diffs.

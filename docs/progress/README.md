# Research progress presentation

This is the editable, reproducible class presentation for the three investigations authorised on 3 December 2026. The current deck is an interim version; completed new evidence will replace the study protocols before the five-hour deadline (12:04:26 UTC).

- `presentation.pdf`: portable vector PDF, with embedded EB Garamond.
- `presentation.pptx`: editable text, equations/figures as high-resolution assets; uses Garamond to match the reference deck.
- `previews/contact-sheet.png`: visual layout audit.
- `slide-manifest.json`: slide titles, notes and sources.
- `slides.py` and `storyline.json`: canonical slide cells and explicit main-talk/appendix order. The builder rejects missing or duplicated slides.
- `references.json`: primary literature and the limits it places on novelty claims.
- `evidence-sources.json`: hashes of the historical JSON artifacts used to generate figures.
- `assets/figures/`: each scientific figure has a plain PDF, titled PDF and data CSV; PNG previews are additional.

The source reference `../NLI/` is user-owned and has not been changed. EB Garamond is bundled under its OFL licence in `assets/fonts/`; Microsoft Garamond is not redistributed. The PDF is authoritative when Garamond is unavailable to the presentation application.

Rebuild from the repository root using Python with NumPy, Matplotlib, Pillow, PyMuPDF, reportlab and python-pptx installed:

```sh
PYTHONPATH=src python docs/progress/make_figures.py
PYTHONPATH=src python docs/progress/sync_results.py
PYTHONPATH=src python docs/progress/make_new_figures.py
PYTHONPATH=src python docs/progress/make_visual_figures.py
PYTHONPATH=src python docs/progress/audit_evidence.py
PYTHONPATH=src python docs/progress/audit_visual_evidence.py
PYTHONPATH=src python docs/progress/build.py
```

The development host keeps presentation-only dependencies outside the repository environment, in `/tmp/progress-presentation-deps`; add that directory to `PYTHONPATH` there. Figures use `language_regularisation.analysis.figures.save_figure`. No model training or evaluation is run by these build commands.

Reported seed scopes are part of the claims. Decoder-seed variation is not independent generator-training uncertainty. No slide should imply discovered branching, loops or universally reusable symbols from task accuracy alone.

`audit_meta_evidence.py` independently reconstructs the 45 new acquisition/recoding cells from saved arrays and manifest targets. It requires every cell by default; `--partial` is explicitly an interim audit and records missing cells. It does not launch training.

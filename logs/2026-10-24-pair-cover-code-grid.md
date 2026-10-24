# 24 October 2026 — show the new class/code grid


## 24 October 2026 — local grid for the new pair-cover models

The user requested the actual grid instead of further diagnosis. `scripts/pair_cover_code_grid.py` builds a separate self-contained HTML from the existing verified validation-code audits for all three completed pair-cover seeds. It verifies dataset/checkpoint/audit hashes and exact validation row/goal identities, includes all64 class cells per seed (56 actual validation thumbnails plus eight explicitly unevaluated held-out classes), and displays every observed code. Fractions count distinct goal views out of8; tooltips retain record-weighted counts. Each thumbnail comes from a view producing that class's modal code for that seed. The best-ID seed1 is initially shown, and buttons switch to seeds0/2. Clicking a code highlights all classes sharing it. Symbol colours label arbitrary0–3 values, not object attributes.

Output: `runs/object-selection-20261024-pair-cover-code-grid-v1/grid.html` (382798bytes), with local `preview.png` and verification.json. Static parsing checks192 total cells,168 embedded images,24 held-out cells and exact equality of all code chips to audit supports. A local Chromium check exercised all three seed switches, shared-code highlighting and reset; all passed. The screenshot was visually inspected and shows the full grid. Initial browser lookup used a nonexistent executable path; the installed chrome-headless-shell path was then found and used successfully. Ruff/whitespace checks passed; no scientific training source changed, and244 integrated tests had passed before the completed training.

No new model inference, final-test image use, training or upload occurred. The user's keep-local preference remains binding. The old17-code HTML and both historical datasets remain unchanged. Only local HTML and its local preview are displayed; no external Page or Site is used.

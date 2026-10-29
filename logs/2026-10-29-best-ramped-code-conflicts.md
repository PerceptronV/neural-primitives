# 29 October 2026 — code conflicts in the winning ramped run

User request: take the best run and identify its code conflicts. Inspect the fixed 24,000-update 16×8 seed-2 ramped endpoint, checkpoint SHA256 `d8744f571fbf36dc1d192bcc40de2bb77a4100634adbe844c0744c35668d58f0`. Motivation: distinguish missing information in the encoder from decoder selection errors. No directional result was assumed. This is analysis of an OOD-selected development winner, not a new independent test.

The 512 distinct goal images (64 categories, eight views each) use 57 codes; nine codes are shared by multiple categories. The 56 ID categories each use one code but only 55 distinct codes. Across all64, 61 categories have one code and three vary across views. The table lists exact full-message collisions, not merely matching individual symbols; each count is out of eight observed goal views.

| Shared message | Categories and observed view counts |
| --- | --- |
| `5 0 5 1 1 6 5 4 3 4 3 5 5 7 5 2` | red 35 mm sphere (ID, 8/8); yellow 55 mm octahedron (OOD, 1/8) |
| `5 6 5 1 1 6 4 4 1 4 5 5 5 7 5 2` | red 55 mm cube (ID, 8/8); yellow 65 mm octahedron (OOD, 8/8) |
| `5 0 5 1 1 6 5 4 1 4 5 5 5 7 5 2` | red 55 mm octahedron (ID, 8/8); yellow 55 mm cube (OOD, 8/8) |
| `3 6 5 1 1 7 4 4 1 4 5 5 5 7 5 2` | red 65 mm octahedron (ID, 8/8); yellow 65 mm cube (OOD, 6/8) |
| `6 7 5 1 5 5 7 5 6 7 0 1 7 3 7 1` | blue 65 mm cube (ID, 8/8); blue 65 mm octahedron (ID, 8/8) |
| `3 6 5 1 1 7 4 4 1 4 5 6 5 7 5 2` | yellow 55 mm sphere (ID, 8/8); yellow 65 mm cube (OOD, 2/8) |
| `6 3 6 4 5 5 7 5 6 7 6 1 4 3 7 1` | green 35 mm sphere (ID, 8/8); green 55 mm octahedron (OOD, 6/8) |
| `6 3 6 4 5 5 7 5 6 7 0 1 7 3 7 1` | green 45 mm sphere (ID, 8/8); green 65 mm cube (OOD, 8/8); green 65 mm octahedron (OOD, 8/8) |
| `6 3 6 4 5 5 7 5 6 7 6 1 7 3 7 1` | green 55 mm cube (OOD, 8/8); green 55 mm octahedron (OOD, 2/8) |

All eight ID errors select blue 65 mm cube for blue 65 mm octahedron. These categories have identical codes in all observed ID goal views, and their identical ordered candidate-board/code group imposes exactly eight unavoidable errors. The model attains that finite ID ceiling of 99.8626%.

OOD has 55 errors. Eleven groups with identical ordered candidate image IDs and identical goal codes but different correct target indices impose at least 46 errors, giving an empirical frozen-channel ceiling of 978/1,024 (95.5078%). Saved predictions are constant within every identical-input group and achieve the majority optimum in all ambiguous groups: 46 errors there and nine elsewhere. This bound concerns the observed finite boards, not all possible scenes. A decoder-only change cannot remove those 46 errors under the same inputs; changing the encoder is necessary. Cross-category code sharing alone does not imply a failure on every board, since candidate context can disambiguate categories that never compete on the same board.

All55 OOD errors have at least one distractor sharing the goal code, among125 such boards total (12.2070%). Correct candidate code differs from goal code on176 boards (17.1875%), including15 errors. These are distinct diagnostics: the decoder uses candidate images, not their re-encoded categorical codes, so candidate-code collisions alone are not an information-theoretic proof of unavoidable errors.

| OOD goal | Wrong selection | Errors |
| --- | --- | --- |
| green 65 mm cube | green 65 mm octahedron | 24 |
| green 55 mm octahedron | green 55 mm cube | 14 |
| green 65 mm octahedron | green 65 mm cube | 8 |
| green 55 mm octahedron | green 35 mm sphere | 6 |
| yellow 65 mm cube | yellow 55 mm sphere | 2 |
| yellow 55 mm octahedron | red 35 mm sphere | 1 |

Reproducible local evidence: `runs/object-selection-20261029-best-ramped-code-conflicts/{analyse.py,summary.json,index.html}`. Analysis SHA256 `025fc13b4a3bc2fc27853804493076eacdd7752f908672de10d7711fb3f475dc`; manifest SHA256 `ce788eb0f1eaa1a942e6810598379111049291d6c4ac3f8adcfbf851133df500`. Checks align every saved record ID/target/prediction, independently reconstruct goal and candidate code mappings, verify duplicate-input predictions, and reproduce existing empirical ceilings exactly. No weights updated, new inference, test-ID evaluation or uploads. Original atlas and old runs are preserved. The local HTML displays coloured full codes and the entire collision/error table.

Untried follow-up: train a controlled representation-separation variant targeting hard-code distinguishability while checking ID/OOD across seeds; softer candidate ranking has not guaranteed distinct hard codes. This inspection does not establish which training change will repair collisions. No new training is launched.

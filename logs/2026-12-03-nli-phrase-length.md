# Seed 0 phrasebooks fitted for shorter programs

Slide 19 of the research talk reports this experiment. We tested whether the frozen seed-0 generator emits recurring symbol sequences that can be replaced with a single dictionary entry. We expected the repeated skip symbol to explain part of any gain. The fit sees only emitted symbol IDs from 10,000 training-calibration specifications (sample seed 20261201, seed-0 63k checkpoint).

For each run, the dictionary includes every training singleton as a literal fallback. The budget counts additional multi-symbol phrases. Every contiguous substring of a training program is eligible. We enumerate every segmentation of each distinct program and select one per program using a shared binary variable for each macro. The primary MILP objective minimises the number of encoded entries summed over training specifications, retaining their empirical frequencies. Ties prefer smaller total expanded macro length. Dictionary storage and per-symbol bit lengths are outside this token-count objective. The held-out partitions had no influence on the fits.

The main condition retains the original four slots, including skips. The diagnostic removes skip 0 before fitting and evaluation, so an all-skip sequence costs zero entries. Only the main condition reconstructs skip locations. The two conditions have 16 and 15 literal entries respectively. We use budgets of 0, 1, 4, 8 and 16 extra phrases and additionally allow one entry per distinct multi-symbol training program to expose the whole-program memorisation limit.

| Input | Extra phrase budget | Training | Validation | Familiar test | Composition test |
|---|---:|---:|---:|---:|---:|
| four_slots | 0 | 4.0000 | 4.0000 | 4.0000 | 4.0000 |
| four_slots | 1 | 3.0889 | 3.0790 | 3.0865 | 2.9765 |
| four_slots | 4 | 2.3487 | 2.3442 | 2.3484 | 2.1606 |
| four_slots | 8 | 1.9551 | 1.9490 | 1.9653 | 2.4300 |
| four_slots | 16 | 1.3099 | 1.2964 | 1.3065 | 1.3148 |
| four_slots | 29 | 1.0000 | 1.0000 | 1.0000 | 1.0045 |
| skips_removed | 0 | 1.2611 | 1.2648 | 1.2558 | 1.0059 |
| skips_removed | 1 | 1.2169 | 1.2182 | 1.2148 | 1.0008 |
| skips_removed | 4 | 1.0847 | 1.0830 | 1.0835 | 0.9725 |
| skips_removed | 8 | 0.9163 | 0.9062 | 0.9140 | 0.9325 |
| skips_removed | 11 | 0.9147 | 0.9054 | 0.9134 | 0.9324 |
| skips_removed | 16 | 0.9147 | 0.9054 | 0.9134 | 0.9324 |

All 12 solves terminated optimally with zero reported MIP gap. Reloading every dictionary and independently enumerating all cut masks reproduced all 48 split/budget length histograms. Exhaustively trying every individual candidate reproduced both one-extra-phrase optima. Each code was covered and decoded exactly in its own representation across all 35,000 specifications per fit. Neural prediction accuracy was not re-evaluated.

The four-extra-phrase four-slot fit selected [0,0], [0,0,0], [56,0] and [433,0,0]. The four-extra-phrase skip-removed fit selected [84,56], [433,84], [433,475] and [475,56]. At eight extra phrases the skip-removed fit also selected [433,56], used 439 times in the training encodings. Its behavioural interpretation as rotate-left-two comes from a separate interpreter probe. Corpus frequency alone does not establish semantics. Held-out length is not necessarily monotone in budget: the four-slot test composition mean rises from 2.1606 at budget four to 2.4300 at budget eight. The training objective favours phrases prevalent in its own corpus.

The solver uses SciPy/HiGHS and the existing PhraseDictionary shortest-parse encoder. Reproduction from repository root uses a new destination:

    PYTHONPATH=. python scripts/nli_minimum_encoded_length.py runs/nli-minimum-phrase-vocabulary-20261202-v1 NEW_OUTPUT_DIRECTORY

The saved run is runs/nli-minimum-encoded-length-seed0-20261203-v1. Its summary binds the source script, checkpoint and original corpus archives by checksum and records every fitted dictionary, per-split length distribution and entry usage.

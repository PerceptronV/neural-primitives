# Single-symbol higher-order operator probe

Probe the frozen 24,000-update multiview neural-only checkpoint for reusable
operator symbols. For the same predicate, native MLMP map marks each element
as 0 or 1, filter returns matching elements, and a fold counts matches into
a singleton list. The mark and count bodies use native conditional expressions.
This is a controlled panel with 11 demonstrations per program. Inputs range
from 3 to 12 elements drawn from 0–15. Retain distinct lists with mixed
matches and three distinguishable reference outputs. These are deliberately
diagnostic tasks, separate from the original accuracy benchmark.

For each ordered pair of operators, choose a single slot and fixed replacement
word on even and less-than-four predicates (three contexts each). Evaluate
on less-than-nine and equal-to-three predicates (four contexts each, 64 new
queries per context). The replacement word comes from a calibration target
program. It has no access to the evaluation target code. Direct exact counts
out of 512 are 5 for mark, 42 for filter and 181 for count. Applying the
best calibrated filter-to-count edit increases count exact from 47 to 156.
Of those 156, 154 are singleton-one answers. The edit produces the correct
answer on just 2 of 304 lists containing multiple matches. Always emitting
[1] would get 208/512. The reverse edit increases filter exact from 2 to 24.
The four directions involving mark convert zero originally source-correct
outputs into target-correct outputs. Evidence supports a narrow change in
output behaviour; a reusable single-symbol map, filter or fold has not
been demonstrated. Distributed encodings remain possible. Seeds, scripts,
per-direction counts and predicate/count strata are retained under
runs/matched-nli-operator-probe-20261129/. No model weights were updated.

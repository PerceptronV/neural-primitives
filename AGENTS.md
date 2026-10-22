# AGENTS.md: language_regularisation

## Orientation

This is an experiment testing whether optimising a learned interface improves acquisition by independently initialised consumers. Status: implementation in progress; no scientific results. Read SPEC.md, PLAN.md, RESULTS.md and recent logs before working. SPEC preserves the complete 22 October proposal and a pre-implementation addendum; change choices in PLAN and append dated amendments before confirmatory data.

## Research chronology (binding)

Maintain version-controlled `logs/` entries for ideas, changes, failures, outcomes and next steps, including untried ideas and incomplete work. Record motivation, expectation, observed effect and code/config references. Append corrections rather than rewriting history. Commit logs with changes. Run data belongs on the cluster, with local ignored diagnostic runs only.

## Code map

- common: producer/consumer interfaces, seeds and provenance.
- data: symbolic and manipulation datasets, exact semantics and split audits.
- models: independent producers/consumers, NLI, NEO and goal-conditioned ACT.
- training: domain adapters, fresh acquisition, joint/reset and differentiable meta-training.
- experiments: command entry points and configuration.
- evaluation: exact task execution, support-only search and physical rollouts.
- analysis: curves, interventions and figures.

## Invariants and guards

SPEC I1–I12 are binding. Guard tests live under tests/guards; domain tests under tests/data and tests/models; deliberate malformed examples must be rejected. The shared API is docs/interfaces.md. Until guards are implemented and executed, G0 remains pending.

## Running things

Use `uv sync --extra dev --extra sim` to install and `uv run pytest` to verify. CLI entry is `language-regularisation`; README will record tested commands. Full experiments are governed by G0/G1, not smoke success.

## Gotchas

The NLI implementation is paper-based unless official source is verified. NEO reference includes its executor/codebook/decoder and must freeze completely. Primary ACT has no CVAE or temporal ensemble; scene and exemplar CNNs share architecture only. Simulation must use MuJoCo, not the older PyBullet environment. Never supply evaluator labels/source programs to models.

Use British English, LaTeX maths in documentation, full-path vault links where relevant. Record seeds and uncertainty; never drop censored or failed runs. Route figures through analysis.figures.save_figure with two PDFs and data CSV.

## Keeping this file true (binding; do not delete this section)

**This file must describe the repository as it actually is.** It is a contract,
not a description written once. Treat it as 100% source of truth: if AGENTS.md
and the repository disagree, the file is wrong and fixing it is the immediate
task, not a chore for later.

**Update it in the same commit as the change it describes**, never as a
follow-up. A separate "update the docs" commit is a commit that does not happen.

**Update it whenever any of these change**, and add anything else you judge a
future agent would need:

- a module is added, removed, or changes responsibility;
- an invariant is added, or a guard test is added, moved, or weakened;
- a command changes, or the environment gains a requirement;
- you discover a gotcha, a load-bearing constant, or a quirk that cost you time;
- the line's status changes, or a phase gate passes or fails;
- a decision is taken that a future session might otherwise reverse by accident.

**Add what you judge important, not only what is listed above.** The list is a
floor. If you learned something while working here that you would have wanted to
know at the start, it belongs in this file, in your own words, now.

**This instruction is recursive and survives edits.** Whatever else changes,
this section stays, and it applies to itself: if the way this repository should
be worked on changes, update these rules too. An AGENTS.md that has drifted is
worse than none, because it is trusted.

`CLAUDE.md` is a symlink to this file, so both names reach the same contract.
Edit `AGENTS.md`; never replace the symlink with a second copy, because two
copies drift and neither is then the source of truth.


## Changelog

- 2026-10-22: created before model implementation; three domain modules delegated with shared API.

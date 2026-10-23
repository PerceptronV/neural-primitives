# 22 October 2026: repository and directory rename

Vincent requested `language-regularisation` for the GitHub repository and vault directory, while retaining `language_regularisation` as the Python package. The private repository is now `PerceptronV/language-regularisation`, mounted at `& Experiments/language-regularisation`. The submodule registration, remote URL, current documentation and wiki links follow the new name. Historical diagnostic artefact paths and earlier log titles retain their original spelling.

This is a naming change: the source proposal, model code, configurations and registered scientific protocol are unchanged. The editable Python installation must be refreshed after moving the directory because generated entry points and the editable import path contain absolute paths. Verification after the move is recorded below.

Verification: rebuilt the editable environment at the new path; the CLI help and package import resolve correctly. The complete test suite passes **151 tests in 24.63 seconds**, including the source-proposal hash guard. Both `CLAUDE.md` symlinks remain intact. No model source or configuration changed.

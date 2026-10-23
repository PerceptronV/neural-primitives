"""Figure output: vector PDFs, tight bounding boxes, titled and untitled.

*Copy this into the new repository's package as ``figures.py`` and route every
figure through* :func:`save_figure`. *Kept in step with the whirr template at*
``& Whirr/skills/creating-experiments/template/whirr_experiment_name/figures.py``
*-- if you change one, change both.*

Every figure is written twice, and the reason is that a figure has two audiences
with opposite needs.

* ``<name>.pdf`` carries **no title**. This is the one a paper includes, where the
  LaTeX caption is the title and a baked-in one duplicates it, sets its own font,
  and cannot be edited during revisions.
* ``<name>.titled.pdf`` carries the title. This is the one you paste into a slide,
  a message, or the lab log, where the figure has to stand on its own.

Producing both costs one extra ``savefig`` and removes the usual choice between a
figure you can share and a figure you can publish. The untitled version takes the
bare name because it is the one referenced from a manuscript, and manuscript paths
should be the short ones.

Two things are not options:

* **PDF, always.** Vector survives arbitrary zoom and embeds without resampling.
  Raster is a decision you cannot undo later without re-running the analysis that
  produced the figure. Where a mark genuinely needs rasterising -- a scatter with
  enough points that the PDF becomes unwieldy -- do it *inside* the figure with
  ``artist.set_rasterized(True)`` at 300 dpi or better, so axes, ticks and text
  stay vector and the labels stay searchable.
* **``bbox_inches="tight"``, always.** Matplotlib's default canvas leaves a margin
  that every downstream user then crops by hand, differently, and inconsistently
  across the figures of one paper.

Plotting functions should not set a figure-level title themselves; they pass
``title=`` here, so that the titled and untitled variants stay in step.
"""

from __future__ import annotations

from pathlib import Path


def use_headless():
    """Import pyplot with a non-interactive backend and the house parameters.

    Deferred and called at use time so that the package stays importable on a
    compute node with no display and no matplotlib.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,  # reached only by artists explicitly rasterised
            "pdf.fonttype": 42,  # embed TrueType, so text stays selectable and searchable
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
        }
    )
    return plt


def _set_suptitle(fig, text: str | None) -> None:
    # An empty suptitle renders no ink, so a tight bounding box trims it away.
    # Avoids reaching into fig._suptitle to remove one.
    fig.suptitle(text or "")


def save_figure(
    fig, path: str | Path, *, title: str | None = None, data=None, close: bool = False
) -> Path:
    """Write the untitled PDF, the titled PDF, and the numbers behind them.

    Parameters
    ----------
    fig
        A matplotlib figure. Any suffix on ``path`` is replaced by ``.pdf``: the
        format is a repository convention, not a per-figure choice.
    title
        Figure-level title for the ``.titled.pdf`` variant. When omitted only the
        untitled PDF is written.
    data
        Optional dataframe of exactly the numbers plotted, written alongside as
        CSV. Run data lives on the cluster, so a reader cannot check a figure
        against its source; the CSV is the cheapest thing that makes it checkable.

    Returns the path of the untitled PDF.
    """
    if not title or data is None:
        raise ValueError("Every figure requires its title and plotted data")
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)

    _set_suptitle(fig, None)
    fig.savefig(path, bbox_inches="tight")

    if title:
        _set_suptitle(fig, title)
        fig.savefig(path.with_name(f"{path.stem}.titled.pdf"), bbox_inches="tight")
        _set_suptitle(fig, None)  # leave the figure as we found it

    if data is not None:
        if hasattr(data, "to_csv"):
            data.to_csv(path.with_suffix(".csv"), index=False)
        else:
            import csv

            rows = list(data)
            if not rows:
                raise ValueError("Plotted data must not be empty")
            with path.with_suffix(".csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    if close:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return path

"""Plot all five-change ablation conditions on the balanced familiar-task bank."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless


def export(report, out):
    use_headless()
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    if not report.get("complete"):
        raise ValueError("All 32 conditions and the author reference are required")
    n = report["per_seed_denominators"]["fresh"] * len(report["seeds"])
    reference = report["pooled"]["author"]["fresh"]
    row_settings = list(product((0, 1), repeat=3))
    column_settings = list(product((0, 1), repeat=2))
    row_names = [" + ".join(name for name, enabled in zip(
        ("Instruction before attention", "Pre-head norm", "Lab G encoder"), row) if enabled)
                 or "Original settings" for row in row_settings]
    column_names = [f"{'Shared' if c else 'Separate'} values\n{'Lab' if e else 'Original'} D init"
                    for c, e in column_settings]
    scores = np.zeros((8, 4))
    table = []
    for i, (a, b, d) in enumerate(row_settings):
        for j, (c, e) in enumerate(column_settings):
            key = f"{a}{b}{c}{d}{e}"
            count = report["pooled"][key]["fresh"]
            scores[i, j] = 100 * count / n
            table.append(dict(arm=key, instruction_before_attention=a, pre_head_norm=b,
                              shared_value_embeddings=c, lab_g_encoder=d, lab_d_init=e,
                              exact=count, total=n, percent=scores[i, j], author_exact=reference,
                              meets_author=int(count >= reference)))

    fig, ax = plt.subplots(figsize=(10.2, 5.7))
    fig.subplots_adjust(left=0.39, right=0.91, top=0.83, bottom=0.16)
    norm = Normalize(vmin=0, vmax=max(5, 5 * np.ceil(scores.max() / 5)))
    cmap = plt.get_cmap("Blues")
    mesh = ax.pcolormesh(scores, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.7)
    ax.grid(False)
    ax.set_ylim(8, 0)
    ax.set_xticks(np.arange(4) + .5, column_names, fontsize=9)
    ax.set_yticks(np.arange(8) + .5, row_names, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for rec in table:
        i = row_settings.index((rec["instruction_before_attention"], rec["pre_head_norm"], rec["lab_g_encoder"]))
        j = column_settings.index((rec["shared_value_embeddings"], rec["lab_d_init"]))
        val = rec["percent"]
        rgb = np.asarray(cmap(norm(val))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = float(linear @ np.array([.2126, .7152, .0722]))
        ax.text(j + .5, i + .5, f"{val:.2f}" + (" ★" if rec["meets_author"] else ""),
                ha="center", va="center", fontsize=10,
                fontweight="bold" if rec["meets_author"] else "normal",
                color="white" if luminance < .179 else "black")
    cax = fig.add_axes([.935, .195, .015, .59])
    fig.colorbar(mesh, cax=cax, label="Exact whole-list accuracy (%)")
    cax.grid(False)
    fig.text(.39, .085, f"★ At or above the author reference ({100 * reference / n:.2f}%).",
             fontsize=9, ha="left")
    fig.text(.39, .045, f"{len(report['seeds'])} seeds, each evaluated on "
             f"{report['per_seed_denominators']['fresh']:,} fresh familiar queries after 6,000 updates.",
             fontsize=9, ha="left")
    save_figure(fig, out, title="Which NLI architecture changes recover early accuracy?", data=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    export(json.loads((args.evaluation / "report.json").read_text()),
           args.evaluation / "five-change-accuracy.pdf")

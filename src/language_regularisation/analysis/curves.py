"""Plot observed replicates without confusing consumers with generator replication."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .figures import save_figure, use_headless


def plot_acquisition(path, output, metric="exact_accuracy"):
    result = json.loads(Path(path).read_text())
    rows = []
    values = defaultdict(list)
    for replicate in result["replicates"]:
        for point in replicate["curve"]:
            rows.append(
                {
                    "generator_seed": replicate["generator_seed"],
                    "learner_seed": replicate["learner_seed"],
                    "updates": point["updates"],
                    "distinct_examples": point["distinct_examples"],
                    metric: point[metric],
                }
            )
            values[point["updates"]].append(point[metric])
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = sorted(values)
    mean = np.array([np.mean(values[k]) for k in x])
    sd = np.array([np.std(values[k]) for k in x])
    ax.plot(x, mean, marker="o", label="Mean over replacement consumers")
    ax.fill_between(
        x, mean - sd, mean + sd, alpha=0.2, label="Consumer SD, conditional on this producer"
    )
    ax.set(xlabel="Consumer updates", ylabel=metric.replace("_", " "))
    ax.legend(fontsize=7)
    return save_figure(
        fig,
        output,
        title="Frozen-interface acquisition" + (" (diagnostic)" if result["diagnostic"] else ""),
        data=rows,
        close=True,
    )

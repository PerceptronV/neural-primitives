"""Recount held-out exact-list scores and replay direct inference from the saved models."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.interfaces import Program
from nli_pilot_models import PilotModel


def read(path):
    return json.loads(path.read_text())


def recount(record, targets, order):
    assert record["direct_n"] == record["search_n"] == len(targets) == len(record["tasks"])
    counts = Counter()
    for i, (task, target) in enumerate(zip(record["tasks"], targets, strict=True)):
        assert task["index"] == i
        losses = np.array(task["support_nll"])
        assert np.isfinite(losses).all()
        winner = int(losses.argmin())
        assert task["winner"] == order[winner]
        success = np.array_equal(task["selected_prediction"], target)
        assert success == task["query_exact"][winner]
        fit = task["exact_support_lists"][winner] == 4
        counts["search_correct"] += int(success)
        counts["direct_correct"] += task["query_exact"][0]
        counts["prior_correct"] += task["query_exact"][int(losses[:2].argmin())]
        counts["refined_only_correct"] += task["query_exact"][2]
        counts["support_fit_tasks"] += fit
        counts["query_correct_among_support_fits"] += int(fit and success)
    assert all(record[k] == v for k, v in counts.items())
    assert counts["direct_correct"] == record["matched_direct_correct"]
    return dict(n=len(targets), **counts)


@torch.no_grad()
def direct_replay(model, bank, depth):
    x, y = [torch.tensor(bank[f"d{depth}_{key}"], dtype=torch.long) for key in ("x", "y")]
    scores = model.logits(model.encode(x[:, :4], y[:, :4]))
    program = scores.softmax(-1)
    codes = program.argmax(-1)
    prediction = model.interpret(x[:, 4], program, None).argmax(-1)
    correct = prediction == y[:, 4]
    # Our historical local evaluator divides both G and D logits by their
    # runtime temperatures. Check that readout separately at the cold endpoint.
    local_cold_matches = None
    if model.arm == "local":
        config = model.consumer.config
        try:
            model.consumer.config = replace(config, temperature=0.1)
            cold = (scores / 0.1).softmax(-1)
            mask = torch.ones(cold.shape[:2], dtype=torch.bool)
            native = model.consumer(x[:, 4] + 1, Program(cold, mask, "relaxed")).argmax(-1)
            local_cold_matches = int((native == y[:, 4] + 1).all(-1).sum())
        finally:
            model.consumer.config = config
    return dict(
        local_native_endpoint_exact=local_cold_matches,
        n=len(codes),
        distinct_argmax_codes=len(torch.unique(codes, dim=0)),
        all_skip_codes=int((codes == 0).all(-1).sum()),
        exact_query_lists=int(correct.all(-1).sum()),
        copied_query_inputs=int((prediction == x[:, 4]).all(-1).sum()),
        correct_query_positions=int(correct.sum()),
        query_positions=correct.numel(),
    )


def render(rows, dest):
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 3.7), layout="constrained")
    for ax, (metric, title) in zip(axes, [("direct_correct", "Direct inference"),
                                          ("search_correct", "Support-selected search")], strict=True):
        for arm, colour in [("lab", "#17648b"), ("local", "#b35e19")]:
            scores = np.array([[100 * r[metric] / r["n"] for r in rows if r["arm"] == arm and r["seed"] == seed]
                               for seed in (0, 1, 2)])
            for seed_scores in scores:
                ax.plot(range(1, 5), seed_scores, color=colour, lw=0.8, alpha=0.36)
            ax.plot(range(1, 5), scores.mean(axis=0), "-o", color=colour, label=arm.capitalize())
        ax.set(title=title, xlabel="Minimum operation depth", xticks=[1, 2, 3, 4], ylim=(-3, 103))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Exact query accuracy (%)")
    axes[1].legend()
    save_figure(fig, dest / "accuracy.pdf", title="Matched Comp-I pilot across three training seeds",
                data=rows, close=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--upstream", type=Path, default=Path("runs/nli-author-source-20261205"))
    args = parser.parse_args()
    dest = args.run / "report"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    rows, replay, timings = [], [], {}
    with np.load(args.run / "data.npz") as data:
        data_hash = hashlib.sha256((args.run / "data.npz").read_bytes()).hexdigest()
        for arm in ("lab", "local"):
            sub = args.run / "training" / arm
            settings = read(sub / "settings.json")
            assert settings["data_sha256"] == data_hash and settings["seeds"] == [0, 1, 2]
            assert read(sub / "progress.json")["phase"] == "complete"
            timings[arm] = []
            for seed in settings["seeds"]:
                j = read(sub / f"seed-{seed}.json")
                assert (j["arm"], j["seed"], j["updates"]) == (arm, seed, settings["updates"])
                assert j["unique_train_episodes"] == settings["train_size"]
                checkpoint = torch.load(sub / f"seed-{seed}.pt", map_location="cpu", weights_only=True)
                assert all(j[k] == checkpoint[k] for k in ("arm", "seed", "updates"))
                model = PilotModel(arm, args.upstream)
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                ev = j["evaluation"]
                assert ev["settings"]["seed"] == 52600 + seed
                assert all(ev["settings"][k] == v for k, v in settings["search"].items())
                timings[arm].append(dict(train_seconds=j["train_seconds"], eval_seconds=j["eval_seconds"]))
                for depth in range(1, 5):
                    counts = recount(ev["by_depth"][str(depth)], data[f"d{depth}_y"][:, 4],
                                     ev["settings"]["selection_order"])
                    rows.append(dict(arm=arm, seed=seed, depth=depth, **counts))
                    diag = direct_replay(model, data, depth)
                    replay.append(dict(arm=arm, seed=seed, depth=depth, **diag,
                                       gpu_exact_query_lists=counts["direct_correct"]))
    with (dest / "direct-replay.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(replay[0]))
        writer.writeheader()
        writer.writerows(replay)
    (dest / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    render(rows, dest)
    for depths in [(1,), (2,), (3,), (4,), (2, 3, 4)]:
        for arm in ("lab", "local"):
            subset = [r for r in rows if r["arm"] == arm and r["depth"] in depths]
            searched = [sum(r["search_correct"] for r in subset if r["seed"] == s) for s in range(3)]
            cols = ["n", "direct_correct", "prior_correct", "search_correct", "support_fit_tasks",
                    "query_correct_among_support_fits"]
            print(depths, arm, *[sum(r[k] for r in subset) for k in cols], "searched by seed", searched)


if __name__ == "__main__":
    main()

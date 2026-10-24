"""One matched seed per channel, concurrently on the two GPUs; final tests sealed."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.run_selection_exploration import audit_run


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = ROOT / "configs/object_selection/balanced_channel_comparison_v1.json"
    cfg = json.loads(config.read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if manifest["schema"] != "object-selection-pair-cover-balanced-v1":
        raise ValueError("This comparison requires the balanced corpus")
    if cfg["generator_seeds"] != [0] or cfg["conditions"] != ["learned", "continuous"]:
        raise ValueError("Expected the registered single-seed channel comparison")
    expected_ids = [r["id"] for r in manifest["splits"]["val_id"]]
    args.output.mkdir(parents=True, exist_ok=False)
    bound = sources()
    for relative in (
        "scripts/run_selection_balanced_channels.py",
        "scripts/run_selection_exploration.py",
        str(config.relative_to(ROOT)),
    ):
        bound[relative] = digest(ROOT / relative)
    complete_hash = digest(args.dataset / "complete.json")
    started = time.perf_counter()
    write_json(
        args.output / "request.json",
        {
            "pid": os.getpid(),
            "sources": bound,
            "dataset_complete_sha256": complete_hash,
            "seed": 0,
            "conditions": cfg["conditions"],
            "final_tests_evaluated": False,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "comparison": cfg["comparison"],
        },
    )
    for relative, expected in bound.items():
        dest = args.output / "sources" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
        if digest(dest) != expected:
            raise ValueError("Source changed while binding queue")
    active, rows = {}, []

    def verify():
        for relative, expected in bound.items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f"Bound source changed: {relative}")
        if digest(args.dataset / "complete.json") != complete_hash:
            raise ValueError("Bound dataset changed")

    def status(stage, **extra):
        write_json(
            args.output / "status.json",
            {
                "stage": stage,
                "pid": os.getpid(),
                "elapsed_seconds": time.perf_counter() - started,
                "active": [
                    {"condition": c, "pid": p.pid, "device": d} for c, (p, _, d) in active.items()
                ],
                "completed": [r["condition"] for r in rows],
                **extra,
            },
        )

    try:
        verify()
        for device, condition in enumerate(cfg["conditions"]):
            output = args.output / f"{condition}-seed0"
            log = (args.output / f"{condition}-seed0.stdout").open("x")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "experiments.object_selection.estimator_comparison",
                    "--dataset",
                    str(args.dataset),
                    "--output",
                    str(output),
                    "--config",
                    str(config),
                    "--estimator",
                    "softmax",
                    "--condition",
                    condition,
                    "--seed",
                    "0",
                    "--device",
                    f"cuda:{device}",
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            active[condition] = (proc, log, device)
        status("training")
        while active:
            time.sleep(2)
            for condition, (proc, log, _) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                if code != 0:
                    raise RuntimeError(f"{condition} exited {code}; partial run retained")
                verify()
                rows.append(
                    audit_run(args.output / f"{condition}-seed0", condition, 0, expected_ids, bound)
                )
                del active[condition]
            status("training" if active else "terminal_audit")
        assert len(rows) == 2
        assert rows[0]["initialisation"] == rows[1]["initialisation"]
        write_json(
            args.output / "summary.json",
            {
                "seed": 0,
                "runs": rows,
                "paired_initialisation_and_order": True,
                "final_tests_evaluated": False,
                "comparison": cfg["comparison"],
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        plt = use_headless()
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_rows = [
            {
                "condition": r["condition"],
                "seed": 0,
                "correct": r["correct"],
                "records": r["records"],
                "accuracy_percent": 100 * r["accuracy"],
            }
            for r in rows
        ]
        ax.bar([r["condition"] for r in rows], [100 * r["accuracy"] for r in rows])
        ax.set_ylim(0, 100)
        ax.set_ylabel("ID-validation accuracy (%)")
        fig.tight_layout()
        save_figure(
            fig,
            args.output / "channel-comparison.pdf",
            title="Balanced dataset, channel comparison, seed 0",
            data=plot_rows,
            close=True,
        )
        status("complete")
    except BaseException as exc:
        for proc, log, _ in active.values():
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            log.close()
        status("failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

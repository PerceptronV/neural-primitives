"""Authorised development control restart, followed by complete sharded ID evaluation.

No learned-interface training, Stage 2 or final-test evaluation is launched here.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml
from run_cube_stage1 import policy_score, read_json, write_json


def merge_shards(directories, expected_ids, checkpoint_sha256):
    records, reference = [], None
    count = len(directories)
    for index, directory in enumerate(directories):
        freeze = read_json(directory / "freeze.json")
        summary = read_json(directory / "summary.json")
        if freeze["checkpoint_sha256"] != checkpoint_sha256:
            raise ValueError("Evaluation used a different checkpoint")
        if freeze["shard_index"] != index or freeze["shard_count"] != count:
            raise ValueError("Wrong evaluation shard assignment")
        ids = expected_ids[index::count]
        rows = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
        if freeze["record_ids"] != ids or [r["record_id"] for r in rows] != ids:
            raise ValueError("Shard does not contain exactly its assigned goals")
        invariant = {k: v for k, v in freeze.items() if k not in {"shard_index", "record_ids"}}
        if reference is not None and invariant != reference:
            raise ValueError("Evaluation shard provenance differs")
        reference = invariant
        if summary["trials"] != len(rows) or summary["successes"] != sum(
            r["success"] for r in rows
        ):
            raise ValueError("Shard summary differs from retained trials")
        records.extend(rows)
    score = policy_score(records, expected_ids)
    by_id = {r["record_id"]: r for r in records}
    return [by_id[i] for i in expected_ids], {**score, **reference}


def recovery_configs(previous, sources, manifest_sha256):
    """Recover the original total budget; never treat latest weights as a warm start."""
    import torch

    previous = Path(previous).resolve()
    request = read_json(previous / "request.json")
    if request["sources"] != sources or request["scene_manifest_sha256"] != manifest_sha256:
        raise ValueError("Recovery source or scene binding differs")
    configs, records = {}, {}
    for condition in ("privileged_oracle", "direct_exemplar"):
        config = {k: v for k, v in request["configs"][condition].items() if k != "resume_from"}
        path = previous / condition / "training-state.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("kind") != "manipulation_training_state":
            raise ValueError("Recovery requires full training state")
        if state["binding"]["sources"] != sources or state["binding"]["config"] != config:
            raise ValueError("Recovery state configuration or source differs")
        if not 0 < state["update"] < config["training"]["updates"] or state["pending"] is None:
            raise ValueError("Recovery requires an incomplete update boundary")
        configs[condition] = {**config, "resume_from": str(path)}
        records[condition] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "update": state["update"],
            "elapsed_seconds": state["elapsed_seconds"],
        }
    return configs, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-workers", type=int, default=4)
    parser.add_argument("--resume-from", type=Path, help="Stopped compact run; use a new output")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    from language_regularisation.data.manipulation.manifests import load_manifest
    from language_regularisation.experiments.competence import source_hashes

    declaration = load_manifest(root / "stage1-scenes.json")
    expected_ids = [r["record_id"] for r in declaration["splits"]["val_id"]]
    if not 1 <= args.evaluation_workers <= len(expected_ids):
        raise ValueError("Invalid evaluation worker count")
    base = yaml.safe_load((repo / "configs/manipulation/compact_competence.yaml").read_text())
    sources = source_hashes()
    snapshot = output / "sources"
    shutil.copytree(
        repo / "src/language_regularisation", snapshot, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(Path(__file__), output / "runner.py")
    shutil.copy2(repo / "scripts/run_cube_stage1.py", output / "run_cube_stage1.py")
    configs = {}
    devices = {"privileged_oracle": "cuda:0", "direct_exemplar": "cuda:1"}
    recovery = None
    if args.resume_from is not None:
        configs, recovery = recovery_configs(args.resume_from, sources, declaration["sha256"])
    for condition, device in devices.items():
        config = configs.get(condition) or {
            **base,
            "condition": condition,
            "training": {**base["training"], "device": device},
        }
        configs[condition] = config
        (output / f"{condition}.yaml").write_text(yaml.safe_dump(config))
    write_json(
        output / "request.json",
        {
            "scope": "seed-0 development controls; fixed total budget; final checkpoint; full val_id afterwards",
            "configs": configs,
            "sources": sources,
            "scene_manifest_sha256": declaration["sha256"],
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "evaluation_workers_per_control": args.evaluation_workers,
            "recovery": recovery,
            "recovered_from": str(args.resume_from.resolve()) if args.resume_from else None,
            "physical_gate": 0.8,
            "failed_and_censored_predecessors": str(root / "stage1-continuation-cache-v1"),
        },
    )
    env = {
        **os.environ,
        "MUJOCO_GL": "egl",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LP_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1",
    }
    active = []

    def launch(command, log):
        if source_hashes() != sources:
            raise RuntimeError("Bound package sources changed; refusing next launch")
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        active.append(process)
        return process

    def wait_all(processes, phase):
        while any(p.poll() is None for p in processes.values()):
            write_json(
                output / "status.json",
                {
                    "status": phase,
                    "processes": {
                        name: {"pid": p.pid, "returncode": p.poll()}
                        for name, p in processes.items()
                    },
                },
            )
            time.sleep(10)
        codes = {name: p.returncode for name, p in processes.items()}
        if any(code != 0 for code in codes.values()):
            raise RuntimeError(f"{phase} failed: {codes}; partial records retained")

    try:
        jobs = {}
        for condition in configs:
            jobs[condition] = launch(
                [
                    sys.executable,
                    "-m",
                    "language_regularisation.experiments.cli",
                    "train-manipulation-competence",
                    "--config",
                    str(output / f"{condition}.yaml"),
                    "--train-data",
                    str(root / "stage1-train-parallel"),
                    "--validation-data",
                    str(root / "stage1-val-id-parallel"),
                    "--output",
                    str(output / condition),
                ],
                output / f"{condition}.log",
            )
        wait_all(jobs, "training")
        jobs = {}
        for condition, device in devices.items():
            for index in range(args.evaluation_workers):
                name = f"{condition}-id-{index}"
                jobs[name] = launch(
                    [
                        sys.executable,
                        "-m",
                        "language_regularisation.evaluation.manipulation",
                        "--threads",
                        "1",
                        "evaluate",
                        "--checkpoint",
                        str(output / condition / "checkpoint.pt"),
                        "--manifest",
                        str(root / "stage1-scenes.json"),
                        "--split",
                        "val_id",
                        "--device",
                        device,
                        "--shard-index",
                        str(index),
                        "--shard-count",
                        str(args.evaluation_workers),
                        "--output",
                        str(output / name),
                    ],
                    output / f"{name}.log",
                )
        wait_all(jobs, "physical_evaluation")
        gates = {}
        for condition in configs:
            checkpoint = output / condition / "checkpoint.pt"
            rows, gates[condition] = merge_shards(
                [output / f"{condition}-id-{i}" for i in range(args.evaluation_workers)],
                expected_ids,
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            folder = output / f"{condition}-id"
            folder.mkdir()
            (folder / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            write_json(folder / "summary.json", gates[condition])
        passed = all(gate["passed"] for gate in gates.values())
        write_json(output / "control-gates.json", {"passed": passed, "controls": gates})
        write_json(
            output / "status.json",
            {
                "status": "controls_passed" if passed else "stopped_bad_result",
                "stage": "task_controls",
                "next": "review results; learned-interface and Stage 2 not launched",
            },
        )
    except BaseException as exc:
        write_json(
            output / "failed.json",
            {
                "error": repr(exc),
                "partial_records_retained": True,
                "child_pids": [p.pid for p in active if p.poll() is None],
            },
        )
        raise


if __name__ == "__main__":
    main()

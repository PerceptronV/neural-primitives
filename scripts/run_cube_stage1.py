"""Explicit ID-development Stage 1 runner; never launches acquisition or final tests.

Run only for the authorised cube campaign. A new output namespace is mandatory.
Collector PID/start-time bindings prevent waiting forever on a dead/reused process.
"""

from __future__ import annotations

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


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        if stat[0] == "Z":
            return None
        return {"pid": pid, "start_ticks": stat[19], "command": command}
    except FileNotFoundError:
        return None


def expert_gate(records):
    cells = []
    for shape in range(4):
        for size in range(4):
            group = [r for r in records if r["category"][1:] == [size, shape]]
            if any(type(r["success"]) is not bool for r in group):
                raise ValueError("Expert outcomes must be boolean")
            successes = sum(r["success"] for r in group)
            cells.append(
                {
                    "shape": shape,
                    "size": size,
                    "trials": len(group),
                    "successes": successes,
                    "passed": bool(group) and 10 * successes >= 9 * len(group),
                }
            )
    return {
        "passed": all(c["passed"] for c in cells),
        "cells": cells,
        "threshold": 0.9,
        "failures_retained": len(records) - sum(r["success"] for r in records),
    }


def policy_score(records, expected_ids):
    ids = [r["record_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids) or not ids:
        raise ValueError("Policy gate requires every declared ID goal exactly once")
    if any(type(r["success"]) is not bool for r in records):
        raise ValueError("Policy outcomes must be boolean")
    successes = sum(r["success"] for r in records)
    return {
        "trials": len(records),
        "successes": successes,
        "success_rate": successes / len(records),
        "passed": 5 * successes >= 4 * len(records),
        "wrong_object_pickups": sum(r.get("wrong_object_pickup", False) for r in records),
        "grasp_failures_after_correct_selection": sum(
            r.get("grasp_failure_after_correct_selection", False) for r in records
        ),
    }


def student_gate(identity, removed, expected_ids):
    resident = policy_score(identity, expected_ids)
    no_code = policy_score(removed, expected_ids)
    difference = resident["successes"] - no_code["successes"]
    gap_passed = 10 * difference >= resident["trials"]
    return {
        "passed": resident["passed"] and gap_passed,
        "resident": resident,
        "no_code": no_code,
        "code_gap": difference / resident["trials"],
        "minimum_code_gap": 0.1,
        "minimum_success": 0.8,
        "interpretation": "ID feasibility only; not acquisition evidence",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-pid", type=int, required=True)
    parser.add_argument("--validation-pid", type=int, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    root = args.root.resolve()
    output = root / "stage1-seed0"
    declaration_path = root / "stage1-scenes.json"
    from language_regularisation.data.manipulation.manifests import load_manifest
    from language_regularisation.experiments.manipulation_data import verify_collection

    declaration = load_manifest(declaration_path)
    collections = {
        "train": root / "stage1-train-parallel",
        "val_id": root / "stage1-val-id-parallel",
    }
    pids = {"train": args.train_pid, "val_id": args.validation_pid}
    identities = {split: process_identity(pid) for split, pid in pids.items()}
    for split, path in collections.items():
        if not (path / "manifest.json").exists():
            identity = identities[split]
            if (
                not identity
                or " collect-parallel " not in identity["command"]
                or (str(path.relative_to(repo)) not in identity["command"])
            ):
                raise ValueError(f"Not the live collector for {split}: {identity}")
    base = yaml.safe_load((repo / "configs/manipulation/joint.yaml").read_text())
    configs = {}
    for name, device in [
        ("privileged_oracle", "cuda:0"),
        ("direct_exemplar", "cuda:1"),
        ("learned_exemplar", "cuda:0"),
    ]:
        configs[name] = {
            **base,
            "condition": name,
            "training": {**base["training"], "device": device},
        }
    plan = {
        "scope": "full-budget seed-0 ID-development Stage 1; no final tests or Stage 2",
        "manifest_sha256": declaration["sha256"],
        "collectors": identities,
        "collections": {k: str(v) for k, v in collections.items()},
        "configs": configs,
        "expert_threshold_per_shape_size_per_split": 0.9,
        "control_and_student_success_threshold": 0.8,
        "student_code_gap_threshold": 0.1,
        "torch_threads": 1,
        "render_threads": 4,
    }
    if args.validate_only:
        print(json.dumps(plan, indent=2))
        return
    output.mkdir(exist_ok=False)
    write_json(output / "request.json", plan)
    source_paths = sorted((repo / "src/language_regularisation").rglob("*.py"))
    source_paths += [Path(__file__).resolve(), repo / "configs/manipulation/joint.yaml"]
    hashes = {}
    for path in source_paths:
        relative = path.relative_to(repo)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        target = output / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(output / "source_hashes.json", hashes)
    for name, config in configs.items():
        (output / f"{name}.yaml").write_text(yaml.safe_dump(config))
    intervention = {
        "mode": "resident",
        "split": "val_id",
        "execution_steps": 5,
        "conditions": [{"kind": "identity"}, {"kind": "no_code"}],
        "training": configs["learned_exemplar"]["training"],
    }
    (output / "interventions.yaml").write_text(yaml.safe_dump(intervention))
    active = []

    def status(state, **details):
        row = {"status": state, "time_unix": time.time(), **details}
        write_json(output / "status.json", row)
        with (output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def launch(name, command):
        for relative, expected in hashes.items():
            if hashlib.sha256((repo / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source changed since queueing: {relative}")
        env = {
            **os.environ,
            "MUJOCO_GL": "egl",
            "LP_NUM_THREADS": "4",
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        with (output / f"{name}.log").open("x") as stream:
            process = subprocess.Popen(
                command, cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        active.append(process)
        status("running", job=name, pid=process.pid, command=list(map(str, command)))
        return process

    def wait_all(jobs):
        codes = {name: process.wait() for name, process in jobs.items()}
        if any(code != 0 for code in codes.values()):
            raise RuntimeError(f"Stage job failed; no later job launched: {codes}")

    cli = [sys.executable, "-m", "language_regularisation.experiments.cli", "--threads", "1"]
    data = [
        "--train-data",
        str(collections["train"]),
        "--validation-data",
        str(collections["val_id"]),
    ]

    def train(name):
        return launch(
            f"train-{name}",
            cli
            + [
                "train-manipulation",
                "--config",
                str(output / f"{name}.yaml"),
                *data,
                "--output",
                str(output / name),
            ],
        )

    try:
        status("waiting_for_complete_collections", collectors=identities)
        while True:
            pending = [s for s, p in collections.items() if not (p / "manifest.json").exists()]
            if not pending:
                break
            for split in pending:
                if process_identity(pids[split]) != identities[split]:
                    raise RuntimeError(f"Collector {split} exited without a completed manifest")
            time.sleep(30)
        # A collector may publish its manifest just before its own final checksum audit.
        # Our independent complete verification is mandatory regardless of PID state.
        status("verifying_complete_collections")
        gates = {}
        for split, directory in collections.items():
            manifest = verify_collection(directory, split)
            if manifest["scene_manifest_sha256"] != declaration["sha256"]:
                raise ValueError("Collection scene binding changed")
            records = [
                json.loads(line) for line in (directory / "attempts.jsonl").read_text().splitlines()
            ]
            gates[split] = expert_gate(records)
        write_json(output / "expert-gates.json", gates)
        if not all(gate["passed"] for gate in gates.values()):
            status("stopped_bad_result", gate="physical_expert", results=gates)
            return
        controls = ("privileged_oracle", "direct_exemplar")
        status("training_controls")
        wait_all({name: train(name) for name in controls})
        evaluation_jobs = {}
        for name in controls:
            checkpoint = output / name / "checkpoint.pt"
            if read_json(output / name / "complete.json")["status"] != "complete":
                raise ValueError(f"Training incomplete: {name}")
            evaluation_jobs[name] = launch(
                f"evaluate-{name}",
                [
                    sys.executable,
                    "-m",
                    "language_regularisation.evaluation.manipulation",
                    "--threads",
                    "1",
                    "evaluate",
                    "--checkpoint",
                    str(checkpoint),
                    "--manifest",
                    str(declaration_path),
                    "--split",
                    "val_id",
                    "--device",
                    configs[name]["training"]["device"],
                    "--output",
                    str(output / f"{name}-id"),
                ],
            )
        wait_all(evaluation_jobs)
        ids = [row["record_id"] for row in declaration["splits"]["val_id"]]
        control_gates = {}
        for name in controls:
            trials = [
                json.loads(line)
                for line in (output / f"{name}-id/trials.jsonl").read_text().splitlines()
            ]
            control_gates[name] = policy_score(trials, ids)
        write_json(output / "control-gates.json", control_gates)
        if not all(g["passed"] for g in control_gates.values()):
            status("stopped_bad_result", gate="task_controls", results=control_gates)
            return
        wait_all({"learned_exemplar": train("learned_exemplar")})
        if read_json(output / "learned_exemplar/complete.json")["status"] != "complete":
            raise ValueError("Learned training incomplete")
        job = launch(
            "learned-id-interventions",
            cli
            + [
                "intervene-manipulation",
                "--config",
                str(output / "interventions.yaml"),
                "--checkpoint",
                str(output / "learned_exemplar/checkpoint.pt"),
                *data,
                "--manifest",
                str(declaration_path),
                "--output",
                str(output / "learned-id"),
            ],
        )
        wait_all({"learned-id-interventions": job})
        result = read_json(output / "learned-id/interventions.json")
        for name in ("identity", "no_code"):
            if result["conditions"][name]["status"] != "complete":
                raise ValueError(f"Incomplete resident condition: {name}")
        gate = student_gate(
            result["conditions"]["identity"]["trials"],
            result["conditions"]["no_code"]["trials"],
            ids,
        )
        write_json(output / "student-gate.json", gate)
        status(
            "stage1_development_passed" if gate["passed"] else "stopped_bad_result",
            gate="learned_student",
            results=gate,
            next="Report before Stage 2; no acquisition launched",
        )
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        for process in active:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()

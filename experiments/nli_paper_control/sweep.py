"""Immutable, preflight-gated NLI queues with at most one worker per GPU."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from language_regularisation.common.provenance import write_json
from language_regularisation.experiments.io import new_run

from . import run
from .data import checksum


def read(path):
    return json.loads(Path(path).read_text())


def validate_configs(configs):
    shapes = [(c["model"]["program_length"], c["model"]["alphabet_size"]) for c in configs]
    if len(shapes) != 4 or len(set(shapes)) != 4 or any(s * v != 2048 for s, v in shapes):
        raise ValueError("Expected four distinct slots/vocabulary pairs with product 2048")
    # Match all scientific settings; only interface dimensions, GPU and prose vary.
    normalised = []
    for config in configs:
        item = json.loads(json.dumps(config))
        for key in ("gpu_uuid", "experiment", "interpretation"):
            item.pop(key, None)
        for key in ("program_length", "alphabet_size"):
            item["model"].pop(key)
        normalised.append(item)
    if any(c != normalised[0] for c in normalised[1:]):
        raise ValueError("Scientific settings differ beyond slots/vocabulary")


def verify_preflight(path, config, manifest_hash):
    request, status, terminal = read(path / "request.json"), read(path / "status.json"), read(path / "exit.json")
    expected = dict(config, updates=20, validation_interval=10, progress_interval=5, preflight_only=True)
    if request["config"] != expected or request["data_manifest_sha256"] != manifest_hash:
        raise ValueError("Preflight configuration/corpus mismatch")
    if status["status"] != "complete" or status["updates"] != 20 or terminal["exit_code"] != 0:
        raise ValueError("Preflight did not complete successfully")
    run.verify_sources(request["source_hashes"])
    if checksum(path / "checkpoint.pt") != status["checkpoint_sha256"]:
        raise ValueError("Preflight checkpoint mismatch")
    return {"path": str(path), "request_sha256": checksum(path / "request.json"),
            "peak_cuda_mib": status["peak_cuda_mib"], "training_seconds": status["training_seconds"]}


def alive(pid, output):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return str(output).encode() in command and b"experiments.nli_paper_control.run" in command
    except FileNotFoundError:
        return False


def terminal_state(output, pid):
    terminal = output / "exit.json"
    if terminal.exists():
        status = read(output / "status.json")
        if read(terminal)["exit_code"] == 0 and status["status"] == "complete":
            if checksum(output / "checkpoint.pt") != status["checkpoint_sha256"]:
                return "failed", "Terminal checkpoint checksum mismatch"
            return "complete", None
        return "failed", status.get("error", "Worker failed")
    if not alive(pid, output):
        return "failed", "Worker absent without terminal record; retain incomplete/censored work"
    return "running", None


def launch(config_paths, data, output, preflight_root):
    paths = [p.resolve() for p in config_paths]
    configs = [read(p) for p in paths]
    validate_configs(configs)
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate run names")
    data, output, preflight_root = data.resolve(), output.resolve(), preflight_root.resolve()
    manifest_hash = checksum(data / "manifest.json")
    evidence = [verify_preflight(preflight_root / p.stem, c, manifest_hash) for p, c in zip(paths, configs)]
    out = new_run(output)
    hashes = run.snapshot(out, paths[0])
    jobs = []
    for path, config, preflight in zip(paths, configs, evidence):
        relative = path.relative_to(run.ROOT)
        destination = out / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[str(relative)] = checksum(path)
        jobs.append({"name": path.stem, "config_path": str(relative), "gpu_uuid": config["gpu_uuid"],
                     "preflight": preflight, "state": "pending"})
    request = {"jobs": jobs, "source_hashes": hashes, "data": str(data),
               "data_manifest_sha256": manifest_hash, "created_unix": time.time(),
               "policy": "One worker per GPU; stop new launches after any failure; retain active workers and all outcomes"}
    write_json(out / "request.json", request)
    env = dict(os.environ, PYTHONPATH=f'{out / "source"}:{out / "source/src"}', OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-m", "experiments.nli_paper_control.sweep", "worker", "--output", str(out)]
    with (out / "supervisor.log").open("w") as log:
        process = subprocess.Popen(command, cwd=out / "source", env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    write_json(out / "launch.json", {"pid": process.pid, "command": command, "launched_unix": time.time()})
    print(json.dumps({"pid": process.pid, "output": str(out), "jobs": [j["name"] for j in jobs]}), flush=True)


def worker(out):
    out = out.resolve()
    request = read(out / "request.json")
    run.verify_sources(request["source_hashes"])
    if checksum(Path(request["data"]) / "manifest.json") != request["data_manifest_sha256"]:
        raise ValueError("Sweep corpus changed")
    jobs = request["jobs"]
    while True:
        for job in jobs:
            if job["state"] == "running":
                state, error = terminal_state(out / job["name"], job["pid"])
                job.update(state=state, error=error)
        failed = any(j["state"] == "failed" for j in jobs)
        busy = {j["gpu_uuid"] for j in jobs if j["state"] == "running"}
        if not failed:
            # The preceding process may still be releasing its CUDA context.
            gpu_processes = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
            for job in jobs:
                gpu = job["gpu_uuid"]
                if job["state"] != "pending" or gpu in busy or gpu in gpu_processes:
                    continue
                try:
                    run.verify_sources(request["source_hashes"])
                    child = out / job["name"]
                    run.launch(run.ROOT / job["config_path"], request["data"], child)
                    job.update(state="running", pid=read(child / "launch.json")["pid"], launched_unix=time.time())
                    busy.add(gpu)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    job.update(state="failed", error=repr(error))
                    failed = True
                    break
        running = any(j["state"] == "running" for j in jobs)
        complete = all(j["state"] == "complete" for j in jobs)
        state = "complete" if complete else "failed" if failed else "running"
        write_json(out / "status.json", {"status": state, "pid": os.getpid(), "updated_unix": time.time(), "jobs": jobs})
        if complete or (failed and not running):
            write_json(out / "exit.json", {"exit_code": 0 if complete else 1, "pid": os.getpid()})
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["launch", "worker"])
    parser.add_argument("--configs", nargs="+", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch":
        launch(args.configs, args.data, args.output, args.preflight_root)
    else:
        try:
            worker(args.output)
        except BaseException as error:
            write_json(args.output / "supervisor-failure.json", {"error": repr(error), "pid": os.getpid()})
            write_json(args.output / "exit.json", {"exit_code": 1, "pid": os.getpid()})
            raise


if __name__ == "__main__":
    main()

"""Train the three local composition models and record placement and final counts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from language_regularisation.common.provenance import write_json

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/nli_composed_lab_train.py"


def gpu_info():
    result = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.used",
        "--format=csv,noheader,nounits"], text=True)
    devices = {}
    for row in result.splitlines():
        index, uuid, free, used = [s.strip() for s in row.split(",")]
        devices[int(index)] = dict(uuid=uuid, free=int(free), used=int(used))
    return devices


def launch(out, seed, gpu, uuid, attempts):
    previous = [a for a in attempts if a["seed"] == seed]
    name = f"seed-{seed}" if not previous else f"seed-{seed}-retry-{len(previous)}"
    directory = out / name
    argv = [sys.executable, "-u", str(TRAINER), "--architecture", "local-prenorm",
            "--seed", str(seed), "--device", "cuda:0", "--g-end", "0.1", "--d-end", "0.5",
            "--output", str(directory)]
    if previous:
        checkpoint = out / previous[-1]["directory"] / "recovery.pt"
        if checkpoint.is_file():
            argv.extend(["--resume", str(checkpoint)])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, TORCHINDUCTOR_COMPILE_THREADS="2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (out / f"{name}.log").open("x") as stream:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stream, stderr=stream)
    entry = dict(seed=seed, gpu=gpu, uuid=uuid, pid=process.pid, directory=name,
                 argv=argv, started_unix=time.time())
    attempts.append(entry)
    return process, entry


def status(directory):
    path = directory / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def final_counts(directory, seed):
    request = json.loads((directory / "request.json").read_text())
    recipe = request["bindings"]["config"]
    assert recipe["seed"] == seed and recipe["steps"] == 200_000
    assert recipe["g_end"] == .1 and recipe["d_end"] == .5
    terminal = status(directory)
    assert terminal["status"] == "complete" and terminal["update"] == recipe["steps"]
    result = json.loads((directory / "final-evaluation.json").read_text())
    assert terminal["final"] == result
    for split, expected in (("val_id", 15000), ("test_id", 30000), ("test_ood", 30000)):
        for mode in ("hard", "relaxed"):
            record = result[split][mode]
            assert record["query_lists"] == expected
            correct = record["correct_query_lists"]
            assert 0 <= correct <= expected and record["exact"] == correct / expected
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    initial = gpu_info()
    attempts, running, completed, errors = [], {}, {}, {}
    queue = [2]
    sharing_checked = False
    decision = "Measure GPU 1 after its first 100 production updates."
    for seed in (0, 1):
        running[seed] = launch(out, seed, seed, initial[seed]["uuid"], attempts)
    while running or queue:
        for seed, (proc, entry) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[seed]
            directory = out / entry["directory"]
            entry.update(exit_code=code, ended_unix=time.time())
            if code == 0:
                completed[seed] = final_counts(directory, seed)
            else:
                failure = status(directory).get("failure", "")
                if not failure:
                    with (out / f"{directory.name}.log").open("rb") as log:
                        log.seek(max(0, log.seek(0, 2) - 8192))
                        failure = log.read().decode(errors="replace")[-2000:]
                entry["failure"] = failure
                if (("out of memory" in failure.lower() or "outofmemory" in failure.lower())
                        and entry.get("shared") and "retry" not in directory.name):
                    queue.append(seed)
                    decision = "Retry the memory-limited seed on an unoccupied GPU."
                else:
                    errors[seed] = failure or f"process exited with {code}"
        if not sharing_checked and 1 in running and queue:
            _, entry = running[1]
            current = status(out / entry["directory"])
            if current.get("update", 0) >= 100:
                device = gpu_info()[1]
                sharing_checked = True
                # Use the actual process footprint, including CUDA-reserved memory.
                footprint = max(current["peak_gpu_mib"], device["used"] - initial[1]["used"])
                share = device["free"] >= footprint + 4096
                decision = dict(gpu=1, measured_seed=1, measured_update=current["update"],
                                free_mib=device["free"], footprint_mib=footprint,
                                co_locate=share, margin_mib=4096)
                if share:
                    running[2] = launch(out, queue.pop(0), 1, device["uuid"], attempts)
                    running[2][1]["shared"] = entry["shared"] = True
        busy = {entry["gpu"] for _, entry in running.values()}
        for gpu in (0, 1):
            if queue and gpu not in busy:
                seed = queue.pop(0)
                running[seed] = launch(out, seed, gpu, initial[gpu]["uuid"], attempts)
                if seed == 2:
                    sharing_checked = True
        report = dict(status="running" if running or queue else ("failed" if errors else "complete"),
                      supervisor_pid=os.getpid(), placement=decision, attempts=attempts, queued=queue,
                      completed_seeds=sorted(completed), failed=errors)
        write_json(out / "cohort.json", report)
        if running:
            time.sleep(10)
    write_json(out / "evaluations.json", completed)
    return 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    sys.exit(run(parser.parse_args().out.resolve()))

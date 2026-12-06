"""Train all subsets of the five cumulative NLI architecture changes on matched seeds."""
import argparse
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import torch

import nli_cumulative_smoke as cumulative
from nli_cumulative_smoke import CumulativeModel, ENDPOINT, HORIZON, PILOT, STAGES, train, write

HISTORICAL = Path("runs/nli-cumulative-smoke-20261205-v1")
SEEDS = (0, 1, 2)
CUMULATIVE = {"1" * (s + 1) + "0" * (4 - s): s for s in range(5)}
CELLS = tuple("".join(bits) for bits in itertools.product("01", repeat=5))
# First remove individual changes from stage 3, then from stage 4, then try single changes.
PRIORITY = ("01110", "10110", "11010", "01111", "10111", "11011", "11101",
            "00010", "01000", "00100", "00001", "00000")


def model_for(cell):
    if cell not in CELLS:
        raise ValueError(f"Invalid ABCDE configuration: {cell!r}")
    return CumulativeModel(None, changes=tuple(bit == "1" for bit in cell))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_module(source):
    module = types.ModuleType("historical_nli_cumulative_smoke")
    exec(compile(source, "<historical cumulative driver>", "exec"), module.__dict__)
    return module


def verify_anchor(factory, cell, seed, x, y):
    torch.manual_seed(47200 + seed)
    original = factory().eval()
    torch.manual_seed(47200 + seed)
    current = model_for(cell).eval()
    original_state, current_state = original.state_dict(), current.state_dict()
    assert original_state.keys() == current_state.keys()
    assert all(torch.equal(v, current_state[k]) for k, v in original_state.items())
    with torch.no_grad():
        a, b = (m.logits(m.encode(x[:, :-1], y[:, :-1])) for m in (original, current))
        assert torch.equal(a, b)
        za = a.softmax(-1)
        assert torch.equal(original.interpret(x[:, -1], za, None), current.interpret(x[:, -1], za, None))


def prepare(out):
    history = json.loads((HISTORICAL / "settings.json").read_text())
    assert digest(PILOT / "data.npz") == history["data_sha256"]
    assert history["endpoint"] == ENDPOINT and history["full_clock"] == HORIZON
    assert history["seeds"] == list(SEEDS) and sum(history["lab_counts"]) == 131
    bindings = json.loads((HISTORICAL / "stage-source.json").read_text())
    early = (HISTORICAL / "launch-source.py").read_bytes()
    late = subprocess.check_output(["git", "show", "a92c16c:scripts/nli_cumulative_smoke.py"])
    assert hashlib.sha256(early).hexdigest() == bindings["driver_sha256"]
    assert hashlib.sha256(late).hexdigest() == bindings["stage_4_worker_sha256"]
    early_model, late_model = (frozen_module(src).CumulativeModel for src in (early, late))
    # train() only added an injectable constructor for later experiments.
    old_train = late.decode().split("def train(")[1].split("\ndef main(")[0].strip()
    new_train = inspect.getsource(train).split("def train(")[1].strip()
    assert old_train == new_train.replace("out, model_factory=CumulativeModel", "out").replace(
        "model_factory(stage).cuda()", "CumulativeModel(stage).cuda()")
    with np.load(PILOT / "data.npz") as data:
        x, y = (torch.tensor(data[f"d1_{k}"][:8], dtype=torch.long) for k in ("x", "y"))
        targets = data["d1_y"][:, -1]
    out.mkdir(parents=True, exist_ok=False)
    for cell in CELLS:
        (out / cell).mkdir()
    inherited = {}
    for cell, stage in CUMULATIVE.items():
        reference = early_model if stage < 4 else late_model
        paths = {}
        for seed in SEEDS:
            verify_anchor(lambda: reference(stage), cell, seed, x, y)
            saved = HISTORICAL / f"stage-{stage}" / f"seed-{seed}.json"
            entry = json.loads(saved.read_text())
            assert (entry["stage"], entry["seed"], entry["n"]) == (stage, seed, len(targets))
            predictions = np.asarray(entry["predictions"])
            assert predictions.shape == targets.shape
            assert int((predictions == targets).all(1).sum()) == entry["history"][-1]["exact"]
            assert entry["history"][-1]["update"] == ENDPOINT
            for path in (saved, saved.with_suffix(".pt")):
                shutil.copy2(path, out / cell / path.name)
                paths[str(path)] = digest(path)
        inherited[cell] = paths
    for seed in SEEDS:
        verify_anchor(lambda: cumulative.PilotModel("local", cumulative.UPSTREAM), "00000", seed, x, y)
    write(out / "protocol.json", dict(
        factors=STAGES, cells=CELLS, seeds=SEEDS, dataset_sha256=history["data_sha256"],
        endpoint=ENDPOINT, clock=HORIZON, lab_counts=history["lab_counts"], primary_n_per_seed=len(targets),
        criterion="pooled direct exact on the original evaluation bank >= lab pooled 131/576",
        historical=inherited, source_hashes={str(p): digest(p) for p in
            (Path(__file__), Path(cumulative.__file__), Path(__file__).with_name("nli_pilot_models.py"))}))


def fresh_jobs():
    order = list(dict.fromkeys((*PRIORITY, *CELLS)))
    return [(cell, seed) for cell in order if cell not in CUMULATIVE for seed in SEEDS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers-per-gpu", type=int, default=3)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("At least one worker required per GPU")
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    workers = 2 * args.workers_per_gpu
    if args.worker is not None:
        torch.set_float32_matmul_precision("high")
        for cell, seed in fresh_jobs()[args.worker::workers]:
            train(cell, seed, args.out / cell, model_factory=model_for)
        return
    prepare(args.out)
    jobs = []
    for worker in range(workers):
        with (args.out / f"worker-{worker}.log").open("x") as log:
            argv = [sys.executable, "-u", __file__, str(args.out), "--worker", str(worker),
                    "--workers-per-gpu", str(args.workers_per_gpu)]
            jobs.append(subprocess.Popen(argv, stdout=log, stderr=log,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(worker % 2))))
    write(args.out / "launch.json", dict(supervisor=os.getpid(), workers=[p.pid for p in jobs],
          gpus=[i % 2 for i in range(workers)], fresh_jobs=fresh_jobs()))
    codes = [p.wait() for p in jobs]
    write(args.out / "exit.json", dict(codes=codes))
    if any(codes):
        raise RuntimeError(f"Workers exited with codes {codes}")


if __name__ == "__main__":
    main()

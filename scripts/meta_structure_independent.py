"""Queue the preregistered independent parent follow-up; preserve failed competence gates."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from language_regularisation.common.provenance import module_hash, write_json
from scripts.meta_structure_train import models, runtime
from scripts.run_shape_teachability import check_original_resident, evaluate_rows, extract_features

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def replay_parent(cfg, destination):
    runtime()
    p, c, saved = models(cfg, "cpu")
    for rel, expected in saved["binding"]["sources"].items():
        assert digest(Path(cfg["parent"]).parent / "sources" / rel) == expected
    data = load(cfg["dataset"], "cpu", final=False)
    bank = data["train_fit"].bank
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows = manifest["splits"]["val_id"]
    ids = sorted({r["goal"] for r in rows})
    codes = np.full((len(bank), 4), -1, dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(ids), 64):
            ii = ids[start : start + 64]
            codes[ii] = p(bank[ii]).validate(hard=True).values.argmax(-1).numpy()
    features = extract_features(c, bank, rows, "cpu")
    pred, nll = evaluate_rows(c, features, rows, codes, "cpu")
    accuracy = float((pred == np.array([r["target"] for r in rows])).mean())
    check_original_resident(
        accuracy, {"expected_original_resident_id": cfg["expected_parent_resident_id"]}
    )
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    write_json(
        destination,
        {
            "passed": True,
            "records": len(rows),
            "accuracy": accuracy,
            "nll": float(nll.mean()),
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "parent_sha256": digest(cfg["parent"]),
            "historical_sources_verified": len(saved["binding"]["sources"]),
            "test_id_evaluated": False,
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--parent-run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    parent = a.parent_run.resolve()
    out = a.output.resolve()
    ledger = parent / "followup-status.json"
    try:
        while True:
            st = (
                read(parent / "learned-seed1/status.json")
                if (parent / "learned-seed1/status.json").exists()
                else {}
            )
            if st.get("stage") == "complete":
                break
            if st.get("stage") == "failed_or_interrupted":
                raise RuntimeError(f"Parent failed: {st}")
            write_json(
                ledger, {"stage": "waiting_parent", "pid": os.getpid(), "last_parent_status": st}
            )
            time.sleep(10)
        training = read(parent / "learned-seed1/training.json")
        if not training["passed"]:
            write_json(
                ledger,
                {
                    "stage": "parent_competence_failed",
                    "fixed_endpoint_preserved": True,
                    "training": training,
                    "no_followup_launched": True,
                },
            )
            return
        cfg = read(ROOT / "configs/object_selection/meta_structure_20261203.json")
        ck = parent / "learned-seed1/checkpoint.pt"
        cfg.update(
            experiment="meta-structure-anchor-independent-seed1-20261203-v1",
            parent=str(ck),
            parent_sha256=digest(ck),
            outer_seeds=[0],
            expected_parent_resident_id=training["identity"]["exact_accuracy"],
            scope="One new outer seed0 conditional on independently trained parent seed1; paired to historical-parent study through identical learner seeds/order; fixed endpoints; no favourable seed replacement",
        )
        replay_parent(cfg, parent / "independent-parent-replay.json")
        config = parent / "followup-config.json"
        write_json(config, cfg)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + ":" + str(ROOT / "src")
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"

        def run(cmd, log, environment):
            with log.open("w") as f:
                proc = subprocess.Popen(
                    cmd, stdout=f, stderr=subprocess.STDOUT, env=environment, cwd=ROOT
                )
                write_json(
                    ledger,
                    {"stage": log.stem, "pid": os.getpid(), "worker_pid": proc.pid, "command": cmd},
                )
                if proc.wait() != 0:
                    raise RuntimeError(f"Failed {log}")

        run(
            [
                sys.executable,
                str(ROOT / "scripts/meta_structure_train.py"),
                "prepare",
                "--output",
                str(out),
                "--config",
                str(config),
            ],
            parent / "followup-prepare.log",
            env,
        )
        frozen = env.copy()
        frozen["PYTHONPATH"] = str(out / "source") + ":" + str(out / "source/src")
        run(
            [
                sys.executable,
                str(out / "source/scripts/meta_structure_train.py"),
                "calibrate",
                "--output",
                str(out),
                "--seed",
                "0",
                "--device",
                a.device,
            ],
            parent / "followup-calibration.log",
            frozen,
        )
        scheduler = out / "scheduler.py"
        shutil.copy2(ROOT / "scripts/meta_structure_schedule.py", scheduler)
        write_json(
            out / "scheduler-binding.json",
            {
                "sha256": digest(scheduler),
                "condition": "Independent parent3arms; maximum2workers; no change to first campaign",
            },
        )
        run(
            [sys.executable, str(scheduler), "--output", str(out), "--device", a.device],
            parent / "followup-scheduler.log",
            frozen,
        )
        run(
            [
                sys.executable,
                str(out / "source/scripts/meta_structure_audit.py"),
                "--output",
                str(out),
                "--device",
                a.device,
            ],
            parent / "followup-audit.log",
            frozen,
        )
        edits = out / "endpoint-edits"
        for mode in ("prepare", "execute", "report"):
            script = (
                out / "source/scripts/meta_structure_endpoint_edits.py"
                if mode == "prepare"
                else edits / "endpoint.py"
            )
            run(
                [
                    sys.executable,
                    str(script),
                    mode,
                    "--source",
                    str(out / "acquisition"),
                    "--output",
                    str(edits),
                    "--device",
                    a.device,
                ],
                parent / f"followup-edits-{mode}.log",
                frozen,
            )
        write_json(ledger, {"stage": "complete", "pid": os.getpid(), "followup": str(out)})
    except BaseException as e:
        write_json(
            ledger,
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(e),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()

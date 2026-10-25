"""Queue matched continuous pretraining, bounded meta preflight and before/after acquisition."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import torch

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.common.provenance import write_json
from language_regularisation.experiments.preflight import bounded_process


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    resident_config = Path("configs/object_selection/continuous_d16_24k_v1.json")
    meta_config = Path("configs/object_selection/stage4_continuous_h128_d16_v1.json")
    meta = json.loads(meta_config.read_text())
    assert Path(meta["parent_run"]).resolve() == (root / "resident-seed0").resolve()
    binding = sources()
    for path in [
        resident_config,
        meta_config,
        Path(__file__).resolve(),
        ROOT / "scripts/run_selection_stage4_continuous.py",
        ROOT / "scripts/run_selection_stage3.py",
    ]:
        binding[str(path.resolve().relative_to(ROOT.resolve()))] = digest(path)
    for name in binding:
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write_json(
        root / "request.json",
        {
            "sources": binding,
            "meta_config": meta,
            "resident_config": json.loads(resident_config.read_text()),
            "device": args.device,
            "pid": os.getpid(),
        },
    )
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify_sources():
        assert all(
            digest(ROOT / k) == digest(root / "sources" / k) == v for k, v in binding.items()
        )

    def run(command, phase):
        verify_sources()
        with (root / f"{phase}.log").open("w") as out:
            process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env)
            status(root, phase, child_pid=process.pid, command=command)
            code = process.wait()
        if code:
            raise RuntimeError(f"{phase} exited {code}; retain its full log and partial run")
        verify_sources()

    try:
        run(
            [
                sys.executable,
                "-m",
                "experiments.object_selection.estimator_comparison",
                "--dataset",
                meta["dataset"],
                "--output",
                meta["parent_run"],
                "--config",
                str(resident_config),
                "--estimator",
                "softmax",
                "--seed",
                "0",
                "--condition",
                "continuous",
                "--device",
                args.device,
            ],
            "resident_training",
        )
        parent = root / "resident-seed0"
        resident = json.loads((parent / "training.json").read_text())
        assert json.loads((parent / "status.json").read_text())["stage"] == "complete"
        assert resident["passed"] and resident["selected_update"] == 24000
        saved = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert saved["condition"] == "continuous"
        assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
        assert saved["binding"]["dataset_complete_sha256"] == digest(
            Path(meta["dataset"]) / "complete.json"
        )
        meta["parent_checkpoint_sha256"] = digest(parent / "checkpoint.pt")
        resolved = root / "resolved-meta-config.json"
        write_json(resolved, meta)
        command = [
            sys.executable,
            "scripts/run_selection_stage4_continuous.py",
            "--config",
            str(resolved),
            "--device",
            args.device,
        ]
        pre = Path(meta["preflight_output"])
        pre.mkdir()
        status(root, "bounded_meta_preflight")
        result = bounded_process(
            command + ["--output", str(pre / "worker"), "--preflight"],
            pre / "process",
            memory_mib=meta["preflight_host_memory_mib"],
            wall_seconds=meta["preflight_wall_seconds"],
            poll_seconds=0.5,
            env=env,
        )
        assert result["status"] == "complete", result
        proof = json.loads((pre / "worker/preflight.json").read_text())
        assert proof["producer_values_unchanged"] and proof["optimiser_updates"] == 0
        assert proof["gradients"]["all_gradients_finite"]
        assert proof["gradients"]["global_gradient_l2"] > 0
        assert proof["consumer_updates"] == 512
        write_json(
            root / "preflight-verification.json",
            {
                "resource": result,
                "peak_cuda_allocated_bytes": proof["peak_cuda_allocated_bytes"],
                "producer_hash": proof["producer_hash"],
                "parent_sha256": meta["parent_checkpoint_sha256"],
            },
        )
        run(command + ["--output", str(root / "meta-seed0")], "meta_training_and_assessment")
        summary = json.loads((root / "meta-seed0/summary.json").read_text())
        assert json.loads((root / "meta-seed0/status.json").read_text())["stage"] == "complete"
        write_json(
            root / "summary.json",
            {"resident": resident, "meta": summary, "preflight": result, "ood_evaluated": False},
        )
        status(root, "complete")
    except BaseException as exc:
        status(root, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

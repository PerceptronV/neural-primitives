"""Bounded physical collection with exact, verified reuse of completed attempts."""

import hashlib
import json
import multiprocessing
import os
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from language_regularisation.common.provenance import write_json
from language_regularisation.data.manipulation import SceneSpec
from language_regularisation.data.manipulation.episodes import DemonstrationEpisode
from language_regularisation.data.manipulation.manifests import load_manifest
from language_regularisation.environments.manipulation import (
    PhysicsConfig,
    ScriptedGraspExpert,
    YAMEnvironment,
    render_exemplar,
)

from .provenance import freeze_sources


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_digest(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _initialise_worker(render_threads):
    os.environ["LP_NUM_THREADS"] = str(render_threads)
    import torch

    torch.set_num_threads(1)


def _collect_one(job):
    index, row, physics, output, scene_hash, source_hash = job
    output = Path(output)
    config = PhysicsConfig(**physics)
    scene = SceneSpec.from_dict(row["scene"])
    exemplar = render_exemplar(scene.target, row["exemplar_seed"], config.diameters)
    with YAMEnvironment(scene, config) as world:
        record = ScriptedGraspExpert().collect(world, exemplar)
    episode = record.pop("episode", None)
    record.update(
        paired_goal=row["paired_goal"],
        record_id=row["record_id"],
        exemplar_seed=row["exemplar_seed"],
        source_manifest_sha256=source_hash,
        scene_manifest_sha256=scene_hash,
    )
    if episode is not None:
        episode.metadata.update({k: v for k, v in record.items() if k not in episode.metadata})
        folder = "episodes" if record["success"] else "failures"
        path = output / folder / f"{index:06d}.npz"
        if path.exists():
            raise FileExistsError(path)
        episode.save(path)
        record.update(episode_path=str(path.relative_to(output)), episode_sha256=_sha(path))
    # Retain out-of-order completions even if the parent is interrupted.
    write_json(output / "attempt_records" / f"{index:06d}.json", record)
    return record


def _validate_record(record, row, source, declaration, split, source_hash):
    for key in ("record_id", "paired_goal", "exemplar_seed"):
        if record.get(key) != row[key]:
            raise ValueError(f"Inherited attempt differs from declared {key}")
    if (
        record.get("scene_spec") != row["scene"]
        or record.get("scene_manifest_sha256") != declaration["sha256"]
    ):
        raise ValueError("Inherited attempt differs from declared scene")
    if record.get("source_manifest_sha256") != source_hash:
        raise ValueError("Inherited attempt source differs from frozen snapshot")
    expected_category = [row["scene"]["target"][k] for k in ("colour", "size", "shape")]
    if (
        record.get("category") != expected_category
        or record.get("split") != split
        or record.get("family_id") != row["scene"]["family_id"]
    ):
        raise ValueError("Inherited goal or partition metadata differs")
    if type(record.get("success")) is not bool:
        raise ValueError("Inherited outcome must be boolean")
    if record["success"] and not record.get("episode_path"):
        raise ValueError("Inherited success lacks its demonstration")
    if record.get("episode_path"):
        path = (source / record["episode_path"]).resolve()
        folder = "episodes" if record["success"] else "failures"
        if path.parent != (source / folder).resolve() or path.suffix != ".npz":
            raise ValueError("Inherited episode path escapes declared outcome folder")
        if _sha(path) != record.get("episode_sha256"):
            raise ValueError("Inherited episode checksum mismatch")
        meta = DemonstrationEpisode.load(path).metadata
        if (
            meta["success"] != record["success"]
            or meta["split"] != split
            or meta["family_id"] != row["scene"]["family_id"]
            or meta.get("scene_spec") != row["scene"]
            or meta.get("source_manifest_sha256") != source_hash
        ):
            raise ValueError("Inherited demonstration metadata mismatch")


def _inherit_prefix(source, output, declaration, split, current_hashes):
    """A stopped serial collector supplies a complete prefix, including every failure."""
    source = Path(source).resolve()
    if load_manifest(source / "scene_manifest.json") != declaration:
        raise ValueError("Inherited collection has a different scene declaration")
    old_hashes = json.loads((source / "source_hashes.json").read_text())
    for name, expected in old_hashes.items():
        if _sha(source / "source_snapshot" / name) != expected:
            raise ValueError("Inherited frozen source snapshot changed")
        # Only the command dispatcher may gain the new scheduling entry point.
        if name != "evaluation/manipulation/__main__.py" and current_hashes.get(name) != expected:
            raise ValueError(f"Inherited scientific source differs: {name}")
    old_digest = _source_digest(old_hashes)
    raw = (source / "attempts.jsonl").read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError("Interrupted ledger line; retain and resolve it before migration")
    records = [json.loads(line) for line in raw.splitlines()]
    rows = declaration["splits"][split]
    if len(records) > len(rows):
        raise ValueError("Inherited ledger exceeds declaration")
    paths = set()
    for record, row in zip(records, rows):
        _validate_record(record, row, source, declaration, split, old_digest)
        relative = record.get("episode_path")
        if relative:
            if relative in paths:
                raise ValueError("Repeated inherited episode path")
            paths.add(relative)
    # An interrupted parallel collector may have durable outcomes beyond its ledger.
    # Refuse to discard them; serial-prefix migration does not guess their status.
    if any((source / "attempt_records").glob("*.json")):
        raise ValueError(
            "Resume from a serial prefix only; parallel outcomes require reconciliation"
        )
    for record in records:
        relative = record.get("episode_path")
        if relative:
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, destination)
            if _sha(destination) != record["episode_sha256"]:
                raise ValueError("Copied episode checksum mismatch")
    if (source / "attempts.jsonl").read_bytes() != raw:
        raise ValueError("Source collector is still changing; stop it before migration")
    shutil.copytree(source / "source_snapshot", output / "inherited_source_snapshot")
    shutil.copy2(source / "source_hashes.json", output / "inherited_source_hashes.json")
    write_json(
        output / "inheritance.json",
        {
            "source": str(source),
            "records": len(records),
            "attempts_sha256": hashlib.sha256(raw).hexdigest(),
            "source_manifest_sha256": old_digest,
            "policy": "Every complete serial attempt is reused, including failures; no retries",
            "uncommitted_files_retained_at_source": sorted(
                str(p.relative_to(source))
                for folder in ("episodes", "failures")
                for p in (source / folder).glob("*.npz")
                if str(p.relative_to(source)) not in paths
            ),
        },
    )
    return records


def collect_parallel(output, manifest, split, *, workers=4, render_threads=4, resume_from=None):
    if workers < 1 or render_threads < 1:
        raise ValueError("Positive worker and renderer thread counts required")
    declaration = load_manifest(manifest)
    if split not in declaration["splits"]:
        raise ValueError("Unknown declared split")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "scene_manifest.json", declaration)
    source_hash = freeze_sources(output)
    hashes = json.loads((output / "source_hashes.json").read_text())
    write_json(
        output / "execution.json",
        {
            "workers": workers,
            "render_threads": render_threads,
            "torch_threads_per_worker": 1,
            "start_method": "spawn",
            "split": split,
            "resume_from": resume_from,
            "scene_manifest_sha256": declaration["sha256"],
            "source_manifest_sha256": source_hash,
        },
    )
    records = (
        _inherit_prefix(resume_from, output, declaration, split, hashes) if resume_from else []
    )
    ledger = output / "attempts.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in records))
    rows = declaration["splits"][split]
    jobs = iter(
        (i, rows[i], declaration["physics"], str(output), declaration["sha256"], source_hash)
        for i in range(len(records), len(rows))
    )

    def retain(record):
        records.append(record)
        with ledger.open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(
            f"{len(records)}/{len(rows)}: {record['success']} {record['planning_failure'] or ''}",
            flush=True,
        )

    if workers == 1:
        _initialise_worker(render_threads)
        for job in jobs:
            retain(_collect_one(job))
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialise_worker,
            initargs=(render_threads,),
        )
        pending = deque()
        try:
            for _ in range(2 * workers):
                job = next(jobs, None)
                if job is not None:
                    pending.append(executor.submit(_collect_one, job))
            while pending:
                retain(pending.popleft().result())
                job = next(jobs, None)
                if job is not None:
                    pending.append(executor.submit(_collect_one, job))
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    counts = {}
    for record in records:
        key = "-".join(map(str, record["category"]))
        cell = counts.setdefault(key, {"attempts": 0, "successes": 0})
        cell["attempts"] += 1
        cell["successes"] += int(record["success"])
    result = {
        "status": "collected",
        "split": split,
        "scene_manifest_sha256": declaration["sha256"],
        "source_manifest_sha256": source_hash,
        "final_tests_predeclared": True,
        "trajectory_attempts": len(records),
        "successful_episodes": sum(r["success"] for r in records),
        "by_category": counts,
        "family_ids": sorted({r["family_id"] for r in records}),
        "physics": records[0]["provenance"],
        "inherited_attempts": json.loads((output / "inheritance.json").read_text())["records"]
        if resume_from
        else 0,
    }
    write_json(output / "manifest.json", result)
    from language_regularisation.experiments.manipulation_data import verify_collection

    verify_collection(output, split)
    return result

"""Streaming final-first generation, durable exclusions and separate evaluator sidecars."""

import hashlib
import importlib.metadata
import json
import platform
import shutil
import sqlite3
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .base import PARTITIONS, Episode
from .randomness import BASE_SEEDS, VERSION
from .serialization import TypedSerializer

TRAIN_SIDE = ("train_fit", "train_outer_query", "val_id", "test_id")
GENERATION_ORDER = ("test_ood", "test_id", "val_id", "train_outer_query", "train_fit")
DEFAULT_COUNTS = {
    "sequence": {
        "train_fit": 90000,
        "train_outer_query": 10000,
        "val_id": 5000,
        "test_id": 10000,
        "test_ood": 10000,
    },
    "deepcoder": {
        "train_fit": 180000,
        "train_outer_query": 20000,
        "val_id": 5000,
        "test_id": 10000,
        "test_ood": 10000,
    },
}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def source_pool(canonical_source):
    """Independent auxiliary 90/5/5 split by canonical AST, never the primary ID split."""
    bucket = int(hashlib.sha256(canonical_source.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 90 else "development" if bucket < 95 else "test"


class PartitionAudit:
    """SQLite keeps full-budget exclusion storage bounded in process memory."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS pairs (key TEXT PRIMARY KEY, partition TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS ood_sources (source TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS ood_semantics (digest TEXT PRIMARY KEY, valid INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS unresolved (source TEXT, signature TEXT, partition TEXT, valid INTEGER, PRIMARY KEY(source,signature,partition));
        """)
        self.counters = Counter()

    def reserve_ood(self, canonical_source):
        self.db.execute("INSERT OR IGNORE INTO ood_sources VALUES (?)", (canonical_source,))

    def reserve_semantics(self, digest, valid):
        self.db.execute("INSERT OR IGNORE INTO ood_semantics VALUES (?,?)", (digest, valid))

    def reject_semantics(self, digest, valid, minimum_valid=16):
        if valid < minimum_valid:
            self.counters["semantic_audit_insufficient_valid_probes"] += 1
            return False
        row = self.db.execute(
            "SELECT valid FROM ood_semantics WHERE digest=?", (digest,)
        ).fetchone()
        return bool(row and row[0] >= minimum_valid)

    def add(self, canonical_source, partition, inputs):
        if partition not in PARTITIONS:
            raise ValueError("Unknown partition.")
        if (
            partition in TRAIN_SIDE
            and self.db.execute(
                "SELECT 1 FROM ood_sources WHERE source=?", (canonical_source,)
            ).fetchone()
        ):
            raise ValueError("Held-out structural source appears in training-side partition.")
        keys = [hashlib.sha256(_json([canonical_source, x]).encode()).hexdigest() for x in inputs]
        for key in keys:
            row = self.db.execute("SELECT partition FROM pairs WHERE key=?", (key,)).fetchone()
            if row and row[0] != partition:
                raise ValueError("Repeated source/input pair across partitions.")
        self.db.executemany(
            "INSERT OR IGNORE INTO pairs VALUES (?,?)", ((key, partition) for key in keys)
        )

    def record_unresolved(self, source, signature, partition, valid):
        self.db.execute(
            "INSERT OR IGNORE INTO unresolved VALUES (?,?,?,?)",
            (source, _json(signature), partition, valid),
        )

    def close(self):
        self.db.commit()
        self.db.close()


def _provenance():
    project_root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(project_root), "status", "--porcelain"], text=True
            )
        )
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = None, True
    root = Path(__file__).parent
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
    }
    versions = {}
    for name in ("torch", "numpy", "absl-py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    lock = project_root / "uv.lock"
    return {
        "git_sha": sha,
        "worktree_dirty": dirty,
        "generator_file_sha256": sources,
        "dependencies": versions,
        "python": platform.python_version(),
        "dependency_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.exists()
        else None,
    }


def read_episodes(path):
    with Path(path).open() as handle:
        for line in handle:
            yield Episode.from_dict(json.loads(line))


def generate_manifest(
    source,
    output_dir,
    counts=None,
    shard=0,
    published_dir=None,
    diagnostic=False,
    auxiliary_unseen_source=False,
    max_candidates_per_episode=1000,
):
    """Generate every requested accepted count, or fail with an incomplete manifest.

    Final data are built before any training/development records and reserved in
    an on-disk audit. Training readers must request named learner files, never
    sidecars. Nondefault counts require the explicit diagnostic label.
    """
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to mix or overwrite an existing dataset directory.")
    output.mkdir(parents=True, exist_ok=True)
    expected = dict(DEFAULT_COUNTS[source.domain])
    if source.domain == "deepcoder" and source.experiment == "NONE":
        expected.pop("test_ood")
    counts = dict(expected if counts is None else counts)
    if set(counts) != set(expected) or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError(
            "Counts must specify every registered partition with nonnegative accepted counts."
        )
    if counts != expected and not diagnostic:
        raise ValueError("Nonstandard budgets require diagnostic=True.")
    if source.domain == "deepcoder" and published_dir is None and not diagnostic:
        raise ValueError(
            "Full DeepCoder manifests require unchanged published tests for exclusion audits."
        )
    if auxiliary_unseen_source and source.domain != "deepcoder":
        raise ValueError("The auxiliary unseen-source split is registered for DeepCoder only.")
    codec = TypedSerializer()
    audit = PartitionAudit(output / "audit.sqlite3")
    report = {
        "version": VERSION,
        "domain": source.domain,
        "experiment": source.experiment,
        "diagnostic": diagnostic,
        "auxiliary_unseen_source": auxiliary_unseen_source,
        "status": "incomplete",
        "requested_counts": counts,
        "accepted_counts": {},
        "generation_order": [],
        "rejections": {},
        "checksums": {},
        "rng_namespace": "(version, domain, experiment, partition, shard, record, purpose, base_seed)",
        "base_seeds": BASE_SEEDS,
        "shard": shard,
        "serializer": asdict(codec),
        "provenance": _provenance(),
        "source_configuration": getattr(source, "configuration", {}),
    }
    configuration = {
        k: v
        for k, v in report.items()
        if k not in ("status", "accepted_counts", "generation_order", "rejections", "checksums")
    }
    config_path = output / "benchmark_config.yaml"
    config_path.write_text(json.dumps(configuration, indent=2) + "\n")
    report["checksums"][config_path.name] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    try:
        if source.domain == "deepcoder":
            from .deepcoder.probes import MIN_VALID_PROBES, semantic_fingerprint

            report["upstream_reference"] = {
                "repository": "https://github.com/google-deepmind/exedec",
                "commit": "ef046ce2cc3fcd024e32f5dfe00e69700dac82ed",
                "license": "Apache-2.0",
            }
            report["semantic_audit"] = {
                "probe_count": 256,
                "minimum_valid": MIN_VALID_PROBES,
                "claim": "Finite-probe agreement, not proof of equivalence.",
            }
            if published_dir is not None:
                from .deepcoder.published import published_pairs, verify_published
                from .deepcoder.semantics import canonicalise, input_signature

                path = Path(published_dir) / f"{source.experiment}.jsonl"
                report["published"] = verify_published(path, source.experiment)
                preserved = output / "published_original.jsonl"
                shutil.copyfile(path, preserved)
                report["checksums"][preserved.name] = hashlib.sha256(
                    preserved.read_bytes()
                ).hexdigest()
                with path.open() as handle:
                    for line in handle:
                        record = json.loads(line)
                        canonical = canonicalise(record["program"])
                        pairs = published_pairs(record)
                        audit.add(canonical, "test_published", tuple(p.x for p in pairs))
                        if source.experiment != "NONE":
                            audit.reserve_ood(canonical)
                            digest, valid = semantic_fingerprint(
                                canonical, input_signature(pairs[0].x)
                            )
                            audit.reserve_semantics(digest, valid)
                            if valid < MIN_VALID_PROBES:
                                audit.record_unresolved(
                                    canonical, input_signature(pairs[0].x), "test_published", valid
                                )
                report["generation_order"].append("test_published")
            else:
                report["published"] = {"omitted": True, "reason": "Explicit diagnostic generation."}
        for partition in GENERATION_ORDER:
            if partition not in counts:
                continue
            report["generation_order"].append(partition)
            rejects = Counter()
            accepted = 0
            seen = 0
            depth_counts = Counter()
            scan_counts = Counter()
            function_counts = Counter()
            shift_quota = None
            if source.domain == "sequence" and source.experiment in ("SHIFT-L", "SHIFT-P"):
                from .sequence.semantics import rotation

                shifts = (
                    (list(range(6, 11)) if partition == "test_ood" else list(range(1, 6)))
                    if source.experiment == "SHIFT-L"
                    else ([1, 2, 3] if partition == "test_ood" else [7, 8, 9])
                )
                shift_quota = {
                    rotation(k).identifier: counts[partition] // len(shifts)
                    + (i < counts[partition] % len(shifts))
                    for i, k in enumerate(shifts)
                }
            depth_quota = (
                {d: counts[partition] // 3 + (d - 2 < counts[partition] % 3) for d in (2, 3, 4)}
                if source.domain == "sequence"
                and source.experiment == "COMPOSE"
                and partition == "test_ood"
                else None
            )
            learner_path = output / f"{partition}.jsonl"
            sidecar_path = output / f"{partition}.metadata.jsonl"
            # Stream both channels; no source information is written in learner records.
            with learner_path.open("w") as learner, sidecar_path.open("w") as sidecar:
                if counts[partition]:
                    for episode, metadata in source.candidates(partition, shard):
                        seen += 1
                        if episode.partition != partition or metadata.id != episode.id:
                            raise ValueError(
                                "Candidate episode/sidecar identity or partition mismatch."
                            )
                        if seen > counts[partition] * max_candidates_per_episode:
                            raise RuntimeError(
                                f"Could not reach accepted count for {partition}: {accepted}/{counts[partition]}, {dict(rejects)}"
                            )
                        if shift_quota and metadata.canonical_source not in shift_quota:
                            raise ValueError("Sequence source violates registered shift partition.")
                        if (
                            shift_quota
                            and function_counts[metadata.canonical_source]
                            >= shift_quota[metadata.canonical_source]
                        ):
                            rejects["shift_balance_quota"] += 1
                            continue
                        if (
                            depth_quota
                            and depth_counts[metadata.attributes["minimum_depth"]]
                            >= depth_quota[metadata.attributes["minimum_depth"]]
                        ):
                            rejects["composition_depth_quota"] += 1
                            continue
                        if auxiliary_unseen_source and partition != "test_ood":
                            expected_pool = (
                                "train"
                                if partition.startswith("train_")
                                else "development"
                                if partition == "val_id"
                                else "test"
                            )
                            if source_pool(metadata.canonical_source) != expected_pool:
                                rejects["auxiliary_source_pool"] += 1
                                continue
                        if (
                            source.domain == "deepcoder"
                            and partition in TRAIN_SIDE
                            and source.experiment != "NONE"
                        ):
                            digest, valid = semantic_fingerprint(
                                metadata.canonical_source,
                                tuple(metadata.attributes["input_signature"]),
                            )
                            if valid < MIN_VALID_PROBES:
                                audit.record_unresolved(
                                    metadata.canonical_source,
                                    metadata.attributes["input_signature"],
                                    partition,
                                    valid,
                                )
                            if audit.reject_semantics(digest, valid, MIN_VALID_PROBES):
                                rejects["semantic_overlap_with_structural_test"] += 1
                                continue
                        try:
                            for pair in episode.support + episode.query:
                                codec.encode_inputs(pair.x)
                                codec.encode_output(pair.y)
                            audit.add(
                                metadata.canonical_source,
                                partition,
                                tuple(p.x for p in episode.support + episode.query),
                            )
                        except ValueError as exc:
                            rejects[str(exc)] += 1
                            continue
                        if partition == "test_ood":
                            audit.reserve_ood(metadata.canonical_source)
                            if source.domain == "deepcoder":
                                digest, valid = semantic_fingerprint(
                                    metadata.canonical_source,
                                    tuple(metadata.attributes["input_signature"]),
                                )
                                audit.reserve_semantics(digest, valid)
                                if valid < MIN_VALID_PROBES:
                                    audit.record_unresolved(
                                        metadata.canonical_source,
                                        metadata.attributes["input_signature"],
                                        partition,
                                        valid,
                                    )
                        learner.write(_json(episode.to_dict()) + "\n")
                        sidecar.write(_json(metadata.to_dict()) + "\n")
                        accepted += 1
                        function_counts[metadata.canonical_source] += 1
                        if "minimum_depth" in metadata.attributes:
                            depth_counts[metadata.attributes["minimum_depth"]] += 1
                        if "isolated_scan" in metadata.attributes:
                            scan_counts[str(metadata.attributes["isolated_scan"])] += 1
                        if accepted % 1000 == 0:
                            audit.db.commit()
                        if accepted == counts[partition]:
                            break
            if shift_quota and dict(function_counts) != {
                key: value for key, value in shift_quota.items() if value
            }:
                raise RuntimeError(
                    "Accepted shifts are not balanced according to registered quotas."
                )
            if depth_quota and dict(depth_counts) != {d: n for d, n in depth_quota.items() if n}:
                raise RuntimeError(
                    "Composition minimum-depth allocation differs from registered quotas."
                )
            report["accepted_counts"][partition] = accepted
            report["rejections"][partition] = dict(rejects)
            if shift_quota:
                report.setdefault("shift_function_counts", {})[partition] = dict(function_counts)
            report.setdefault("composition_depth_counts", {})[partition] = dict(depth_counts)
            report.setdefault("isolated_scan_counts", {})[partition] = dict(scan_counts)
            for path in (learner_path, sidecar_path):
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                report["checksums"][path.name] = digest.hexdigest()
            audit.db.commit()
        if report["accepted_counts"] != counts:
            raise RuntimeError("Accepted counts differ from the registered requested budgets.")
        report["status"] = "complete"
        return report
    finally:
        report["audit_counters"] = dict(audit.counters)
        report["source_counters"] = dict(getattr(source, "counters", {}))
        if source.domain == "deepcoder":
            unresolved_path = output / "semantic_unresolved.metadata.jsonl"
            unresolved_count = 0
            with unresolved_path.open("w") as handle:
                for canonical, signature, partition, valid in audit.db.execute(
                    "SELECT source,signature,partition,valid FROM unresolved ORDER BY source,signature,partition"
                ):
                    handle.write(
                        _json(
                            {
                                "canonical_source": canonical,
                                "input_signature": json.loads(signature),
                                "partition": partition,
                                "valid_probes": valid,
                                "reason": "Insufficient valid probes to exclude semantic equivalence.",
                            }
                        )
                        + "\n"
                    )
                    unresolved_count += 1
            report["semantic_audit"]["unresolved_cases"] = unresolved_count
            report["checksums"][unresolved_path.name] = hashlib.sha256(
                unresolved_path.read_bytes()
            ).hexdigest()
        audit.close()
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        (output / "manifest.sha256").write_text(
            hashlib.sha256(manifest_path.read_bytes()).hexdigest() + "  manifest.json\n"
        )

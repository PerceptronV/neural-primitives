"""Freeze the exact simulator/data method alongside generated diagnostic artefacts."""

import hashlib
import json
import shutil
from pathlib import Path


def freeze_sources(output):
    package = Path(__file__).resolve().parents[2]
    directories = [
        package / "environments/manipulation",
        package / "data/manipulation",
        package / "evaluation/manipulation",
        package / "models/manipulation",
        package / "common",
    ]
    hashes = {}
    snapshot = Path(output) / "source_snapshot"
    for directory in directories:
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(package)
            data = path.read_bytes()
            hashes[str(relative)] = hashlib.sha256(data).hexdigest()
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    (Path(output) / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

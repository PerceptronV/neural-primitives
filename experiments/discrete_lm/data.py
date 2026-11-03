"""Checksum-bound pretokenised FineWeb; downloads belong on local home storage."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

REPO = "kjj0/fineweb10B-gpt2"
REVISION = "889765ea1f903759787add96995d81171b632d0c"
FILES = [f"fineweb_train_{i:06d}.bin" for i in range(1, 5)] + ["fineweb_val_000000.bin"]
DEFAULT_ROOT = Path.home() / "language-regularisation-data" / "fineweb10B-gpt2"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def shard(path):
    header = np.fromfile(path, dtype="<i4", count=256)
    if len(header) != 256 or header[0] != 20240520 or header[1] != 1:
        raise ValueError(f"Invalid GPT-2 shard header: {path}: {header[:3]}")
    n = int(header[2])
    if n <= 0 or Path(path).stat().st_size != 1024 + 2 * n:
        raise ValueError(f"Truncated shard: {path}")
    return np.memmap(path, dtype="<u2", mode="r", offset=1024, shape=(n,))


def prepare(root):
    root = Path(root).expanduser().resolve()
    if (
        Path.home() not in root.parents
        or (Path.home() / "vincent-in-georgia").resolve() in root.parents
    ):
        raise ValueError("Dataset must live under local home, outside vincent-in-georgia")
    root.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?limit=1000"
    metadata = {x["path"]: x for x in json.load(urllib.request.urlopen(url, timeout=60))}
    entries = []
    for name in FILES:
        entry = metadata[name]
        expected = entry["lfs"]["oid"]
        path = root / name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            temporary = path.with_suffix(".download")
            request = urllib.request.Request(
                f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}?download=true",
                headers={"User-Agent": "language-regularisation-research"},
            )
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                temporary.open("wb") as f,
            ):
                while chunk := response.read(8 * 1024 * 1024):
                    f.write(chunk)
            if digest(temporary) != expected:
                raise ValueError(f"Download checksum mismatch: {name}")
            temporary.replace(path)
        if path.stat().st_size != entry["size"] or digest(path) != expected:
            raise ValueError(f"Existing shard checksum mismatch: {name}")
        tokens = shard(path)
        if int(tokens.max()) >= 50257:
            raise ValueError("Foreign tokenizer or corrupt token IDs")
        entries.append(
            {"name": name, "sha256": expected, "tokens": len(tokens), "bytes": entry["size"]}
        )
        print(f"verified {name}: {len(tokens)} tokens", flush=True)
    manifest = {"repo": REPO, "revision": REVISION, "tokenizer": "GPT-2", "files": entries}
    atomic_json(root / "manifest.json", manifest)
    return manifest


class TokenStream:
    """Sequential targets; sequence boundaries reset context, not token accounting."""

    def __init__(self, paths):
        self.parts = [shard(p) for p in paths]
        self.ends = np.cumsum([len(x) for x in self.parts]).tolist()

    def read(self, start, count):
        if start < 0 or count < 1 or start + count > self.ends[-1]:
            raise ValueError("Token stream exhausted; no implicit wrap or repetition")
        chunks = []
        while count:
            i = bisect.bisect_right(self.ends, start)
            offset = start - (self.ends[i - 1] if i else 0)
            n = min(count, len(self.parts[i]) - offset)
            chunks.append(np.asarray(self.parts[i][offset : offset + n]))
            start += n
            count -= n
        return np.concatenate(chunks).astype(np.int64)

    def batch(self, start, valid_tokens, batch_size, context):
        """Mask only the exact final-budget remainder, with fixed compiled shapes."""
        capacity = batch_size * context
        if not 0 < valid_tokens <= capacity:
            raise ValueError("Invalid valid-token count")
        buf = np.zeros(capacity + 1, dtype=np.int64)
        buf[: valid_tokens + 1] = self.read(start, valid_tokens + 1)
        x = buf[:-1].reshape(batch_size, context).copy()
        y = buf[1:].copy()
        y[valid_tokens:] = -100
        return x, y.reshape(batch_size, context)


def verify(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["repo"] != REPO or manifest["revision"] != REVISION:
        raise ValueError("Wrong corpus revision")
    if [x["name"] for x in manifest["files"]] != FILES:
        raise ValueError("Wrong shard set")
    for entry in manifest["files"]:
        path = root / entry["name"]
        if digest(path) != entry["sha256"] or len(shard(path)) != entry["tokens"]:
            raise ValueError(f"Corpus changed: {path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    prepare(parser.parse_args().root)

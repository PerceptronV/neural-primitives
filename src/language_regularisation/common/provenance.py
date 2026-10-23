"""Stable namespaces and auditable immutable run artefacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch


def seed_for(*parts: object) -> int:
    return int.from_bytes(
        hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:8], "big"
    ) % (2**31 - 1)


def module_hash(module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode())
        value = tensor.detach().cpu().contiguous()
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def jsonable(value):
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def environment():
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[3]), *args],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "source_sha": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "created_unix": time.time(),
    }


@contextmanager
def frozen_values(module, detach: bool):
    """Freeze numerical values, not the computation graph for meta-training."""
    before = module_hash(module)
    modes = {m: m.training for m in module.modules()}
    module.eval()
    try:
        with torch.no_grad() if detach else torch.enable_grad():
            yield module
    finally:
        for m, mode in modes.items():
            m.training = mode
        if module_hash(module) != before:
            raise RuntimeError("Producer values or buffers changed inside an acquisition trial")

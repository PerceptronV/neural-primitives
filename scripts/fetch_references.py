"""Recreate inspected source snapshots; no code from /tmp is needed to run the package."""

import argparse
import subprocess
from pathlib import Path

SOURCES = {
    "exedec": (
        "https://github.com/google-deepmind/exedec.git",
        "ef046ce2cc3fcd024e32f5dfe00e69700dac82ed",
    ),
    "neo": (
        "https://github.com/ahn-ml/learning-to-theorize.git",
        "a3bf1bc7fcea498f3edc5dcc5b812b537a2b6a10",
    ),
    "act": ("https://github.com/tonyzhaozh/act.git", "742c753c0d4a5d87076c8f69e5628c79a8cc5488"),
    "i2rt": (
        "https://github.com/i2rt-robotics/i2rt.git",
        "120c3c81400171174604e503943f8d1ebc891058",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    for name, (url, revision) in SOURCES.items():
        path = a.output / name
        if path.exists():
            head = subprocess.check_output(
                ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
            ).strip()
            if head != revision:
                raise ValueError(f"{path} exists at another revision; refusing to overwrite")
        else:
            subprocess.run(["git", "clone", url, str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
        print(name, revision)
    print(
        "NLI remains paper-based: no verified official implementation repository. See docs/references/nli.md."
    )


if __name__ == "__main__":
    main()

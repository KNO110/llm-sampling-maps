"""Install the evaluated SM89 presets in a disposable, unmodified b13171 clone."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import align_pools
import hybrid
import ple
import reserve
import rope
import shortlist
from apply import PARENT, REV, apply, replace


def install(tree: Path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode()

    if git("rev-parse", "HEAD").strip() != REV or git("status", "--porcelain"):
        raise ValueError("use a new, clean clone at the pinned revision")
    if (tree / ".lsm-lab.json").exists():
        raise ValueError("the checkout already contains lab modifications")
    apply(tree, gqa=True)
    for tool in (reserve, hybrid, align_pools, ple, rope, shortlist):
        tool.patch(tree)
    master = tree / PARENT / "ggml-cuda.cu"
    # Version 1 features 0..5 denote dense, grouped, folded, adaptive,
    # hybrid and compact guarded readback respectively.
    master.write_text(replace(master.read_text(), "return 0x107;", "return 0x13f;"))
    changed = set(git("diff", "--name-only").splitlines())
    changed.update(git("ls-files", "--others", "--exclude-standard").splitlines())
    changed.discard(".lsm-lab.json")
    paths = sorted(changed)
    manifest = {
        "revision": REV,
        "features": 0x13F,
        "files": {n: hashlib.sha256((tree / n).read_bytes()).hexdigest() for n in paths},
    }
    (tree / ".lsm-tree.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Combined CUDA tree", len(paths), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    install(p.parse_args().tree.resolve())

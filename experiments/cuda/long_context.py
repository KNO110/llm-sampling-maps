"""Install the measured six-query CUDA attention profile on a clean b13171 clone."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import lean
import occupancy
import peel
import rescale
import reserve
import shortlist
import values
from apply import PARENT, REV, apply, replace

PROFILE = 33603643


def install(tree: Path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode()

    if git("rev-parse", "HEAD").strip() != REV or git("status", "--porcelain"):
        raise ValueError("use a new dedicated b13171 checkout")
    apply(tree, gqa=True)
    reserve.patch(tree)
    shortlist.patch(tree)
    lean.patch(tree, keys=1, values=4)
    for tool in (values, rescale, peel, occupancy):
        tool.patch(tree)
    source = tree / PARENT / "ggml-cuda.cu"
    code = replace(source.read_text(), "return 0x107;", "return 0x123;")
    source.write_text(
        code
        + f"""
extern "C" __attribute__((visibility("default"))) int lsm_shared_attention_profile() {{
    return {PROFILE};
}}
"""
    )
    names = set(git("diff", "--name-only").splitlines())
    names.update(git("ls-files", "--others", "--exclude-standard").splitlines())
    names.discard(".lsm-lab.json")
    record = {
        "revision": REV,
        "flags": PROFILE,
        "features": 0x123,
        "files": {n: hashlib.sha256((tree / n).read_bytes()).hexdigest() for n in sorted(names)},
    }
    (tree / ".lsm-tree.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    install(p.parse_args().tree.resolve())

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


def install(tree: Path, wide=False):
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
    if wide:
        import expert_fusion
        import qsa_selection
        import route_channels
        import shape_dispatch
        import whole_batch

        for tool in (whole_batch, route_channels, expert_fusion, shape_dispatch):
            tool.patch(tree)
        # A plain increase of the width limit fails the singleton comparison.
        # Advertise the named wide profile only after all dispatches are present.
        record = tree / ".lsm-tree.json"
        manifest = json.loads(record.read_text())
        master.write_text(replace(master.read_text(), "return 0x17f;", "return 0x1ff;"))
        manifest["features"] = 0x1FF
        manifest["files"][PARENT + "ggml-cuda.cu"] = hashlib.sha256(master.read_bytes()).hexdigest()
        record.write_text(json.dumps(manifest, indent=2) + "\n")
        qsa_selection.patch(tree, vector_only=True)
        master.write_text(
            master.read_text()
            + """
extern "C" __attribute__((visibility("default"))) int lsm_qwen4_vector_profile() {
    return 1770979363;
}
"""
        )
        manifest = json.loads(record.read_text())
        manifest["files"][PARENT + "ggml-cuda.cu"] = hashlib.sha256(master.read_bytes()).hexdigest()
        record.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Combined CUDA tree", len(paths), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    install(args.tree.resolve(), args.wide)

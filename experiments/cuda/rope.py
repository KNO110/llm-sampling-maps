"""Use the single-token reduction geometry in the fused Qwen4 RMSNorm and RoPE."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from apply import PARENT, REV, replace


def patch(tree: Path) -> None:
    rel = PARENT + "rope.cu"
    path = tree / rel
    expected = subprocess.check_output(["git", "-C", str(tree), "show", REV + ":" + rel])
    if path.read_bytes() != expected or not (tree / ".lsm-lab.json").exists():
        raise ValueError("use the pinned hybrid lab with an unmodified RoPE kernel")
    text = replace(
        path.read_text(), '#include "rope.cuh"', '#include "rope.cuh"\n#include "lsm_mode.cuh"'
    )
    # A CUDA grid still covers all sequences. Only block geometry changes.
    # For 256 channels the 64-thread path would square four values per
    # thread before the first exchange. The singleton squares just one.
    original = "    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 8 * WARP_SIZE) {"
    code = replace(
        text,
        original,
        """    const bool single_geometry = (lsm_flags() & 8388608) && ncols == 256 &&
        nchannels >= 2 && nchannels <= 8 && nsamples == 1;
    if (single_geometry) {
        if (is_neox && !is_mrope) {
            launch_block(std::integral_constant<int, 256>{}, std::false_type{});
        } else {
            launch_block(std::integral_constant<int, 256>{}, std::true_type{});
        }
    } else"""
        + original[3:],
    )
    path.write_text(code)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

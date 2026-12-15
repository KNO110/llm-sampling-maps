"""Use the MMVF channel grid for separate Qwen4 single-column reductions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from apply import PARENT, REV

CHANNELS = """
        if (lsm_flags() & 536870912) {
            // x and y have one contiguous set of columns. A channel points
            // at the original column base. All channels see weight channel 0.
            ggml_tensor x=*src1, y=*dst;
            x.ne[1]=y.ne[1]=1;
            x.ne[2]=y.ne[2]=ne11;
            x.nb[2]=src1->nb[1];
            y.nb[2]=dst->nb[1];
            ggml_cuda_mul_mat_vec_f(ctx,src0,&x,nullptr,&y);
            return false;
        }
"""


def patch(tree: Path):
    profile = json.loads((tree / ".lsm-tree.json").read_text())
    if profile["revision"] != REV or profile["features"] != 0x17F:
        raise ValueError("use a separate wide hybrid checkout")
    key = PARENT + "ggml-cuda.cu"
    path = tree / key
    if hashlib.sha256(path.read_bytes()).hexdigest() != profile["files"][key]:
        raise ValueError("unexpected changes to CUDA dispatch")
    text = path.read_text()
    marker = "        for (int j=0;j<ne11;++j) {\n            ggml_tensor x=*src1, y=*dst;"
    if text.count(marker) != 2:
        raise ValueError("expected separate BF16 and router dispatches")
    path.write_text(text.replace(marker, CHANNELS + marker))
    profile["files"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
    profile["routing_channels"] = True
    (tree / ".lsm-tree.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

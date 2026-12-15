"""Preserve the singleton routed gate/up fusion for independent Qwen4 samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from apply import PARENT, REV, replace


def patch(tree: Path):
    profile = json.loads((tree / ".lsm-tree.json").read_text())
    if profile["revision"] != REV or profile["features"] != 0x17F:
        raise ValueError("use a dedicated wide hybrid tree")
    key = PARENT + "fusion.cu"
    original = subprocess.check_output(["git", "-C", str(tree), "show", REV + ":" + key])
    if original != (tree / key).read_bytes():
        raise ValueError("unrecognized fusion source")
    source = original.decode()
    marker = "    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {"
    before = """
    // The sample path calls the singleton dispatch with one column per
    // sample. This guard never enables larger column counts in stock MMVQ.
    if ((lsm_flags() & 1073741824) && (lsm_flags() & 65536) &&
        tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > 8 && dst->ne[2] <= 24 &&
        src0->type == GGML_TYPE_IQ4_XS && src0->ne[0] == 2048 && src0->ne[1] == 512 &&
        src0->ne[2] == 256 && src0->ne[3] == 1 && src1->ne[2] == dst->ne[2] &&
        src1->ne[3] == 1 && dst->ne[3] == 1) {
        return use_mul_mat_vec_q;
    }

"""
    source = '#include "ggml.h"\n#include "lsm_mode.cuh"\n' + replace(
        source, marker, before + marker
    )
    mmvq = PARENT + "mmvq.cu"
    code = (tree / mmvq).read_text()
    if hashlib.sha256(code.encode()).hexdigest() != profile["files"][mmvq]:
        raise ValueError("unexpected MMVQ source")
    marker = "    const bool independent_samples = ids && !fusion && ne12==ne2"
    code = replace(
        code,
        marker,
        """    const bool independent_gate = fusion && (lsm_flags() & 1073741824) &&
        src0->type==GGML_TYPE_IQ4_XS && ne00==2048 && ne01==512 && ne02==256 &&
        fusion->gate && !fusion->shared_up && !fusion->x_bias && !fusion->gate_bias &&
        !fusion->x_scale && !fusion->gate_scale;
    const bool independent_samples = ids && (!fusion || independent_gate) && ne12==ne2""",
    )
    marker = "GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));"
    code = replace(code, marker, marker.replace("!ids ||", "!ids || independent_samples ||"))
    for path, data in ((key, source), (mmvq, code)):
        (tree / path).write_text(data)
        profile["files"][path] = hashlib.sha256(data.encode()).hexdigest()
    profile["independent_gate"] = True
    (tree / ".lsm-tree.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

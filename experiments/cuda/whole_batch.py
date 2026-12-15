"""Extend the per-sample Qwen4 projections to one forward with up to 24 samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from apply import PARENT, REV, replace


def patch(tree: Path):
    profile = json.loads((tree / ".lsm-tree.json").read_text())
    if profile["revision"] != REV or profile["features"] != 0x13F:
        raise ValueError("use the combined baseline in a separate clean checkout")
    for path, digest in profile["files"].items():
        if hashlib.sha256((tree / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unrecognized changes to {path}")
    base = tree / PARENT
    edits = {
        base / "ggml-cuda.cu": (
            ("return 0x13f;", "return 0x17f;"),
            ("ne11<=8 && ne02==1 && ne03==1", "ne11<=24 && ne02==1 && ne03==1"),
            ("ne11<=8 && src0->type==GGML_TYPE_F32", "ne11<=24 && src0->type==GGML_TYPE_F32"),
            ("ne2<=8 && !scale_fold", "ne2<=24 && !scale_fold"),
        ),
        base / "top-k-mask.cu": (("top_k->ne[1]<=8", "top_k->ne[1]<=24"),),
        base / "rope.cu": (("nchannels <= 8 && nsamples", "nchannels <= 24 && nsamples"),),
        tree / "src/models/qwen4exp.cpp": (("ubatch.n_seqs_unq<=8", "ubatch.n_seqs_unq<=24"),),
        base / "mmvq.cu": (
            (
                "    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);",
                """    // The widened path constructs single-column commands with a sample
    // dimension. Never send a larger column count to the stock dispatch.
    const bool independent_samples = ids && !fusion && ne12==ne2 && ne2>1 && ne2<=24 &&
        ne03==1 && ne13==1 && ne3==1 && (lsm_flags() & 65536) &&
        (src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_IQ4_XS);
    GGML_ASSERT(!ids || independent_samples || ne12 <= MMVQ_MAX_BATCH_SIZE);""",
            ),
            (
                "if (ids && ncols_dst>1 && ncols_dst<=8 && ne03==1 && ne3==1 &&",
                "if (independent_samples || (ids && ncols_dst>1 && ncols_dst<=8 && ne03==1 && ne3==1 &&",
            ),
            (
                "src0->type==GGML_TYPE_IQ4_XS)) {\n        GGML_ASSERT(ids_stride",
                "src0->type==GGML_TYPE_IQ4_XS))) {\n        GGML_ASSERT(ids_stride",
            ),
        ),
    }
    for path, pairs in edits.items():
        text = path.read_text()
        for before, after in pairs:
            text = replace(text, before, after)
        path.write_text(text)
        profile["files"][path.relative_to(tree).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    profile["features"] = 0x17F
    (tree / ".lsm-tree.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

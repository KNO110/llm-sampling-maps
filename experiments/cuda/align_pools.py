"""Normalize the QSA list geometry of equal-length, single-query branches."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from apply import HERE, PARENT, REV, replace


def patch(tree):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode()

    if git("rev-parse", "HEAD").strip() != REV:
        raise ValueError("use the pinned b13171 hybrid lab checkout")
    name = "src/models/qwen4exp.cpp"
    path = tree / name
    original = git("show", REV + ":" + name)
    if path.read_text() != original:
        raise ValueError("unexpected changes to Qwen4 source")
    marker = "    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;"
    code = replace(
        original,
        marker,
        """
    // In this lab equal text histories are stored in consecutive per-sequence
    // ranges of a unified pool list. Recover one sequence's padded capacity.
    uint32_t per_sequence = n_pool;
    if (ubatch.n_seqs_unq>1 && ubatch.n_seqs_unq<=8 && ubatch.n_tokens==ubatch.n_seqs_unq &&
        llm_graph_input_kpool::sel_group(cparams,ubatch)==1) {
        const uint32_t b=ubatch.n_seqs_unq;
        per_sequence=GGML_PAD((n_pool+b-1)/b,64u);
    }
    inp->n_sel=kpool*std::min<uint32_t>(per_sequence, hparams.indexer_top_k/kpool)+kpool-1;
""",
    )
    marker = (
        "    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);"
    )
    code = replace(code, marker, "    const int64_t n_top_pool = inp_kpool->n_sel / kpool;")
    device = tree / PARENT / "lsm_qsa.cuh"
    text = (HERE / "lsm_qsa.cuh").read_text()
    if device.read_text() != text:
        raise ValueError("the base hybrid extension is required")
    text = replace(
        text,
        "    int rank = 0;",
        """    const bool present=p>=0 && p<n && scores[p]>-INFINITY;
    int rank = 0;""",
    )
    marker = "        const bool before = j < top && (other < p || (other == p && j < i));"
    text = replace(
        text,
        marker,
        """
        const bool present_other=other>=0 && other<n && scores[other]>-INFINITY;
        const bool order=other<p || (other==p && j<i);
        const bool before = j<top && (gridDim.y==1 || present==present_other ? order : present_other);
""",
    )
    path.write_text(code)
    device.write_text(text)
    print("equal-depth QSA layout applied")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

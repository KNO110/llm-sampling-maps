"""Apply the opt-in lab profile to a disposable, pinned llama.cpp clone."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REV = "88405c1afe4557e6e90e078650d94d61a3a568aa"
PARENT = "ggml/src/ggml-cuda/"
HERE = Path(__file__).resolve().parent
MODE = """
#include "lsm_mode.cuh"
#include "lsm_routes.cuh"

extern "C" __attribute__((visibility("default"))) int lsm_tree_features() {
    return 0x101;
}

extern "C" __attribute__((visibility("default"))) int lsm_lab_mode(int value) {
    static thread_local int profile;
    const int previous = profile;
    if (value >= 0)
        profile = value;
    return previous;
}
"""
ROUTE = """
    if (cc == GGML_CUDA_CC_ADA_LOVELACE && !scale_fold && lsm_dense(src0, src1, dst)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, nullptr);
        return false;
    }
"""
DISPATCH = (
    """
    if (!ids && !fusion && lsm_dense(src0, src1, dst)) {
        GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_ADA_LOVELACE);
        const auto * xx = reinterpret_cast<const block_q8_1 *>(src1_q8_1.get());
        if (src0->type == GGML_TYPE_Q4_K && (lsm_flags() & 128)) {
            ggml_cuda_pool_alloc<char> temp(ctx.pool(), ne11*(ne00/16)*(sizeof(int4)+sizeof(lsm_aux8)));
            return lsm_tile_product(src0->data, xx, dst_d, ne00, ne01, ne11, s01, s11, s1, temp.get(), stream);
        }
        switch (src0->type) {
"""
    + "".join(
        f"            case GGML_TYPE_{t}: return lsm_dense_rows<GGML_TYPE_{t}>(src0->data, xx, dst_d, ne00, ne01, ne11, s01, s11, s1, stream);\n"
        for t in ("Q4_K", "Q5_K", "Q6_K", "Q8_0")
    )
    + """
            default: GGML_ABORT("unsupported LSM type");
        }
    }
"""
)


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}")
    return text.replace(old, new)


def transform(files):
    master = files["ggml-cuda.cu"]
    declaration = "static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx,"
    master = replace(master, declaration, MODE + "\n" + declaration)
    marker = (
        "    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);"
    )
    master = replace(master, marker, ROUTE + marker)
    marker = "    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n    if ((src1->type"
    files["ggml-cuda.cu"] = replace(
        master, marker, "    lsm_observe_routes(ctx, src0, ids);\n" + marker
    )
    vec = files["mmvq.cu"]
    marker = "void ggml_cuda_mul_mat_vec_q(\n"
    vec = replace(
        vec,
        marker,
        '#include "lsm_mode.cuh"\n#include "lsm_rows.cuh"\n#include "lsm_tile.cuh"\n#include "lsm_bench.cuh"\n\n'
        + marker,
    )
    marker = "    mul_mat_vec_q_switch_type(\n        src0->data, src0->type, src1_q8_1.get(),"
    files["mmvq.cu"] = replace(vec, marker, DISPATCH + marker)
    attn = files["fattn-common.cuh"]
    attn = replace(attn, '#include "common.cuh"', '#include "common.cuh"\n#include "lsm_mode.cuh"')
    # Only the cost model for choosing a reduction split sees one sequence.
    # Grid, scratch buffers and K/V pointers retain the true sequence count.
    attn = replace(
        attn,
        "const int nblocks_total = ntiles_dst * parallel_blocks_test;",
        """const bool lsm_fix = Q->ne[1] == 1 && Q->ne[3] > 1 && (lsm_flags() & 2);
            const int per_row = lsm_fix ? ntiles_dst / Q->ne[3] : ntiles_dst;
            const int nblocks_total = per_row * parallel_blocks_test;""",
    )
    files["fattn-common.cuh"] = attn
    for name in (
        "lsm_mode.cuh",
        "lsm_rows.cuh",
        "lsm_routes.cuh",
        "lsm_warp.cuh",
        "lsm_bench.cuh",
        "lsm_pairs.cuh",
        "lsm_q6.cuh",
        "lsm_tile.cuh",
    ):
        files[name] = (HERE / name).read_text(encoding="utf-8")
    return files


def apply(tree, windows_sm86=False, gqa=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode("utf-8")

    if (
        git("rev-parse", "HEAD").strip() != REV
        or Path(git("rev-parse", "--show-toplevel").strip()).resolve() != tree
    ):
        raise ValueError("use a dedicated b13171 clone")
    target = tree / PARENT
    record = tree / ".lsm-lab.json"
    previous = json.loads(record.read_text()) if record.exists() else {}
    names = ("ggml-cuda.cu", "mmvq.cu", "fattn-common.cuh")
    if gqa:
        names += ("fattn-vec.cuh",)
    base = {k: git("show", REV + ":" + PARENT + k) for k in names}
    output = transform(base.copy())
    if gqa:
        from grouped import patch

        patch(output)
        output["ggml-cuda.cu"] = replace(output["ggml-cuda.cu"], "return 0x101;", "return 0x107;")
        output["lsm_key_reduce.cuh"] = (HERE / "lsm_key_reduce.cuh").read_text(encoding="utf-8")
    elif "fattn-vec.cuh" in previous:
        raise ValueError("use a separate clone or pass --gqa")
    if windows_sm86:
        # A separate laptop compatibility probe. This never changes the
        # architecture or compiler flags of the SM89 production experiment.
        for key in output:
            output[key] = (
                output[key]
                .replace('__attribute__((visibility("default")))', "__declspec(dllexport)")
                .replace("== GGML_CUDA_CC_ADA_LOVELACE && !scale_fold", "== 860 && !scale_fold")
                .replace(
                    "devices[ctx.device].cc == GGML_CUDA_CC_ADA_LOVELACE);",
                    "devices[ctx.device].cc == 860);",
                )
                .replace(
                    'extern "C" int lsm_lab_mode',
                    'extern "C" __declspec(dllexport) int lsm_lab_mode',
                )
            )
    for name in output:
        path = target / name
        if path.is_symlink() or path.resolve().parent != target.resolve():
            raise ValueError("unexpected source path")
        if (
            path.exists()
            and path.read_text(encoding="utf-8") != base.get(name)
            and (hashlib.sha256(path.read_bytes()).hexdigest() != previous.get(name))
        ):
            raise ValueError(f"refusing to overwrite local edits to {name}")
    digests = {}
    for name, value in output.items():
        path = target / name
        data = value.encode("utf-8")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    record.write_text(json.dumps(digests, sort_keys=True, indent=2) + "\n")
    print(record.read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    p.add_argument("--windows-sm86", action="store_true")
    p.add_argument("--gqa", action="store_true")
    args = p.parse_args()
    apply(args.tree.resolve(), args.windows_sm86, args.gqa)

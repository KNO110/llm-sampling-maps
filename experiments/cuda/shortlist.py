"""Enable a caller-supplied top-20 output buffer in a separate Linux lab build."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from apply import HERE, REV, replace

CONSUMER = """
extern "C" int lsm_cuda_scores(ggml_backend_t,const ggml_tensor *,int,int,int32_t *,float *);

struct lsm_request {
    int rows = 0;
    int32_t * tokens = nullptr;
    float * values = nullptr;
    int status = 0;
};
static thread_local lsm_request lsm_target;

extern "C" __attribute__((visibility("default"))) int lsm_begin_scores(
    int rows,int32_t * tokens,float * values) {
    if (lsm_target.rows || rows<1 || rows>64 || !tokens || !values)
        return 0;
    lsm_target={rows,tokens,values,0};
    return 1;
}

extern "C" __attribute__((visibility("default"))) int lsm_end_scores() {
    int status=lsm_target.status;
    lsm_target={};
    return status;
}

"""
RECEIVE = """
                // The explicit consumer requests candidates only. Multi-ubatch
                // outputs and all exceptional rows use the ordinary host path.
                if (lsm_target.rows && n_outputs_prev==0 && n_outputs==n_outputs_all &&
                    n_outputs==lsm_target.rows && !cparams.embeddings && !cparams.embeddings_nextn) {
                    lsm_target.status=lsm_cuda_scores(backend_res,t_logits,n_vocab,n_outputs,
                                                      lsm_target.tokens,lsm_target.values);
                }
                if (lsm_target.status!=1)
                    ggml_backend_tensor_get_async(backend_res,t_logits,logits_out,0,n_outputs*n_vocab*sizeof(float));
"""


def patch(tree):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode("utf-8")

    if git("rev-parse", "HEAD").strip() != REV or not (tree / ".lsm-lab.json").exists():
        raise ValueError("use a dedicated CUDA lab checkout")
    cuda = tree / "ggml/src/ggml-cuda"
    source = cuda / "ggml-cuda.cu"
    marker = '#include "lsm_mode.cuh"'
    inc = '#include "lsm_shortlist.cuh"'
    if inc not in source.read_text():
        source.write_text(replace(source.read_text(), marker, marker + "\n" + inc))
    (cuda / "lsm_shortlist.cuh").write_bytes((HERE / "lsm_shortlist.cuh").read_bytes())
    for name in ("src/CMakeLists.txt", "src/llama-context.cpp"):
        path = tree / name
        text = git("show", REV + ":" + name)
        if name.endswith(".cpp"):
            marker = "int llama_context::decode(const llama_batch_ext & batch_inp) {"
            desired = replace(text, marker, CONSUMER + marker)
            marker = "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));"
            desired = replace(desired, marker, RECEIVE)
        else:
            marker = "target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)"
            desired = replace(
                text, marker, marker + "\ntarget_link_libraries(llama PRIVATE ggml-cuda)"
            )
        if path.read_text() not in (text, desired):
            raise ValueError(f"unrecognized source edits in {name}")
        if path.read_text() != desired:
            path.write_text(desired)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    patch(p.parse_args().tree.resolve())

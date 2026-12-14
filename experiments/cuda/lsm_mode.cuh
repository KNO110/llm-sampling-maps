#pragma once

// Host-side switches for a controlled SM89 experiment. The default profile
// uses the pinned dispatch. A process should use a single active profile per
// context. CUDA graph replays reuse the configuration at capture time.
extern "C" int lsm_lab_mode(int value);

static inline int lsm_flags() {
    return lsm_lab_mode(-1);
}

static inline bool lsm_dense(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * out) {
    if (!(lsm_flags() & 1) || x->ne[1] < 2 || x->ne[1] > 64 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            out->ne[2] != 1 || out->ne[3] != 1 || x->type != GGML_TYPE_F32 ||
            out->type != GGML_TYPE_F32 || out->ne[1] != x->ne[1]) {
        return false;
    }
    switch (w->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

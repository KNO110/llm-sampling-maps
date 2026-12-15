#pragma once

// A warp determines the sorted rank of one selected pool, then emits its
// four cells. Comparisons are integer-only. Equal picks retain input order.
// This is the single-query-per-list Qwen4 decode path.
template <class T>
static __global__ void lsm_rank_pools(const int32_t* picks, const float* scores,
                                      const int32_t* blocks, const int32_t* tail, T* out, int top,
                                      int n, int cells, int size, int pick_pitch, int score_pitch,
                                      int block_pitch, int tail_pitch, int dest_pitch) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int i = blockIdx.x * 4 + tid / 32;

    ggml_cuda_pdl_sync();
    picks += row * pick_pitch;
    scores += row * score_pitch;
    tail += row * tail_pitch;
    out += row * dest_pitch;

    if (blockIdx.x == gridDim.x - 1) {
        for (int p = tid + 4 * top; p < size; p += blockDim.x) {
            int cell = p < 4 * top + 3 ? tail[p - 4 * top] : -1;
            if (cell < 0 || cell >= cells)
                cell = -1;
            if constexpr (std::is_same_v<T, int32_t>)
                out[p] = cell;
            else
                out[p] = ggml_cuda_cast<T>(cell < 0 ? -INFINITY : 0.0f);
        }
        return;
    }
    if (i >= top)
        return;
    const int p = picks[i];
    int rank = 0;
    for (int base = 0; base < top; base += 32) {
        int j = base + lane;
        int other = j < top ? picks[j] : 0;
        const bool before = j < top && (other < p || (other == p && j < i));
        rank += __popc(__ballot_sync(0xffffffffu, before));
    }
    if (lane < 4) {
        int cell = (p >= 0 && p < n && scores[p] > -INFINITY) ? blocks[p * block_pitch + lane] : -1;
        if (cell < 0 || cell >= cells)
            cell = -1;
        if constexpr (std::is_same_v<T, int32_t>)
            out[rank * 4 + lane] = cell;
        else
            out[rank * 4 + lane] = ggml_cuda_cast<T>(cell < 0 ? -INFINITY : 0.0f);
    }
}

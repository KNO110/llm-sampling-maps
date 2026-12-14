#pragma once

// Explicit input/output device pointers for the isolated laboratory test.
// No model data is exposed. Run only on one device in a separate process.
extern "C" __attribute__((visibility("default"))) int lsm_projection(
    int kind, int inner, int rows, int cols, int method, int reps, const void * w,
    const void * inputs, float * result, float * milliseconds) {
    const auto type = static_cast<ggml_type>(kind);
    if (!w || !inputs || !result || !milliseconds || rows < 1 || rows > 262144 ||
        inner < 256 || inner > 65536 || inner % 256 || cols < 1 || cols > 64 ||
        reps < 1 || reps > 10000 || (method == -1 && cols > 8))
        return -1;
    if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
        type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0)
        return -2;
    const int ws = inner / ggml_blck_size(type);
    const int xs = inner / QK8_1;
    const auto * x = static_cast<const block_q8_1 *>(inputs);
    const int saved = lsm_lab_mode(std::max(0, method));
    cudaStream_t stream;
    cudaEvent_t a, b;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    void * temp = nullptr;
    if (method > 0 && (method & 128) && type == GGML_TYPE_Q4_K)
        CUDA_CHECK(cudaMalloc(&temp, size_t(cols)*(inner/16)*(sizeof(int4)+sizeof(lsm_aux8))));
    auto launch = [&]() {
        if (temp)
            return lsm_tile_product(w,x,result,inner,rows,cols,ws,xs,rows,temp,stream);
        if (method <= 0) {
            // Pass the same layout as the original dense 2D dispatcher.
            const int stride = method == 0 ? 1 : cols;
            for (int j = 0; j < cols; j += stride) {
                mul_mat_vec_q_switch_type(w,type,x + j*xs,nullptr,{},result+j*rows,
                    inner,rows,stride,ws,xs,rows,1,1,1,ws*rows,xs*stride,rows*stride,
                    1,1,ws*rows,xs*stride,rows*stride,0,stream);
            }
            return;
        }
        switch (type) {
            case GGML_TYPE_Q4_K: return lsm_dense_rows<GGML_TYPE_Q4_K>(w,x,result,inner,rows,cols,ws,xs,rows,stream);
            case GGML_TYPE_Q5_K: return lsm_dense_rows<GGML_TYPE_Q5_K>(w,x,result,inner,rows,cols,ws,xs,rows,stream);
            case GGML_TYPE_Q6_K: return lsm_dense_rows<GGML_TYPE_Q6_K>(w,x,result,inner,rows,cols,ws,xs,rows,stream);
            case GGML_TYPE_Q8_0: return lsm_dense_rows<GGML_TYPE_Q8_0>(w,x,result,inner,rows,cols,ws,xs,rows,stream);
            default: GGML_ABORT("unsupported projection");
        }
    };
    launch();
    CUDA_CHECK(cudaEventRecord(a,stream));
    for (int i = 0; i < reps; ++i)
        launch();
    CUDA_CHECK(cudaEventRecord(b,stream));
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(milliseconds,a,b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (temp)
        CUDA_CHECK(cudaFree(temp));
    lsm_lab_mode(saved);
    return 0;
}

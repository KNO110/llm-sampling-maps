#pragma once

#include <algorithm>
#include <cstring>
#include <ggml-backend.h>
#include <pybind11/pybind11.h>
#include <string>
#include <string_view>
#include <vector>

namespace lsm::llama_backend {

// Temporary operator data stays in memory. An evaluation callback can break
// a fusion, so this diagnostic is never used for a throughput measurement.
class LayerProbe {
    struct Frame {
        std::string name;
        std::string op;
        std::string type;
        int64_t cols;
        std::vector<char> first;
    };
    int mode = 0;
    int qsa_index = 0;
    std::string boundary;
    std::vector<Frame> frames;

    bool selected(const ggml_tensor* t) const {
        if (!mode || frames.size() >= 7500 || t->op == GGML_OP_NONE || ggml_nelements(t) <= 0)
            return false;
        std::string_view name(t->name);
        if (mode == 1)
            return name.starts_with("l_last") || name.starts_with("result");
        if (mode == 2)
            return !name.empty() && !name.starts_with("node_");
        if (mode == 4)
            return name == boundary || name.starts_with("l_last");
        if (mode == 5)
            return t->op == GGML_OP_FLASH_ATTN_EXT && t->src[5];
        return true;
    }

    // Normalize physical cell addresses in a unified cache before comparing
    // the first branch. Copy only diagnostic data and never persist activations.
    void qsa(ggml_tensor* dst) {
        const auto suffix = "-" + std::to_string(qsa_index++);
        const auto* rows = dst->src[5];
        const auto* query = dst->src[0];
        const auto* mask = dst->src[3];
        if (!mask || query->ne[1] != 1 || rows->type != GGML_TYPE_I32 || rows->ne[0] <= 0 ||
            rows->ne[0] > 32768 || rows->nb[0] != sizeof(int32_t))
            return;
        std::vector<int32_t> indices(rows->ne[0]);
        ggml_backend_tensor_get(rows, indices.data(), 0, indices.size() * sizeof(int32_t));
        auto capture = [&](std::string name, const ggml_tensor* t, int64_t n, size_t pitch,
                           bool gather) {
            const auto part = ggml_row_size(t->type, t->ne[0]);
            const auto extent = ggml_nbytes(t);
            if (n <= 0 || n > 1024 || !extent || extent > (size_t(128) << 20))
                return;
            const size_t total = size_t(n) * part * (gather ? indices.size() : 1);
            if (total > (size_t(64) << 20))
                return;
            std::vector<char> input(extent);
            ggml_backend_tensor_get(t, input.data(), 0, extent);
            Frame frame{name + suffix, "QSA", ggml_type_name(t->type), int64_t(n * part),
                        std::vector<char>(total)};
            for (size_t i = 0; i < (gather ? indices.size() : 1); ++i) {
                if (gather && (indices[i] < 0 || indices[i] >= t->ne[1]))
                    continue;
                const size_t offset = gather ? size_t(indices[i]) * t->nb[1] : 0;
                for (int64_t h = 0; h < n; ++h) {
                    if (offset + h * pitch + part > extent)
                        return;
                    std::memcpy(frame.first.data() + (i * n + h) * part,
                                input.data() + offset + h * pitch, part);
                }
            }
            frames.push_back(std::move(frame));
        };
        capture("query", query, query->ne[2], query->nb[2], false);
        capture("mask", mask, 1, 0, false);
        for (int k : {1, 2}) {
            const auto* t = dst->src[k];
            capture(k == 1 ? "key" : "value", t, t->ne[2], t->nb[2], true);
        }
        capture("attended", dst, dst->ne[1], dst->nb[1], false);
    }

  public:
    void begin(int level) {
        frames.clear();
        mode = level;
        qsa_index = 0;
    }

    void cut(const std::string& name) {
        boundary = name;
        begin(4);
    }

    static bool collect(ggml_tensor* t, bool ask, void* user) {
        auto& self = *static_cast<LayerProbe*>(user);
        if (ask)
            return self.selected(t);
        if (!self.selected(t) || !t->data || !t->buffer)
            return true;
        if (self.mode == 5) {
            self.qsa(t);
            return true;
        }
        const size_t size =
            std::min({size_t(32768), ggml_nbytes(t), size_t(ggml_row_size(t->type, t->ne[0]))});
        Frame frame{t->name, ggml_op_name(t->op), ggml_type_name(t->type), t->ne[0],
                    std::vector<char>(size)};
        if (size)
            ggml_backend_tensor_get(t, frame.first.data(), 0, size);
        self.frames.push_back(std::move(frame));
        return true;
    }

    pybind11::list finish() {
        mode = 0;
        pybind11::list out;
        for (const auto& frame : frames)
            out.append(
                pybind11::make_tuple(frame.name, frame.op, frame.type, frame.cols,
                                     pybind11::bytes(frame.first.data(), frame.first.size())));
        frames.clear();
        return out;
    }
};
} // namespace lsm::llama_backend

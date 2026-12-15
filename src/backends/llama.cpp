#include "deferred_lanes.hpp"
#include "guarded_top.hpp"
#include "lanes.hpp"
#include "sampling_maps/core.hpp"
#include "sequence_cache.hpp"
#include "stream_state.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ggml-backend.h>
#include <limits>
#include <llama.h>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string_view>
#include <utility>
#ifdef LSM_LAYER_PROBE
#include "layer_probe.hpp"
#endif
namespace py = pybind11;
#ifdef LSM_CUDA_SHORTLIST
extern "C" int lsm_begin_scores(int, int32_t*, float*);
extern "C" int lsm_end_scores();
#endif
namespace {
using namespace lsm;
using Tokens = std::vector<llama_token>;
using Head = std::pair<Tokens, std::vector<float>>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
ggml_type cache_type(const std::string& s) {
    if (s == "f16")
        return GGML_TYPE_F16;
    if (s == "q8_0")
        return GGML_TYPE_Q8_0;
    if (s == "q4_0")
        return GGML_TYPE_Q4_0;
    throw std::invalid_argument("unsupported KV type");
}
void init(const std::string& path) {
    static std::once_flag once;
    std::call_once(once, [&] {
        if (!path.empty())
            ggml_backend_load_all_from_path(path.c_str());
        check(ggml_backend_dev_count() > 0,
              "no linked backends, set LSM_LLAMA_LIB to the trusted library directory");
        llama_backend_init();
    });
}
static py::bytes decode_tokens(const llama_vocab* vocab, const Tokens& ids) {
    std::string result;
    std::vector<char> buf(256);
    for (int id : ids) {
        check(id >= 0 && id < llama_vocab_n_tokens(vocab), "bad token id");
        if (llama_vocab_is_eog(vocab, id))
            break;
        int n = llama_token_to_piece(vocab, id, buf.data(), int(buf.size()), 0, false);
        if (n < 0) {
            buf.resize(size_t(-n));
            n = llama_token_to_piece(vocab, id, buf.data(), int(buf.size()), 0, false);
        }
        check(n >= 0, "cannot decode token");
        // Some vocabularies mark reasoning delimiters as control tokens.
        // Keep only these delimiters when normal text decoding suppresses them.
        if (n == 0) {
            const char* text = llama_vocab_get_text(vocab, id);
            if (text &&
                (std::string_view(text) == "<think>" || std::string_view(text) == "</think>")) {
                result.append(text);
            }
        }
        result.append(buf.data(), size_t(n));
    }
    return py::bytes(result);
}
class Vocabulary {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};

  public:
    Vocabulary(const std::string& path, const std::string& libdir) {
        init(libdir);
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        model.reset(llama_model_load_from_file(path.c_str(), params));
        check(bool(model), "tokenizer load failed");
    }
    py::bytes decode(const Tokens& ids) const {
        return decode_tokens(llama_model_get_vocab(model.get()), ids);
    }
};
class Model {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    Sampler chain{nullptr, llama_sampler_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr,
                                                                            llama_batch_ext_free};
    Sampler top{nullptr, llama_sampler_free};
    const llama_vocab* vocab = nullptr;
    int vocab_size = 0, k = 0, capacity, window;
    bool recurrent = false;
    bool stream_kv = false;
    bool reuse_prompt_slot = false;
    int stream_width = 64;
    int pooled_rows = 0;
    llama_context_params initial_params{};
    int growing_window = 0;
    bool guarded = false;
    std::vector<int> active;
    Tokens prompt;
    std::vector<Tokens> slots;
    std::vector<uint64_t> branch_age;
    uint64_t generation = 0;
    std::vector<llama_token_data> candidates;
    std::map<std::string, double> counters;
    llama_backend::SequenceCache snapshots;
    llama_backend::DeferredLanes deferred;
    Head root;
#ifdef LSM_LAYER_PROBE
    lsm::llama_backend::LayerProbe probe;
#endif
#ifdef LSM_CUDA_SHORTLIST
    bool candidates_only = false;
    int compact_rows = 0;
    std::array<int32_t, 64 * 20> selected_ids;
    std::array<float, 64 * 20> selected_scores;
    struct OutputRequest {
        bool armed;
        OutputRequest(bool request, int n, int32_t* ids, float* scores)
            : armed(request && lsm_begin_scores(n, ids, scores)) {}
        OutputRequest(const OutputRequest&) = delete;
        OutputRequest& operator=(const OutputRequest&) = delete;
        int finish() { return std::exchange(armed, false) ? lsm_end_scores() : 0; }
        ~OutputRequest() { finish(); }
    };
#endif
    // Logical lane zero represents a prompt-only source. With reclamation
    // every physical lane starts at zero and the first also holds the prompt.
    int physical(int slot) const { return slot - int(reuse_prompt_slot && slot > 0); }
    void append(int slot, int pos, llama_token token, bool logits) {
        check(token >= 0 && token < vocab_size && pos >= 0 && pos < window,
              "invalid input token or position");
        auto b = batch.get();
        int i = llama_batch_ext_add_token(b, physical(slot), token);
        llama_pos p = pos;
        check(i >= 0 && llama_batch_ext_set_pos(b, i, &p) &&
                  llama_batch_ext_set_output_logits(b, i, logits),
              "cannot add token to batch");
    }
    void forward(int tokens, bool prefill = false) {
        auto t = Clock::now();
#ifdef LSM_CUDA_SHORTLIST
        compact_rows = 0;
        OutputRequest request(candidates_only && !prefill && k == 20, tokens, selected_ids.data(),
                              selected_scores.data());
#endif
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            throw std::runtime_error("llama_process failed (context or memory limit)");
        llama_synchronize(ctx.get());
#ifdef LSM_CUDA_SHORTLIST
        if (request.armed) {
            const int result = request.finish();
            if (result == 1) {
                compact_rows = tokens;
                counters["compact_score_rows"] += tokens;
            } else {
                counters["raw_score_rows"] += tokens;
                counters[result == -3   ? "tie_batches"
                         : result == -2 ? "overflow_batches"
                                        : "other_raw_batches"]++;
            }
        }
#endif
        counters[prefill ? "prefill_s" : "decode_s"] += elapsed(t);
        counters[prefill ? "prefill_tokens" : "decode_tokens"] += tokens;
        counters[prefill ? "prefill_calls" : "decode_calls"]++;
    }
    Head choose(int i) {
        auto t = Clock::now();
#ifdef LSM_CUDA_SHORTLIST
        if (compact_rows) {
            check(i >= 0 && i < compact_rows && k == 20, "unexpected compact score row");
            Head h;
            for (int j = 0; j < 20; ++j) {
                int idx = i * 20 + j;
                check(selected_ids[idx] >= 0 && selected_ids[idx] < vocab_size &&
                          std::isfinite(selected_scores[idx]) &&
                          (!j || selected_scores[idx] < selected_scores[idx - 1]),
                      "invalid compact output");
                h.first.push_back(selected_ids[idx]);
                h.second.push_back(selected_scores[idx]);
            }
            counters["top_k_s"] += elapsed(t);
            return h;
        }
#endif
        if (chain) {
            auto c = ctx.get();
            auto* values = llama_get_sampled_logits_ith(c, i);
            auto* ids = llama_get_sampled_candidates_ith(c, i);
            check(values && ids && llama_get_sampled_logits_count_ith(c, i) == U(k + 1) &&
                      llama_get_sampled_candidates_count_ith(c, i) == U(k + 1),
                  "device did not return the requested truncated head");
            Head result;
            bool tied = false;
            std::array<int, max_k + 1> order;
            for (int j = 0; j <= k; j++) {
                check(std::isfinite(values[j]) && ids[j] >= 0 && ids[j] < vocab_size,
                      "invalid device candidate");
                order[j] = j;
            }
            // ggml_top_k is a selection operator. Its output need not be sorted.
            std::sort(order.begin(), order.begin() + k + 1, [&](int a, int b) {
                return values[a] != values[b] ? values[a] > values[b] : ids[a] < ids[b];
            });
            for (int j = 0; j <= k; j++) {
                if (j)
                    tied |= values[order[j]] == values[order[j - 1]];
                if (j < k) {
                    result.first.push_back(ids[order[j]]);
                    result.second.push_back(values[order[j]]);
                }
            }
            counters["tied_device_heads"] += int(tied);
            counters["top_k_s"] += elapsed(t);
            return result;
        }
        const float* z = llama_get_logits_ith(ctx.get(), i);
        check(z != nullptr, "no logits available");
        if (guarded) {
            llama_backend::GuardedTop<max_k> fast;
            if (fast.select(z, vocab_size, k)) {
                Head h;
                h.first.reserve(k);
                h.second.reserve(k);
                for (int j = 0; j < k; ++j) {
                    h.first.push_back(fast.data[j].id);
                    h.second.push_back(fast.data[j].score);
                }
                counters["guarded_heads"]++;
                counters["top_k_s"] += elapsed(t);
                return h;
            }
            counters["guard_fallbacks"]++;
        }
        for (int j = 0; j < vocab_size; ++j)
            candidates[j] = {j, z[j], 0};
        llama_token_data_array a{candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(top.get(), &a);
        check(a.size == size_t(k) && a.sorted, "bad top-k result");
        Head h;
        for (int j = 0; j < k; j++) {
            check(std::isfinite(a.data[j].logit), "nonfinite model output");
            h.first.push_back(a.data[j].id);
            h.second.push_back(a.data[j].logit);
        }
        counters["top_k_s"] += elapsed(t);
        return h;
    }
    void prefill() {
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        for (auto& h : slots)
            h.clear();
        std::fill(branch_age.begin(), branch_age.end(), 0);
        generation = 0;
        active = {int(reuse_prompt_slot)};
        int n = int(prompt.size());
        for (int pos = 0; pos < n; pos += 64) {
            llama_batch_ext_clear(batch.get());
            int count = std::min(n - pos, 64);
            for (int j = 0; j < count; j++)
                append(0, pos + j, prompt[pos + j], j == count - 1);
            forward(count, true);
            if (pos + count == n)
                root = choose(count - 1);
        }
    }
    void rollback(int slot, size_t len) {
        auto t = Clock::now();
        auto mem = llama_get_memory(ctx.get());
        int pos = int(prompt.size() + len);
        if (recurrent || !llama_memory_seq_rm(mem, physical(slot), pos, -1) ||
            llama_memory_seq_pos_max(mem, physical(slot)) != pos - 1) {
            check(capacity == 1, "unsupported partial KV removal");
            prefill();
        } else
            slots[slot].resize(len);
        counters["rollback_s"] += elapsed(t);
        counters["rollbacks"]++;
    }
    void copy(int dst, int src, size_t len) {
        auto mem = llama_get_memory(ctx.get());
        auto t = Clock::now();
        check(dst != src && len <= slots[src].size(), "invalid KV copy");
        check(physical(src) != physical(dst) && llama_memory_seq_rm(mem, physical(dst), -1, -1),
              "KV eviction failed");
        int end = int(prompt.size() + len);
        check(!stream_kv || len == slots[src].size(), "cross-stream copy needs a whole path");
        llama_memory_seq_cp(mem, physical(src), physical(dst), 0, stream_kv ? -1 : end);
        check(llama_memory_seq_pos_max(mem, physical(dst)) == end - 1, "KV copy failed");
        slots[dst].assign(slots[src].begin(), slots[src].begin() + len);
        counters["copy_s"] += elapsed(t);
        counters["copies"]++;
    }
    static size_t common(const Tokens& a, const Tokens& b) {
        return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
    }
    // Recurrent state is defined only for the entire stored history. A partial
    // copy would make the recurrent layers disagree with the attention cache.
    void transfer_whole(int src, int dst) {
        auto t = Clock::now();
        auto mem = llama_get_memory(ctx.get());
        check(src != dst && llama_memory_seq_rm(mem, dst, -1, -1), "branch slot eviction failed");
        llama_memory_seq_cp(mem, src, dst, 0, -1);
        check(llama_memory_seq_pos_max(mem, dst) == int(prompt.size() + slots[src].size()) - 1,
              "incomplete branch state");
        slots[dst] = slots[src];
        counters["branch_transfer_s"] += elapsed(t);
    }

    void recover_branch(const Tokens& ids) {
        int src = 0;
        size_t best = 0;
        for (size_t j = 1; j < branch_age.size(); ++j) {
            if (!branch_age[j] || slots[j].size() >= ids.size())
                continue;
            if ((!src || slots[j].size() > best) && common(ids, slots[j]) == slots[j].size()) {
                best = slots[j].size();
                src = int(j);
            }
        }
        if (src) {
            transfer_whole(src, 0);
            branch_age[src] = ++generation;
            counters["branch_hits"]++;
            counters["branch_restored_tokens"] += double(best);
        } else {
            counters["branch_misses"]++;
            prefill();
        }
    }

    // Recovery path after resume or a change to an unrelated subtree. The
    // warm path below uses integer parent rows instead of comparing histories.
    std::vector<Head> restart_streams(const std::vector<Tokens>& histories) {
        const int n = int(histories.size());
        std::vector<int> parents(n), pool(slots.size()), source(n, int(reuse_prompt_slot));
        std::vector<size_t> lengths(n);
        Tokens tokens(n);
        std::iota(parents.begin(), parents.end(), 0);
        std::iota(pool.begin(), pool.end(), 0);
        const auto depth = histories[0].size();
        check(depth > 0 && prompt.size() + depth <= size_t(window), "bad stream depth");
        check(n <= lane_limit(depth), "insufficient shared KV pool for this batch");
        if (!deferred.recover(ctx.get(), prompt.size(), slots, histories, counters))
            prefill();
        const auto mem = llama_get_memory(ctx.get());
        for (int i = 0; i < n; ++i) {
            const auto& ids = histories[i];
            check(ids.size() == depth, "stream batch needs equal-length histories");
            tokens[i] = ids.back();
            for (int s = 1; s <= capacity; ++s) {
                if (llama_memory_seq_pos_max(mem, physical(s)) < 0)
                    continue;
                const auto len = std::min(common(slots[s], ids), depth - 1);
                // A recurrent layer can resume only a whole retained state.
                // Slot zero remains a valid source of the original prompt.
                if (recurrent && len != slots[s].size())
                    continue;
                if (len > lengths[i] || (len == lengths[i] && s == i + 1)) {
                    lengths[i] = len;
                    source[i] = s;
                }
            }
        }
        // Make every clone before truncating a source needed by a sibling.
        llama_backend::LanePlan plan(pool, source, capacity);
        for (int i = 0; i < n; ++i)
            if (plan.slot[i] != source[i])
                copy(plan.slot[i], source[i], slots[source[i]].size());
        release_unused(n);
        for (int i = 0; i < n; ++i)
            if (slots[plan.slot[i]].size() > lengths[i])
                rollback(plan.slot[i], lengths[i]);

        // Recreate only missing suffixes. Each physical batch contains
        // contiguous streams, one token per stream at an identical position.
        for (size_t pos = *std::min_element(lengths.begin(), lengths.end()); pos + 1 < depth;
             ++pos) {
            for (int s = 1; s <= n;) {
                if (slots[s].size() != pos) {
                    ++s;
                    continue;
                }
                const int start = s;
                llama_batch_ext_clear(batch.get());
                while (s <= n && s - start < stream_width && slots[s].size() == pos) {
                    const auto token = histories[plan.row[s]][pos];
                    append(s, int(prompt.size() + pos), token, true);
                    slots[s].push_back(token);
                    ++s;
                }
                forward(s - start);
                counters["replayed_tokens"] += s - start;
                counters["replay_calls"]++;
            }
        }
        active = std::move(plan.slot);
        counters["stream_restarts"]++;
        return advance_rows(parents, tokens, depth);
    }

  public:
    // Reserve room for the original prompt, a full unshared copy of each
    // active history, and one padding page. Sharing can only lower this bound.
    int lane_limit(size_t depth) const {
        if (!pooled_rows || !depth)
            return capacity;
        check(!prompt.empty() && prompt.size() + depth <= size_t(window), "bad KV pool depth");
        const auto free = size_t(pooled_rows) - prompt.size() - 256;
        return std::min(capacity, int(free / (prompt.size() + depth)));
    }

    void release_unused(int n) {
        if (!pooled_rows)
            return;
        auto* mem = llama_get_memory(ctx.get());
        // LanePlan compacts destinations to 1..n. A previously active source
        // can be evicted only after every requested clone has been made.
        for (int slot = n + 1; slot <= capacity; ++slot) {
            if (slots[slot].empty())
                continue;
            check(llama_memory_seq_rm(mem, slot, -1, -1), "failed to release a dormant lane");
            slots[slot].clear();
            counters["pool_releases"]++;
        }
    }

    Model(const std::string& file, int layers, int context, int threads, int parallel,
          const std::string& kv, const std::string& libdir, bool device, int branches = 0,
          bool streams = false, bool guarded_top = false, bool reclaim = false, int pool_rows = 0)
        : capacity(parallel), window(context), stream_kv(streams), reuse_prompt_slot(reclaim),
          pooled_rows(pool_rows), guarded(guarded_top) {
        NumericEnvironment::validate();
        check(!reclaim || streams, "prompt reclamation needs separate KV streams");
        check(!streams || (parallel >= 2 && !branches && !device),
              "invalid KV stream configuration");
        check(!guarded || !device, "host selection requires host logits");
        check(window >= 64 && window <= 1048576 && threads >= 1 && threads <= 256 &&
                  capacity >= 1 && capacity <= ((streams && reclaim) ? 128 : 64),
              "invalid context configuration");
        auto type = cache_type(kv);
        init(libdir);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = layers;
        model.reset(llama_model_load_from_file(file.c_str(), mp));
        check(bool(model), "model load failed");
        vocab = llama_model_get_vocab(model.get());
        vocab_size = llama_vocab_n_tokens(vocab);
        check(vocab_size > 0, "empty vocab");
        int n_suppress = 0;
        llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        check(!n_suppress, "suppressed tokens require an explicit sampler profile");
        recurrent = llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get());
#ifdef LSM_HYBRID_STREAMS
        if (recurrent && capacity > 1) {
            check(stream_kv && !reclaim && capacity <= (pooled_rows ? 24 : 8) &&
                      llama_model_is_hybrid(model.get()) && vocab_size == 248320 &&
                      architecture() == "qwen4exp",
                  "unsupported experimental hybrid stream geometry");
            stream_width = std::min(capacity, 8);
        }
#else
        check(!recurrent || capacity == 1,
              "recurrent and hybrid models require single-sequence mode");
#endif
        check(!pooled_rows ||
                  (recurrent && stream_kv && !reclaim && pooled_rows % 256 == 0 &&
                   pooled_rows >= 2 * window + 256 && pooled_rows <= window * (capacity + 1)),
              "invalid whole-state KV pool size");
        check(branches >= 0 && branches <= 8 &&
                  (!branches || (capacity == 1 && recurrent && !device)),
              "extra branch slots require singleton hybrid or recurrent execution");
        auto cp = llama_context_default_params();
#ifdef LSM_LAYER_PROBE
        cp.cb_eval = lsm::llama_backend::LayerProbe::collect;
        cp.cb_eval_user_data = &probe;
#endif
        int sequences = capacity == 1 ? 1 + branches : capacity + 1 - int(reclaim);
        slots.resize(sequences + int(reclaim));
        if (branches)
            branch_age.resize(sequences);
        cp.n_ctx = pooled_rows ? U(pooled_rows) : U(window) * sequences;
        cp.n_seq_max = sequences;
        // The extra sequence holds the common prompt. b13171 reserves one
        // output per sequence even when the user requests only decode logits.
        cp.n_batch = cp.n_ubatch = sequences > 64 ? 128 : 64;
        if (device) {
            check(capacity == 1, "device head currently requires one sequence");
            cp.n_outputs_max_per_seq = 1;
            chain.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        }
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = type;
        if (capacity > 1 || branches)
            cp.kv_unified = recurrent || !stream_kv;
        if (llama_model_n_swa(model.get()) > 0)
            cp.swa_full = true;
        initial_params = cp;
        ctx.reset(llama_init_from_model(model.get(), cp));
        check(bool(ctx), "context creation failed");
        check(llama_n_ctx_seq(ctx.get()) >= U(window), "context smaller than requested");
        check(!pooled_rows || llama_n_ctx_seq(ctx.get()) == U(pooled_rows),
              "unexpected unified KV size");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch creation failed");
        candidates.resize(vocab_size);
    }
    void configure_snapshots(size_t mib, bool verify, size_t min_tokens) {
        check(capacity == 1 && !recurrent && !chain && prompt.empty(),
              "snapshots require a fresh single-sequence attention context and host sampler");
        snapshots.configure(mib, verify, min_tokens);
    }
    void configure_forks(size_t mib) {
        check(capacity == 1 && recurrent && !chain && prompt.empty() && branch_age.empty(),
              "host forks need a fresh single-sequence hybrid backend without auxiliary slots");
        snapshots.configure_forks(mib);
    }
    std::string architecture() const {
        std::array<char, 128> text{};
        int32_t n =
            llama_model_meta_val_str(model.get(), "general.architecture", text.data(), text.size());
        check(n > 0 && size_t(n) < text.size(), "invalid GGUF architecture");
        return std::string(text.data(), size_t(n));
    }
#ifdef LSM_LAYER_PROBE
    void start_probe(int level) { probe.begin(level); }
    void cut_probe(const std::string& name) { probe.cut(name); }
    py::list read_probe() { return probe.finish(); }
#endif
    void configure_streams(int width) {
        check(stream_kv && prompt.empty() && width >= 1 && width <= capacity && width <= 64,
              "invalid stream microbatch width");
#ifdef LSM_HYBRID_WIDE
        check(!recurrent || width <= (pooled_rows ? 24 : 8),
              "wide hybrid forwards require pooled rows");
#else
        check(!recurrent || width <= 8, "hybrid forward supports at most eight rows");
#endif
        stream_width = width;
    }
    void constrain_cache(int rows) {
        check(stream_kv && prompt.empty() && rows >= 256 && rows <= window && rows % 256 == 0,
              "invalid physical KV capacity");
        window = rows;
    }
    void start_growth(int logical) {
        check(stream_kv && reuse_prompt_slot && !recurrent && !pooled_rows && !chain &&
                  prompt.empty() && window <= logical && logical <= 1048576 &&
                  initial_params.n_ctx == U(logical) * U(capacity),
              "growth requires a dedicated attention stream reservation");
        growing_window = logical;
    }
    void configure_deferred(size_t mib) {
        check(stream_kv && reuse_prompt_slot && !recurrent && !chain && prompt.empty(),
              "deferred states require reclaimed dense streams");
        deferred.configure(mib);
    }
    void save_deferred(const std::vector<int>& rows) {
        check(stream_kv && reuse_prompt_slot && !recurrent && !prompt.empty(),
              "deferred states require active dense streams");
        for (int i : rows) {
            check(i >= 0 && size_t(i) < active.size(), "invalid deferred parent index");
            auto slot = active[i];
            check(slot >= 1 && slot <= capacity, "invalid deferred slot");
            deferred.save(ctx.get(), physical(slot), slots[slot], counters);
        }
    }

    // The CUDA reservation hook supplied by the caller selects rows per lane.
    // Keep the loaded model and rebuild only the context and its batch object.
    bool resize_cache(int lanes, int rows, size_t memory_mib) {
        check(growing_window && lanes >= 2 && lanes <= int(initial_params.n_seq_max) &&
                  rows > window && rows <= growing_window && rows % 256 == 0 &&
                  memory_mib <= 32768 && !prompt.empty(),
              "invalid stream cache growth");
        const auto started = Clock::now();
        deferred.reset();
        const size_t budget = memory_mib * size_t(1048576);
        std::vector<std::vector<uint8_t>> states;
        size_t used = 0, scratch = 0;
        if (budget && !active.empty() && active.size() <= size_t(lanes) &&
            llama_model_n_swa(model.get()) == 0) {
            for (auto s : active) {
                if (s < 1 || s > lanes)
                    break;
                const int id = physical(s);
                const size_t n = llama_state_seq_get_size(ctx.get(), id);
                scratch = std::max(scratch, n);
                if (!n || n > budget - used || scratch > budget - used - n)
                    break;
                auto& bytes = states.emplace_back(n);
                if (llama_state_seq_get_data(ctx.get(), bytes.data(), n, id) != n ||
                    !llama_backend::narrow_state(bytes, capacity, lanes, id,
                                                 U(prompt.size() + slots[s].size()))) {
                    states.pop_back();
                    break;
                }
                used += n;
            }
        }
        bool preserved = !states.empty() && states.size() == active.size();
        batch.reset();
        ctx.reset();
        auto cp = initial_params;
        cp.n_ctx = U(growing_window) * U(lanes);
        cp.n_seq_max = U(lanes);
        ctx.reset(llama_init_from_model(model.get(), cp));
        check(bool(ctx), "larger KV context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "replacement batch creation failed");
        capacity = lanes;
        window = rows;
        stream_width = std::min(stream_width, capacity);
        slots.resize(size_t(lanes) + 1);
        if (preserved) {
            for (size_t j = 0; j < active.size(); ++j) {
                const auto& data = states[j];
                const auto id = physical(active[j]);
                const auto n = data.size();
                std::vector<uint8_t> copy(n);
                if (llama_state_seq_set_data(ctx.get(), data.data(), n, id) != n ||
                    llama_memory_seq_pos_max(llama_get_memory(ctx.get()), id) !=
                        llama_pos(prompt.size() + slots[active[j]].size() - 1) ||
                    llama_state_seq_get_data(ctx.get(), copy.data(), n, id) != n || copy != data) {
                    preserved = false;
                    break;
                }
            }
        }
        if (preserved) {
            for (size_t s = active.size() + 1; s < slots.size(); ++s)
                slots[s].clear();
            counters["growth_restored_lanes"] += double(active.size());
            counters["growth_host_peak_bytes"] =
                std::max(counters["growth_host_peak_bytes"], double(used + scratch));
        } else {
            const auto prior = root;
            prefill();
            check(root.first == prior.first && root.second.size() == prior.second.size() &&
                      !std::memcmp(root.second.data(), prior.second.data(),
                                   root.second.size() * sizeof(float)),
                  "prompt changed after cache growth");
            counters["growth_restarts"]++;
        }
        counters["growth_events"]++;
        counters["growth_s"] += elapsed(started);
        return preserved;
    }
#ifdef LSM_CUDA_SHORTLIST
    void enable_shortlist() {
        check(prompt.empty() && guarded && !chain,
              "compact scores require a fresh backend with the host tie guard");
        candidates_only = true;
    }
#endif
    void retain_branch(const Tokens& prefix) {
        check((!branch_age.empty() || snapshots.fork_mode()) && !prompt.empty() &&
                  slots[0] == prefix,
              "branch retention requires the exact active path");
        if (snapshots.fork_mode()) {
            snapshots.save_fork(ctx.get(), prefix, counters);
            return;
        }
        auto candidate = std::min_element(branch_age.begin() + 1, branch_age.end());
        if (*candidate) {
            counters["branch_skips"]++;
            return;
        }
        const int dst = int(candidate - branch_age.begin());
        transfer_whole(0, dst);
        *candidate = ++generation;
        counters["branch_saves"]++;
    }
    Tokens prepare(const std::string& text, int width, int limit, bool add_special) {
        check(width >= 1 && width <= int(max_k) && width <= vocab_size, "invalid top-k");
        const int request = growing_window ? growing_window : window;
        check(text.size() <= INT32_MAX && limit > 0 && limit < request,
              "invalid prompt or generation budget");
        if (chain && k != width) {
            check(width < vocab_size, "device top-k needs one guard candidate");
            if (k)
                check(llama_set_sampler(ctx.get(), 0, nullptr), "cannot detach sampler");
            chain.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(width + 1));
            check(llama_set_sampler(ctx.get(), 0, chain.get()), "backend sampling unavailable");
        }
        k = width;
        top.reset(llama_sampler_init_top_k(k));
        int n =
            -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, add_special, true);
        check(n > 0 && n <= request - limit && n < window, "empty input or context exceeded");
        prompt.resize(n);
        check(llama_tokenize(vocab, text.data(), int(text.size()), prompt.data(), n, add_special,
                             true) == n,
              "tokenization failed");
        counters.clear();
        snapshots.reset();
        deferred.reset();
        prefill();
        return prompt;
    }
    std::vector<Head> heads(const std::vector<Tokens>& histories) {
        check(!prompt.empty() && !histories.empty() && histories.size() <= size_t(capacity),
              "invalid batch");
        if (histories.size() == 1 && histories[0].empty()) {
            if (reuse_prompt_slot && !slots[1].empty())
                rollback(1, 0);
            active = {int(reuse_prompt_slot)};
            return {root};
        }
        if (stream_kv)
            return restart_streams(histories);
        std::vector<int> assigned;
        std::vector<bool> used(slots.size(), false);
        for (const auto& ids : histories) {
            check(!ids.empty() && ids.size() + prompt.size() < size_t(window),
                  "prefix length outside context");
            int slot = 0;
            if (capacity > 1) {
                // Sequence zero retains only the original prompt. Share the best
                // surviving prefix and replay any suffix lost to eviction.
                int best = 0;
                size_t len = 0;
                for (size_t j = 1; j < slots.size(); j++) {
                    size_t l = std::min(common(slots[j], ids), ids.size() - 1);
                    if (l > len) {
                        len = l;
                        best = int(j);
                    }
                }
                if (best && !used[best]) {
                    slot = best;
                    if (slots[slot].size() > len)
                        rollback(slot, len);
                } else {
                    for (int j = 1; j <= capacity; j++)
                        if (!used[j] && (!slot || slots[j].size() < slots[slot].size()))
                            slot = j;
                    check(slot > 0, "no available KV slots");
                    copy(slot, best, len);
                }
            } else {
                auto len = std::min(common(slots[0], ids), ids.size() - 1);
                len = snapshots.switch_path(ctx.get(), prompt.size(), slots[0], ids, len, counters);
                if (len < slots[0].size()) {
                    if (!branch_age.empty())
                        recover_branch(ids);
                    else
                        rollback(0, len);
                }
            }
            used[slot] = true;
            assigned.push_back(slot);
        }
        // In single-sequence mode replay one step at a time, exactly as in
        // the reference. Multi-sequence mode may combine missing suffixes.
        for (;;) {
            llama_batch_ext_clear(batch.get());
            int count = 0;
            const int limit = capacity == 1 ? 1 : 64;
            for (size_t i = 0; i < histories.size() && count < limit; i++) {
                int slot = assigned[i];
                auto& current = slots[slot];
                const auto& ids = histories[i];
                while (current.size() + 1 < ids.size() && count < limit) {
                    auto token = ids[current.size()];
                    append(slot, int(prompt.size() + current.size()), token, true);
                    current.push_back(token);
                    ++count;
                }
            }
            if (!count)
                break;
            forward(count);
            counters["replayed_tokens"] += count;
            counters["replay_calls"]++;
        }
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < histories.size(); ++i) {
            auto& ids = histories[i];
            int slot = assigned[i];
            append(slot, int(prompt.size() + ids.size() - 1), ids.back(), true);
        }
        forward(int(histories.size()));
        std::vector<Head> result;
        for (size_t i = 0; i < histories.size(); ++i) {
            slots[assigned[i]] = histories[i];
            result.push_back(choose(int(i)));
        }
        return result;
    }
    std::vector<Head> advance_rows(const std::vector<int>& parents, const Tokens& tokens,
                                   size_t depth) {
        check(stream_kv && !prompt.empty() && parents.size() == tokens.size() && depth > 0 &&
                  depth <= size_t(window) - prompt.size(),
              "invalid incremental stream request");
        const int n = int(parents.size());
        check(n <= lane_limit(depth), "batch exceeds shared KV pool");
        llama_backend::LanePlan plan(active, parents, capacity);
        for (int i = 0; i < n; ++i) {
            check(slots[plan.source[i]].size() + 1 == depth, "wrong stream parent depth");
            check(tokens[i] >= 0 && tokens[i] < vocab_size, "invalid stream token");
        }
        for (int i = 0; i < n; ++i)
            if (plan.slot[i] != plan.source[i])
                copy(plan.slot[i], plan.source[i], depth - 1);
        release_unused(n);
        std::vector<Head> result(n);
        for (int first = 1; first <= n; first += stream_width) {
            const int end = std::min(n + 1, first + stream_width);
            llama_batch_ext_clear(batch.get());
            for (int s = first; s < end; ++s)
                append(s, int(prompt.size() + depth - 1), tokens[plan.row[s]], true);
            forward(end - first);
            for (int s = first; s < end; ++s) {
                const int i = plan.row[s];
                slots[s].push_back(tokens[i]);
                result[i] = choose(s - first);
            }
        }
        active = std::move(plan.slot);
        counters["stream_steps"]++;
        counters["stream_tokens"] += n;
        counters["width_" + std::to_string(n)]++;
        return result;
    }
    Head advance(llama_token token, size_t depth) {
        check(capacity == 1 && !prompt.empty() && slots[0].size() + 1 == depth,
              "incremental step requires the current single-sequence parent");
        llama_batch_ext_clear(batch.get());
        append(0, int(prompt.size() + slots[0].size()), token, true);
        forward(1);
        slots[0].push_back(token);
        counters["incremental_steps"]++;
        return choose(0);
    }
    std::string chat_template() const {
        const char* text = llama_model_chat_template(model.get(), nullptr);
        check(text && *text, "model does not include a chat template");
        return text;
    }
    bool eog(llama_token id) const { return llama_vocab_is_eog(vocab, id); }
    py::bytes decode(const Tokens& ids) const { return decode_tokens(vocab, ids); }
    std::pair<Tokens, std::vector<Head>> direct(U seed, int limit, float t, float p, float m) {
        check(seed != UINT32_MAX && limit >= 1 && limit <= window - int(prompt.size()) &&
                  std::isfinite(t) && t >= 0.f && p > 0 && p <= 1 && m >= 0 && m <= 1,
              "invalid native sampler arguments");
        Tokens ids;
        std::vector<Head> trace;
        Sampler nucleus(llama_sampler_init_top_p(p, 1), llama_sampler_free);
        Sampler minimum(llama_sampler_init_min_p(m, 1), llama_sampler_free);
        Sampler temperature(llama_sampler_init_temp(t), llama_sampler_free);
        Sampler dist(llama_sampler_init_dist(seed), llama_sampler_free);
        for (int j = 0; j < limit; ++j) {
            trace.push_back(heads({ids}).front());
            auto& h = trace.back();
            if (t > 0.f && t < 1.f) {
                double limit = double(std::numeric_limits<float>::max()) * t;
                check(std::abs(double(h.second.front())) <= limit &&
                          std::abs(double(h.second.back())) <= limit,
                      "temperature division may overflow binary32");
            }
            std::vector<llama_token_data> a;
            for (int i = 0; i < k; ++i)
                a.push_back({h.first[i], h.second[i], 0});
            llama_token_data_array data{a.data(), a.size(), -1, true};
            for (auto s : {nucleus.get(), minimum.get(), temperature.get(), dist.get()})
                llama_sampler_apply(s, &data);
            check(data.selected >= 0 && size_t(data.selected) < data.size, "native sampler failed");
            ids.push_back(data.data[data.selected].id);
            if (eog(ids.back()))
                break;
        }
        return {ids, trace};
    }
    auto stats() const { return counters; }
};
} // namespace
PYBIND11_MODULE(_llama, m) {
    m.attr("revision") = LSM_REVISION;
    py::class_<Vocabulary>(m, "Vocabulary")
        .def(py::init<const std::string&, const std::string&>())
        .def("decode", &Vocabulary::decode);
    py::class_<Model>(m, "Model")
        .def(py::init<const std::string&, int, int, int, int, const std::string&,
                      const std::string&, bool>())
        .def(py::init<const std::string&, int, int, int, int, const std::string&,
                      const std::string&, bool, int>())
        .def(py::init<const std::string&, int, int, int, int, const std::string&,
                      const std::string&, bool, int, bool, bool>())
        .def(py::init<const std::string&, int, int, int, int, const std::string&,
                      const std::string&, bool, int, bool, bool, bool>())
        .def(py::init<const std::string&, int, int, int, int, const std::string&,
                      const std::string&, bool, int, bool, bool, bool, int>())
        .def("lane_limit", &Model::lane_limit)
        .def("advance_rows", &Model::advance_rows)
        .def("configure_streams", &Model::configure_streams)
        .def("architecture", &Model::architecture)
        .def("constrain_cache", &Model::constrain_cache)
        .def("start_growth", &Model::start_growth)
        .def("resize_cache", &Model::resize_cache)
        .def("configure_deferred", &Model::configure_deferred)
        .def("save_deferred", &Model::save_deferred)
#ifdef LSM_LAYER_PROBE
        .def("start_probe", &Model::start_probe)
        .def("cut_probe", &Model::cut_probe)
        .def("read_probe", &Model::read_probe)
#endif
#ifdef LSM_CUDA_SHORTLIST
        .def("enable_shortlist", &Model::enable_shortlist)
#endif
        .def("retain_branch", &Model::retain_branch)
        .def("prepare", &Model::prepare)
        .def("configure_snapshots", &Model::configure_snapshots)
        .def("configure_forks", &Model::configure_forks)
        .def("chat_template", &Model::chat_template)
        .def("heads", &Model::heads)
        .def("advance", &Model::advance)
        .def("direct", &Model::direct)
        .def("stats", &Model::stats)
        .def("eog", &Model::eog)
        .def("decode", &Model::decode);
}

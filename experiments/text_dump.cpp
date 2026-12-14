// Decode private native records using only the tokenizer. Output is data, never code.
#include <fstream>
#include <ggml-backend.h>
#include <iostream>
#include <llama.h>
#include <memory>
#include <stdexcept>
#include <vector>
int main(int argc, char** argv) try {
    if (argc < 3)
        throw std::runtime_error("usage: dump model.gguf trace.bin ...");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model)
        throw std::runtime_error("tokenizer initialization failed");
    auto* vocab = llama_model_get_vocab(model.get());
    for (int i = 2; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        int32_t record[41];
        std::ofstream out(std::string(argv[i]) + ".text", std::ios::binary);
        size_t n = 0;
        while (in.read(reinterpret_cast<char*>(record), sizeof(record))) {
            int id = record[0];
            if (id < 0 || id >= llama_vocab_n_tokens(vocab))
                throw std::runtime_error("bad token id");
            ++n;
            if (llama_vocab_is_eog(vocab, id))
                break;
            char token[8192];
            int len = llama_token_to_piece(vocab, id, token, sizeof(token), 0, false);
            if (len < 0)
                throw std::runtime_error("piece too long");
            out.write(token, len);
        }
        if (!n || !out)
            throw std::runtime_error("invalid trace");
        std::cout << argv[i] << " " << n << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}

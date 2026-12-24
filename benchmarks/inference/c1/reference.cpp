// Independent CPU oracle. Emit the complete last-position vocabulary.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <algorithm>

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    std::vector<llama_token> tokens;
    if (argc == 4 && !std::strcmp(argv[2], "--tokens")) {
        const auto vocab = llama_model_get_vocab(model);
        tokens.resize(128);
        int n = llama_tokenize(vocab, argv[3], std::strlen(argv[3]), tokens.data(), 128, true, false);
        if (n < 1 || n > 112) return 6;
        tokens.resize(n);
        for (auto id : tokens) std::printf("%d ", id);
        std::puts("");
        for (int i = 0; i < 16; ++i) {
            if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) return 7;
            auto y = llama_get_logits_ith(ctx, -1);
            if (!y) return 8;
            auto next = std::max_element(y, y + llama_vocab_n_tokens(vocab)) - y;
            if (next == llama_vocab_eos(vocab)) break;
            std::printf("%d ", int(next));
            tokens.assign(1, next);
        }
        std::puts("");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    for (int i = 2; i < argc; ++i) tokens.push_back(std::atoi(argv[i]));
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) return 4;
    auto logits = llama_get_logits_ith(ctx, -1);
    if (!logits) return 5;
    for (int i = 0; i < llama_vocab_n_tokens(llama_model_get_vocab(model)); ++i)
        std::printf("%.9g\n", logits[i]);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

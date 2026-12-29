// Small line-oriented llama.cpp b13726 tokenization/detokenization oracle.
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static std::string hex(const std::string & text) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char byte : text) {
        out += digits[byte >> 4];
        out += digits[byte & 15];
    }
    return out;
}

static std::string detokenize(const llama_vocab * vocab,
                              const std::vector<llama_token> & tokens,
                              bool unparse_special) {
    std::vector<char> buffer(1 << 20);
    int size = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(),
                                buffer.data(), (int32_t)buffer.size(), false,
                                unparse_special);
    return size < 0 ? "ERR" : hex(std::string(buffer.data(), size));
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        puts("NOLOAD");
        return 0;
    }
    const auto * vocab = llama_model_get_vocab(model);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() < 4) {
            puts("EXC");
            continue;
        }
        const bool add_special = line[0] == '1';
        const bool parse_special = line[2] == '1';
        std::string input;
        try {
            for (size_t i = 4; i + 1 < line.size(); i += 2) {
                input.push_back((char)std::stoi(line.substr(i, 2), nullptr, 16));
            }
            std::vector<llama_token> tokens(input.size() * 4 + 64);
            int count = llama_tokenize(vocab, input.data(), input.size(),
                                       tokens.data(), (int32_t)tokens.size(),
                                       add_special, parse_special);
            if (count < 0) {
                puts("NEG");
                continue;
            }
            tokens.resize(count);
            for (size_t i = 0; i < tokens.size(); ++i) {
                printf("%s%d", i ? "," : "", tokens[i]);
            }
            printf("|%s|%s\n", detokenize(vocab, tokens, true).c_str(),
                   detokenize(vocab, tokens, false).c_str());
        } catch (...) {
            puts("EXC");
        }
    }
    fflush(stdout);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

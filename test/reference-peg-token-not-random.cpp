// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit broad token-not parse cases from the b13726 PEG implementation.
#include "peg-parser.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static std::string hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char byte : text) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }
    return out;
}

static const char * status_name(const common_peg_parse_result & result) {
    return result.success() ? "success" : result.need_more_input() ? "need-more" : "fail";
}

int main() {
    const std::array<uint32_t, 16> seeds = {
        0x31b13726, 0x10203040, 0x5eed1234, 0x7f00aa55,
        0x0badc0de, 0x13579bdf, 0x2468ace0, 0xdeadbeef,
        0x31415926, 0x27182818, 0xabcdef01, 0x76543210,
        0xfacefeed, 0xc001d00d, 0x900df00d, 0x6ba7babe
    };
    std::cout << "# seeds=";
    for (size_t i = 0; i < seeds.size(); ++i) std::cout << (i ? "," : "") << seeds[i];
    std::cout << " cases-per-seed=100 shapes=5\n";
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 100; ++i) {
            const size_t length = rng() % 9;
            const bool partial = (rng() % 2) != 0;
            std::vector<llama_token> input_tokens;
            std::vector<std::string> excluded_names;
            std::vector<llama_token> excluded_ids;
            for (llama_token id = 1; id <= 5; ++id) {
                if ((rng() % 3) == 0) {
                    excluded_ids.push_back(id);
                    excluded_names.push_back("<" + std::to_string(id) + ">");
                }
            }
            for (size_t pos = 0; pos < length; ++pos) {
                input_tokens.push_back((rng() % 4) == 0 ? LLAMA_TOKEN_NULL : 1 + (rng() % 5));
            }

            common_peg_tokens tokens;
            for (llama_token id = 1; id <= 5; ++id) {
                const auto name = "<" + std::to_string(id) + ">";
                tokens.ids.emplace(name, id);
                tokens.tokens.emplace(id, common_peg_token{ name, LLAMA_TOKEN_ATTR_CONTROL });
            }
            common_peg_parser_builder builder(tokens);
            builder.set_root(builder.token(excluded_names, true));
            auto parser = builder.build();
            common_peg_parse_context ctx(std::string(length, 'x'), input_tokens,
                partial ? COMMON_PEG_PARSE_FLAG_LENIENT : COMMON_PEG_PARSE_FLAG_NONE);
            const auto result = parser.parse(ctx);

            std::cout << (partial ? 1 : 0) << '\t' << hex_text(ctx.input) << '\t';
            for (size_t j = 0; j < input_tokens.size(); ++j) {
                std::cout << (j ? "," : "") << input_tokens[j];
            }
            std::cout << '\t';
            for (size_t j = 0; j < excluded_ids.size(); ++j) {
                std::cout << (j ? "," : "") << excluded_ids[j];
            }
            std::cout << '\t' << status_name(result) << '\t' << result.end << '\n';
        }
    }
}

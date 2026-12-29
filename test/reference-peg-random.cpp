// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Test-only differential probe for the b13726 PEG literal parser.

#include "peg-parser.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <string>

int main() {
    constexpr uint32_t seed = 0x31b13726;
    constexpr int count = 1000;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> length_dist(2, 24);
    std::uniform_int_distribution<int> char_dist(0, 5);
    const std::string alphabet = "abcxyz";
    std::cout << "# seed=" << seed << " count=" << count << "\n";
    for (int index = 0; index < count; ++index) {
        const int length = length_dist(rng);
        std::string literal;
        for (int i = 0; i < length; ++i) literal.push_back(alphabet[char_dist(rng)]);
        const int kind = index % 3;
        const int cut = 1 + (rng() % (length - 1));
        std::string input;
        bool partial = false;
        if (kind == 0) input = literal;
        else if (kind == 1) { input = literal.substr(0, cut); partial = true; }
        else { input = literal.substr(0, cut) + "!"; partial = true; }

        common_peg_parser_builder builder;
        auto root = builder.literal(literal);
        builder.set_root(root);
        auto arena = builder.build();
        common_peg_parse_context ctx(input, partial ? COMMON_PEG_PARSE_FLAG_LENIENT
                                                    : COMMON_PEG_PARSE_FLAG_NONE);
        const auto result = arena.parse(ctx);
        const char * status = result.success() ? "success" : result.need_more_input() ? "need-more" : "fail";
        std::cout << literal << '\t' << input << '\t' << (partial ? 1 : 0) << '\t' << status << '\n';
    }
}

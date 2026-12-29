// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Broad seeded generator for complete, partial, and malformed JSON inputs.
#include "peg-parser.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"

using json = nlohmann::json;

static std::string hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char byte : text) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }
    return out;
}

static json random_value(std::mt19937 & rng, int depth) {
    const int kind = depth >= 3 ? int(rng() % 4) : int(rng() % 6);
    switch (kind) {
        case 0: return bool(rng() & 1);
        case 1: return nullptr;
        case 2: return int(rng() % 2001) - 1000;
        case 3: return std::string("v\"\\\n") + char('a' + rng() % 26);
        case 4: {
            json values = json::array();
            const int size = rng() % 4;
            for (int i = 0; i < size; ++i) values.push_back(random_value(rng, depth + 1));
            return values;
        }
        default: {
            json values = json::object();
            const int size = rng() % 4;
            for (int i = 0; i < size; ++i) {
                values[std::string("k") + char('a' + rng() % 26) + std::to_string(i)] =
                    random_value(rng, depth + 1);
            }
            return values;
        }
    }
}

static std::string random_input(std::mt19937 & rng, bool & partial) {
    const std::string valid = random_value(rng, 0).dump();
    const int shape = rng() % 6;
    partial = shape != 0;
    if (shape == 0) return valid;
    if (shape == 1) return valid.substr(0, rng() % (valid.size() + 1));
    if (shape == 2) return valid.substr(0, valid.size() ? rng() % valid.size() : 0);
    if (shape == 3) return valid + std::array<std::string, 4>{",", ":", "]", "x"}[rng() % 4];
    if (shape == 4) {
        const size_t pos = rng() % (valid.size() + 1);
        return valid.substr(0, pos) + std::array<std::string, 4>{"x", ",", "]", "}"}[rng() % 4] + valid.substr(pos);
    }
    return std::string("[") + valid + ",";
}

int main() {
    const std::array<uint32_t, 16> seeds = {
        0x31b13726, 0x10203040, 0x5eed1234, 0x7f00aa55,
        0x0badc0de, 0x13579bdf, 0x2468ace0, 0xdeadbeef,
        0x31415926, 0x27182818, 0xabcdef01, 0x76543210,
        0xfacefeed, 0xc001d00d, 0x900df00d, 0x6ba7babe
    };
    auto parser = build_peg_parser([](common_peg_parser_builder & builder) {
        return builder.json();
    });
    std::cout << "# seeds=";
    for (size_t i = 0; i < seeds.size(); ++i) std::cout << (i ? "," : "") << seeds[i];
    std::cout << " cases-per-seed=64 shapes=6\n";
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 64; ++i) {
            bool partial = false;
            const std::string input = random_input(rng, partial);
            common_peg_parse_context ctx(input, partial ? COMMON_PEG_PARSE_FLAG_LENIENT
                                                        : COMMON_PEG_PARSE_FLAG_NONE);
            const auto result = parser.parse(ctx);
            size_t reachable_nodes = 0;
            ctx.ast.visit(result, [&](const common_peg_ast_node &) { ++reachable_nodes; });
            const char * status = result.success() ? "success"
                                 : result.need_more_input() ? "need-more" : "fail";
            std::cout << hex_text(input) << '\t' << (partial ? 1 : 0) << '\t' << status << '\t'
                      << result.end << '\t' << result.nodes.size() << '\t' << reachable_nodes << '\n';
        }
    }
}

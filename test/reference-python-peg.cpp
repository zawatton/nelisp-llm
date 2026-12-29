// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Test-only b13726 oracle for the recursive Python PEG value parser.
#include "peg-parser.h"
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

static std::string random_value(std::mt19937 & rng, int depth) {
    const int kind = depth == 0 ? (int) (rng() % 5) : (int) (rng() % 7);
    switch (kind) {
        case 0: return (rng() & 1) ? "True" : "False";
        case 1: return "None";
        case 2: return std::to_string((int) (rng() % 2001) - 1000);
        case 3: return (rng() & 1) ? "'s" + std::to_string(rng() % 1000) + "'"
                                   : "\"s" + std::to_string(rng() % 1000) + "\"";
        case 4: return std::to_string((int) (rng() % 20000) - 10000) + ".25e1";
        case 5: {
            std::string result = "[";
            const int count = (int) (rng() % 4);
            for (int i = 0; i < count; ++i) {
                if (i) result += ", ";
                result += random_value(rng, depth - 1);
            }
            return result + "]";
        }
        default: {
            std::string result = "{";
            const int count = (int) (rng() % 3);
            for (int i = 0; i < count; ++i) {
                if (i) result += ", ";
                result += "'k" + std::to_string(i) + "': " + random_value(rng, depth - 1);
            }
            return result + "}";
        }
    }
}

int main() {
    std::vector<std::pair<std::string, bool>> cases = {
        {"True", false}, {"False", false}, {"None", false}, {"-3.5e2", false},
        {"'cats'", false}, {"\"cats\"", false}, {"[]", false}, {"{}", false},
        {"[True, None, 1, 'x']", false},
        {"{'items': [1, {'ok': False}], 'name': 'n'}", false},
        {"{'items': [1,", true}, {"{'x':}", false}, {"[True False]", false},
        {"1.", true}, {"1e+", true}, {"None", true},
    };
    const std::uint32_t seeds[] = {
        833697574, 270544960, 1592594996, 2130750037,
        195936478, 324508639, 610839776, 3735928559,
        826366246, 655894552, 2882400001, 1985229328,
        4207869677, 3221344269, 2416832525, 1806154430,
    };
    std::cerr << "Python PEG random seeds: 833697574,270544960,1592594996,2130750037,"
                 "195936478,324508639,610839776,3735928559,826366246,655894552,"
                 "2882400001,1985229328,4207869677,3221344269,2416832525,1806154430\n";
    for (std::uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 32; ++i) {
            std::string input;
            const int shape = i % 8;
            if (shape == 0) input = random_value(rng, 2);
            else if (shape == 1) input = "{'outer': {'inner': [" + random_value(rng, 1) + "]}}";
            else if (shape == 2) input = "[" + random_value(rng, 1) + ", " + random_value(rng, 1) + "]";
            else if (shape == 3) input = "{'key': " + random_value(rng, 1) + ", 'next': None}";
            else if (shape == 4) input = "[True, False, None, -" + std::to_string(rng() % 200) + "]";
            else if (shape == 5) input = "{'bad' " + random_value(rng, 1) + "}";
            else if (shape == 6) input = random_value(rng, 2) + ", trailing";
            else input = "{ 'space' : [ " + random_value(rng, 1) + " , None ] }";
            const bool partial = (rng() % 3) == 0;
            if (partial && !input.empty()) input.resize(rng() % (input.size() + 1));
            cases.emplace_back(input, partial);
        }
    }
    auto arena = build_peg_parser([](common_peg_parser_builder & builder) {
        return builder.python_value();
    });
    for (const auto & item : cases) {
        common_peg_parse_context ctx(item.first, item.second ? COMMON_PEG_PARSE_FLAG_LENIENT
                                                             : COMMON_PEG_PARSE_FLAG_NONE);
        const auto result = arena.parse(ctx);
        const char * status = result.success() ? "success"
                             : result.need_more_input() ? "need-more" : "fail";
        std::cout << item.first << '\t' << (item.second ? 1 : 0) << '\t'
                  << status << '\t' << result.end << '\t' << result.nodes.size()
                  << '\t' << ctx.ast.size() << '\n';
    }
}

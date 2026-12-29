// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Test-only b13726 oracle for incremental JSON parse status.
#include "peg-parser.h"
#include <iostream>
#include <string>
#include <vector>

int main() {
    const std::vector<std::pair<std::string, bool>> cases = {
        {"", true}, {"1", true}, {"1.", true}, {"1e", true}, {"1e+", true},
        {"true", true}, {"null", true}, {"-1", true}, {"1.0", true},
        {"{", true}, {"{\"a\":", true}, {"{\"a\":1", true},
        {"[1,", true}, {"\"abc", true}, {"{\"a\":1}", true},
        {"[1,2]", false}, {"{x", true},
    };
    auto arena = build_peg_parser([](common_peg_parser_builder & builder) {
        return builder.json();
    });
    std::cout << "# llama.cpp b13726 JSON partial/complete cases=" << cases.size() << '\n';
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

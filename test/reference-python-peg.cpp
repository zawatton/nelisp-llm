// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Test-only b13726 oracle for the recursive Python PEG value parser.
#include "peg-parser.h"
#include <iostream>
#include <string>
#include <utility>
#include <vector>

int main() {
    const std::vector<std::pair<std::string, bool>> cases = {
        {"True", false}, {"False", false}, {"None", false}, {"-3.5e2", false},
        {"'cats'", false}, {"\"cats\"", false}, {"[]", false}, {"{}", false},
        {"[True, None, 1, 'x']", false},
        {"{'items': [1, {'ok': False}], 'name': 'n'}", false},
        {"{'items': [1,", true}, {"{'x':}", false}, {"[True False]", false},
        {"1.", true}, {"1e+", true}, {"None", true},
    };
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

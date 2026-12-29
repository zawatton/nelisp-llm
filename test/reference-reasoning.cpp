// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Small b13726 PEG oracle for reasoning tag whitespace behavior.
#include "peg-parser.h"

#include <iostream>
#include <map>
#include <string>

int main() {
    const std::string input = "<think>reason</think>\nHello";
    common_peg_parser_builder builder;
    builder.set_root(builder.sequence({
        builder.literal("<think>"),
        builder.tag("reasoning", builder.until("</think>")),
        builder.literal("</think>\n"),
        builder.tag("content", builder.rest()),
        builder.end()
    }));
    auto arena = builder.build();
    common_peg_parse_context context(input, COMMON_PEG_PARSE_FLAG_NONE);
    const auto result = arena.parse(context);
    std::map<std::string, std::string> values;
    context.ast.visit(result, [&](const common_peg_ast_node & node) {
        if (!node.tag.empty()) values[node.tag] = node.sanitized_text();
    });
    std::string escaped;
    for (char ch : input) escaped += ch == '\n' ? "\\n" : std::string(1, ch);
    std::cout << escaped << '\t'
              << (result.success() ? "success" : result.need_more_input() ? "need-more" : "fail")
              << '\t' << result.end << '\t' << values["reasoning"]
              << '\t' << values["content"] << '\n';
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the b13726 LFM2 Python-style tool-call parser.
#include "chat-peg-parser.h"

#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    const std::string input = "<|tool_call_start|>[special_function(arg1=1)]<|tool_call_end|>";
    const common_json tools = common_json::parse(
        R"([{"type":"function","function":{"name":"special_function","parameters":{"type":"object","properties":{"arg1":{"type":"integer"}},"required":["arg1"]}}}])");
    auto arena = build_chat_peg_parser([&](common_chat_peg_builder & parser) {
        return parser.sequence({
            parser.literal("<|tool_call_start|>"),
            parser.python_style_tool_calls(tools, true, true, true),
            parser.literal("<|tool_call_end|>"),
            parser.end()
        });
    });
    common_peg_parse_context context(input, COMMON_PEG_PARSE_FLAG_NONE);
    const auto parsed = arena.parse(context);
    common_chat_msg message;
    common_chat_peg_mapper mapper(message);
    mapper.from_ast(context.ast, parsed);
    if (message.tool_calls.empty()) {
        std::cout << "NO-CALL\t" << parsed.end << "\t" << context.ast.dump() << "\n";
        return 0;
    }
    const auto & call = message.tool_calls.front();
    std::cout << input << '\t' << (parsed.success() ? "success" : "fail") << '\t'
              << parsed.end << '\t' << call.name << '\t' << call.arguments << '\n';
}

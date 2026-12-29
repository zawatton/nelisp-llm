// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the b13726 LFM2 Python-style tool-call parser.
#include "chat-peg-parser.h"

#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    const common_json tools = common_json::parse(
        R"([{"type":"function","function":{"name":"special_function","parameters":{"type":"object","properties":{"arg1":{"type":"integer"}},"required":["arg1"]}}},{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"set_config","parameters":{"type":"object","properties":{"config":{"type":"object"}},"required":["config"]}}}])");
    auto arena = build_chat_peg_parser([&](common_chat_peg_builder & parser) {
        return parser.sequence({
            parser.literal("<|tool_call_start|>"),
            parser.python_style_tool_calls(tools, true, true, true),
            parser.literal("<|tool_call_end|>"),
            parser.end()
        });
    });
    auto emit = [&](const std::string & input) {
        common_peg_parse_context context(input, COMMON_PEG_PARSE_FLAG_NONE);
        const auto parsed = arena.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, parsed);
        std::string names;
        std::string arguments;
        for (const auto & call : message.tool_calls) {
            if (!names.empty()) {
                names += ",";
                arguments += ";";
            }
            names += call.name;
            arguments += call.arguments;
        }
        std::cout << input << '\t' << (parsed.success() ? "success" : "fail") << '\t'
                  << parsed.end << '\t' << names << '\t' << arguments << '\n';
    };
    emit("<|tool_call_start|>[special_function(arg1=1)]<|tool_call_end|>");
    emit("<|tool_call_start|>[special_function(arg1=1), get_time(city=\"Paris\")]<|tool_call_end|>");
    emit("<|tool_call_start|>[set_config(config={\"enabled\": True, \"count\": 3})]<|tool_call_end|>");
    emit("<|tool_call_start|>[set_config(config={\"enabled\": true, \"note\": null})]<|tool_call_end|>");
}

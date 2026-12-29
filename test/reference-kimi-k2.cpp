// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the b13726 Kimi K2 tool-call section parser.
#include "chat-peg-parser.h"

#include <iostream>

int main() {
    common_chat_peg_builder builder;
    auto make_call = [&](const std::string & name) {
        auto id = builder.tool_id(builder.literal("functions.") +
                                  builder.tool_name(builder.literal(name)) +
                                  builder.literal(":") + builder.chars("[0-9]", 1, -1));
        auto tool = builder.tool(
            builder.tool_open(id + builder.literal("<|tool_call_argument_begin|>")) +
            builder.tool_args(builder.json()) +
            builder.tool_close(builder.optional(builder.literal("<|tool_call_end|>"))));
        return builder.sequence({builder.literal("<|tool_call_begin|>"), tool});
    };
    auto root = builder.sequence({
        builder.literal("<|tool_calls_section_begin|>"),
        make_call("special_function"),
        builder.optional(make_call("get_time")),
        builder.literal("<|tool_calls_section_end|>"),
        builder.end()
    });
    builder.set_root(root);
    auto arena = builder.build();
    auto emit = [&](const std::string & input) {
        common_peg_parse_context context(input, COMMON_PEG_PARSE_FLAG_NONE);
        const auto parsed = arena.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, parsed);
        std::string names;
        std::string ids;
        std::string arguments;
        for (const auto & call : message.tool_calls) {
            if (!names.empty()) {
                names += ",";
                ids += ";";
                arguments += ";";
            }
            names += call.name;
            ids += call.id;
            arguments += call.arguments;
        }
        std::cout << input << '\t' << (parsed.success() ? "success" : "fail") << '\t'
                  << parsed.end << '\t' << names << '\t' << ids << '\t' << arguments << '\n';
    };
    emit("<|tool_calls_section_begin|><|tool_call_begin|>functions.special_function:0<|tool_call_argument_begin|>{\"arg1\": 1}<|tool_call_end|><|tool_calls_section_end|>");
    emit("<|tool_calls_section_begin|><|tool_call_begin|>functions.special_function:0<|tool_call_argument_begin|>{\"arg1\": 1}<|tool_call_end|><|tool_call_begin|>functions.get_time:1<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>");
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the Cohere markdown tool-call test in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include "json.h"
#include <iostream>
#include <string>

using json = common_json;

int main() {
    json tools = json::array({json{
        {"type", "function"},
        {"function", json{
            {"name", "special_function"},
            {"parameters", json{
                {"type", "object"},
                {"properties", json{{"arg1", json{{"type", "integer"}}}}}
            }}
        }}
    }});
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & builder) {
        auto calls = builder.standard_json_tools(
            "Action:\n```json\n", "```", tools, true, false,
            "tool_name", "parameters", true, false, "", "", {});
        return builder.sequence({
            builder.content(builder.until("Action:")),
            builder.optional(calls),
            builder.end()
        });
    });
    const std::string input =
        "Action:\n```json\n"
        "[{\"tool_name\": \"special_function\", \"parameters\": {\"arg1\": 1}}]\n"
        "```";
    common_peg_parse_context context(input);
    auto result = parser.parse(context);
    common_chat_msg message;
    common_chat_peg_mapper mapper(message);
    mapper.from_ast(context.ast, result);
    std::cout << (result.success() ? "success" : "fail") << '\t' << result.end << '\t'
              << message.content << '\t' << message.tool_calls.size();
    for (const auto & call : message.tool_calls) {
        std::cout << '\t' << call.id << '\t' << call.name << '\t' << call.arguments;
    }
    std::cout << '\n';
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the Mistral [TOOL_CALLS] JSON array test in tests/test-chat.cpp.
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
            "[TOOL_CALLS][", "]", tools, true, false,
            "", "", false, false, "id", "", {});
        return builder.sequence({
            builder.content(builder.until("[TOOL_CALLS]")),
            builder.optional(calls),
            builder.end()
        });
    });
    const std::string input =
        "[TOOL_CALLS][{\"name\": \"special_function\", \"arguments\": {\"arg1\": 1}, \"id\": \"123456789\"}]";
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

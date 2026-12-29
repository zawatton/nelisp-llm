// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for the GigaChat v3 call layout in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include "json.h"
#include <iomanip>
#include <iostream>
#include <string>

using json = common_json;

int main() {
    const std::string marker = "<|message_sep|>\n\nfunction call<|role_sep|>\n";
    json schema{{"type", "object"}, {"properties", json{{"arg1", json{{"type", "integer"}}}}}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto name = p.json_member("name", "\"" + p.tool_name(p.literal("special_function")) + "\"");
        auto args = p.json_member("arguments", p.tool_args(p.schema(p.json(), "tool-schema", schema)));
        auto call = p.tool(p.tool_open(p.literal("{") << name) << "," << args << "}");
        auto trigger = p.literal(marker) + call;
        auto root = p.literal("assistant<|role_sep|>\n") + p.content(p.until("<|message_sep|>\n\n"))
                    << p.trigger_rule("tool-call-root", p.repeat(trigger, 0, 1));
        return root + p.end();
    });
    const std::string inputs[] = {
        "assistant<|role_sep|>\n<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": \"special_function\", \"arguments\": {\"arg1\": 1}}",
        "assistant<|role_sep|>\nHello, world!\n<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": \"special_function\", \"arguments\": {\"arg1\": 1}}",
        "assistant<|role_sep|>\nHello, world!"
    };
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        for (unsigned char c : input)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t';
        for (unsigned char c : message.content)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec;
        for (const auto & call : message.tool_calls)
            std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

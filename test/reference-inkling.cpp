// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Inkling 1 and 2 blocks in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string H = "<|message_model|>";
    const std::string E = "<|end_message|>";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto thinking = p.literal(H) + p.literal("<|content_thinking|>")
            + p.reasoning(p.until(E)) + p.literal(E);
        auto text = p.literal(H) + p.literal("<|content_text|>")
            + p.content(p.until(E)) + p.literal(E);
        auto blocks = p.zero_or_more(thinking | text);
        auto body = p.tool_open(p.literal("{"))
            << p.json_member("name", p.literal("\"") + p.tool_name(p.string_content('"')) + p.literal("\""))
            << p.literal(",")
            << p.json_member("args", p.tool_args(p.json()))
            << p.tool_close(p.literal("}"));
        auto call = p.optional(p.literal(H)) + p.until("<|content_invoke_tool_json|>")
            + p.literal("<|content_invoke_tool_json|>") + p.tool(body) + p.literal(E);
        return p.literal(H) + blocks + p.optional(call + p.zero_or_more(call)) + p.end();
    });
    const std::string inputs[] = {
        H + H + "<|content_text|>Hello, world!\nWhat's up?" + E,
        H + H + "<|content_thinking|>I'm thinking" + E + H + "<|content_text|>Hello, world!\nWhat's up?" + E,
        H + "special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}" + E,
        H + H + "<|content_text|>Calling a tool." + E + H + "special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}" + E,
        H + H + "special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}" + E + H + "special_function_with_opt<|content_invoke_tool_json|>{\"name\":\"special_function_with_opt\",\"args\":{\"arg1\":1,\"arg2\":2}}" + E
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
        std::cout << std::dec << '\t';
        for (unsigned char c : message.reasoning_content)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        for (const auto & call : message.tool_calls)
            std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

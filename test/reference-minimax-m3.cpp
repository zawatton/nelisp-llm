// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder using the MiniMax M3 namespaced invoke and argument tags.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string ns = "]<]minimax[>[";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto bare_end = p.optional(p.literal("</mm:think>"));
        auto reasoning = p.optional(p.literal("<mm:think>") +
            p.reasoning(p.until("</mm:think>")) + p.literal("</mm:think>"));
        auto value = p.tool_arg_string_value(p.until(ns + "</city>"));
        auto arg = p.tool_arg(p.tool_arg_open(p.literal(ns + "<city>") + p.tool_arg_name(p.literal("city"))) +
                              value + p.tool_arg_close(p.literal(ns + "</city>")));
        auto invoke = p.tool(p.tool_open(p.literal(ns + "<invoke name=\"") +
            p.tool_name(p.literal("get_time")) + p.literal("\">")) + arg +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto calls = p.literal(ns + "<tool_call>\n") + invoke + p.literal(ns + "</tool_call>");
        auto content = p.content(p.until(ns + "<tool_call>"));
        return bare_end + reasoning + content + p.optional(calls) + p.end();
    });
    const std::string inputs[] = { "</mm:think>Hello, world!\nWhat's up?" };
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        for (unsigned char c : input) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t';
        for (unsigned char c : message.content) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t';
        for (unsigned char c : message.reasoning_content) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

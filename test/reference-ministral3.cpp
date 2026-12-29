// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Ministral 3 reasoning and tool blocks from tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto reasoning = p.optional("[THINK]" + p.reasoning(p.until_one_of({"[/THINK]", "[TOOL_CALLS]"})) +
                                    p.choice({p.literal("[/THINK]"), p.peek(p.literal("[TOOL_CALLS]"))}));
        auto call = p.tool(p.tool_open(p.tool_name(p.literal("special_function")) + "[ARGS]") +
                           p.tool_args(p.json()));
        return reasoning + p.content(p.until("[TOOL_CALLS]")) + p.optional("[TOOL_CALLS]" + call);
    });
    const std::string inputs[] = {
        "[THINK]I'm\nthinking[/THINK]Hello, world!",
        "[THINK]I'm\nthinking[/THINK][TOOL_CALLS]special_function[ARGS]{\"arg1\":1}",
        "[THINK]I'm\nthinking[TOOL_CALLS]special_function[ARGS]{\"arg1\":1}",
        "[TOOL_CALLS]special_function[ARGS]{\"arg1\":1}"
    };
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
        for (const auto & call : message.tool_calls) std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for TranslateGemma's translated model turn.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.literal("<start_of_turn>model\n") << p.content(p.rest());
    });
    const std::string inputs[] = {
        "<start_of_turn>model\nBonjour.",
        "<start_of_turn>model\nGuten Morgen!",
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
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

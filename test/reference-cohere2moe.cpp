// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 CoHere2 MoE content and reasoning results.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned char byte : text) {
        std::cout << hex[byte >> 4] << hex[byte & 15];
    }
}

int main() {
    const std::string turn_start = "<|START_OF_TURN_TOKEN|>";
    const std::string chatbot = "<|CHATBOT_TOKEN|>";
    const std::string think_start = "<|START_THINKING|>";
    const std::string think_end = "<|END_THINKING|>";
    const std::string text_start = "<|START_TEXT|>";
    const std::string text_end = "<|END_TEXT|>";
    const std::vector<std::string> outputs = {
        "I'm\nthinking" + think_end + text_start + "Hello, world!" + text_end,
        think_end + text_start + "Hello, world!" + text_end
    };
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(turn_start + chatbot);
        auto reasoning = p.optional(p.literal(think_start) +
            p.reasoning(p.until_one_of({ think_end, text_start, "<|START_ACTION|>" })) +
            p.optional(p.literal(think_end)));
        auto content = p.literal(text_start) + p.content(p.until(text_end)) +
            p.optional(p.literal(text_end));
        return generation_prompt + reasoning + content + p.optional(p.literal("<|END_OF_TURN_TOKEN|>")) + p.end();
    });
    for (const auto & output : outputs) {
        const std::string input = turn_start + chatbot + think_start + output;
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(message.content);
        std::cout << '\t';
        hex_text(message.reasoning_content);
        std::cout << '\n';
    }
}

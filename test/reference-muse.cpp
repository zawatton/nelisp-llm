// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 Muse recipient-message content and reasoning results.
#include "chat-peg-parser.h"
#include <iostream>
#include <string>
#include <vector>

static void hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned char byte : text) std::cout << hex[byte >> 4] << hex[byte & 15];
}

int main() {
    const std::string start = "<|start|>";
    const std::string message = "<|message|>";
    const std::string eom = "<|eom|>";
    const std::vector<std::string> outputs = {
        " to=user<|message|>Hello, world!",
        " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=user<|message|>Hello!",
        " to=self<|message|>thinking<|eom|><|start|>assistant to=commentary<|message|>Looking it up.<|eom|><|start|>assistant to=user<|message|>Done."
    };
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start_token = p.literal(start);
        auto message_token = p.literal(message);
        auto eom_token = p.literal(eom);
        auto assistant = p.rule("start", start_token + p.literal("assistant"));
        auto analysis = p.rule("analysis", p.literal(" to=self") + message_token +
            p.reasoning(p.until(eom)) + eom_token);
        auto preamble = p.rule("preamble", p.literal(" to=commentary") + message_token +
            p.content(p.until(eom)) + eom_token);
        auto aside = p.rule("aside", analysis | preamble);
        auto recipient = p.optional(p.literal(" to=user"));
        auto final_message = p.rule("final", recipient + message_token + p.content(p.until(eom)));
        return p.zero_or_more(assistant + aside) + assistant + final_message;
    });
    for (const auto & output : outputs) {
        const auto input = start + "assistant" + output;
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg parsed;
        common_chat_peg_mapper mapper(parsed);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(parsed.content);
        std::cout << '\t';
        hex_text(parsed.reasoning_content);
        std::cout << '\n';
    }
}

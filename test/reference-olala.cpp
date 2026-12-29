// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for Olala channel and tool-call parsing.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using json = common_json;
    json schema = {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}},
                   {"required", json::array({"q"})}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start = p.literal("<|im_start|>assistant");
        auto analysis = p.literal("<|channel_start|>analysis<|content|>") +
                        p.reasoning(p.until("<|channel_end|>")) + p.literal("<|channel_end|>");
        auto final = p.literal("<|channel_start|>final<|content|>") +
                     p.content(p.until("<|channel_end|>")) + p.literal("<|channel_end|>");
        auto call = p.tool(p.tool_open(p.literal("<call id=\"") + p.tool_id(p.until("\"")) +
            p.literal("\"><name>") + p.tool_name(p.literal("lookup")) +
            p.literal("</name><arguments>")) + p.tool_args(p.schema(p.json(), "tool-schema", schema)) +
            p.tool_close(p.literal("</arguments></call>")));
        auto tools = p.literal("<|channel_start|>tools<|content|><toolcalls>") + call +
                     p.literal("</toolcalls><|channel_end|>");
        return start + analysis + final + p.optional(tools) + p.end();
    });
    const std::string inputs[] = {
        "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|>",
        "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"c1\"><name>lookup</name><arguments>{\"q\":\"x\"}</arguments></call></toolcalls><|channel_end|>",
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

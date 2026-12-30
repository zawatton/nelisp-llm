// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for LLM-jp Harmony's space-after-token dialect.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using json = common_json;
    json schema = {{"type", "object"}, {"properties", {{"arg1", {{"type", "integer"}}}}},
                   {"required", json::array({"arg1"})}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto sp = p.chars("[ ]", 0, -1);
        auto channel = p.literal("<|channel|>") + sp;
        auto message = p.literal("<|message|>") + p.optional(p.literal(" "));
        auto start = p.literal("<|start|>") + sp + p.literal("assistant");
        auto analysis = channel + p.literal("analysis") + message +
                        p.reasoning(p.until("<|end|>")) + p.literal("<|end|>");
        auto final = channel + p.literal("final") + message +
                     p.content(p.until("<|end|>")) + p.literal("<|end|>");
        auto tool_for = [&](const std::string & name) {
            auto role_recipient = p.literal(" to=functions.") + p.tool_name(p.literal(name));
            auto channel_recipient = p.literal(" to=functions.") + p.tool_name(p.literal(name));
            auto tool = p.tool(p.tool_open(role_recipient + channel + p.literal("analysis") + message |
                                           channel + p.literal("analysis") + channel_recipient + message) +
                               p.tool_args(p.schema(p.json(), "tool-schema-" + name, schema)));
            return p.rule("tool-" + name, tool);
        };
        auto tool_choice = p.choice();
        tool_choice |= tool_for("special_function");
        tool_choice |= tool_for("search");
        auto tool_calls = tool_choice + p.zero_or_more(p.literal("<|end|>") + start + tool_choice);
        return p.zero_or_more(start + analysis) + start + (final | tool_calls) + p.end();
    });
    const std::string inputs[] = {
        "<|start|> assistant<|channel|> analysis<|message|>Think<|end|><|start|> assistant<|channel|> final<|message|>Hi<|end|>",
        "<|start|> assistant<|channel|> final<|message|>  padded<|end|>",
        "<|start|> assistant to=functions.special_function<|channel|> analysis<|message|>{\"arg1\":1}",
        "<|start|> assistant<|channel|> analysis to=functions.special_function<|message|>{\"arg1\":2}",
        "<|start|> assistant to=functions.special_function<|channel|> analysis<|message|>{\"arg1\":1}<|end|><|start|> assistant<|channel|> analysis to=functions.search<|message|>{\"arg1\":2}",
        "<|start|>assistant<|channel|>analysis<|message|>I'm thinking<|end|><|start|>assistant<|channel|>final<|message|>Hello, world!\nWhat's up?<|end|>",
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

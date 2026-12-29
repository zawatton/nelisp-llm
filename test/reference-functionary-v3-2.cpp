// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for Functionary v3.2 recipient based output.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using json = common_json;
    json schema = {{"type", "object"}, {"properties", {{"arg1", {{"type", "integer"}}}}},
                   {"required", json::array({"arg1"})}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal("<|start_header_id|>assistant<|end_header_id|>\n\n>>>");
        auto content = p.literal("all\n") + p.content(p.rest());
        auto tool = p.tool(p.tool_open(p.tool_name(p.literal("special_function")) + p.literal("\n")) +
                           p.tool_args(p.schema(p.json(), "tool-0-schema", schema)));
        return generation_prompt + p.choice({content, p.one_or_more(tool)}) + p.end();
    });
    const std::string prefix = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>";
    const std::string inputs[] = {
        prefix + "all\nHello, world!",
        prefix + "special_function\n{\"arg1\": 1}",
        prefix + "special_function\n{\"arg1\": 1}special_function\n{\"arg1\": 2}",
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

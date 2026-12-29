// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Functionary v3.2 mixed content and nonparallel tool output.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using json = common_json;
    const std::string name = "special_function";
    const std::string prefix = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(prefix);
        auto content_until_tool = p.literal("all\n") + p.content(p.until(">>>"));
        auto content_only = p.literal("all\n") + p.content(p.rest());
        auto tool = p.tool(p.tool_open(p.tool_name(p.literal(name)) + p.literal("\n")) +
                           p.tool_args(p.json()));
        auto content_and_tool = content_until_tool + p.literal(">>>") + tool;
        auto tool_choice = p.choice();
        tool_choice |= p.rule("tool-special", tool);
        auto tools_only = p.one_or_more(tool_choice);
        return generation_prompt + p.choice({content_and_tool, content_only, tools_only}) + p.end();
    });
    const std::string input = prefix +
        "all\nBefore call >>>special_function\n{\"arg1\":5}special_function\n{\"arg1\":6}";
    common_peg_parse_context context(input);
    auto result = parser.parse(context);
    common_chat_msg message;
    common_chat_peg_mapper mapper(message);
    mapper.from_ast(context.ast, result);
    for (unsigned char c : input) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
    std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t';
    for (unsigned char c : message.content) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
    std::cout << std::dec << '\t';
    if (message.reasoning_content.empty()) std::cout << '-';
    else for (unsigned char c : message.reasoning_content)
        std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
    for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
    std::cout << '\n';
}

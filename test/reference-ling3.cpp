// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Ling 3 reasoning and tagged calls in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string call = "<tool_call>get_time\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto opener = p.optional(p.literal("<role>ASSISTANT</role>") + p.optional(p.space()));
        auto arg = p.tool_arg(p.tool_arg_open(p.literal("<arg_key>") + p.tool_arg_name(p.literal("city")) +
            p.literal("</arg_key>")) + p.optional(p.space()) + p.literal("<arg_value>") +
            p.tool_arg_string_value(p.until("</arg_value>")) + p.tool_arg_close(p.literal("</arg_value>")));
        auto tool = p.rule("ling3-tool-0", p.tool(p.tool_open(p.literal("<tool_call>") +
            p.tool_name(p.literal("get_time")) + p.optional(p.space())) + p.tool_args(arg) +
            p.tool_close(p.optional(p.space()) + p.literal("</tool_call>"))));
        auto reasoning = p.optional(p.reasoning(p.until_one_of({"</think>", "<tool_call>"})) +
                                    p.optional(p.literal("</think>")));
        auto content = p.optional(p.content(p.until_one_of({"<tool_call>", "<|role_end|>"})));
        auto calls = p.optional(tool + p.zero_or_more(p.space() + tool));
        auto tail = p.optional(p.content(p.until("<|role_end|>"))) + p.optional(p.literal("<|role_end|>"));
        return opener + reasoning + content + calls + tail + p.end();
    });
    const std::string inputs[] = {
        "I need to check the time first.\n" + call,
        "Let me check the time.\n</think>\nChecking it now.\n" + call,
        call + "\nThe time has been checked.",
        "</think>Here is the answer.<|role_end|>",
        "</think>\n" + call + "\n" + call,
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

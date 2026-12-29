// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for DeepSeek V4.1 DSML reasoning and tool calls in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string A = "<｜Assistant｜><think>";
    const std::string B = "<｜DSML｜ calls>";
    const std::string E = "</｜DSML｜ calls>";
    const std::string t1 = "<｜DSML｜ invoke name=\"get_time\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
    const std::string t2 = "<｜DSML｜ invoke name=\"special_function\">\n<｜DSML｜ parameter name=\"arg1\" string=\"false\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto get_time = p.tool(p.tool_open(p.literal("<｜DSML｜ invoke name=\"") + p.tool_name(p.literal("get_time")) + p.literal("\">\n")) +
            p.tool_arg(p.tool_arg_open(p.literal("<｜DSML｜ parameter name=\"") +
                p.tool_arg_name(p.literal("city")) + p.literal("\" string=\"true\">")) +
                p.tool_arg_string_value(p.until("</｜DSML｜ parameter>")) +
                p.tool_arg_close(p.literal("</｜DSML｜ parameter>"))) + p.space() + p.tool_close(p.literal("</｜DSML｜ invoke>")));
        auto special = p.tool(p.tool_open(p.literal("<｜DSML｜ invoke name=\"") + p.tool_name(p.literal("special_function")) + p.literal("\">\n")) +
            p.tool_arg(p.tool_arg_open(p.literal("<｜DSML｜ parameter name=\"") +
                p.tool_arg_name(p.literal("arg1")) + p.literal("\" string=\"false\">")) +
                p.tool_arg_json_value(p.json_number()) +
                p.tool_arg_close(p.literal("</｜DSML｜ parameter>"))) + p.space() + p.tool_close(p.literal("</｜DSML｜ invoke>")));
        auto choices = p.choice({p.rule("tool-0", get_time), p.rule("tool-1", special)});
        auto section = p.optional(p.literal(B) + p.space() + choices + p.zero_or_more(p.space() + choices) + p.space() + p.literal(E));
        auto reasoning = p.optional(p.literal("<think>") + p.reasoning(p.until_one_of({"</think>", B})) + p.optional(p.literal("</think>")));
        auto content = p.optional(p.content(p.until_one_of({"\n\n" + B, B})) + p.space());
        return p.literal("<｜Assistant｜>") + reasoning + content + section + p.end();
    });
    const std::string inputs[] = {
        A + "</think>Hello, world!\nWhat's up?",
        A + "I'm\nthinking</think>Hello, world!\nWhat's up?",
        A + "Let me check the time</think>\n\n" + B + "\n" + t1 + "\n" + E,
        A + "Calling both</think>\n\n" + B + "\n" + t1 + "\n" + t1 + "\n" + E,
        A + "Thinking about it</think>Let me call the function.\n\n" + B + "\n" + t2 + "\n" + E,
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

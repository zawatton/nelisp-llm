// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for K2 Horizon reasoning and XML/JSON call blocks from tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string gen = "<|ifm|im_start|>assistant\n";
    const std::string section = "<ifm|tool_calls>";
    const std::string call_open = "<ifm|tool_call>";
    const std::string call_close = "</ifm|tool_call>";
    const std::string section_close = "</ifm|tool_calls>";
    using json = common_json;
    json tools = json::array({ json{{"type", "function"}, {"function", json{{"name", "special_function"},
        {"parameters", json{{"type", "object"}, {"properties", json{{"arg1", json{{"type", "integer"}}}}},
                           {"required", json::array({"arg1"})}}}}}} });
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto reasoning = p.optional("<ifm|think>" + p.space() +
            p.reasoning(p.until_one_of({"</ifm|think>", section})) +
            p.choice({p.literal("</ifm|think>"), p.peek(p.literal(section))}));
        auto arg_close = p.tool_arg_close(p.literal("</ifm|arg_value>"));
        auto arg = p.space() + p.tool_arg(
            p.tool_arg_open(p.literal("<ifm|arg_key>") + p.tool_arg_name(p.literal("arg1")) + p.literal("</ifm|arg_key>")) + p.space() +
            p.literal("<ifm|arg_value>") + p.tool_arg_json_value(p.json_number()) + arg_close);
        auto args = p.permute("tool-0-args", { arg });
        auto xml_call = p.rule("tool-xml-special", p.tool(
            p.tool_open(p.literal(call_open) + p.tool_name(p.literal("special_function")) + "\n") +
            p.tool_args(args) << p.tool_close(p.literal(call_close))));
        auto json_call = p.standard_json_tools(call_open, call_close, tools, true, false);
        auto tool_call = p.choice({xml_call, json_call});
        auto tool_calls = p.optional(section <<
            (tool_call + p.zero_or_more(p.space() + tool_call)) << section_close);
        return p.literal(gen) + reasoning + p.content(p.until(section)) + tool_calls;
    });
    const std::string inputs[] = {
        "I'm\nthinking</ifm|think>Hello, world!\nWhat's up?",
        "I'm\nthinking",
        "I'm\nthinking</ifm|think><ifm|tool_calls>\n<ifm|tool_call>special_function\n<ifm|arg_key>arg1</ifm|arg_key>\n<ifm|arg_value>1</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>",
        "<ifm|tool_calls>\n<ifm|tool_call>{\"name\": \"special_function\", \"arguments\": {\"arg1\": 1}}</ifm|tool_call>\n</ifm|tool_calls>",
    };
    size_t index = 0;
    for (const auto & suffix : inputs) {
        const auto input = gen + "<ifm|think>\n" + suffix;
        common_peg_parse_context context(input, index == 1 ? COMMON_PEG_PARSE_FLAG_LENIENT : COMMON_PEG_PARSE_FLAG_NONE);
        index++;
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

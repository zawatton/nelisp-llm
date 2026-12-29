// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Kimi K3 XTML reasoning and tool sections in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    using json = common_json;
    const std::string gen = "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>";
    const std::string call = "<|open|>call tool=\"special_function\" index=\"1\"<|sep|>"
        "<|open|>argument key=\"arg1\" type=\"number\"<|sep|>1<|close|>argument<|sep|>"
        "<|close|>call<|sep|>";
    json tools = json::array({ json{{"type", "function"}, {"function", json{{"name", "special_function"},
        {"parameters", json{{"type", "object"}, {"properties", json{{"arg1", json{{"type", "integer"}}}}},
                            {"required", json::array({"arg1"})}}}}}} });
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        const std::string think_end = "<|close|>think<|sep|>";
        const std::string response_start = "<|open|>response<|sep|>";
        const std::string response_end = "<|close|>response<|sep|>";
        const std::string tools_start = "<|open|>tools<|sep|>";
        const std::string tools_end = "<|close|>tools<|sep|>";
        const std::string message_end = "<|close|>message<|sep|>";
        const std::string think_start = "<|open|>think<|sep|>";
        auto reasoning = p.optional(p.reasoning(p.until_one_of({think_end, response_start})) + p.optional(p.literal(think_end)));
        auto content = p.optional(p.literal(response_start)) + p.content(p.until_one_of({response_end, tools_start, message_end})) + p.optional(p.literal(response_end));
        auto value = p.tool_arg_json_value(p.json_number());
        auto arg = p.tool_arg(p.tool_arg_open(p.literal("<|open|>argument key=\"") + p.tool_arg_name(p.literal("arg1")) + p.literal("\" type=\"number\"<|sep|>")) + value + p.tool_arg_close(p.literal("<|close|>argument<|sep|>")));
        auto call_rule = p.rule("kimi-k3-tool-0", p.tool(p.tool_open(p.literal("<|open|>call tool=\"") + p.tool_name(p.literal("special_function")) + p.literal("\" index=\"1\"<|sep|>")) + p.tool_args(arg) + p.tool_close(p.literal("<|close|>call<|sep|>"))));
        auto tools_rule = p.optional(p.literal(tools_start) + p.one_or_more(call_rule) + p.literal(tools_end));
        return p.optional(p.literal("<|open|>message role=\"assistant\"<|sep|>")) +
            p.optional(p.literal(think_start)) + reasoning + content + tools_rule +
            p.optional(p.literal(message_end)) + p.optional(p.literal("<|end_of_msg|>")) + p.end();
    });
    const std::string inputs[] = {
        gen + "I'm thinking about this" + "<|close|>think<|sep|><|open|>response<|sep|>Hello<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>",
        gen + "I was still thinking when the budget ran out",
        gen + "<|close|>think<|sep|><|open|>response<|sep|>On it.<|close|>response<|sep|><|open|>tools<|sep|>" + call + "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
    };
    for (size_t i = 0; i < 3; ++i) {
        const auto & input = inputs[i];
        common_peg_parse_context context(input, i == 1 ? COMMON_PEG_PARSE_FLAG_LENIENT : COMMON_PEG_PARSE_FLAG_NONE);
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

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for Apertus 1.5 tool and reasoning blocks in tests/test-chat.cpp.
#include "chat-peg-parser.h"
#include "json.h"
#include <iomanip>
#include <iostream>
#include <string>

using json = common_json;

int main() {
    json tools = json::array({
        json{{"type", "function"}, {"function", json{{"name", "special_function"}, {"parameters", json{
            {"type", "object"}, {"properties", json{{"arg1", json{{"type", "integer"}}}}}
        }}}}},
        json{{"type", "function"}, {"function", json{{"name", "python"}, {"parameters", json{
            {"type", "object"}, {"properties", json{{"code", json{{"type", "string"}}}}}
        }}}}}
    });
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto choices = p.choice();
        for (const auto & tool : tools) {
            const auto & fn = tool.at("function");
            const std::string name = fn.at("name");
            auto key = p.atomic(p.tool_open(p.literal("{") + p.space() + p.literal("\"")
                + p.tool_name(p.literal(name)) + p.literal("\"") + p.space() + p.literal(":")));
            auto call = p.rule("tool-" + name, p.tool(key + p.space()
                + p.tool_args(p.schema(p.json(), "tool-schema", fn.at("parameters")))
                + p.space() + p.tool_close(p.literal("}"))));
            choices |= call;
        }
        auto calls = choices + p.zero_or_more(p.space() + p.literal(",") + p.space() + choices);
        auto section = p.trigger_rule("tool-call", p.literal("<|tools_prefix|>") + p.space()
            + p.literal("[") + p.space() + calls + p.space() + p.literal("]") + p.space()
            + p.optional(p.literal("<|tools_suffix|>")));
        auto reasoning = p.optional(p.literal("<|inner_prefix|>")
            + p.reasoning(p.until("<|inner_suffix|>")) + p.literal("<|inner_suffix|>"));
        return p.literal("<|assistant_start|>") + reasoning + p.content(p.until("<|tools_prefix|>"))
            + p.optional(section) + p.content(p.rest()) + p.end();
    });
    const std::string inputs[] = {
        "<|assistant_start|><|tools_prefix|>[{\"special_function\": {\"arg1\": 1}}]<|tools_suffix|>",
        "<|assistant_start|>Calling a tool.<|tools_prefix|>[{\"special_function\": {\"arg1\": 1}}]<|tools_suffix|>",
        "<|assistant_start|><|inner_prefix|>Check the schema.<|inner_suffix|>answer",
        "<|assistant_start|><|tools_prefix|>[{\"special_function\": {\"arg1\": 1}}]"
    };
    for (size_t index = 0; index < sizeof(inputs) / sizeof(inputs[0]); ++index) {
        const auto & input = inputs[index];
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        for (unsigned char c : input)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t';
        for (unsigned char c : message.content)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t';
        for (unsigned char c : message.reasoning_content)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        for (const auto & call : message.tool_calls)
            std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

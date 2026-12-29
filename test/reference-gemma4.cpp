// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder using common/parsers/gemma4.cpp value rules and mapper.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using gemma4 = common_chat_peg_gemma4_mapper;

void value_rules(common_chat_peg_builder & p) {
    auto quote = p.token("<|\"|>");
    p.rule("gemma4-string", p.tag(gemma4::STRING, quote + p.tag(gemma4::STRING_CONTENT, p.until(quote)) + quote));
    p.rule("gemma4-bool", p.tag(gemma4::BOOL, p.json_bool()));
    p.rule("gemma4-null", p.tag(gemma4::NULL_, p.json_null()));
    p.rule("gemma4-number", p.tag(gemma4::NUMBER, p.json_number()));
    p.rule("gemma4-dict-key", p.tag(gemma4::DICT_KEY, p.choice({
        quote + p.tag(gemma4::DICT_KEY_NAME, p.until(quote)) + quote,
        p.literal("\"") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^\"]", 1, -1)) + p.literal("\""),
        p.literal("'") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^']", 1, -1)) + p.literal("'"),
        p.tag(gemma4::DICT_KEY_NAME, p.chars("[^:}]", 1, -1)),
    }) + p.literal(":")));
    p.rule("gemma4-dict-kv", p.tag(gemma4::DICT_KV,
        p.ref("gemma4-dict-key") + p.space() + p.ref("gemma4-value")));
    p.rule("gemma4-dict", [&]() {
        auto ws = p.space();
        auto member = p.ref("gemma4-dict-kv");
        auto members = p.sequence({member, p.zero_or_more(p.sequence({p.literal(","), ws, member}))});
        return p.tag(gemma4::DICT, p.sequence({p.literal("{"), ws,
            p.choice({p.literal("}"), p.sequence({members, ws, p.literal("}")})})}));
    });
    p.rule("gemma4-array", [&]() {
        auto ws = p.space();
        auto value = p.ref("gemma4-value");
        auto elements = p.sequence({value, p.zero_or_more(p.sequence({p.literal(","), ws, value}))});
        return p.tag(gemma4::ARRAY, p.sequence({p.literal("["), ws,
            p.choice({p.literal("]"), p.sequence({elements, ws, p.literal("]")})})}));
    });
    p.rule("gemma4-value", [&]() { return p.choice({
        p.ref("gemma4-string"), p.ref("gemma4-dict"), p.ref("gemma4-array"),
        p.ref("gemma4-number"), p.ref("gemma4-bool"), p.ref("gemma4-null")}); });
}
}

int main() {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        value_rules(p);
        auto tool_start = p.token("<|tool_call>");
        auto tool = p.tool(p.tool_open(p.tool_name(p.literal("get_time")) + p.peek(p.literal("{"))) +
                           p.tool_args(p.ref("gemma4-dict")) + p.tool_close(p.token("<tool_call|>")));
        auto call = tool_start + p.literal("call:") + tool;
        auto thought = p.optional(p.literal("<|channel>thought") +
            p.reasoning(p.until_one_of({"<channel|>", "<|tool_call>"})) +
            p.optional(p.literal("<channel|>")));
        auto content = p.optional(p.content(p.until("<|tool_call>")));
        return thought + content + p.optional(call) + p.end();
    });
    const std::string inputs[] = {
        "<|channel>thoughtThinking<channel|>answer",
        "<|channel>thoughtThinking<|tool_call>call:get_time{city:<|\"|>London<|\"|>, n:2}<tool_call|>",
        "<|tool_call>call:get_time{nested:{\"x\":[1,true,null]}, 'city':<|\"|>Tokyo<|\"|>}<tool_call|>",
    };
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_gemma4_mapper mapper(message);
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

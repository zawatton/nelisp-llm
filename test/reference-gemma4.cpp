// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder using common/parsers/gemma4.cpp value rules and mapper.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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
        auto start = p.rule("start", p.optional(p.token("<|turn>") + p.literal("model\n")));
        auto channel_start = p.token("<|channel>");
        auto channel_end = p.token("<channel|>");
        auto think_start = channel_start + p.literal("thought");
        auto tool_start = p.token("<|tool_call>");
        auto think_end = channel_end | p.peek(tool_start);
        p.rule("thought", think_start + p.space() +
               p.reasoning(p.until(channel_end | tool_start)) + think_end);
        auto consume_empty_channels = p.gbnf(
            p.zero_or_more(channel_start + p.negate(p.literal("thought"))), "");
        auto thought = (p.peek(channel_start) + consume_empty_channels + p.ref("thought")) |
                       p.negate(channel_start);
        auto make_tool = [&](const std::string & name) {
            return p.tool(p.tool_open(p.tool_name(p.literal(name)) + p.peek(p.literal("{"))) +
                          p.tool_args(p.ref("gemma4-dict")));
        };
        auto tool = p.choice({ make_tool("get_time"), make_tool("get_weather"),
                               make_tool("empty_args"), make_tool("special_function"),
                               make_tool("amount"), make_tool("toggle"),
                               make_tool("set_nullable"), make_tool("todo_list"),
                               make_tool("set_config"), make_tool("shape"),
                               make_tool("odd name"), make_tool("slash/name"),
                               make_tool("東京") });
        auto tool_call_rest = p.literal("call:") + tool + p.token("<tool_call|>");
        auto tool_call = p.rule("tool-call", tool_start + tool_call_rest);
        auto tool_calls = p.trigger_rule("tool-calls", tool_start,
                                         tool_call_rest + p.zero_or_more(tool_call));
        auto scan_to_toolcall = p.rule("scan-to-toolcall", p.until(tool_start));
        auto content = p.rule("content", p.content(p.until(channel_start | channel_end | tool_start)));
        auto message = p.rule("message", thought + content);
        return start + p.zero_or_more(message) + scan_to_toolcall + p.optional(tool_calls) + p.end();
    });
    std::vector<std::string> inputs = {
        "<|channel>thoughtThinking<channel|>answer",
        "<|channel>thought\nI'm thinking<channel|>Hello, world!\nWhat's up?",
        "<|channel>thoughtThinking<|tool_call>call:get_time{city:<|\"|>London<|\"|>, n:2}<tool_call|>",
        "<|tool_call>call:get_time{nested:{\"x\":[1,true,null]}, 'city':<|\"|>Tokyo<|\"|>}<tool_call|>",
        "<|tool_call>call:get_time{n:1}<tool_call|><|tool_call>call:get_time{n:2}<tool_call|>",
        "<|tool_call>call:get_time{two words:1,comma,key:2}<tool_call|>",
        "<|tool_call>call:get_time{city:London}<tool_call|>",
        "<|tool_call>oops<tool_call|>",
        "<|tool_call>call:get_time{city:}<tool_call|>",
        "<|tool_call>call:get_time{city:\"London}<tool_call|>",
        "<|tool_call>call:get_time{city:London",
        "<|tool_call>call:get_time{\"\":1}<tool_call|>",
        "<|tool_call>call:get_time{'':1}<tool_call|>",
        "<|tool_call>call:get_time{<|\"|>:1}<tool_call|>",
        "<|tool_call>call:get_time{\"unclosed:1}<tool_call|>",
        "<|tool_call>call:get_time{'unclosed:1}<tool_call|>",
        "<|tool_call>call:get_time{<|\"|>unclosed:1}<tool_call|>",
        "<|tool_call>call:get_time{n:-}<tool_call|>",
        "<|tool_call>call:get_time{n:01}<tool_call|>",
        "<|tool_call>call:get_time{n:1.}<tool_call|>",
        "<|tool_call>call:get_time{n:1e}<tool_call|>",
        "<|tool_call>call:get_time{n:1e+}<tool_call|>",
        "<|tool_call>call:get_time{n:+1}<tool_call|>",
        "<|tool_call>call:get_time{n:1e-2}<tool_call|>",
        "<|tool_call>call:get_time{n:-0}<tool_call|>",
        "<|tool_call>call:get_time{n:1E+2}<tool_call|>",
        "<|tool_call>call:get_time{x:1,x:2}<tool_call|>",
        "<|tool_call>call:get_time{\"x\":1,x:2}<tool_call|>",
        "<|tool_call>call:odd name{n:7}<tool_call|>",
        "<|tool_call>call:slash/name{n:8}<tool_call|>",
        "<|tool_call>call:東京{n:9}<tool_call|>",
        "<|tool_call>call:get_time {n:10}<tool_call|>",
        "<|tool_call>call:shape{edits:[{newText:<|\"|>b<|\"|>,oldText:<|\"|>a<|\"|>}],path:<|\"|>f.c<|\"|>}<tool_call|>",
        "Hello, world!",
        "<|channel>thought\nI'm\nthinking<channel|>Hello, world!\nWhat's up?",
        "<|channel>thought<channel|>Hello, world!\nWhat's up?",
        "<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|>",
        "<|tool_call>call:get_time{city:<|\"|>San Francisco<|\"|>}<tool_call|>",
        "<|tool_call>call:empty_args{}<tool_call|>",
        "Hello, world!\nWhat's up?<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|channel>thought\nI'm\nthinking<channel|><|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|channel>thought\nI'm\nthinking<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|tool_call>call:special_function{arg1:42}<tool_call|>",
        "<|tool_call>call:special_function{arg1:-7}<tool_call|>",
        "<|tool_call>call:amount{orig:3.14}<tool_call|>",
        "<|tool_call>call:toggle{enabled:true}<tool_call|>",
        "<|tool_call>call:toggle{enabled:false}<tool_call|>",
        "<|tool_call>call:set_nullable{value:null}<tool_call|>",
        "<|tool_call>call:todo_list{todos:[<|\"|>buy milk<|\"|>,<|\"|>walk dog<|\"|>]}<tool_call|>",
        "<|tool_call>call:set_config{config:{theme:<|\"|>dark<|\"|>,count:3}}<tool_call|>",
        "<|tool_call>call:todo_list{todos:[]}<tool_call|>",
        "<|tool_call>call:set_config{config:{}}<tool_call|>",
        "<|tool_call>call:amount{orig:1.5e10}<tool_call|>",
        "<|tool_call>call:shape{edits:[{newText:<|\"|>b<|\"|>,oldText:<|\"|>a<|\"|>}],path:<|\"|>f.c<|\"|>}<tool_call|>",
        "<|tool_call>call:shape{count:3,edits:[],headers:{<|\"|>accept:lang<|\"|>:<|\"|>en<|\"|>,'content-type':<|\"|>text<|\"|>},mode:<|\"|>fast<|\"|>,options:{b:1,a:[true]},path:<|\"|>f<|\"|>}<tool_call|>",
        "<|tool_call>call:shape{edits:[],headers:{\"content-type\":<|\"|>text<|\"|>},path:<|\"|>f<|\"|>}<tool_call|>",
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<channel|>",
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|>",
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|><channel|>",
        "<|channel><|channel>thought\n<channel|>Hello, world!\nWhat's up?",
    };
    const uint32_t seeds[] = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639,
        610839776, 3735928559, 826366246, 655894552, 2882400001, 1985229328,
        4207869677, 3221344269, 2416832525, 1806154430,
    };
    std::cerr << "Gemma 4 random seeds: 833697574,270544960,1592594996,2130750037,195936478,324508639,610839776,3735928559,826366246,655894552,2882400001,1985229328,4207869677,3221344269,2416832525,1806154430\n";
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 64; ++i) {
            const int shape = (int)(rng() % 12);
            const int n = (int)(rng() % 10000);
            const std::string token_string = "<|\"|>s" + std::to_string(n) + "<|\"|>";
            const std::string scalar = shape % 3 == 0 ? std::to_string(n) :
                                       shape % 3 == 1 ? (rng() % 2 ? "true" : "false") : "null";
            const std::string value = shape == 0 ? scalar :
                shape == 1 ? token_string :
                shape == 2 ? "[" + std::to_string(n) + ",true,null]" :
                shape == 3 ? "{child:" + scalar + ",arr:[1,2]}" :
                shape == 4 ? "{'quoted':" + token_string + ",nested:{x:" + std::to_string(n) + "}}" :
                shape == 5 ? "[" + token_string + ",{x:false}]" :
                shape == 6 ? "[]" :
                shape == 7 ? "{}" :
                shape == 8 ? "{first:" + std::to_string(n) + ",second:" + token_string + "}" :
                shape == 9 ? "[[" + std::to_string(n) + "],[]]" :
                shape == 10 ? "{flag:false,values:[-" + std::to_string(n) + "]}" :
                              "[{a:" + scalar + "},[" + token_string + "]]";
            const std::string key = shape % 8 == 0 ? "'k" + std::to_string(i) + "'" :
                                    shape % 8 == 1 ? "\"k" + std::to_string(i) + "\"" :
                                    shape % 8 == 2 ? "k" + std::to_string(i) :
                                    shape % 8 == 3 ? "<|\"|>k" + std::to_string(i) + "<|\"|>" :
                                    shape % 8 == 4 ? "two words" :
                                    shape % 8 == 5 ? "comma,key" :
                                    shape % 8 == 6 ? "a_b" : "<|\"|>";
            const std::string body = "call:get_time{" + key + ":" + value + "}";
            const std::string prefix = rng() % 2 ? "<|channel>thoughtr" + std::to_string(n) : "";
            inputs.push_back(prefix + "<|tool_call>" + body + "<tool_call|>");
        }
    }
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
        std::cout << std::dec << '\t' << message.tool_calls.size();
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for LLM-jp Harmony's space-after-token dialect.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    using json = common_json;
    json schema = {{"type", "object"}, {"properties", {{"arg1", {{"type", "integer"}}}}},
                   {"required", json::array({"arg1"})}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto sp = p.chars("[ ]", 0, -1);
        auto channel_tag = p.literal("<|channel|>") + sp;
        auto message = p.literal("<|message|>") + p.optional(p.literal(" "));
        auto start = p.rule("start", p.literal("<|start|>") + sp + p.literal("assistant"));
        auto end = p.literal("<|end|>");
        auto content = p.until(end);
        auto analysis_header = channel_tag + p.literal("analysis") + message;
        auto analysis = p.rule("analysis", analysis_header + p.reasoning(content) + end);
        auto final = p.rule("final", channel_tag + p.literal("final") + message + p.content(content));
        auto channel = channel_tag + (p.literal("commentary") | p.literal("analysis"));
        auto constraint_type = p.chars("[A-Za-z0-9_-]", 1, -1);
        auto constraint = p.optional(p.space() + p.optional(p.literal("<|constrain|>") + sp) + constraint_type);
        auto choice = p.choice();
        for (const auto & name : {"special_function", "search", "odd name", "東京"}) {
            auto recipient = p.literal(" to=functions.") + p.tool_name(p.literal(name));
            auto args = p.tool_args(p.schema(p.json(), std::string("tool-schema-") + name, schema));
            auto role = p.tool(p.tool_open(recipient + channel + constraint + message) + args);
            auto in_channel = p.tool(p.tool_open(channel + recipient + constraint + message) + args);
            choice |= p.rule(std::string("tool-") + name, role | in_channel);
        }
        auto calls = choice + p.zero_or_more(end + start + choice);
        return p.zero_or_more(start + analysis) + start + (calls | final) + p.end();
    });
    std::vector<std::string> inputs = {
        "<|start|> assistant<|channel|> final<|message|> Hello, world!\nWhat's up?",
        "<|start|> assistant<|channel|> final<|message|>  padded",
        "<|start|> assistant<|channel|> analysis<|message|> I'm\nthinking<|end|><|start|> assistant<|channel|> final<|message|> Hello, world!\nWhat's up?",
        "<|start|> assistant<|channel|> analysis<|message|> I'm\nthinking<|end|><|start|> assistant to=functions.special_function<|channel|> commentary <|constrain|>  json<|message|> {\"arg1\": 1}",
        "<|start|> assistant<|channel|> commentary to=functions.special_function<|message|> {\"arg1\": 1}",
        "<|start|> assistant to=functions.odd name<|channel|> commentary <|constrain|>  json<|message|> {\"arg1\": 2}",
        "<|start|> assistant<|channel|> commentary to=functions.東京<|message|> {\"arg1\": 3}",
        "<|start|> assistant<|channel|> analysis<|message|> I'm\nthinking<|end|><|start|> assistant to=functions.special_function<|channel|> commentary <|constrain|>  json<|message|> {\"arg1\": 1}<|end|><|start|> assistant to=functions.special_function<|channel|> commentary <|constrain|>  json<|message|> {\"arg1\": 2}",
        "<|start|> assistant<|channel|> analysis<|message|> I'm\nthinking",
        "<|start|>assistant<|channel|>analysis<|message|>I'm thinking<|end|><|start|>assistant<|channel|>final<|message|>Hello, world!\nWhat's up?",
    };
    const std::vector<unsigned int> seeds = {833697574, 270544960, 1592594996, 2130750037};
    const std::vector<std::string> shapes = {
        "", "thinking", "  padded\nline", "{\"a\":[1,true,null]}",
        "<|channel|>final<|message|>inner marker text",
        "<|start|> assistant to=functions.search<|message|>{\"q\":\"x\"}",
        "Unicode: ", "Open bracket { \"unfinished\": ["
    };
    for (unsigned int seed : seeds) {
        std::mt19937 rng(seed);
        std::cerr << "seed=" << seed << '\n';
        for (unsigned int i = 0; i < 32; ++i) {
            std::string body = shapes[i % shapes.size()];
            if (i % shapes.size() == 1 || i % shapes.size() == 6) {
                body += std::to_string(rng());
            }
            inputs.push_back("<|start|> assistant<|channel|> analysis<|message|> " + body);
        }
    }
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
        if (message.reasoning_content.empty()) std::cout << '-';
        else for (unsigned char c : message.reasoning_content)
            std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

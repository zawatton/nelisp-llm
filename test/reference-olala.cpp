// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for Olala channel and tool-call parsing.
#include "chat-peg-parser.h"
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static common_json random_value(std::mt19937 & rng, int depth) {
    using json = common_json;
    const int kind = depth == 0 ? (int) (rng() % 5) : (int) (rng() % 7);
    switch (kind) {
        case 0: return nullptr;
        case 1: return (rng() & 1) != 0;
        case 2: return (int) (rng() % 2001) - 1000;
        case 3: return (double) ((int) (rng() % 20001) - 10000) / 100.0;
        case 4: return std::string("value-\\\"") + std::to_string(rng() % 1000);
        case 5: {
            json result = json::array();
            const int size = (int) (rng() % 4);
            for (int i = 0; i < size; ++i) result.push_back(random_value(rng, depth - 1));
            return result;
        }
        default: {
            json result = json::object();
            const int size = (int) (rng() % 4);
            for (int i = 0; i < size; ++i)
                result[std::string("k") + std::to_string(i)] = random_value(rng, depth - 1);
            return result;
        }
    }
}

int main() {
    using json = common_json;
    json schema = {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}},
                   {"required", json::array({"q"})}};
    json schema2 = {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}},
                     {"count", {{"type", "integer"}}}}}, {"required", json::array({"q"})}};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start = p.literal("<|im_start|>assistant");
        auto analysis = p.literal("<|channel_start|>analysis<|content|>") +
                        p.reasoning(p.until("<|channel_end|>")) + p.literal("<|channel_end|>");
        auto final = p.literal("<|channel_start|>final<|content|>") +
                     p.content(p.until("<|channel_end|>")) + p.literal("<|channel_end|>");
        auto call = p.tool(p.tool_open(p.literal("<call id=\"") + p.tool_id(p.until("\"")) +
            p.literal("\">") + p.space() + p.literal("<name>") + p.tool_name(p.literal("lookup")) +
            p.literal("</name>") + p.space() + p.literal("<arguments>")) +
            p.tool_args(p.schema(p.json(), "tool-schema", schema)) +
            p.tool_close(p.literal("</arguments>") + p.space() + p.literal("</call>")));
        auto call2 = p.tool(p.tool_open(p.literal("<call id=\"") + p.tool_id(p.until("\"")) +
            p.literal("\">") + p.space() + p.literal("<name>") + p.tool_name(p.literal("search")) +
            p.literal("</name>") + p.space() + p.literal("<arguments>")) +
            p.tool_args(p.schema(p.json(), "tool-schema2", schema2)) +
            p.tool_close(p.literal("</arguments>") + p.space() + p.literal("</call>")));
        auto tool_choice = p.choice();
        tool_choice |= call;
        tool_choice |= call2;
        auto tools = p.literal("<|channel_start|>tools<|content|><toolcalls>") + p.space() +
                     p.repeat(tool_choice + p.space(), 0, -1) +
                     p.literal("</toolcalls><|channel_end|>");
        return start + analysis + final + p.optional(tools) + p.end();
    });
    std::vector<std::string> inputs = {
        "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|>",
        "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>answer<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"c1\"><name>lookup</name><arguments>{\"q\":\"x\"}</arguments></call></toolcalls><|channel_end|>",
        "<|im_start|>assistant<|channel_start|>analysis<|content|>think<|channel_end|><|channel_start|>final<|content|><|channel_end|><|channel_start|>tools<|content|><toolcalls>\n    <call id=\"call_1\">\n        <name>lookup</name>\n        <arguments>{\"q\":\"x\"}</arguments>\n    </call>\n    <call id=\"call_2\">\n        <name>search</name>\n        <arguments>{\"q\":\"y\",\"count\":2}</arguments>\n    </call>\n</toolcalls><|channel_end|>",
        "<|im_start|>assistant<|channel_start|>analysis<|content|>consider<|channel_end|><|channel_start|>final<|content|>Call it like <toolcalls></toolcalls><|channel_end|>",
        "<|im_start|>assistant<|channel_start|>analysis<|content|>I'm thinking<|channel_end|><|channel_start|>final<|content|>Hello, world!\nWhat's up?<|channel_end|>",
    };
    const std::array<std::uint32_t, 16> seeds = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639, 610839776, 3735928559,
        826366246, 655894552, 2882400001, 1985229328, 4207869677, 3221344269, 2416832525, 1806154430,
    };
    for (std::uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int sample = 0; sample < 16; ++sample) {
            const int call_count = (int) (rng() % 4);
            std::string output = "<|im_start|>assistant<|channel_start|>analysis<|content|>";
            if (rng() & 1) output += "thinking-" + std::to_string(rng() % 1000);
            output += "<|channel_end|><|channel_start|>final<|content|>";
            if (rng() & 1) output += "answer-" + std::to_string(rng() % 1000);
            output += "<|channel_end|>";
            if (call_count > 0) {
                output += "<|channel_start|>tools<|content|><toolcalls>";
                for (int index = 0; index < call_count; ++index) {
                    const bool search = (rng() & 1) != 0;
                    const std::string name = search ? "search" : "lookup";
                    json args = {{"q", random_value(rng, 1)}};
                    if (search && (rng() & 1)) args["count"] = (int) (rng() % 101) - 50;
                    output += "<call id=\"call_" + std::to_string(seed) + "_" + std::to_string(index) +
                              "\"><name>" + name + "</name><arguments>" + args.dump() +
                              "</arguments></call>";
                }
                output += "</toolcalls><|channel_end|>";
            }
            inputs.push_back(std::move(output));
        }
    }
    std::cout << "# seeds=833697574,270544960,1592594996,2130750037,195936478,324508639,610839776,3735928559,826366246,655894552,2882400001,1985229328,4207869677,3221344269,2416832525,1806154430\n";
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
        for (const auto & item : message.tool_calls)
            std::cout << '\t' << item.id << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

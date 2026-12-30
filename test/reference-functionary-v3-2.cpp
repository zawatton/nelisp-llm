// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for Functionary v3.2 recipient based output.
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
    const int kind = depth == 0 ? (int) (rng() % 6) : (int) (rng() % 7);
    switch (kind) {
        case 0: return nullptr;
        case 1: return (rng() & 1) != 0;
        case 2: return (int) (rng() % 2001) - 1000;
        case 3: return (double) ((int) (rng() % 20001) - 10000) / 100.0;
        case 4: return std::string("s\\\"") + std::to_string(rng() % 1000);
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
    const std::array<std::string, 6> names = {
        "special_function", "lookup", "search", "update", "odd name", "東京"};
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal("<|start_header_id|>assistant<|end_header_id|>\n\n>>>");
        auto content = p.literal("all\n") + p.content(p.rest());
        auto tools = p.choice();
        for (const auto & name : names) {
            auto tool = p.tool(p.tool_open(p.tool_name(p.literal(name)) + p.literal("\n")) +
                               p.tool_args(p.json()));
            tools |= p.rule("tool-" + name, tool);
        }
        auto mixed = p.literal("all\n") + p.content(p.until(">>>")) + p.literal(">>>") +
                     p.one_or_more(tools);
        return generation_prompt + p.choice({mixed, content, p.one_or_more(tools)}) + p.end();
    });
    const std::string prefix = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>";
    std::vector<std::string> inputs = {
        prefix + "all\nHello, world!",
        prefix + "all\nHello, world!\nWhat's up?",
        prefix + "special_function\n{\"arg1\": 1}",
        prefix + "special_function\n{\"arg1\": 1}special_function\n{\"arg1\": 2}",
        prefix + "not_declared\n{\"arg1\": 3}",
        prefix + "odd name\n{\"arg1\": 7}",
        prefix + "東京\n{\"arg1\": 8}",
        prefix + "special_function \n{\"arg1\": 9}",
        prefix + "not_declared\n",
        prefix + "special_function\nnot-json",
        prefix + "special_function\n{\"arg1\": 10",
        prefix + "all\ntext\n{\"arg1\": 4}",
        prefix + "all\nBefore call >>>lookup\n{\"arg1\": 5}search\n{\"arg1\": 6}",
    };
    const std::array<std::uint32_t, 16> seeds = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639, 610839776, 3735928559,
        826366246, 655894552, 2882400001, 1985229328, 4207869677, 3221344269, 2416832525, 1806154430,
    };
    for (std::uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 64; ++i) {
            if (i % 5 == 0) {
                inputs.push_back(prefix + "all\nrandom-" + std::to_string(rng()) + " text");
            } else {
                std::string output;
                const int count = 1 + (int) (rng() % 2);
                for (int j = 0; j < count; ++j) {
                    const auto & name = names[rng() % names.size()];
                    json arguments = json::object();
                    const int size = (int) (rng() % 3);
                    for (int k = 0; k < size; ++k)
                        arguments[std::string("a") + std::to_string(k)] = random_value(rng, 2);
                    output += name + "\n" + arguments.dump();
                }
                inputs.push_back(prefix + output);
            }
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
        if (message.reasoning_content.empty()) {
            std::cout << '-';
        } else {
            for (unsigned char c : message.reasoning_content)
                std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        }
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder for the b13726 Harmony XML chat PEG format.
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

int main(int argc, char ** argv) {
    const bool nonparallel = argc > 1;
    const std::vector<std::string> names = {"special_function", "lookup", "odd name", "東京"};
    const std::vector<std::string> eog = {
        "<|call|>", "<|return|>", "<|endoftext|>", "<|im_end|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
    };
    auto build_parser = [&](bool allow_parallel) {
      return build_chat_peg_parser([&, allow_parallel](common_chat_peg_builder & p) {
        auto start = p.literal("<|start|>assistant");
        auto eog_parser = p.choice();
        for (const auto & token : eog) eog_parser |= p.literal(token);
        auto next_param = eog_parser | p.literal("<rfl:parameter name=\"") | p.literal("<|end|>");
        auto arg_close = p.tool_arg_close(
            p.literal("\n</rfl:parameter>") |
            (p.literal("\n") + p.peek(p.optional(p.literal("\n")) + next_param)));
        std::vector<std::string> analysis_ends = {"<|end|>"};
        analysis_ends.insert(analysis_ends.end(), eog.begin(), eog.end());
        auto analysis = p.literal("<|channel|>analysis<|message|>") +
                        p.reasoning(p.until_one_of(analysis_ends)) +
                        p.optional(p.literal("<|end|>") | eog_parser);
        auto param_name = p.chars("[^\"\\n<]", 1, -1);
        auto arg = p.tool_arg(
            p.tool_arg_open(p.literal("<rfl:parameter name=\"") + p.tool_arg_name(param_name) +
                            p.literal("\">\n")) +
            p.tool_arg_json_value(p.json()) +
            arg_close);
        auto tool_choice = p.choice();
        for (const auto & name : names) {
            auto call = p.tool(
                p.tool_open(p.literal(" to=") + p.tool_name(p.literal(name)) +
                            p.literal("<|channel|>analysis <|constrain|>xml<|message|>")) +
                p.tool_args(p.zero_or_more(arg + p.optional(p.literal("\n")))) +
                p.tool_close(p.optional(p.literal("<|end|>") | eog_parser | p.peek(start))));
            tool_choice |= p.rule("tool-" + name, call);
        }
        auto tool_calls = allow_parallel ? tool_choice + p.zero_or_more(start + tool_choice)
                                         : tool_choice;
        auto final_message = p.literal("<|channel|>final<|message|>") +
                             p.content(p.until_one_of({"<|end|>", "<|call|>", "<|return|>"})) +
                             p.optional(p.literal("<|end|>") | eog_parser);
        auto rest = start + p.zero_or_more(analysis + start) +
                    p.choice({tool_calls, final_message, p.content(p.rest())});
        return allow_parallel ? rest + p.end() : rest;
      });
    };
    auto parser = build_parser(true);
    auto parser_nonparallel = build_parser(false);
    std::vector<std::string> inputs = {
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"arg1\">\n1\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"arg1\">\n2\n<|call|>",
        "<|start|>assistant<|channel|>analysis<|message|>consider this<|end|>"
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"arg1\">\n{\"nested\":[1,true]}\n</rfl:parameter>"
        "<rfl:parameter name=\"arg2\">\n\"hello\"\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"arg1\">\n1\n</rfl:parameter><|call|>"
        "<|start|>assistant to=lookup<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"q\">\n\"cats\"\n</rfl:parameter><|return|>",
        "<|start|>assistant to=odd name<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"q\">\n\"odd\"\n</rfl:parameter><|call|>",
        "<|start|>assistant to=東京<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"q\">\n\"東京\"\n</rfl:parameter><|call|>",
        "<|start|>assistant to=lookup <|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"q\">\n\"bad spacing\"\n</rfl:parameter><|call|>",
        "<|start|>assistant<|channel|>final<|message|>done<|end|>",
        "<|start|>assistantplain text",
        "<|start|>assistant to=missing<|channel|>analysis <|constrain|>xml<|message|>"
        "<rfl:parameter name=\"x\">\n1\n</rfl:parameter><|call|>",
    };
    for (const auto & token : std::vector<std::string>{
             "<|end|>", "<|call|>", "<|return|>", "<|endoftext|>", "<|im_end|>",
             "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"}) {
        inputs.push_back(
            "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|>"
            "<rfl:parameter name=\"arg1\">\n7\n" + token);
    }
    if (nonparallel) {
        inputs = {inputs[3]};
    }
    const std::array<std::uint32_t, 16> seeds = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639, 610839776, 3735928559,
        826366246, 655894552, 2882400001, 1985229328, 4207869677, 3221344269, 2416832525, 1806154430,
    };
    if (!nonparallel) for (std::uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 16; ++i) {
            std::string output;
            const int call_count = 1 + (int) (rng() % 3);
            for (int call_index = 0; call_index < call_count; ++call_index) {
                const auto & name = names[rng() % names.size()];
                output += "<|start|>assistant to=" + name +
                          "<|channel|>analysis <|constrain|>xml<|message|>";
                const int parameter_count = (int) (rng() % 4);
                for (int parameter = 0; parameter < parameter_count; ++parameter) {
                    output += "<rfl:parameter name=\"p" + std::to_string(parameter) + "\">\n";
                    output += random_value(rng, 2).dump() + "\n";
                    if (rng() % 5 != 0) output += "</rfl:parameter>";
                }
                if (call_index + 1 < call_count) output += "<|call|>";
            }
            output += "<|call|>";
            inputs.push_back(output);
        }
    }
    if (!nonparallel)
        std::cout << "# seeds=833697574,270544960,1592594996,2130750037,195936478,324508639,610839776,3735928559,826366246,655894552,2882400001,1985229328,4207869677,3221344269,2416832525,1806154430\n";
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = (nonparallel ? parser_nonparallel : parser).parse(context);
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
        for (const auto & call : message.tool_calls) std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

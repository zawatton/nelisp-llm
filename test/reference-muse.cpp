// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 Muse recipient-message content and reasoning results.
#include "chat-peg-parser.h"
#include "json.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static void hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned char byte : text) std::cout << hex[byte >> 4] << hex[byte & 15];
}

int main() {
    using json = common_json;
    const std::string start = "<|start|>";
    const std::string message = "<|message|>";
    const std::string eom = "<|eom|>";
    const std::vector<std::string> outputs = {
        " to=user<|message|>Hello, world!",
        " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=user<|message|>Hello!",
        " to=self<|message|>thinking<|eom|><|start|>assistant to=commentary<|message|>Looking it up.<|eom|><|start|>assistant to=user<|message|>Done."
    };
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start_token = p.literal(start);
        auto message_token = p.literal(message);
        auto eom_token = p.literal(eom);
        auto assistant = p.rule("start", start_token + p.literal("assistant"));
        auto analysis = p.rule("analysis", p.literal(" to=self") + message_token +
            p.reasoning(p.until(eom)) + eom_token);
        auto preamble = p.rule("preamble", p.literal(" to=commentary") + message_token +
            p.content(p.until(eom)) + eom_token);
        auto aside = p.rule("aside", analysis | preamble);
        auto recipient = p.optional(p.literal(" to=user"));
        auto final_message = p.rule("final", recipient + message_token + p.content(p.until(eom)));
        return p.zero_or_more(assistant + aside) + assistant + final_message;
    });
    for (const auto & output : outputs) {
        const auto input = start + "assistant" + output;
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg parsed;
        common_chat_peg_mapper mapper(parsed);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(parsed.content);
        std::cout << '\t';
        hex_text(parsed.reasoning_content);
        std::cout << '\n';
    }

    const std::string call_markup =
        "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n"
        "<atem:parameter name=\"arg1\">1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    const std::string call_markup_two =
        "<atem:function_calls>\n<atem:invoke name=\"special_function\">\n"
        "<atem:parameter name=\"arg1\">2</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    const std::string call_markup_odd =
        "<atem:function_calls>\n<atem:invoke name=\"odd name\">\n"
        "<atem:parameter name=\"arg1\">1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    const std::string call_markup_unicode =
        "<atem:function_calls>\n<atem:invoke name=\"東京\">\n"
        "<atem:parameter name=\"arg1\">1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    const std::vector<std::string> tool_names = {"special_function", "odd name", "東京"};
    const std::vector<std::string> argument_names = {"arg1", "arg2", "arg3", "arg4"};
    auto tool_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start_token = p.literal(start);
        auto message_token = p.literal(message);
        auto eom_token = p.literal(eom);
        auto assistant = p.rule("start", start_token + p.literal("assistant"));
        auto analysis = p.rule("analysis", p.literal(" to=self") + message_token +
            p.reasoning(p.until(eom)) + eom_token);
        auto preamble = p.rule("preamble", p.literal(" to=commentary") + message_token +
            p.content(p.until(eom)) + eom_token);
        auto aside = p.rule("aside", analysis | preamble);
        auto recipient = p.optional(p.literal(" to=user"));
        auto final_message = p.rule("final", recipient + message_token + p.content(p.until(eom)));
        auto close = p.tool_arg_close(p.literal("</atem:parameter>"));
        auto argument_name = p.choice();
        for (const auto & name : argument_names) argument_name |= p.literal(name);
        auto parameter = p.tool_arg(
            p.tool_arg_open(p.literal("<atem:parameter name=\"") +
                            p.tool_arg_name(argument_name) + p.literal("\">")) +
            p.tool_arg_json_value(p.json()) + close);
        auto args = p.zero_or_more(p.choice({ parameter }) + p.space());
        auto tool_choice = p.choice();
        for (size_t i = 0; i < tool_names.size(); ++i) {
            const auto & name = tool_names[i];
            auto tool_body = p.rule("tool-body-" + std::to_string(i),
                p.literal("<atem:function_calls>") + p.space() +
                p.literal("<atem:invoke name=\"" + name + "\">") + p.space() <<
                p.tool_args(args) <<
                p.tool_close(p.literal("</atem:invoke>") + p.space() +
                             p.literal("</atem:function_calls>")));
            auto tool = p.tool(p.tool_open(start_token + p.literal("assistant to=") +
                             p.tool_name(p.literal(name)) + message_token) + tool_body);
            tool_choice |= p.rule("tool-choice-" + std::to_string(i), tool);
        }
        auto more = p.zero_or_more(eom_token + tool_choice);
        auto tool_calls = p.rule("tool-calls", tool_choice + more);
        return p.zero_or_more(assistant + aside) +
            (tool_calls | (assistant + final_message + p.optional(eom_token + tool_calls)));
    });
    const std::vector<std::string> call_outputs = {
        " to=special_function<|message|>" + call_markup,
        " to=special_function<|message|>" + call_markup + "<|eom|>"
            "<|start|>assistant to=special_function<|message|>" + call_markup_two,
        " to=odd name<|message|>" + call_markup_odd,
        " to=東京<|message|>" + call_markup_unicode,
        " to=self<|message|>I could use " + call_markup + " here<|eom|>"
            "<|start|>assistant to=user<|message|>Hello!"
    };
    for (const auto & output : call_outputs) {
        const auto input = start + "assistant" + output;
        common_peg_parse_context context(input);
        auto result = tool_parser.parse(context);
        common_chat_msg parsed;
        common_chat_peg_mapper mapper(parsed);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(parsed.content);
        std::cout << '\t';
        hex_text(parsed.reasoning_content);
        std::cout << '\t' << parsed.tool_calls.size();
        for (const auto & call : parsed.tool_calls) {
            std::cout << '\t' << call.id << '\t' << call.name << '\t' << call.arguments;
        }
        std::cout << '\n';
    }

    const std::vector<uint32_t> random_seeds = {
        1337, 2025, 24301, 19088743, 124076833, 12648430,
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639,
    };
    const std::vector<std::string> json_values = {
        "0", "-17", "3.25", "true", "false", "null", "\"word\"",
        "\"line\\nvalue\"", "[1,2]", "{\"nested\":true}",
    };
    for (const uint32_t seed : random_seeds) {
        std::mt19937 rng(seed);
        for (int case_index = 0; case_index < 16; ++case_index) {
            std::string output;
            const uint32_t preamble_shape = rng() % 4;
            switch (preamble_shape) {
                case 1:
                    output += " to=self<|message|>thinking " + std::to_string(rng() % 91) + "<|eom|>";
                    break;
                case 2:
                    output += " to=commentary<|message|>looking up " + std::to_string(rng() % 91) + "<|eom|>";
                    break;
                case 3:
                    output += " to=self<|message|>reason " + std::to_string(rng() % 91) + "<|eom|>"
                              "<|start|>assistant to=commentary<|message|>status " +
                              std::to_string(rng() % 91) + "<|eom|>";
                    break;
                default: break;
            }
            if (preamble_shape != 0) output += "<|start|>assistant";
            const int call_count = 1 + static_cast<int>(rng() % 3);
            for (int call_index = 0; call_index < call_count; ++call_index) {
                const auto & name = tool_names[rng() % tool_names.size()];
                if (call_index > 0) output += "<|eom|><|start|>assistant";
                output += " to=" + name + "<|message|><atem:function_calls>\n"
                          "<atem:invoke name=\"" + name + "\">\n";
                std::vector<size_t> parameter_order(argument_names.size());
                for (size_t i = 0; i < parameter_order.size(); ++i) parameter_order[i] = i;
                std::shuffle(parameter_order.begin(), parameter_order.end(), rng);
                const size_t parameter_count = rng() % (argument_names.size() + 1);
                for (size_t i = 0; i < parameter_count; ++i) {
                    output += "<atem:parameter name=\"" + argument_names[parameter_order[i]] +
                              "\">" + json_values[rng() % json_values.size()] + "</atem:parameter>\n";
                }
                output += "</atem:invoke>\n</atem:function_calls>";
            }
            const auto input = start + "assistant" + output;
            common_peg_parse_context context(input);
            auto result = tool_parser.parse(context);
            common_chat_msg parsed;
            common_chat_peg_mapper mapper(parsed);
            mapper.from_ast(context.ast, result);
            std::cout << "random\t" << seed << '\t' << case_index << '\t';
            hex_text(output);
            std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
            hex_text(parsed.content);
            std::cout << '\t';
            hex_text(parsed.reasoning_content);
            std::cout << '\t' << parsed.tool_calls.size();
            for (const auto & call : parsed.tool_calls) {
                std::cout << '\t' << call.id << '\t' << call.name << '\t' << call.arguments;
            }
            std::cout << '\n';
        }
    }
}

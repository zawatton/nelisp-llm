// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 Muse recipient-message content and reasoning results.
#include "chat-peg-parser.h"
#include "json.h"
#include <iostream>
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
        auto parameter = p.tool_arg(
            p.tool_arg_open(p.literal("<atem:parameter name=\"") +
                            p.tool_arg_name(p.literal("arg1")) + p.literal("\">")) +
            p.tool_arg_json_value(p.json_number()) + close);
        auto args = p.zero_or_more(p.choice({ parameter }) + p.space());
        auto tool_body = p.rule("tool-0",
            p.literal("<atem:function_calls>") + p.space() +
            p.literal("<atem:invoke name=\"special_function\">") + p.space() <<
            p.tool_args(args) <<
            p.tool_close(p.literal("</atem:invoke>") + p.space() +
                         p.literal("</atem:function_calls>")));
        auto tool = p.tool(p.tool_open(start_token + p.literal("assistant to=") +
                         p.tool_name(p.literal("special_function")) + message_token) + tool_body);
        auto more = p.zero_or_more(eom_token + tool);
        auto tool_calls = p.rule("tool-calls", tool + more);
        return p.zero_or_more(assistant + aside) +
            (tool_calls | (assistant + final_message + p.optional(eom_token + tool_calls)));
    });
    const std::vector<std::string> call_outputs = {
        " to=special_function<|message|>" + call_markup,
        " to=special_function<|message|>" + call_markup + "<|eom|>"
            "<|start|>assistant to=special_function<|message|>" + call_markup_two,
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
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 CoHere2 MoE content and reasoning results.
#include "chat-peg-parser.h"
#include "json.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned char byte : text) {
        std::cout << hex[byte >> 4] << hex[byte & 15];
    }
}

int main() {
    using json = common_json;
    const std::string turn_start = "<|START_OF_TURN_TOKEN|>";
    const std::string chatbot = "<|CHATBOT_TOKEN|>";
    const std::string think_start = "<|START_THINKING|>";
    const std::string think_end = "<|END_THINKING|>";
    const std::string text_start = "<|START_TEXT|>";
    const std::string text_end = "<|END_TEXT|>";
    const std::vector<std::string> outputs = {
        "I'm\nthinking" + think_end + text_start + "Hello, world!" + text_end,
        think_end + text_start + "Hello, world!" + text_end
    };
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(turn_start + chatbot);
        auto reasoning = p.optional(p.literal(think_start) +
            p.reasoning(p.until_one_of({ think_end, text_start, "<|START_ACTION|>" })) +
            p.optional(p.literal(think_end)));
        auto content = p.literal(text_start) + p.content(p.until(text_end)) +
            p.optional(p.literal(text_end));
        return generation_prompt + reasoning + content + p.optional(p.literal("<|END_OF_TURN_TOKEN|>")) + p.end();
    });
    for (const auto & output : outputs) {
        const std::string input = turn_start + chatbot + think_start + output;
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(message.content);
        std::cout << '\t';
        hex_text(message.reasoning_content);
        std::cout << '\n';
    }

    json tools = json::array({json{
        {"type", "function"},
        {"function", json{
            {"name", "special_function"},
            {"parameters", json{
                {"type", "object"},
                {"properties", json{{"arg1", json{{"type", "integer"}}}}}
            }}
        }}
    }});
    auto tool_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(turn_start + chatbot);
        auto reasoning = p.optional(p.literal(think_start) +
            p.reasoning(p.until_one_of({ think_end, text_start, "<|START_ACTION|>" })) +
            p.optional(p.literal(think_end)));
        auto text_content = p.literal(text_start) + p.content(p.until(text_end)) +
            p.optional(p.literal(text_end));
        auto calls = p.standard_json_tools(
            "<|START_ACTION|>", "<|END_ACTION|>", tools, true, true,
            "tool_name", "parameters", true, false, "", "tool_call_id",
            { "tool_call_id", "tool_name", "parameters" });
        return generation_prompt + reasoning + p.choice({ calls, text_content }) +
            p.optional(p.literal("<|END_OF_TURN_TOKEN|>")) + p.end();
    });
    const std::vector<std::string> action_outputs = {
        "I'm thinking" + think_end + "<|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":1}}]<|END_ACTION|>",
        "<|END_THINKING|><|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":1}},{\"tool_call_id\":\"1\",\"tool_name\":\"special_function\",\"parameters\":{\"arg1\":2}}]<|END_ACTION|>"
    };
    for (const auto & output : action_outputs) {
        const std::string input = turn_start + chatbot + think_start + output;
        common_peg_parse_context context(input);
        auto result = tool_parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        hex_text(output);
        std::cout << '\t' << (result.success() ? "success" : "fail") << '\t';
        hex_text(message.content);
        std::cout << '\t';
        hex_text(message.reasoning_content);
        std::cout << '\t' << message.tool_calls.size();
        for (const auto & call : message.tool_calls) {
            std::cout << '\t' << call.id << '\t' << call.name << '\t' << call.arguments;
        }
        std::cout << '\n';
    }
}

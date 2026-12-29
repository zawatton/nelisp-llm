// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for MiniCPM5 XML tool calls using the b13726 PEG parser.
#include "chat-peg-parser.h"
#include "json.h"
#include <iostream>
#include <string>
#include <iomanip>

using json = common_json;

int main() {
    json tools = json::array({
        json{{"type", "function"}, {"function", json{{"name", "python"}, {"parameters", json{
            {"type", "object"}, {"properties", json{{"code", json{{"type", "string"}}}}}
        }}}}},
        json{{"type", "function"}, {"function", json{{"name", "empty_args"}, {"parameters", json{
            {"type", "object"}, {"properties", json::object()}
        }}}}},
        json{{"type", "function"}, {"function", json{{"name", "typed"}, {"parameters", json{
            {"type", "object"}, {"properties", json{{"count", json{{"type", "integer"}}}}}
        }}}}},
        json{{"type", "function"}, {"function", json{{"name", "html"}, {"parameters", json{
            {"type", "object"}, {"properties", json{{"markup", json{{"type", "string"}}}}}
        }}}}}
    });
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto string_value = p.choice({
            p.literal("<![CDATA[") + p.through(p.tool_arg_string_value(p.until("]]>") ), "]]>")
                + p.tool_arg_close(p.literal("</param>")),
            p.negate(p.literal("<![CDATA["))
                + p.through(p.tool_arg_string_value(p.until("</param>")), "</param>")
                + p.tool_arg_close(p.literal("</param>"))
        });
        auto choices = p.choice();
        const char * names[] = {"python", "empty_args", "typed", "html"};
        const char * params[] = {"code", "", "count", "markup"};
        for (int i = 0; i < 4; ++i) {
            auto val = i == 2
                ? p.tool_arg_json_value(p.json()) + p.tool_arg_close(p.literal("</param>"))
                : string_value;
            auto args = i == 1 ? p.eps() : p.zero_or_more(p.choice({p.tool_arg(
                p.tool_arg_open(p.literal(std::string("<param name=\"") )
                    + p.tool_arg_name(p.literal(params[i])) + p.literal("\">")) + val)}) + p.space());
            choices |= p.rule(std::string("tool-") + std::to_string(i), p.tool(
                p.tool_open(p.literal("<function name=\"") + p.tool_name(p.literal(names[i])) + p.literal("\">"))
                << p.tool_args(args) << p.tool_close(p.literal("</function>"))));
        }
        return p.literal("<|im_start|>assistant\n") + p.content(p.until("<function")) + p.trigger_rule("tool-call", p.repeat(choices + p.space(), 1, -1)) + p.end();
    });
    const std::string inputs[] = {
        "<|im_start|>assistant\n<function name=\"empty_args\"></function>",
        "<|im_start|>assistant\n<function name=\"typed\"><param name=\"count\">17</param></function>",
        "<|im_start|>assistant\n<function name=\"html\"><param name=\"markup\"><![CDATA[<a href=\"/x\">hi</a> </param>]]></param></function>"
    };
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        const std::string output = input.substr(std::string("<|im_start|>assistant\n").size());
        for (unsigned char c : output) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t' << message.content;
        for (const auto & call : message.tool_calls)
            std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

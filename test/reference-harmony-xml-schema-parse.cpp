// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle for declared Harmony XML parameter names and string values.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main() {
    using json = common_json;
    auto parser = build_chat_peg_parser([](common_chat_peg_builder & p) {
        auto start = p.literal("<|start|>assistant");
        auto eog = p.choice({p.literal("<|call|>"), p.literal("<|return|>"),
                             p.literal("<|endoftext|>"), p.literal("<|im_end|>"),
                             p.literal("<|fim_pad|>"), p.literal("<|repo_name|>"),
                             p.literal("<|file_sep|>")});
        auto next = eog | p.literal("<rfl:parameter name=\"") | p.literal("<|end|>");
        auto close = p.tool_arg_close(p.literal("\n</rfl:parameter>") |
                                      (p.literal("\n") + p.peek(p.optional(p.literal("\n")) + next)));
        auto count = p.tool_arg(
            p.tool_arg_open(p.literal("<rfl:parameter name=\"") +
                            p.tool_arg_name(p.literal("count")) + p.literal("\">\n")) +
            p.tool_arg_json_value(p.schema(p.json(), "count-schema", json{{"type", "integer"}})) + close);
        auto label_value = p.tool_arg_string_value(p.until_one_of({"\n</rfl:parameter>"}));
        auto label = p.tool_arg(
            p.tool_arg_open(p.literal("<rfl:parameter name=\"") +
                            p.tool_arg_name(p.literal("label")) + p.literal("\">\n")) +
            p.through(label_value, p.tool_arg_close(p.literal("\n</rfl:parameter>"))));
        auto call = p.tool(
            p.tool_open(p.literal(" to=") + p.tool_name(p.literal("special_function")) +
                        p.literal("<|channel|>analysis <|constrain|>xml<|message|>")) +
            p.tool_args(p.zero_or_more(p.choice({count, label}) + p.optional(p.literal("\n")))) +
            p.tool_close(p.optional(p.literal("<|end|>") | eog | p.peek(start))));
        auto choice = p.rule("tool-special", call);
        return start + p.choice({choice, p.content(p.rest())});
    });
    const std::vector<std::string> inputs = {
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\n7\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"extra\">\n7\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\n7\n</rfl:parameter><rfl:parameter name=\"extra\">\n8\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"extra\">\n8\n</rfl:parameter><rfl:parameter name=\"count\">\n7\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"label\">\n123\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"label\">\ntrue\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"label\">\nnull\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"label\">\n\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"label\">\nplain text\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\nnot-json\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\n\"seven\"\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\ntrue\n</rfl:parameter><|call|>",
        "<|start|>assistant to=special_function<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"count\">\n7\n</rfl:parameter><rfl:parameter name=\"count\">\n\"seven\"\n</rfl:parameter><|call|>",
    };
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
        for (const auto & call : message.tool_calls) std::cout << '\t' << call.name << '\t' << call.arguments;
        std::cout << '\n';
    }
}

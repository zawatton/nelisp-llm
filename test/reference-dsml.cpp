// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Reference-generated expectation for the local DSML call parser test.
#include "peg-parser.h"

#include <iostream>
#include <map>
#include <string>

int main() {
    const std::string input =
        "before<think>reason</think><｜DSML｜function_calls>"
        "<｜DSML｜invoke name=\"lookup\">"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris"
        "</｜DSML｜parameter>"
        "<｜DSML｜parameter name=\"count\" string=\"false\">2"
        "</｜DSML｜parameter></｜DSML｜invoke>"
        "</｜DSML｜function_calls>after";

    common_peg_parser_builder builder;
    auto parameter = [&](const std::string & name, const std::string & type) {
        const auto open = "<｜DSML｜parameter name=\"" + name + "\" string=\"" + type + "\">";
        return builder.sequence({builder.literal(open),
                                 builder.tag(name, builder.until("</｜DSML｜parameter>")),
                                 builder.literal("</｜DSML｜parameter>")});
    };
    auto root = builder.sequence({
        builder.tag("content", builder.literal("before")),
        builder.literal("<think>"),
        builder.tag("reasoning", builder.until("</think>")),
        builder.literal("</think><｜DSML｜function_calls>"),
        builder.literal("<｜DSML｜invoke name=\""),
        builder.tag("name", builder.until("\">")),
        builder.literal("\">"),
        parameter("city", "true"),
        parameter("count", "false"),
        builder.literal("</｜DSML｜invoke></｜DSML｜function_calls>"),
        builder.tag("content", builder.literal("after"))
    });
    builder.set_root(root);
    auto arena = builder.build();
    auto emit = [&](const std::string & text, common_peg_parse_flags flags) {
        common_peg_parse_context context(text, flags);
        const auto result = arena.parse(context);
        std::map<std::string, std::string> values;
        context.ast.visit(result, [&](const common_peg_ast_node & node) {
            if (node.tag == "content") values[node.tag] += node.sanitized_text();
            else if (!node.tag.empty()) values[node.tag] = node.sanitized_text();
        });
        std::cout << text << '\t'
                  << (result.success() ? "success" : result.need_more_input() ? "need-more" : "fail") << '\t'
                  << result.end << '\t'
                  << values["content"] << '\t' << values["reasoning"] << '\t'
                  << values["name"] << '\t' << values["city"] << '\t' << values["count"] << '\n';
    };
    emit(input, COMMON_PEG_PARSE_FLAG_NONE);
    emit("before<think>reason</think><｜DSML｜function_calls><｜DSML｜invoke",
         COMMON_PEG_PARSE_FLAG_LENIENT);
}

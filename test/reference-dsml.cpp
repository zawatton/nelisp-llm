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
            else if (node.tag == "name") {
                if (!values[node.tag].empty()) values[node.tag] += ",";
                values[node.tag] += node.sanitized_text();
            } else if (!node.tag.empty()) values[node.tag] = node.sanitized_text();
        });
        std::cout << text << '\t'
                  << (result.success() ? "success" : result.need_more_input() ? "need-more" : "fail") << '\t'
                  << result.end << '\t'
                  << values["content"] << '\t' << values["reasoning"] << '\t'
                  << (values["name"].empty() ? "-" : values["name"]) << '\t'
                  << (values["city"].empty() ? "-" : values["city"]) << '\t'
                  << (values["count"].empty() ? "-" : values["count"]) << '\n';
    };
    emit(input, COMMON_PEG_PARSE_FLAG_NONE);
    emit("before<think>reason</think><｜DSML｜function_calls><｜DSML｜invoke",
         COMMON_PEG_PARSE_FLAG_LENIENT);

    const std::string parallel =
        "Calling both</think><｜DSML｜function_calls>"
        "<｜DSML｜invoke name=\"get_time\">"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>"
        "</｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\">"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>"
        "</｜DSML｜invoke></｜DSML｜function_calls>";
    common_peg_parser_builder parallel_builder;
    auto parallel_invoke = [&](const std::string & name) {
        return parallel_builder.sequence({
            parallel_builder.literal("<｜DSML｜invoke name=\""),
            parallel_builder.tag("name", parallel_builder.until("\">")),
            parallel_builder.literal("\"><｜DSML｜parameter name=\"city\" string=\"true\">"),
            parallel_builder.tag("city", parallel_builder.until("</｜DSML｜parameter>")),
            parallel_builder.literal("</｜DSML｜parameter></｜DSML｜invoke>")});
    };
    parallel_builder.set_root(parallel_builder.sequence({
        parallel_builder.tag("content", parallel_builder.literal("Calling both")),
        parallel_builder.literal("</think><｜DSML｜function_calls>"),
        parallel_invoke("get_time"), parallel_invoke("get_weather"),
        parallel_builder.literal("</｜DSML｜function_calls>")}));
    auto parallel_arena = parallel_builder.build();
    common_peg_parse_context parallel_context(parallel, COMMON_PEG_PARSE_FLAG_NONE);
    const auto parallel_result = parallel_arena.parse(parallel_context);
    std::map<std::string, std::string> parallel_values;
    parallel_context.ast.visit(parallel_result, [&](const common_peg_ast_node & node) {
        if (node.tag == "content") parallel_values[node.tag] += node.sanitized_text();
        else if (node.tag == "name") {
            if (!parallel_values[node.tag].empty()) parallel_values[node.tag] += ",";
            parallel_values[node.tag] += node.sanitized_text();
        } else if (!node.tag.empty()) parallel_values[node.tag] = node.sanitized_text();
    });
    std::cout << parallel << '\t'
              << (parallel_result.success() ? "success" : parallel_result.need_more_input() ? "need-more" : "fail") << '\t'
              << parallel_result.end << '\t' << parallel_values["content"] << '\t'
              << parallel_values["reasoning"] << '\t' << (parallel_values["name"].empty() ? "-" : parallel_values["name"]) << '\t'
              << (parallel_values["city"].empty() ? "-" : parallel_values["city"]) << '\t'
              << (parallel_values["count"].empty() ? "-" : parallel_values["count"]) << '\n';
}

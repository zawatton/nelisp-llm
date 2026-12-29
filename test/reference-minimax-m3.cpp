// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Oracle builder using the MiniMax M3 namespaced invoke and argument tags.
#include "chat-peg-parser.h"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    const std::string ns = "]<]minimax[>[";
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto bare_end = p.optional(p.literal("</mm:think>"));
        auto reasoning = p.optional(p.literal("<mm:think>") +
            p.reasoning(p.until("</mm:think>")) + p.literal("</mm:think>"));
        auto close = ns + "</city>";
        auto arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("city")) + p.literal(">")) +
            p.through(p.tool_arg_string_value(p.until(close)),
                      p.tool_arg_close(p.literal(close))));
        auto make_invoke = [&](const std::string & name) {
            return p.tool(p.tool_open(p.literal(ns + "<invoke name=\"") +
                p.tool_name(p.literal(name)) + p.literal("\">")) + p.space() + arg + p.space() +
                p.tool_close(p.literal(ns + "</invoke>")));
        };
        auto number_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("arg1")) + p.literal(">")) +
            p.tool_arg_json_value(p.json_number()) +
            p.tool_arg_close(p.literal(ns + "</arg1>")));
        auto special_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") +
                p.tool_name(p.literal("special_function")) + p.literal("\">")) + p.space() + number_arg +
            p.optional(p.space() + p.tool_arg(
                p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("name")) + p.literal(">")) +
                p.tool_arg_string_value(p.until(ns + "</name>")) +
                p.tool_arg_close(p.literal(ns + "</name>")))) +
            p.space() + p.tool_close(p.literal(ns + "</invoke>")));
        auto empty_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") +
                p.tool_name(p.literal("empty_args")) + p.literal("\">")) +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto negative_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("ref")) + p.literal(">")) +
            p.tool_arg_json_value(p.json_number()) +
            p.tool_arg_close(p.literal(ns + "</ref>")));
        auto negative_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") +
                p.tool_name(p.literal("magic_int")) + p.literal("\">")) + p.space() + negative_arg +
            p.space() + p.tool_close(p.literal(ns + "</invoke>")));
        auto make_scalar_invoke = [&](const std::string & name, const std::string & tag,
                                      common_peg_parser value) {
            auto scalar_arg = p.tool_arg(
                p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal(tag)) + p.literal(">")) +
                p.tool_arg_json_value(value) +
                p.tool_arg_close(p.literal(ns + "</" + tag + ">")));
            return p.tool(
                p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal(name)) +
                            p.literal("\">")) + p.space() + scalar_arg + p.space() +
                p.tool_close(p.literal(ns + "</invoke>")));
        };
        auto decimal_invoke = make_scalar_invoke("amount", "orig", p.json_number());
        auto boolean_invoke = make_scalar_invoke("toggle", "enabled", p.json_bool());
        auto union_string_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("label")) + p.literal(">")) +
            p.through(p.tool_arg_string_value(p.until(ns + "</label>")),
                      p.tool_arg_close(p.literal(ns + "</label>"))));
        auto union_string_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal("union_args")) +
                        p.literal("\">")) + p.space() + union_string_arg + p.space() +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto union_limit_close = p.tool_arg_close(p.literal(ns + "</limit>"));
        auto union_limit_number = p.tool_arg_json_value(p.json_number()) + union_limit_close;
        auto union_max = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("max")) + p.literal(">")) +
            p.tool_arg_json_value(p.json_number()) +
            p.tool_arg_close(p.literal(ns + "</max>")));
        auto union_limit_object = p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_OBJECT, union_max) +
            p.space() + union_limit_close;
        auto union_limit_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("limit")) + p.literal(">")) +
            p.choice({ union_limit_number, union_limit_object }));
        auto union_limit_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal("union_args")) +
                        p.literal("\">")) + p.space() + union_limit_arg + p.space() +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto union_array_item = p.rule("union-array-item",
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ITEM,
                p.literal(ns + "<item>") +
                p.through(p.tool_arg_string_value(p.until(ns + "</item>")),
                          p.tool_arg_close(p.literal(ns + "</item>")))));
        auto union_filter_close = p.tool_arg_close(p.literal(ns + "</filter>"));
        auto union_filter_array = p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ARRAY,
                                        p.zero_or_more(p.space() + union_array_item)) +
            p.space() + union_filter_close;
        auto union_filter_field = [&](const std::string & name) {
            auto close = ns + "</" + name + ">";
            return p.tool_arg(
                p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal(name)) + p.literal(">")) +
                p.through(p.tool_arg_string_value(p.until(close)),
                          p.tool_arg_close(p.literal(close))));
        };
        auto union_filter_object = p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_OBJECT,
                                         union_filter_field("field") + p.space() + union_filter_field("op")) +
            p.space() + union_filter_close;
        auto union_array_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("filter")) + p.literal(">")) +
            p.choice({ union_filter_array, union_filter_object }));
        auto union_array_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal("union_args")) +
                        p.literal("\">")) + p.space() + union_array_arg + p.space() +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto imaginary_members = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("real")) + p.literal(">")) +
            p.tool_arg_json_value(p.json_number()) +
            p.tool_arg_close(p.literal(ns + "</real>"))) + p.space() +
            p.tool_arg(
                p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("imaginary")) +
                                p.literal(">")) +
                p.tool_arg_json_value(p.json_number()) +
                p.tool_arg_close(p.literal(ns + "</imaginary>")));
        auto imaginary_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("number")) + p.literal(">")) +
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_OBJECT, imaginary_members) + p.space() +
            p.tool_arg_close(p.literal(ns + "</number>")));
        auto imaginary_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal("imaginary_number")) +
                        p.literal("\">")) + p.space() + imaginary_arg + p.space() +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto string_item = p.rule("nested-tags-item",
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ITEM,
                p.literal(ns + "<item>") +
                p.through(p.tool_arg_string_value(p.until(ns + "</item>")),
                          p.tool_arg_close(p.literal(ns + "</item>")))));
        auto tags_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("tags")) + p.literal(">")) +
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ARRAY,
                  p.zero_or_more(p.space() + string_item)) + p.space() +
            p.tool_arg_close(p.literal(ns + "</tags>")));
        auto entry_members = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("id")) + p.literal(">")) +
            p.tool_arg_json_value(p.json_number()) + p.tool_arg_close(p.literal(ns + "</id>"))) + p.space() +
            p.tool_arg(
                p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("label")) + p.literal(">")) +
                p.through(p.tool_arg_string_value(p.until(ns + "</label>")),
                          p.tool_arg_close(p.literal(ns + "</label>"))));
        auto entry_item = p.rule("nested-entries-item",
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ITEM,
                p.literal(ns + "<item>") +
                p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_OBJECT, entry_members) + p.space() +
                p.literal(ns + "</item>")));
        auto entries_arg = p.tool_arg(
            p.tool_arg_open(p.literal(ns + "<") + p.tool_arg_name(p.literal("entries")) + p.literal(">")) +
            p.tag(common_chat_peg_minimax_m3_mapper::TOOL_ARG_ARRAY,
                  p.zero_or_more(p.space() + entry_item)) + p.space() +
            p.tool_arg_close(p.literal(ns + "</entries>")));
        auto nested_invoke = p.tool(
            p.tool_open(p.literal(ns + "<invoke name=\"") + p.tool_name(p.literal("nested_args")) +
                        p.literal("\">")) + p.space() + tags_arg + p.space() + entries_arg + p.space() +
            p.tool_close(p.literal(ns + "</invoke>")));
        auto invoke = p.choice({ make_invoke("get_time"), make_invoke("get_weather"),
                                 special_invoke, empty_invoke, negative_invoke,
                                 decimal_invoke, boolean_invoke, union_string_invoke,
                                 union_limit_invoke, union_array_invoke, imaginary_invoke,
                                 nested_invoke });
        auto calls = p.literal(ns + "<tool_call>") + p.space() + invoke +
            p.zero_or_more(p.space() + invoke) + p.space() + p.literal(ns + "</tool_call>");
        auto content = p.content(p.until(ns + "<tool_call>"));
        return bare_end + reasoning + content + p.optional(calls) + p.end();
    });
    const std::string inputs[] = {
        "</mm:think>Hello, world!\nWhat's up?",
        "<mm:think>I'm\nthinking</mm:think>Hello, world!\nWhat's up?",
        "<mm:think>I'm thinking</mm:think>Hello, world!\nWhat's up?",
        "</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"special_function\">"
        "]<]minimax[>[<arg1>1]<]minimax[>[</arg1>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Thinking about it</mm:think>Let me call the function."
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"special_function\">"
        "]<]minimax[>[<arg1>1]<]minimax[>[</arg1>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Nested object</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"imaginary_number\">"
        "]<]minimax[>[<number>"
        "]<]minimax[>[<real>1.5]<]minimax[>[</real>"
        "]<]minimax[>[<imaginary>-2.5]<]minimax[>[</imaginary>"
        "]<]minimax[>[</number>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Nested arrays</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"nested_args\">"
        "]<]minimax[>[<tags>"
        "]<]minimax[>[<item>alpha]<]minimax[>[</item>"
        "]<]minimax[>[<item>beta]<]minimax[>[</item>"
        "]<]minimax[>[</tags>"
        "]<]minimax[>[<entries>"
        "]<]minimax[>[<item>"
        "]<]minimax[>[<id>1]<]minimax[>[</id>"
        "]<]minimax[>[<label>one]<]minimax[>[</label>"
        "]<]minimax[>[</item>"
        "]<]minimax[>[</entries>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Multi-arg call</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"special_function\">"
        "]<]minimax[>[<arg1>42]<]minimax[>[</arg1>"
        "]<]minimax[>[<name>foo bar]<]minimax[>[</name>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Test decimal</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"amount\">"
        "]<]minimax[>[<orig>3.14]<]minimax[>[</orig>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Test boolean</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"toggle\">"
        "]<]minimax[>[<enabled>true]<]minimax[>[</enabled>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Test boolean</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"toggle\">"
        "]<]minimax[>[<enabled>false]<]minimax[>[</enabled>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Test negative</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"magic_int\">"
        "]<]minimax[>[<ref>-14]<]minimax[>[</ref>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Let's call a tool:</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"empty_args\">"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Let me check the time</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"get_time\">"
        "]<]minimax[>[<city>Tokyo]<]minimax[>[</city>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think></mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"get_time\">"
        "]<]minimax[>[<city>XYZCITY]<]minimax[>[</city>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union string</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<label>"
        "]<]minimax[>[<text>hi]<]minimax[>[</text>"
        "]<]minimax[>[</label>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union string</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<label>hi]<]minimax[>[</label>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union scalar</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<limit>5]<]minimax[>[</limit>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union array</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<filter>"
        "]<]minimax[>[<item>alpha]<]minimax[>[</item>"
        "]<]minimax[>[<item>beta]<]minimax[>[</item>"
        "]<]minimax[>[</filter>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union nested</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<limit>"
        "]<]minimax[>[<max>10]<]minimax[>[</max>"
        "]<]minimax[>[</limit>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Union object</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"union_args\">"
        "]<]minimax[>[<filter>"
        "]<]minimax[>[<field>name]<]minimax[>[</field>"
        "]<]minimax[>[<op>eq]<]minimax[>[</op>"
        "]<]minimax[>[</filter>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        "<mm:think>Calling both</mm:think>"
        "]<]minimax[>[<tool_call>\n"
        "]<]minimax[>[<invoke name=\"get_time\">"
        "]<]minimax[>[<city>Paris]<]minimax[>[</city>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[<invoke name=\"get_weather\">"
        "]<]minimax[>[<city>Paris]<]minimax[>[</city>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>"
    };
    for (const auto & input : inputs) {
        common_peg_parse_context context(input);
        auto result = parser.parse(context);
        common_chat_msg message;
        common_chat_peg_minimax_m3_mapper mapper(message);
        mapper.from_ast(context.ast, result);
        for (unsigned char c : input) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t' << (result.success() ? "success" : "fail") << '\t';
        for (unsigned char c : message.content) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        std::cout << std::dec << '\t';
        for (unsigned char c : message.reasoning_content) std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        for (const auto & item : message.tool_calls) std::cout << '\t' << item.name << '\t' << item.arguments;
        std::cout << '\n';
    }
}

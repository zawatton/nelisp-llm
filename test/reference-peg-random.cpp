// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Broad seeded PEG combinator oracle for b13726.
#include "peg-parser.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

static const char * status_name(const common_peg_parse_result & result) {
    return result.success() ? "success" : result.need_more_input() ? "need-more" : "fail";
}

static std::string hex_text(const std::string_view & text) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char byte : text) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }
    return out;
}

int main() {
    const std::array<uint32_t, 16> seeds = {
        0x31b13726, 0x10203040, 0x5eed1234, 0x7f00aa55,
        0x0badc0de, 0x13579bdf, 0x2468ace0, 0xdeadbeef,
        0x31415926, 0x27182818, 0xabcdef01, 0x76543210,
        0xfacefeed, 0xc001d00d, 0x900df00d, 0x6ba7babe
    };
    const std::array<std::string, 12> words = { "a", "b", "ab", "ba", "x", "xy", "1", "12", " ", "<>", "abc", "z" };
    const std::string alphabet = "abxyz12 <>";
    std::cout << "# seeds=";
    for (size_t i = 0; i < seeds.size(); ++i) std::cout << (i ? "," : "") << seeds[i];
    std::cout << " cases-per-seed=188 shapes=27\n";
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int i = 0; i < 188; ++i) {
            const int shape = rng() % 27;
            const std::string a = words[rng() % words.size()];
            const std::string b = words[rng() % words.size()];
            const int mode = rng() % 5;
            std::string target, input;
            bool partial = mode == 1 || mode == 2;
            common_peg_parser_builder builder;
            common_peg_parser root = builder.eps();
            switch (shape) {
                case 0: root = builder.literal(a); target = a; break;
                case 1: root = builder.sequence({builder.literal(a), builder.literal(b)}); target = a + b; break;
                case 2: root = builder.choice({builder.literal(a), builder.literal(b)}); target = a; break;
                case 3: root = builder.optional(builder.literal(a)); target = (rng() % 2) ? a : ""; break;
                case 4: {
                    int count = rng() % 3;
                    root = builder.repeat(builder.literal(a), 0, 2);
                    while (count--) target += a;
                    break;
                }
                case 5: {
                    const std::string classes = "[abxyz]";
                    root = builder.chars(classes, 1, 2);
                    target = std::string(1, alphabet[rng() % 5]);
                    break;
                }
                case 6: root = builder.any(); target = std::string(1, alphabet[rng() % alphabet.size()]); break;
                case 7: root = builder.token({a, b}); target = (rng() % 2) ? a : b; break;
                case 8: root = builder.peek(builder.literal(a)); target = a; break;
                case 9: root = builder.negate(builder.literal(a)); target = b; break;
                case 10: root = builder.until(a); target = b + a; break;
                case 11: root = builder.through(builder.literal(b), builder.literal(a)); target = b + a; break;
                case 12: root = builder.sequence({builder.start(), builder.literal(a)}); target = a; break;
                case 13: root = builder.sequence({builder.literal(a), builder.end()}); target = a; break;
                case 14: root = builder.space(); target = " "; break;
                case 15: root = builder.chars("[^ab]", 1, 1); target = "x"; break;
                case 16: root = builder.tag("sample", builder.literal(a)); target = a; break;
                case 17: root = builder.atomic(builder.literal(a)); target = a; break;
                case 18: {
                    const std::string quote = (rng() % 2) ? "\"" : "'";
                    const std::string escaped_quote = quote == "\"" ? "\\\"" : "\\'";
                    const std::array<std::string, 8> quoted = {
                        quote + a + quote, quote + "a" + escaped_quote + "b" + quote,
                        quote + "a\\\\b" + quote, quote + "a\\/b" + quote,
                        quote + "a\\nb" + quote, quote + "a\\u1234b" + quote,
                        quote + "a\\u12" + quote, quote + "a\\qb" + quote
                    };
                    root = builder.quoted_string();
                    target = quoted[rng() % quoted.size()];
                    break;
                }
                case 19: {
                    const std::array<std::string, 6> json_values = {
                        "{\"a\":1}", "[true,null]", "\"x\"", "42", "false", "{\"k\":[1,2]}"
                    };
                    root = builder.json();
                    target = json_values[rng() % json_values.size()];
                    break;
                }
                case 20: {
                    const bool use_first = (rng() % 2) == 0;
                    const bool with_suffix = (rng() % 2) == 0;
                    root = builder.sequence({
                        builder.choice({builder.literal(a), builder.literal(b)}),
                        builder.optional(builder.literal("x"))
                    });
                    target = use_first ? a : b;
                    if (with_suffix) target += "x";
                    break;
                }
                case 21: {
                    const bool twice = (rng() % 2) == 0;
                    const std::string first = (rng() % 2) ? a : b;
                    const std::string second = (rng() % 2) ? a : b;
                    root = builder.sequence({
                        builder.repeat(builder.choice({builder.literal(a), builder.literal(b)}), 1, 2),
                        builder.literal("#")
                    });
                    target = first + (twice ? second : "") + "#";
                    break;
                }
                case 22: {
                    root = builder.sequence({
                        builder.tag("outer", builder.sequence({
                            builder.literal(a), builder.tag("inner", builder.literal(b))
                        })),
                        builder.end()
                    });
                    target = a + b;
                    break;
                }
                case 23: {
                    const bool first_branch = (rng() % 2) == 0;
                    auto delimiter_a = builder.literal("!");
                    auto rest_a = builder.literal(b);
                    auto delimiter_b = builder.literal("?");
                    auto rest_b = builder.literal(a);
                    root = builder.through(builder.literal(a), {
                        {delimiter_a.id(), rest_a.id()},
                        {delimiter_b.id(), rest_b.id()}
                    }, true);
                    target = a + (first_branch ? "!" + b : "?" + a);
                    break;
                }
                case 24: {
                    root = builder.rule("sample-rule", builder.literal(a));
                    target = a;
                    break;
                }
                case 25: {
                    const int repetitions = 1 + rng() % 3;
                    root = builder.rule("recursive-rule", [&]() {
                        return builder.choice({
                            builder.sequence({builder.literal(a), builder.ref("recursive-rule")}),
                            builder.literal(a)
                        });
                    });
                    for (int n = 0; n < repetitions; ++n) target += a;
                    break;
                }
                default: {
                    const bool first_trigger = (rng() % 2) == 0;
                    root = builder.trigger_rule("trigger-call",
                        builder.choice({builder.literal("!"), builder.literal("?")}),
                        builder.literal(a));
                    target = (first_trigger ? "!" : "?") + a;
                    break;
                }
            }
            if (mode == 0) input = target;
            else if (mode == 1) input = target.empty() ? "" : target.substr(0, rng() % (target.size() + 1));
            else if (mode == 2) input = target + "!";
            else if (mode == 3) input = words[rng() % words.size()];
            else input = target + words[rng() % words.size()];
            builder.set_root(root);
            auto arena = builder.build();
            common_peg_parse_context ctx(input, partial ? COMMON_PEG_PARSE_FLAG_LENIENT : COMMON_PEG_PARSE_FLAG_NONE);
            const auto result = arena.parse(ctx);
            size_t reachable = 0;
            std::ostringstream signature;
            ctx.ast.visit(result, [&](const common_peg_ast_node & node) {
                if (reachable++) signature << ';';
                signature << (node.rule.empty() ? node.tag : node.rule) << '|'
                          << node.start << '|' << node.end << '|'
                          << (node.is_partial ? 1 : 0) << '|' << hex_text(node.text);
            });
            std::cout << seed << '\t' << shape << '\t' << a << '\t' << b << '\t'
                      << input << '\t' << (partial ? 1 : 0) << '\t'
                      << status_name(result) << '\t' << result.end << '\t'
                      << result.nodes.size() << '\t' << reachable << '\t'
                      << (signature.str().empty() ? "-" : signature.str()) << '\n';
        }
    }
}

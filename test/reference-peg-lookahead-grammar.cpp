// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 GBNF for PEG lookahead expressions.
#include "peg-parser.h"
#include "json-schema-to-grammar.h"
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

static std::string hex_text(const std::string & text) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char byte : text) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }
    return out;
}

int main() {
    const std::vector<std::string> cases = {
        "peek-sequence", "not-sequence", "lookahead-choice", "until-close-bracket",
        "token-not-set"
    };
    for (const auto & name : cases) {
        common_peg_parser_builder p;
        if (name == "peek-sequence") p.set_root(p.sequence({p.peek(p.literal("x")), p.literal("x")}));
        if (name == "not-sequence") p.set_root(p.sequence({p.negate(p.literal("x")), p.literal("y")}));
        if (name == "lookahead-choice") p.set_root(p.choice({p.peek(p.literal("x")), p.literal("a")}));
        if (name == "until-close-bracket") p.set_root(p.until("]"));
        if (name == "token-not-set") {
            common_peg_tokens tokens;
            tokens.ids.emplace("<a>", 1);
            tokens.ids.emplace("<b>", 2);
            tokens.tokens.emplace(1, common_peg_token{ "<a>", LLAMA_TOKEN_ATTR_CONTROL });
            tokens.tokens.emplace(2, common_peg_token{ "<b>", LLAMA_TOKEN_ATTR_CONTROL });
            common_peg_parser_builder token_parser(tokens);
            token_parser.set_root(token_parser.token({ "<a>", "<b>" }) +
                                  token_parser.token({ "<a>", "<b>" }, true));
            auto parser = token_parser.build();
            auto grammar = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
            std::cout << name << '\t' << hex_text(grammar) << '\n';
            continue;
        }
        auto parser = p.build();
        auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::cout << name << '\t' << hex_text(grammar) << '\n';
    }
}

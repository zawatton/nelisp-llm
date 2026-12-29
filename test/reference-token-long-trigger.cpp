// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
#include "peg-parser.h"
#include "json-schema-to-grammar.h"
#include <iostream>

int main() {
    common_peg_tokens tokens;
    tokens.ids.emplace("<a>", 1);
    tokens.ids.emplace("<b>", 2);
    tokens.tokens.emplace(1, common_peg_token{ "<a>", LLAMA_TOKEN_ATTR_CONTROL });
    tokens.tokens.emplace(2, common_peg_token{ "<b>", LLAMA_TOKEN_ATTR_CONTROL });

    common_peg_parser_builder p(tokens);
    auto start = p.token("<a>") + p.literal("xy");
    p.set_root(p.until(start) + p.trigger_rule("tool", start, p.token("<b>")));
    auto parser = p.build();
    auto gbnf = build_grammar([&](const common_grammar_builder & builder) {
        parser.build_grammar(builder, true);
    });
    std::cout << gbnf;
}

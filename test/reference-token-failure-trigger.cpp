// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
#include "peg-parser.h"
#include "json-schema-to-grammar.h"
#include <iostream>

int main() {
    common_peg_tokens tokens;
    for (int id = 1; id <= 5; ++id) {
        const std::string text = "<" + std::string(1, char('a' + id - 1)) + ">";
        tokens.ids.emplace(text, id);
        tokens.tokens.emplace(id, common_peg_token{ text, LLAMA_TOKEN_ATTR_CONTROL });
    }
    common_peg_parser_builder p(tokens);
    auto first = p.token("<a>") + p.token("<b>") + p.token("<c>");
    auto second = p.token("<b>") + p.token("<e>");
    p.set_root(p.trigger_rule("first", first, p.token("<d>")) |
               p.trigger_rule("second", second, p.token("<c>")));
    auto parser = p.build();
    auto gbnf = build_grammar([&](const common_grammar_builder & builder) {
        parser.build_grammar(builder, true);
    });
    std::cout << gbnf;
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
#include "peg-parser.h"
#include "json-schema-to-grammar.h"
#include <iostream>

int main() {
    common_peg_tokens tokens;
    for (int id = 1; id <= 4; ++id) {
        const std::string text = "<" + std::string(1, char('a' + id - 1)) + ">";
        tokens.ids.emplace(text, id);
        tokens.tokens.emplace(id, common_peg_token{ text, LLAMA_TOKEN_ATTR_CONTROL });
    }
    common_peg_parser_builder p(tokens);
    auto ax = p.token("<a>") + p.literal("x");
    auto by = p.token("<b>") + p.literal("y");
    p.set_root(p.until(ax | by) +
               (p.trigger_rule("one", ax, p.token("<c>")) |
                p.trigger_rule("two", by, p.token("<d>"))));
    auto parser = p.build();
    auto gbnf = build_grammar([&](const common_grammar_builder & builder) {
        parser.build_grammar(builder, true);
    });
    std::cout << gbnf;
}

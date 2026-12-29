#include "llama-grammar.h"

#include <iostream>
#include <string>
#include <vector>

int main() {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"negative-class-overlap", "root ::= [^é]\n"},
        {"positive-class-overlap", "root ::= [é]\n"},
    };
    const std::vector<std::string> pieces = {std::string("\xc3", 1), std::string("\xc3", 1)};
    for (size_t i = 0; i < cases.size(); ++i) {
        auto * grammar = llama_grammar_init_impl(
            nullptr, cases[i].second.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (grammar == nullptr) {
            return 2;
        }
        const auto decoded = llama_grammar_decode_utf8(pieces[i], grammar->partial_utf8);
        const llama_grammar_candidate candidate{
            0, decoded.first.data(), decoded.second, 0, false};
        const auto rejected = llama_grammar_reject_candidates_for_stack(
            *grammar->rules, grammar->stacks.front(), {candidate});
        std::cout << cases[i].first << '\t' << (rejected.empty() ? 1 : 0) << '\n';
        llama_grammar_free_impl(grammar);
    }
}

// Small b13726 reference probe for lazy trigger-pattern match positions.
#include "llama-grammar.h"

#include <iostream>
#include <regex>
#include <string>

static std::string decode_hex(const std::string & encoded) {
    std::string result;
    for (size_t index = 0; index + 1 < encoded.size(); index += 2) {
        result.push_back(static_cast<char>(std::stoi(encoded.substr(index, 2), nullptr, 16)));
    }
    return result;
}

static bool accepts_token(const char * grammar_text, int token, const std::string & piece) {
    llama_grammar * grammar = llama_grammar_init_impl(
        nullptr, grammar_text, "root", false, nullptr, 0, nullptr, 0);
    if (grammar == nullptr) {
        return false;
    }
    bool accepted = true;
    try {
        llama_grammar_accept_token(*grammar, token, piece);
    } catch (const std::exception &) {
        accepted = false;
    }
    llama_grammar_free_impl(grammar);
    return accepted;
}

int main() {
    std::string pattern_hex;
    std::string input_hex;
    while (std::getline(std::cin, pattern_hex) && std::getline(std::cin, input_hex)) {
        const std::string pattern = decode_hex(pattern_hex);
        const std::string input = decode_hex(input_hex);
        llama_grammar_trigger_pattern trigger{pattern, std::regex(pattern)};
        const size_t start = trigger.find(input);
        if (start == std::string::npos) {
            std::cout << "-1\n";
        } else {
            std::cout << start << "\n";
        }
    }

    llama_grammar * token_grammar = llama_grammar_init_impl(
        nullptr, "root ::= <[42]>\n", "root", false, nullptr, 0, nullptr, 0);
    if (token_grammar == nullptr) {
        return 2;
    }
    llama_grammar_accept_token(*token_grammar, 42, "x");
    bool token_done = false;
    for (const auto & stack : token_grammar->stacks) {
        token_done = token_done || stack.empty();
    }
    std::cout << "token " << (token_done ? 1 : 0) << "\n";
    llama_grammar_free_impl(token_grammar);

    llama_grammar * utf8_grammar = llama_grammar_init_impl(
        nullptr, "root ::= \"日\"\n", "root", false, nullptr, 0, nullptr, 0);
    if (utf8_grammar == nullptr) {
        return 3;
    }
    llama_grammar_accept_token(*utf8_grammar, 7, std::string("\xe6", 1));
    llama_grammar_accept_token(*utf8_grammar, 8, std::string("\x97", 1));
    llama_grammar_accept_token(*utf8_grammar, 9, std::string("\xa5", 1));
    bool utf8_done = false;
    for (const auto & stack : utf8_grammar->stacks) {
        utf8_done = utf8_done || stack.empty();
    }
    std::cout << "utf8 " << (utf8_done ? 1 : 0) << "\n";
    llama_grammar_free_impl(utf8_grammar);

    std::cout << "opaque "
              << (accepts_token("root ::= \"p\"\nunused ::= <[42]>\n", 42, "p") ? 1 : 0)
              << "\n";
}

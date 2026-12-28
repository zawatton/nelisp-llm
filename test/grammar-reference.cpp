#include "llama-grammar.h"

#include <cstdint>
#include <iostream>
#include <string>

static std::string decode64(const std::string & input) {
    static const std::string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    uint32_t value = 0;
    int bits = -8;
    for (unsigned char ch : input) {
        if (ch == '=') break;
        const auto pos = alphabet.find(ch);
        if (pos == std::string::npos) continue;
        value = (value << 6) | static_cast<uint32_t>(pos);
        bits += 6;
        if (bits >= 0) {
            output.push_back(static_cast<char>((value >> bits) & 0xff));
            bits -= 8;
        }
    }
    return output;
}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto sep = line.find('\t');
        if (sep == std::string::npos) return 2;
        const std::string grammar_text = decode64(line.substr(0, sep));
        const std::string candidate = decode64(line.substr(sep + 1));
        llama_grammar * grammar = llama_grammar_init_impl(
            nullptr, grammar_text.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (grammar == nullptr) {
            std::cout << "0\t0\t0\n";
            continue;
        }
        bool accepted = true;
        try {
            llama_grammar_accept_str(*grammar, candidate);
        } catch (...) {
            accepted = false;
        }
        bool done = false;
        if (accepted && grammar->partial_utf8.n_remain == 0) {
            for (const auto & stack : llama_grammar_get_stacks(grammar)) {
                if (stack.empty()) {
                    done = true;
                    break;
                }
            }
        }
        std::cout << "1\t" << (accepted ? 1 : 0) << "\t" << (done ? 1 : 0) << '\n';
        llama_grammar_free_impl(grammar);
    }
}

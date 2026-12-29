#include "json-schema-to-grammar.h"
#include "json.h"

#include <iostream>
#include <string>

static const std::string alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static std::string decode64(const std::string & input) {
    std::string output;
    unsigned value = 0;
    int bits = -8;
    for (unsigned char ch : input) {
        if (ch == '=') break;
        const auto pos = alphabet.find(ch);
        if (pos == std::string::npos) continue;
        value = (value << 6) | static_cast<unsigned>(pos);
        bits += 6;
        if (bits >= 0) {
            output.push_back(static_cast<char>((value >> bits) & 0xff));
            bits -= 8;
        }
    }
    return output;
}

static std::string encode64(const std::string & input) {
    std::string output;
    unsigned value = 0;
    int bits = -6;
    for (unsigned char ch : input) {
        value = (value << 8) | ch;
        bits += 8;
        while (bits >= 0) {
            output.push_back(alphabet[(value >> bits) & 0x3f]);
            bits -= 6;
        }
    }
    if (bits > -6) output.push_back(alphabet[((value << 8) >> (bits + 8)) & 0x3f]);
    while (output.size() % 4) output.push_back('=');
    return output;
}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto schema = common_json::parse(decode64(line));
            std::cout << "OK\t" << encode64(json_schema_to_grammar(schema, true)) << '\n';
        } catch (...) {
            std::cout << "ERR\n";
        }
    }
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// The cases are the normalize_quotes_to_json tests in test-chat-auto-parser.cpp.
#include <iostream>
#include <random>
#include <string>
#include <vector>

static std::string normalize(const std::string & input) {
    std::string result;
    bool single = false;
    bool dual = false;
    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (c == '\\' && i + 1 < input.size()) {
            char next = input[i + 1];
            if (single) {
                if (next == '\'') { result += '\''; ++i; continue; }
                if (next == '"') { result += "\\\""; ++i; continue; }
                result += c; result += next; ++i; continue;
            }
            if (dual) { result += c; result += next; ++i; continue; }
            result += c;
            continue;
        }
        if (c == '"') {
            if (single) result += "\\\"";
            else { dual = !dual; result += c; }
        } else if (c == '\'') {
            if (dual) result += c;
            else if (single) { single = false; result += '"'; }
            else { single = true; result += '"'; }
        } else result += c;
    }
    return result;
}

static std::string hex(const std::string & text) {
    static const char digits[] = "0123456789abcdef";
    std::string result;
    for (unsigned char c : text) { result += digits[c >> 4]; result += digits[c & 15]; }
    return result;
}

int main() {
    const std::vector<std::string> cases = {
        "{'key': 'value'}",
        "{'code': 'print(\\'hello\\')'}",
        "{'msg': 'He said \"hi\"'}",
        "{'path': 'C:\\\\Users\\\\test'}",
        "{'text': 'line1\\nline2'}",
        "{\"already_double\": 'single_value'}",
        "{'filename': 'foo.cpp', 'oldString': 'def foo(arg = \"14\"):\\n    return arg + \"bar\"\\n', 'newString': 'def foo(arg = \"15\"):\\n    pass\\n'}"
    };
    for (const auto & input : cases) std::cout << hex(input) << '\t' << hex(normalize(input)) << '\n';
    const std::vector<uint32_t> seeds = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639,
        610839776, 3735928559, 826366246, 655894552, 2882400001, 1985229328,
        4207869677, 3221344269, 2416832525, 1806154430
    };
    std::cout << "# seeds=833697574,270544960,1592594996,2130750037,195936478,324508639,610839776,3735928559,826366246,655894552,2882400001,1985229328,4207869677,3221344269,2416832525,1806154430\n";
    for (size_t si = 0; si < seeds.size(); ++si) {
        std::mt19937 rng(seeds[si]);
        auto word = [&]() {
            std::string value;
            int length = 1 + int(rng() % 12);
            for (int i = 0; i < length; ++i) value += char('a' + rng() % 26);
            return value;
        };
        for (int i = 0; i < 64; ++i) {
            std::string a = word(), b = word(), input;
            switch (i % 8) {
                case 0: input = "{'" + a + "': '" + b + "'}"; break;
                case 1: input = "{'" + a + "': 'say \"" + b + "\"'}"; break;
                case 2: input = "{'" + a + "': 'it\\'s " + b + "'}"; break;
                case 3: input = "{'" + a + "': 'C:\\\\" + b + "\\\\tail'}"; break;
                case 4: input = "{\"" + a + "\": '" + b + "'}"; break;
                case 5: input = "\"outer '" + a + "' and \"" + b + "\""; break;
                case 6: input = "{'" + a + "': '{[" + b + "]}'}"; break;
                default: input = "{'" + a + "': '" + b + "\\n" + a + "'}"; break;
            }
            std::cout << hex(input) << '\t' << hex(normalize(input)) << '\n';
        }
    }
}

// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit broad deterministic schema grammar samples from b13726.
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

static void hex_text(const std::string & text) {
    static constexpr char digits[] = "0123456789abcdef";
    for (unsigned char c : text) {
        std::cout << digits[c >> 4] << digits[c & 15];
    }
}

static std::string grammar_for(const common_json & schema) {
    try {
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), "schema-wrapper", schema);
        });
        return build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
    } catch (const std::exception & error) {
        return "ERROR:" + std::string(error.what());
    }
}

static std::string relevant_rules(const std::string & grammar) {
    if (grammar.rfind("ERROR:", 0) == 0) {
        return grammar;
    }
    std::string result;
    size_t start = 0;
    while (start < grammar.size()) {
        const size_t end = grammar.find('\n', start);
        const std::string line = grammar.substr(start, end == std::string::npos ? end : end - start);
        if (line.rfind("root ::= ", 0) == 0 ||
            line.rfind("schema-wrapper", 0) == 0 ||
            line.rfind("ref", 0) == 0) {
            result += line + "\n";
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return result;
}

int main() {
    constexpr std::array<uint32_t, 16> seeds = {
        1337, 2025, 0x5eed, 0x1234567, 0x7654321, 0xc0ffee, 0xabad1dea, 0xdeadbeef,
        0x1020304, 0x31415926, 0x27182818, 0x7f4a7c15, 0x9e3779b9, 0x6a09e667,
        0xbb67ae85, 0x3c6ef372,
    };
    constexpr std::array<const char *, 6> types = {
        "string", "number", "integer", "boolean", "null", "array",
    };
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        for (int index = 0; index < 25; index++) {
            const int shape = (index + static_cast<int>(rng() % 37)) % 37;
            const int value = static_cast<int>(rng() % 90) + 10;
            const int min_len = static_cast<int>(rng() % 3);
            const int max_len = min_len + 1 + static_cast<int>(rng() % 4);
            std::string schema_text;
            switch (shape) {
                case 0:
                    schema_text = "{\"const\":\"word" + std::to_string(value) + "\"}";
                    break;
                case 1:
                    schema_text = "{\"enum\":[\"alpha" + std::to_string(value) +
                                  "\",\"beta" + std::to_string(value + 1) + "\"]}";
                    break;
                case 2:
                    schema_text = "{\"type\":\"" + std::string(types[rng() % types.size()]) + "\"}";
                    break;
                case 3:
                    schema_text = "{\"type\":[\"string\",\"null\"]}";
                    break;
                case 4:
                    schema_text = "{\"type\":\"string\",\"minLength\":" + std::to_string(min_len) +
                                  ",\"maxLength\":" + std::to_string(max_len) + "}";
                    break;
                case 5:
                    schema_text = "{\"type\":\"object\",\"required\":[\"name\"],\"properties\":{\"name\":{\"const\":\"name" +
                                  std::to_string(value) + "\"},\"flag\":{\"const\":" +
                                  ((value % 2) == 0 ? "true" : "false") + "}}}";
                    break;
                case 6:
                    schema_text = "{\"type\":\"array\",\"items\":{\"const\":" + std::to_string(value) +
                                  "},\"minItems\":" + std::to_string(value % 2) +
                                  ",\"maxItems\":" + std::to_string(1 + value % 4) + "}";
                    break;
                case 7:
                    schema_text = "{\"type\":\"array\",\"items\":[{\"const\":" + std::to_string(value) +
                                  "},{\"const\":\"tail\"}]}";
                    break;
                case 8:
                    schema_text = "{\"anyOf\":[{\"const\":\"a" + std::to_string(value) +
                                  "\"},{\"const\":" + std::to_string(value) + "}]}";
                    break;
                case 9:
                    schema_text = "{\"oneOf\":[{\"const\":true},{\"const\":false}]}";
                    break;
                case 10:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"child\":{\"type\":\"string\",\"minLength\":" +
                                  std::to_string(min_len) + ",\"maxLength\":" + std::to_string(max_len) + "}}}";
                    break;
                case 11:
                    schema_text = "{\"type\":\"array\",\"prefixItems\":[{\"const\":\"p" +
                                  std::to_string(value) + "\"},{\"const\":" + std::to_string(value) + "}]}";
                    break;
                case 12:
                    schema_text = "{\"allOf\":[{\"type\":\"object\",\"properties\":{\"left" +
                                  std::to_string(value) + "\":{\"const\":\"l\"}},\"required\":[\"left" +
                                  std::to_string(value) + "\"]},{\"type\":\"object\",\"properties\":{\"right" +
                                  std::to_string(value) + "\":{\"const\":2}}}]}";
                    break;
                case 13:
                    schema_text = "{\"allOf\":[{\"enum\":[\"z" +
                                  std::to_string(value) + "\",\"same" +
                                  std::to_string(value) + "\"]},{\"enum\":[\"same" +
                                  std::to_string(value) + "\",\"b" +
                                  std::to_string(value) + "\"]}]}";
                    break;
                case 14:
                    schema_text = "{\"allOf\":[{\"type\":\"object\",\"properties\":{\"only" +
                                  std::to_string(value) + "\":{\"type\":\"string\"}}}]}";
                    break;
                case 15:
                    schema_text = "{\"type\":\"integer\",\"minimum\":" +
                                  std::to_string(value / 3) + ",\"maximum\":" +
                                  std::to_string(value / 2 + 20) + "}";
                    break;
                case 16:
                    schema_text = "{\"allOf\":[{\"type\":\"integer\",\"minimum\":" +
                                  std::to_string(value / 3) + ",\"maximum\":" +
                                  std::to_string(value / 2 + 20) + "},{\"type\":\"integer\",\"minimum\":" +
                                  std::to_string(value / 2) + ",\"maximum\":" +
                                  std::to_string(value / 2 + 10) + "}]}";
                    break;
                case 17: {
                    const char * format = (value % 4 == 0) ? "uuid" : (value % 4 == 1) ? "date" :
                                          (value % 4 == 2) ? "time" : "date-time";
                    schema_text = "{\"type\":\"string\",\"format\":\"" +
                                  std::string(format) + "\"}";
                    break;
                }
                case 18:
                    schema_text = "{\"type\":\"object\",\"required\":[\"known\"],\"properties\":{\"known\":{\"const\":\"k" +
                                  std::to_string(value) + "\"}},\"additionalProperties\":true}";
                    break;
                case 19:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"n" +
                                  std::to_string(value) + "\":{\"type\":\"boolean\"}},\"additionalProperties\":{\"type\":\"integer\",\"minimum\":-3,\"maximum\":7}}";
                    break;
                case 20:
                    schema_text = "{\"$defs\":{\"N\":{\"type\":\"integer\",\"minimum\":-" +
                                  std::to_string(value % 8) + ",\"maximum\":" +
                                  std::to_string(value % 11 + 2) + "}},\"$ref\":\"#/$defs/N\"}";
                    break;
                case 21:
                    schema_text = "{\"$defs\":{\"Choice\":{\"enum\":[\"x" +
                                  std::to_string(value) + "\",\"y" +
                                  std::to_string(value + 1) + "\"]}},\"type\":\"object\",\"properties\":{\"choice\":{\"$ref\":\"#/$defs/Choice\"}}}";
                    break;
                case 22:
                    schema_text = "{\"allOf\":[{\"type\":\"number\",\"minimum\":1},{\"type\":\"number\",\"maximum\":" +
                                  std::to_string(value) + "}]}";
                    break;
                case 23:
                    schema_text = "{\"allOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}";
                    break;
                case 24:
                    schema_text = "{\"allOf\":[{\"enum\":[\"a" + std::to_string(value) +
                                  "\"]},{\"enum\":[\"b" + std::to_string(value) + "\"]}]}";
                    break;
                case 25:
                    schema_text = "{\"allOf\":[{\"const\":\"merged" + std::to_string(value) + "\"}]}";
                    break;
                case 26: {
                    const int pattern_shape = static_cast<int>(rng() % 5);
                    const int upper = 1 + static_cast<int>(rng() % 4);
                    const std::string pattern = pattern_shape == 0 ? "^word[0-9]+$" :
                                                pattern_shape == 1 ? "^[A-Z]{1," + std::to_string(upper) + "}$" :
                                                pattern_shape == 2 ? "^(?:a|b)+$" :
                                                pattern_shape == 3 ? "^id-[0-9]+$" : "^a\\\\.b$";
                    schema_text = "{\"type\":\"string\",\"pattern\":\"" + pattern + "\"}";
                    break;
                }
                case 27: {
                    static constexpr std::array<const char *, 5> selectors = {
                        "0tail", "1tail", " +1tail", "-0tail",
                        "-18446744073709551615",
                    };
                    const char * selector = selectors[rng() % selectors.size()];
                    schema_text = std::string("{\"type\":\"object\",\"properties\":{\"target\":{\"$ref\":\"#/$defs/") +
                                  selector + "\"}},\"$defs\":[{\"const\":0},{\"const\":" +
                                  std::to_string(value) + "}]}";
                    break;
                }
                case 28:
                    schema_text = "{\"type\":[\"string\",\"null\"],\"oneOf\":[{\"const\":\"union" +
                                  std::to_string(value) + "\"},{\"const\":" +
                                  std::to_string(value) + "}]}";
                    break;
                case 29:
                    schema_text = "{\"type\":" + std::to_string(value) + "}";
                    break;
                case 30:
                    schema_text = "{\"type\":\"string\",\"pattern\":" +
                                  std::to_string(value) + "}";
                    break;
                case 31:
                    schema_text = "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":-" +
                                  std::to_string(value % 5 + 1) + "}";
                    break;
                case 32:
                    schema_text = "{\"type\":\"object\",\"properties\":" +
                                  std::to_string(value) + "}";
                    break;
                case 33:
                    schema_text = "{\"$ref\":\"#/missing" + std::to_string(value) + "\"}";
                    break;
                case 34:
                    schema_text = "{\"type\":[\"string\",\"integer\"],\"minimum\":\"bad" +
                                  std::to_string(value) + "\"}";
                    break;
                case 35:
                    schema_text = "{\"type\":[\"object\",\"array\"],\"properties\":{\"name\":{\"type\":\"string\"}},\"items\":{\"type\":\"integer\"}}";
                    break;
                default:
                    schema_text = "{\"allOf\":[{\"type\":\"object\",\"properties\":{\"known\":{\"type\":\"string\"}}},false]}";
                    break;
            }
            const common_json schema = common_json::parse(schema_text);
            const std::string name = std::to_string(seed) + "-" + std::to_string(index);
            std::cout << name << '\t';
            hex_text(schema.dump());
            std::cout << '\t';
            hex_text(relevant_rules(grammar_for(schema)));
            std::cout << '\n';
        }
    }
}

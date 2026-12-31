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
    for (size_t seed_index = 0; seed_index < seeds.size(); ++seed_index) {
        const uint32_t seed = seeds[seed_index];
        std::mt19937 rng(seed);
        const int case_count = 20;
        for (int index = 0; index < case_count; index++) {
            const int shape = (index + static_cast<int>(seed_index) * case_count) % 85;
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
                case 36:
                    schema_text = "{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]},{\"type\":\"array\",\"items\":{\"type\":\"string\"}}]}}";
                    break;
                case 37:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":3,\"items\":{\"oneOf\":[{\"enum\":[\"r\",\"b\"]},{\"type\":\"integer\",\"minimum\":-3,\"maximum\":5}]}}}}";
                    break;
                case 38:
                    schema_text = "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"flag\":{\"type\":\"boolean\"}}}}}";
                    break;
                case 39:
                    schema_text = "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"anyOf\":[{\"const\":\"x\"},{\"const\":\"y\"}]}},{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}}]}";
                    break;
                case 40:
                    schema_text = "{\"type\":\"array\",\"items\":{\"allOf\":[{\"type\":\"integer\",\"minimum\":-4,\"maximum\":12},{\"type\":\"integer\",\"minimum\":-1,\"maximum\":8}]}}";
                    break;
                case 41:
                    schema_text = "{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"choice\":{\"oneOf\":[{\"type\":\"array\",\"items\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":2}},{\"type\":\"string\",\"format\":\"date\"}]}}}}";
                    break;
                case 42:
                    schema_text = "{\"type\":\"array\",\"minItems\":1,\"items\":{\"anyOf\":[{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}},{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\"}}]}}";
                    break;
                case 43:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"payload\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Node\"}}},\"$defs\":{\"Node\":{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}},{\"type\":\"array\",\"items\":{\"type\":\"string\"}}]}}}";
                    break;
                case 44:
                    schema_text = "{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Choices\"},\"$defs\":{\"Choices\":{\"oneOf\":[{\"const\":\"choice" + std::to_string(value) + "\"},{\"type\":\"object\",\"properties\":{\"tag\":{\"enum\":[\"a\",\"b\"]}}}]}}}";
                    break;
                case 45:
                    schema_text = "{\"type\":\"object\",\"additionalProperties\":{\"oneOf\":[{\"type\":\"array\",\"items\":{\"type\":[\"string\",\"integer\"]}},{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\",\"minimum\":-2,\"maximum\":2}}}]}}";
                    break;
                case 46:
                    schema_text = "{\"type\":\"array\",\"items\":{\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}},{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}]}}";
                    break;
                case 47:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"matrix\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":2,\"items\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}}}}}";
                    break;
                case 48:
                    schema_text = "{\"type\":\"array\",\"items\":{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"array\",\"items\":{\"const\":\"x\"}}}},{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}]}}";
                    break;
                case 49:
                    schema_text = "{\"type\":\"array\",\"items\":{\"allOf\":[{\"type\":\"integer\",\"minimum\":-2},{\"type\":\"integer\",\"maximum\":5}]}}";
                    break;
                case 50:
                    schema_text = "{\"type\":\"array\",\"items\":{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"}},\"required\":[\"kind\"],\"additionalProperties\":false},{\"type\":\"null\"}]}}";
                    break;
                case 51:
                    schema_text = "{\"type\":\"array\",\"items\":{\"anyOf\":[{\"$ref\":\"#/$defs/Entry\"},{\"enum\":[\"none\",\"unset\"]}]},\"$defs\":{\"Entry\":{\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}}}}";
                    break;
                case 52:
                    schema_text = "{\"type\":\"array\",\"items\":{\"type\":[\"object\",\"array\"],\"properties\":{\"named\":{\"type\":\"string\"}},\"items\":{\"type\":\"integer\",\"minimum\":0}}}";
                    break;
                case 53:
                    schema_text = "{\"type\":\"array\",\"items\":{\"oneOf\":[{\"type\":\"array\",\"items\":{\"enum\":[\"red\",\"blue\"]}},{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}}}]}}";
                    break;
                case 54:
                    schema_text = "{\"allOf\":[{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"integer\"}},{\"type\":\"array\",\"maxItems\":3,\"items\":{\"type\":\"integer\",\"minimum\":0}}]}";
                    break;
                case 55:
                    schema_text = "{\"anyOf\":[{\"allOf\":[{\"type\":\"array\",\"items\":{\"type\":\"string\"}},{\"type\":\"array\",\"minItems\":1}]},{\"type\":\"object\",\"properties\":{\"fallback\":{\"const\":true}}}]}";
                    break;
                case 56:
                    schema_text = "{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"rows\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]}}},\"required\":[\"rows\"],\"additionalProperties\":{\"type\":\"string\"}}}";
                    break;
                case 57:
                    schema_text = "{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Node\"},\"$defs\":{\"Node\":{\"oneOf\":[{\"type\":\"null\"},{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Node\"}}]}}}";
                    break;
                case 58:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"grid\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Cell\"}}},\"$defs\":{\"Cell\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"string\",\"minLength\":1},{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"}}}]}}}}";
                    break;
                case 59:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"fixed\":{\"const\":\"f\"}},\"additionalProperties\":{\"anyOf\":[{\"$ref\":\"#/$defs/Number\"},{\"type\":\"array\",\"items\":{\"enum\":[\"a\",\"b\"]}}]},\"$defs\":{\"Number\":{\"type\":\"integer\",\"minimum\":0}}}";
                    break;
                case 60:
                    schema_text = "{\"type\":\"array\",\"items\":{\"allOf\":[{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}},\"required\":[\"id\"]},{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\"}}]}}";
                    break;
                case 61:
                    schema_text = "{\"type\":\"array\",\"items\":{\"oneOf\":[{\"type\":\"string\",\"pattern\":\"^[A-Z]{2}[0-9]+$\",\"minLength\":4},{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"pattern\":\"^[a-z]+$\"}}}]}}";
                    break;
                case 62:
                    schema_text = "{\"type\":\"array\",\"items\":[{\"type\":\"array\",\"items\":[{\"const\":\"x\"},{\"type\":\"integer\"}]},{\"type\":\"object\",\"properties\":{\"rest\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}]}";
                    break;
                case 63:
                    schema_text = "{\"allOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},{\"type\":\"array\",\"items\":{\"allOf\":[{\"type\":\"integer\",\"minimum\":-1},{\"type\":\"integer\",\"maximum\":9}]}}]}";
                    break;
                case 64:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"groups\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Group\"}}},\"$defs\":{\"Group\":{\"allOf\":[{\"type\":\"object\",\"properties\":{\"names\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}},{\"type\":\"object\",\"required\":[\"names\"],\"properties\":{\"flags\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}]}}}";
                    break;
                case 65:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{0}$\"}";
                    break;
                case 66:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{2,}$\"}";
                    break;
                case 67:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{,3}$\"}";
                    break;
                case 68:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{0,1}$\"}";
                    break;
                case 69:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{1,}$\"}";
                    break;
                case 70:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{3}$\"}";
                    break;
                case 71:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{2,4}$\"}";
                    break;
                case 72:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^a{0,0}$\"}";
                    break;
                case 73:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^\\\\{a\\\\}$\"}";
                    break;
                case 74:
                    schema_text = "{\"type\":\"string\",\"pattern\":\"^(ab){2,3}$\"}";
                    break;
                case 75:
                    schema_text = "{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Node\"},\"$defs\":{\"Node\":{\"allOf\":[{\"type\":\"object\",\"properties\":{\"children\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Node\"}}}},{\"type\":\"object\",\"properties\":{\"label\":{\"type\":\"string\"}}}]}}}";
                    break;
                case 76:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"values\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},{\"type\":\"object\",\"properties\":{\"ref\":{\"$ref\":\"#/$defs/Leaf\"}}}]}}},\"$defs\":{\"Leaf\":{\"oneOf\":[{\"const\":\"x\"},{\"type\":\"null\"}]}}}";
                    break;
                case 77:
                    schema_text = "{\"allOf\":[{\"type\":\"object\",\"required\":[\"items\"],\"properties\":{\"items\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}},{\"type\":\"object\",\"additionalProperties\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}]}}]}";
                    break;
                case 78:
                    schema_text = "{\"anyOf\":[{\"type\":\"array\",\"items\":{\"oneOf\":[{\"type\":\"array\",\"items\":{\"type\":\"string\"}},{\"type\":\"object\",\"properties\":{\"nested\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}}]}},{\"type\":\"null\"}]}";
                    break;
                case 79:
                    schema_text = "{\"type\":\"array\",\"items\":{\"allOf\":[{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]},{\"type\":\"integer\",\"minimum\":-5}]}}";
                    break;
                case 80:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"codes\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/Code\"}}},\"$defs\":{\"Code\":{\"allOf\":[{\"type\":\"string\",\"pattern\":\"^[a-z]{1,3}$\"},{\"type\":\"string\",\"minLength\":1}]}}}";
                    break;
                case 81:
                    schema_text = "{\"type\":[\"object\",\"array\"],\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"array\",\"items\":{\"type\":\"string\"}}]}},\"items\":{\"oneOf\":[{\"type\":\"null\"},{\"type\":\"object\",\"properties\":{\"y\":{\"type\":\"boolean\"}}}]}}";
                    break;
                case 82:
                    schema_text = "{\"type\":\"object\",\"properties\":{\"head\":{\"$ref\":\"#/$defs/Node\"}},\"additionalProperties\":{\"$ref\":\"#/$defs/Node\"},\"$defs\":{\"Node\":{\"anyOf\":[{\"type\":\"null\"},{\"type\":\"object\",\"properties\":{\"next\":{\"$ref\":\"#/$defs/Node\"},\"value\":{\"type\":\"integer\"}}}]}}}";
                    break;
                case 83:
                    schema_text = "{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"string\"}}},false]}}";
                    break;
                case 84:
                    schema_text = "{\"allOf\":[{\"type\":\"object\",\"properties\":{\"item\":{\"$ref\":\"#/$defs/A\"}}},{\"type\":\"object\",\"properties\":{\"item\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}}],\"$defs\":{\"A\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"string\"}}}}}";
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

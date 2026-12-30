// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 scalar-schema PEG rules used by Harmony XML parameters.
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static std::string hex_text(const std::string & text) {
    static const char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(text.size() * 2);
    for (unsigned char c : text) {
        result.push_back(digits[c >> 4]);
        result.push_back(digits[c & 15]);
    }
    return result;
}

static common_json random_schema(std::mt19937 & rng, int depth) {
    using json = common_json;
    const auto pick = [&rng](uint32_t count) { return rng() % count; };
    if (depth <= 0) {
        switch (pick(6)) {
            case 0: return json{{"type", "integer"}};
            case 1: return json{{"type", "number"}};
            case 2: return json{{"type", "boolean"}};
            case 3: return json{{"type", "null"}};
            case 4: return json{{"type", "string"}};
            default: return json{{"enum", json::array({"ready", "idle"})}};
        }
    }
    switch (pick(9)) {
        case 0: {
            const int minimum = static_cast<int>(pick(15)) - 7;
            return json{{"type", "integer"}, {"minimum", minimum},
                        {"maximum", minimum + static_cast<int>(pick(8))}};
        }
        case 1: {
            const std::vector<std::string> formats = {
                "date", "time", "date-time", "uuid", "email", "ipv4", "hostname",
            };
            json schema{{"type", "string"}, {"format", formats[pick(formats.size())]}};
            if (pick(3) == 0) schema["pattern"] = "^[a-z]{1,3}$";
            return schema;
        }
        case 2:
            return json{{"const", pick(2) == 0 ? json("on") : json("off")}};
        case 3:
            return json{{"enum", json::array({"red", "blue", "green"})}};
        case 4: {
            json schema{{"type", "array"}, {"items", random_schema(rng, depth - 1)}};
            if (pick(2) == 0) {
                const int minimum = static_cast<int>(pick(2));
                schema["minItems"] = minimum;
                schema["maxItems"] = minimum + static_cast<int>(pick(3));
            }
            return schema;
        }
        case 5: {
            json properties = json::object();
            json required = json::array();
            const int count = static_cast<int>(pick(3));
            for (int index = 0; index < count; ++index) {
                const std::string key = "field" + std::to_string(index);
                properties[key] = random_schema(rng, depth - 1);
                if (pick(2) == 0) required.push_back(key);
            }
            json schema{{"type", "object"}, {"properties", properties}};
            if (!required.empty()) schema["required"] = required;
            switch (pick(3)) {
                case 0: schema["additionalProperties"] = true; break;
                case 1: schema["additionalProperties"] = false; break;
                default: schema["additionalProperties"] = random_schema(rng, depth - 1); break;
            }
            return schema;
        }
        case 6: {
            json items = json::array();
            const int count = 1 + static_cast<int>(pick(3));
            for (int index = 0; index < count; ++index)
                items.push_back(random_schema(rng, depth - 1));
            return json{{pick(2) == 0 ? "anyOf" : "oneOf", items}};
        }
        case 7:
            return json{{"type", json::array({"string", "null"})}};
        default: {
            const int minimum = static_cast<int>(pick(3));
            return json{{"type", "string"}, {"minLength", minimum},
                        {"maxLength", minimum + static_cast<int>(pick(4))}};
        }
    }
}

static common_json random_composed_schema(std::mt19937 & rng, int shape) {
    using json = common_json;
    const json left = random_schema(rng, 1);
    const json right = random_schema(rng, 1);
    switch (shape % 32) {
        case 0: {
            json schema = json::object();
            schema["type"] = "array";
            schema["items"] = json{{(shape % 2 == 0 ? "anyOf" : "oneOf"), json::array({left, right})}};
            return schema;
        }
        case 1: {
            json array_branch = json::object();
            array_branch["type"] = "array";
            array_branch["items"] = left;
            json object_branch = json::object();
            object_branch["type"] = "object";
            object_branch["properties"] = json{{"value", right}};
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", json{{"oneOf", json::array({array_branch, object_branch})}}}};
            schema["required"] = json::array({"payload"});
            return schema;
        }
        case 2: {
            json schema = json::object();
            schema["type"] = "object";
            schema["additionalProperties"] = json{{"anyOf", json::array({left, right})}};
            return schema;
        }
        case 3: {
            json integer_a{{"type", "integer"}, {"minimum", -5}, {"maximum", 8}};
            json integer_b{{"type", "integer"}, {"minimum", 0}, {"maximum", 5}};
            json schema = json::object();
            schema["allOf"] = json::array({integer_a, integer_b});
            return schema;
        }
        case 4: {
            json schema = json::object();
            schema["type"] = "array";
            schema["prefixItems"] = json::array({left, json{{"anyOf", json::array({left, right})}}});
            return schema;
        }
        case 5: {
            json schema = json::object();
            schema["type"] = json::array({"string", "integer"});
            schema["oneOf"] = json::array({left, right});
            return schema;
        }
        case 6: {
            json empty_object{{"type", "object"}, {"properties", json::object()},
                              {"additionalProperties", false}};
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", json{{"type", "array"}, {"items", empty_object}}}};
            return schema;
        }
        case 7: {
            json schema = json::object();
            schema["type"] = "string";
            schema["format"] = "uuid";
            schema["pattern"] = "^[a-z]{1,3}$";
            schema["minLength"] = 1;
            schema["maxLength"] = 3;
            return schema;
        }
        case 8: {
            json left_object = json::object();
            left_object["type"] = "object";
            left_object["properties"] = json{{"left", left}};
            json right_object = json::object();
            right_object["type"] = "object";
            right_object["properties"] = json{{"right", right}};
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", json{{"allOf", json::array({left_object, right_object})}}}};
            return schema;
        }
        case 9: {
            json item_all_of = json::object();
            item_all_of["allOf"] = json::array({
                json{{"type", "integer"}, {"minimum", 0}, {"maximum", 9}},
                json{{"type", "integer"}, {"minimum", 2}, {"maximum", 7}}
            });
            json schema = json::object();
            schema["type"] = "array";
            schema["items"] = item_all_of;
            return schema;
        }
        case 10: {
            json object_branch = json::object();
            object_branch["type"] = "object";
            object_branch["properties"] = json::object();
            object_branch["additionalProperties"] = right;
            json array_branch = json::object();
            array_branch["type"] = "array";
            array_branch["items"] = json{{"oneOf", json::array({left, right})}};
            json schema = json::object();
            schema["oneOf"] = json::array({object_branch, array_branch});
            return schema;
        }
        case 11: {
            json item = json::object();
            item["type"] = "object";
            item["properties"] = json::object();
            item["additionalProperties"] = json{{"anyOf", json::array({left, right})}};
            json payload = json::object();
            payload["type"] = "array";
            payload["items"] = item;
            payload["minItems"] = 1;
            payload["maxItems"] = 3;
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", payload}};
            return schema;
        }
        case 12: {
            json tuple_object = json::object();
            tuple_object["type"] = "object";
            tuple_object["properties"] = json{{"value", left}};
            json schema = json::object();
            schema["type"] = "array";
            schema["prefixItems"] = json::array({tuple_object, right});
            schema["items"] = json{{"type", "integer"}};
            return schema;
        }
        case 13: {
            json payload = json::object();
            payload["type"] = json::array({"string", "integer"});
            payload["oneOf"] = json::array({left, right});
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", payload}};
            schema["additionalProperties"] = json{{"type", "array"}, {"items", right}};
            return schema;
        }
        case 14: {
            json child = json::object();
            child["type"] = "string";
            child["format"] = "uuid";
            child["pattern"] = "^[a-z]{1,3}$";
            child["minLength"] = 1;
            child["maxLength"] = 3;
            json schema = json::object();
            schema["type"] = "object";
            schema["properties"] = json{{"payload", child}};
            return schema;
        }
        case 15: {
            json item = json::object();
            item["type"] = "array";
            item["items"] = json{{"anyOf", json::array({left, right})}};
            json additional = json::object();
            additional["type"] = "object";
            additional["properties"] = json{{"node", item}};
            additional["required"] = json::array({"node"});
            json schema = json::object();
            schema["type"] = "object";
            schema["additionalProperties"] = additional;
            return schema;
        }
        case 16: {
            json array{{"type", "array"}, {"items", json{{"allOf", json::array({left, right})}}}};
            return json{{"type", "object"}, {"properties", json{{"values", array}}},
                        {"required", json::array({"values"})}};
        }
        case 17: {
            json branch_a{{"type", "object"}, {"properties", json{{"left", left}}}};
            json branch_b{{"type", "object"}, {"additionalProperties", right}};
            return json{{"type", "array"},
                        {"items", json{{"anyOf", json::array({branch_a, branch_b})}}}};
        }
        case 18: {
            json item{{"type", "array"}, {"items", json{{"oneOf", json::array({left, right})}}},
                      {"minItems", 1}, {"maxItems", 2}};
            return json{{"type", "array"}, {"items", item}, {"maxItems", 3}};
        }
        case 19: {
            json first{{"type", "object"}, {"properties", json{{"value", left}}},
                       {"additionalProperties", false}};
            json second{{"type", "object"}, {"properties", json{{"value", right}}}};
            return json{{"allOf", json::array({first, second})}};
        }
        case 20: {
            json tuple{{"type", "array"},
                       {"prefixItems", json::array({left, json{{"anyOf", json::array({left, right})}}})},
                       {"items", json{{"oneOf", json::array({left, right})}}}};
            return json{{"type", "object"}, {"properties", json{{"tuple", tuple}}}};
        }
        case 21: {
            json nested{{"type", "object"}, {"properties", json{{"value", right}}},
                        {"required", json::array({"value"})}};
            json branch{{"type", "array"}, {"items", nested}};
            return json{{"oneOf", json::array({branch, json{{"type", "null"}}})}};
        }
        case 22: {
            json schema{{"type", json::array({"object", "array"})},
                        {"properties", json{{"payload", left}}},
                        {"items", json{{"allOf", json::array({left, right})}}}};
            schema["anyOf"] = json::array({json{{"type", "string"}}, json{{"type", "null"}}});
            return schema;
        }
        case 23: {
            json nested{{"type", "object"},
                        {"additionalProperties", json{{"type", "array"},
                                                   {"items", json{{"anyOf", json::array({left, right})}}}}}};
            return json{{"type", "object"}, {"properties", json{{"records", nested}}},
                        {"required", json::array({"records"})}};
        }
        case 24: {
            json item_object{{"type", "object"},
                             {"properties", json{{"value", json{{"allOf", json::array({left, right})}}}}},
                             {"required", json::array({"value"})}};
            json item_array{{"type", "array"}, {"items", left}, {"maxItems", 2}};
            return json{{"type", "array"},
                        {"items", json{{"oneOf", json::array({item_object, item_array})}}}};
        }
        case 25: {
            json tuple{{"type", "array"},
                       {"prefixItems", json::array({
                           json{{"type", "object"}, {"properties", json{{"nested", json{
                               {"type", "array"}, {"items", json{{"anyOf", json::array({left, right})}}}}}}}},
                           json{{"const", "stop"}}})}};
            return json{{"type", "object"}, {"properties", json{{"payload", tuple}}}};
        }
        case 26: {
            json records{{"type", "array"},
                         {"items", json{{"type", "object"},
                                        {"properties", json{{"value", left}}},
                                        {"required", json::array({"value"})}}}};
            return json{{"type", "object"}, {"additionalProperties", records}};
        }
        case 27: {
            json first{{"type", "array"}, {"items", left}};
            json second{{"type", "array"}, {"items", right}};
            return json{{"allOf", json::array({first, second})}};
        }
        case 28: {
            json object_branch{{"type", "object"},
                               {"properties", json{{"payload", json{{"type", "array"},
                                   {"prefixItems", json::array({left, right})}}}}}};
            json array_branch{{"type", "array"},
                              {"items", json{{"type", "object"},
                                             {"additionalProperties", right}}}};
            return json{{"anyOf", json::array({object_branch, array_branch})}};
        }
        case 29: {
            json child{{"type", json::array({"object", "array"})},
                       {"properties", json{{"value", left}}},
                       {"items", json{{"oneOf", json::array({left, right})}}}};
            return json{{"type", "object"}, {"properties", json{{"payload", child}}}};
        }
        case 30: {
            json nested{{"type", "array"},
                        {"items", json{{"allOf", json::array({
                            json{{"enum", json::array({"red", "blue"})}},
                            json{{"type", "string"}, {"format", "uuid"}}})}}}};
            return json{{"type", "array"}, {"items", nested}, {"minItems", 1}};
        }
        default: {
            json property{{"type", "object"},
                          {"properties", json{{"value", left}, {"value2", right}}},
                          {"additionalProperties", json{{"type", "array"},
                                                         {"items", json{{"anyOf", json::array({left, right})}}}}}};
            return json{{"type", "object"}, {"properties", json{{"payload", property}}},
                        {"required", json::array({"payload"})}};
        }
    }
}

int main() {
    using json = common_json;
    std::set<std::string> emitted;
    for (const std::string type : {"integer", "boolean", "null", "number", "string"}) {
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), "schema", json{{"type", type}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream lines(grammar);
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
                line.rfind("decimal-part ::= ", 0) == 0 ||
                line.rfind("integral-part ::= ", 0) == 0 ||
                line.rfind("integer ::= ", 0) == 0 || line.rfind("number ::= ", 0) == 0 ||
                line.rfind("boolean ::= ", 0) == 0 || line.rfind("null ::= ", 0) == 0)
                if (emitted.insert(line).second) std::cout << line << '\n';
        }
    }
    auto enum_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-5",
                        json{{"enum", json::array({"red", "blue"})}});
    });
    const auto enum_grammar = build_grammar([&](const common_grammar_builder & builder) {
        enum_parser.build_grammar(builder);
    });
    std::istringstream enum_lines(enum_grammar);
    for (std::string line; std::getline(enum_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-5 ::= ", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto mixed_enum_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-6",
                        json{{"enum", json::array({1, false, nullptr, json{{"x", 1}},
                                                    json::array({2})})}});
    });
    const auto mixed_enum_grammar = build_grammar([&](const common_grammar_builder & builder) {
        mixed_enum_parser.build_grammar(builder);
    });
    std::istringstream mixed_enum_lines(mixed_enum_grammar);
    for (std::string line; std::getline(mixed_enum_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-6 ::= ", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto union_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-7",
                        json{{"anyOf", json::array({json{{"type", "string"}},
                                                    json{{"type", "integer"}}})}});
    });
    const auto union_grammar = build_grammar([&](const common_grammar_builder & builder) {
        union_parser.build_grammar(builder);
    });
    std::istringstream union_lines(union_grammar);
    for (std::string line; std::getline(union_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-7 ::= ", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto one_of_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-8",
                        json{{"oneOf", json::array({json{{"type", "number"}},
                                                    json{{"type", "null"}}})}});
    });
    const auto one_of_grammar = build_grammar([&](const common_grammar_builder & builder) {
        one_of_parser.build_grammar(builder);
    });
    std::istringstream one_of_lines(one_of_grammar);
    for (std::string line; std::getline(one_of_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-8 ::= ", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-9",
                        json{{"type", "object"},
                             {"properties", json{{"x", json{{"type", "integer"}}}}},
                             {"required", json::array({"x"})}});
    });
    const auto object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        object_parser.build_grammar(builder);
    });
    std::istringstream object_lines(object_grammar);
    for (std::string line; std::getline(object_lines, line);) {
        if ((line.rfind("harmony-xml-parameter-value-9", 0) == 0 ||
             line.rfind("space ::= ", 0) == 0) && emitted.insert(line).second)
            std::cout << line << '\n';
    }
    auto optional_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-10",
                        json{{"type", "object"},
                             {"properties", json{{"x", json{{"type", "integer"}}}}}});
    });
    const auto optional_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        optional_object_parser.build_grammar(builder);
    });
    std::istringstream optional_object_lines(optional_object_grammar);
    for (std::string line; std::getline(optional_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-10", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto mixed_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-11",
                        json{{"type", "object"},
                             {"properties", json{{"x", json{{"type", "integer"}}},
                                             {"y", json{{"type", "boolean"}}}}},
                             {"required", json::array({"x"})}});
    });
    const auto mixed_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        mixed_object_parser.build_grammar(builder);
    });
    std::istringstream mixed_object_lines(mixed_object_grammar);
    for (std::string line; std::getline(mixed_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-11", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto two_optional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-12",
                        json{{"type", "object"},
                             {"properties", json{{"x", json{{"type", "integer"}}},
                                             {"y", json{{"type", "boolean"}}}}}});
    });
    const auto two_optional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        two_optional_parser.build_grammar(builder);
    });
    std::istringstream two_optional_lines(two_optional_grammar);
    for (std::string line; std::getline(two_optional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-12", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-24",
                        json{{"type", "object"},
                             {"properties", json{{"child", json{{"type", "object"},
                                 {"properties", json{{"flag", json{{"type", "integer"}}},
                                                 {"meta", json{{"type", "object"},
                                                     {"properties", json{{"enabled", json{{"type", "boolean"}}}}},
                                                     {"required", json::array({"enabled"})}}}}},
                                 {"required", json::array({"flag"})}}},
                                             {"count", json{{"type", "integer"}}}}},
                             {"required", json::array({"child"})}});
    });
    const auto nested_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_object_parser.build_grammar(builder);
    });
    std::istringstream nested_object_lines(nested_object_grammar);
    for (std::string line; std::getline(nested_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-24", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto patterned_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-27",
                        json{{"type", "array"},
                             {"items", json{{"type", "string"}, {"pattern", "^[A-Z]{2}$"}}},
                             {"minItems", 1}, {"maxItems", 2}});
    });
    const auto patterned_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        patterned_array_parser.build_grammar(builder);
    });
    std::istringstream patterned_array_lines(patterned_array_grammar);
    for (std::string line; std::getline(patterned_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-27", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    for (const auto & entry : {std::pair<std::string, json>{"bounded-string-array",
                         json{{"type", "array"},
                              {"items", json{{"type", "string"}, {"minLength", 2}, {"maxLength", 4}}}}},
                         {"date-string-array", json{{"type", "array"},
                              {"items", json{{"type", "string"}, {"format", "date"}}}}},
                         {"uuid-string-array", json{{"type", "array"},
                              {"items", json{{"type", "string"}, {"format", "uuid"}}}}}}) {
        const std::string name = entry.first == "bounded-string-array" ? "harmony-xml-parameter-value-28" :
                                 entry.first == "date-string-array" ? "harmony-xml-parameter-value-29" :
                                 "harmony-xml-parameter-value-30";
        auto item_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, entry.second);
        });
        const auto item_grammar = build_grammar([&](const common_grammar_builder & builder) {
            item_parser.build_grammar(builder);
        });
        std::istringstream item_lines(item_grammar);
        for (std::string line; std::getline(item_lines, line);) {
            if (line.rfind(name, 0) == 0 ||
                (name == "harmony-xml-parameter-value-29" &&
                 (line.rfind("date ::= ", 0) == 0 || line.rfind("date-string ::= ", 0) == 0)) ||
                (name == "harmony-xml-parameter-value-30" && line.rfind("uuid ::= ", 0) == 0))
                if (emitted.insert(line).second) std::cout << line << '\n';
        }
    }
    auto additional_integer_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-34",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"required", json::array({"name"})},
                             {"additionalProperties", json{{"type", "integer"}}}});
    });
    const auto additional_integer_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_integer_parser.build_grammar(builder);
    });
    std::istringstream additional_integer_lines(additional_integer_grammar);
    for (std::string line; std::getline(additional_integer_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-34", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-34-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-35",
                        json{{"type", "array"}, {"minItems", 1}, {"maxItems", 2},
                             {"items", json{{"type", "object"},
                                            {"properties", json{{"label", json{{"type", "string"}}}}},
                                            {"required", json::array({"label"})},
                                            {"additionalProperties", json{{"type", "integer"}}}}}});
    });
    const auto additional_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_array_parser.build_grammar(builder);
    });
    std::istringstream additional_array_lines(additional_array_grammar);
    for (std::string line; std::getline(additional_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-35", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_enum_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-36",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"enum", json::array({"red", "blue"})}}}});
    });
    const auto additional_enum_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_enum_parser.build_grammar(builder);
    });
    std::istringstream additional_enum_lines(additional_enum_grammar);
    for (std::string line; std::getline(additional_enum_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-36", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_union_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-37",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"anyOf", json::array({
                                 json{{"type", "string"}}, json{{"type", "integer"}}})}}}});
    });
    const auto additional_union_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_union_parser.build_grammar(builder);
    });
    std::istringstream additional_union_lines(additional_union_grammar);
    for (std::string line; std::getline(additional_union_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-37", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-38",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "object"},
                                {"properties", json{{"count", json{{"type", "integer"}}}}},
                                {"required", json::array({"count"})}}}});
    });
    const auto additional_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_object_parser.build_grammar(builder);
    });
    std::istringstream additional_object_lines(additional_object_grammar);
    for (std::string line; std::getline(additional_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-38", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto empty_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-39",
                        json{{"type", "object"}, {"additionalProperties", true}});
    });
    const auto empty_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        empty_additional_parser.build_grammar(builder);
    });
    std::istringstream empty_additional_lines(empty_additional_grammar);
    for (std::string line; std::getline(empty_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-39", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("object ::= ", 0) == 0 || line.rfind("value ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto empty_integer_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-40",
                        json{{"type", "object"},
                             {"additionalProperties", json{{"type", "integer"}}}});
    });
    const auto empty_integer_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        empty_integer_additional_parser.build_grammar(builder);
    });
    std::istringstream empty_integer_additional_lines(empty_integer_additional_grammar);
    for (std::string line; std::getline(empty_integer_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-40", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-40-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto patterned_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-41",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "string"},
                                                             {"pattern", "^x{2,3}$"}}}});
    });
    const auto patterned_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        patterned_additional_parser.build_grammar(builder);
    });
    std::istringstream patterned_additional_lines(patterned_additional_grammar);
    for (std::string line; std::getline(patterned_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-41", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-41-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto dated_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-42",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "string"},
                                                             {"format", "date"}}}});
    });
    const auto dated_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        dated_additional_parser.build_grammar(builder);
    });
    std::istringstream dated_additional_lines(dated_additional_grammar);
    for (std::string line; std::getline(dated_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-42", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-42-additional", 0) == 0 ||
            line.rfind("date ::= ", 0) == 0 || line.rfind("date-string ::= ", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    for (const auto & entry : {std::pair<std::string, std::string>{"time", "43"},
                               {"date-time", "44"}, {"uuid", "45"}}) {
        const std::string name = "harmony-xml-parameter-value-" + entry.second;
        auto formatted_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name,
                            json{{"type", "object"},
                                 {"properties", json{{"name", json{{"type", "string"}}}}},
                                 {"additionalProperties", json{{"type", "string"},
                                                                 {"format", entry.first}}}});
        });
        const auto formatted_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
            formatted_additional_parser.build_grammar(builder);
        });
        std::istringstream formatted_additional_lines(formatted_additional_grammar);
        for (std::string line; std::getline(formatted_additional_lines, line);) {
            if (line.rfind(name, 0) == 0 || line.rfind("date ::= ", 0) == 0 ||
                line.rfind("time ::= ", 0) == 0 || line.rfind("date-time ::= ", 0) == 0 ||
                line.rfind("date-string ::= ", 0) == 0 || line.rfind("time-string ::= ", 0) == 0 ||
                line.rfind("date-time-string ::= ", 0) == 0 || line.rfind("uuid ::= ", 0) == 0 ||
                line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
                if (emitted.insert(line).second) std::cout << line << '\n';
        }
    }
    auto array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-46",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"minItems", 1}, {"maxItems", 2},
                                 {"items", json{{"type", "integer"}}}}}});
    });
    const auto array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        array_additional_parser.build_grammar(builder);
    });
    std::istringstream array_additional_lines(array_additional_grammar);
    for (std::string line; std::getline(array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-46", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-46-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto enum_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-47",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"enum", json::array({"red", "blue"})}}}}}});
    });
    const auto enum_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        enum_array_additional_parser.build_grammar(builder);
    });
    std::istringstream enum_array_additional_lines(enum_array_additional_grammar);
    for (std::string line; std::getline(enum_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-47", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-47-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto const_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-48",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"const", "ready"}}}}}});
    });
    const auto const_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        const_array_additional_parser.build_grammar(builder);
    });
    std::istringstream const_array_additional_lines(const_array_additional_grammar);
    for (std::string line; std::getline(const_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-48", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-48-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto union_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-49",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"anyOf", json::array({
                                     json{{"type", "string"}}, json{{"type", "integer"}}})}}}}}});
    });
    const auto union_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        union_array_additional_parser.build_grammar(builder);
    });
    std::istringstream union_array_additional_lines(union_array_additional_grammar);
    for (std::string line; std::getline(union_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-49", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-49-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto patterned_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-50",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"type", "string"}, {"pattern", "^[A-Z]{2}$"}}}}}});
    });
    const auto patterned_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        patterned_array_additional_parser.build_grammar(builder);
    });
    std::istringstream patterned_array_additional_lines(patterned_array_additional_grammar);
    for (std::string line; std::getline(patterned_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-50", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-50-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto object_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-51",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"type", "object"},
                                     {"properties", json{{"count", json{{"type", "integer"}}}}},
                                     {"required", json::array({"count"})}}}}}});
    });
    const auto object_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        object_array_additional_parser.build_grammar(builder);
    });
    std::istringstream object_array_additional_lines(object_array_additional_grammar);
    for (std::string line; std::getline(object_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-51", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-51-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto formatted_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-52",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"type", "string"}, {"format", "date"}}}}}});
    });
    const auto formatted_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        formatted_array_additional_parser.build_grammar(builder);
    });
    std::istringstream formatted_array_additional_lines(formatted_array_additional_grammar);
    for (std::string line; std::getline(formatted_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-52", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-52-additional", 0) == 0 ||
            line.rfind("date ::= ", 0) == 0 || line.rfind("date-string ::= ", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto generic_array_additional_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-53",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"}}}});
    });
    const auto generic_array_additional_grammar = build_grammar([&](const common_grammar_builder & builder) {
        generic_array_additional_parser.build_grammar(builder);
    });
    std::istringstream generic_array_additional_lines(generic_array_additional_grammar);
    for (std::string line; std::getline(generic_array_additional_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-53", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-53-additional", 0) == 0 ||
            line.rfind("object ::= ", 0) == 0 || line.rfind("array ::= ", 0) == 0 ||
            line.rfind("value ::= ", 0) == 0 || line.rfind("char ::= ", 0) == 0 ||
            line.rfind("string ::= ", 0) == 0 || line.rfind("boolean ::= ", 0) == 0 ||
            line.rfind("null ::= ", 0) == 0 || line.rfind("number ::= ", 0) == 0 ||
            line.rfind("decimal-part ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_integer_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-54",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"counts", json{{"type", "array"},
                                     {"minItems", 1}, {"maxItems", 2},
                                     {"items", json{{"type", "integer"}}}}}}}}}}}});
    });
    const auto nested_integer_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_integer_array_parser.build_grammar(builder);
    });
    std::istringstream nested_integer_array_lines(nested_integer_array_grammar);
    for (std::string line; std::getline(nested_integer_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-54", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_enum_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-55",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"colors", json{{"type", "array"},
                                     {"items", json{{"enum", json::array({"red", "blue"})}}}}}}}}}}}});
    });
    const auto nested_enum_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_enum_array_parser.build_grammar(builder);
    });
    std::istringstream nested_enum_array_lines(nested_enum_array_grammar);
    for (std::string line; std::getline(nested_enum_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-55", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_const_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-56",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"states", json{{"type", "array"},
                                     {"items", json{{"const", "ready"}}}}}}}}}}}});
    });
    const auto nested_const_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_const_array_parser.build_grammar(builder);
    });
    std::istringstream nested_const_array_lines(nested_const_array_grammar);
    for (std::string line; std::getline(nested_const_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-56", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_type_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-57",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"values", json{{"type", "array"},
                                     {"items", json{{"type", json::array({"string", "integer"})}}}}}}}}}}}});
    });
    const auto nested_type_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_type_array_parser.build_grammar(builder);
    });
    std::istringstream nested_type_array_lines(nested_type_array_grammar);
    for (std::string line; std::getline(nested_type_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-57", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto direct_type_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-58",
                        json{{"type", "array"},
                             {"items", json{{"type", json::array({"string", "integer"})}}}});
    });
    const auto direct_type_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        direct_type_array_parser.build_grammar(builder);
    });
    std::istringstream direct_type_array_lines(direct_type_array_grammar);
    for (std::string line; std::getline(direct_type_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-58", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_type_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-59",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"type", "array"},
                                 {"items", json{{"type", json::array({"string", "integer"})}}}}}});
    });
    const auto additional_type_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_type_array_parser.build_grammar(builder);
    });
    std::istringstream additional_type_array_lines(additional_type_array_grammar);
    for (std::string line; std::getline(additional_type_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-59", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-59-additional", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_object_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-60",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"nodes", json{{"type", "array"},
                                     {"items", json{{"type", "object"},
                                         {"properties", json{{"count", json{{"type", "integer"}}}}},
                                         {"required", json::array({"count"})}}}}}}}}}}}});
    });
    const auto nested_object_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_object_array_parser.build_grammar(builder);
    });
    std::istringstream nested_object_array_lines(nested_object_array_grammar);
    for (std::string line; std::getline(nested_object_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-60", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-61",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"matrix", json{{"type", "array"},
                                     {"items", json{{"type", "array"}, {"minItems", 1},
                                         {"maxItems", 2}, {"items", json{{"type", "integer"}}}}}}}}}}}}}});
    });
    const auto nested_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_array_parser.build_grammar(builder);
    });
    std::istringstream nested_array_lines(nested_array_grammar);
    for (std::string line; std::getline(nested_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-61", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("integral-part ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_pattern_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-62",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{{"codes", json{{"type", "array"},
                                     {"items", json{{"type", "string"},
                                         {"pattern", "^[A-Z]{2}$"}}}}}}}}}}}});
    });
    const auto nested_pattern_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_pattern_array_parser.build_grammar(builder);
    });
    std::istringstream nested_pattern_array_lines(nested_pattern_array_grammar);
    for (std::string line; std::getline(nested_pattern_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-62", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-62-details-codes-item-", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_format_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-63",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{
                                     {"dates", json{{"type", "array"},
                                         {"items", json{{"type", "string"}, {"format", "date"}}}}},
                                     {"uuids", json{{"type", "array"},
                                         {"items", json{{"type", "string"}, {"format", "uuid"}}}}},
                                     {"tags", json{{"type", "array"},
                                         {"items", json{{"type", "string"},
                                             {"minLength", 2}, {"maxLength", 4}}}}}}}}}}}});
    });
    const auto nested_format_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_format_array_parser.build_grammar(builder);
    });
    std::istringstream nested_format_array_lines(nested_format_array_grammar);
    for (std::string line; std::getline(nested_format_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-63", 0) == 0 ||
            line.rfind("uuid ::= ", 0) == 0 || line.rfind("date ::= ", 0) == 0 ||
            line.rfind("date-string ::= ", 0) == 0 || line.rfind("char ::= ", 0) == 0 ||
            line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto nested_string_schema_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-64",
                        json{{"type", "object"},
                             {"properties", json{{"details", json{{"type", "object"},
                                 {"properties", json{
                                     {"code", json{{"type", "string"}, {"pattern", "^[A-Z]{2}$"}}},
                                     {"date", json{{"type", "string"}, {"format", "date"}}},
                                     {"tag", json{{"type", "string"},
                                         {"minLength", 2}, {"maxLength", 4}}}}}}}}}});
    });
    const auto nested_string_schema_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_string_schema_parser.build_grammar(builder);
    });
    std::istringstream nested_string_schema_lines(nested_string_schema_grammar);
    for (std::string line; std::getline(nested_string_schema_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-64", 0) == 0 ||
            line.rfind("date ::= ", 0) == 0 || line.rfind("date-string ::= ", 0) == 0 ||
            line.rfind("char ::= ", 0) == 0 || line.rfind("string ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto union_object_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-65",
                        json{{"type", "array"},
                             {"items", json{{"anyOf", json::array({
                                 json{{"type", "object"},
                                      {"properties", json{{"x", json{{"type", "integer"}}}}},
                                      {"required", json::array({"x"})}},
                                 json{{"type", "integer"}}})}}}});
    });
    const auto union_object_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        union_object_array_parser.build_grammar(builder);
    });
    std::istringstream union_object_array_lines(union_object_array_grammar);
    for (std::string line; std::getline(union_object_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-65", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("space ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto public_union_object_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-66",
                        json{{"type", "array"},
                             {"items", json{{"anyOf", json::array({
                                 json{{"type", "object"},
                                      {"properties", json{{"x", json{{"type", "integer"}}}}},
                                      {"required", json::array({"x"})}},
                                 json{{"type", "integer"}}})}}}});
    });
    const auto public_union_object_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        public_union_object_array_parser.build_grammar(builder);
    });
    std::istringstream public_union_object_array_lines(public_union_object_array_grammar);
    for (std::string line; std::getline(public_union_object_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-66", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("space ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto public_union_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-67",
                        json{{"anyOf", json::array({
                            json{{"type", "object"},
                                 {"properties", json{{"x", json{{"type", "integer"}}}}},
                                 {"required", json::array({"x"})}},
                            json{{"type", "integer"}}})}});
    });
    const auto public_union_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        public_union_object_parser.build_grammar(builder);
    });
    std::istringstream public_union_object_lines(public_union_object_grammar);
    for (std::string line; std::getline(public_union_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-67", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("space ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto object_property_union_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-68",
                        json{{"type", "object"},
                             {"properties", json{{"choice", json{
                                 {"anyOf", json::array({
                                     json{{"type", "object"},
                                          {"properties", json{{"x", json{{"type", "integer"}}}}},
                                          {"required", json::array({"x"})}},
                                     json{{"type", "integer"}}})}}}}},
                             {"required", json::array({"choice"})}});
    });
    const auto object_property_union_grammar = build_grammar([&](const common_grammar_builder & builder) {
        object_property_union_parser.build_grammar(builder);
    });
    std::istringstream object_property_union_lines(object_property_union_grammar);
    for (std::string line; std::getline(object_property_union_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-68", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("space ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto additional_object_union_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-69",
                        json{{"type", "object"},
                             {"properties", json{{"name", json{{"type", "string"}}}}},
                             {"additionalProperties", json{{"anyOf", json::array({
                                 json{{"type", "object"},
                                      {"properties", json{{"x", json{{"type", "integer"}}}}},
                                      {"required", json::array({"x"})}},
                                 json{{"type", "integer"}}})}}}});
    });
    const auto additional_object_union_grammar = build_grammar([&](const common_grammar_builder & builder) {
        additional_object_union_parser.build_grammar(builder);
    });
    std::istringstream additional_object_union_lines(additional_object_union_grammar);
    for (std::string line; std::getline(additional_object_union_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-69", 0) == 0 ||
            line.rfind("integer ::= ", 0) == 0 || line.rfind("space ::= ", 0) == 0)
            if (emitted.insert(line).second) std::cout << line << '\n';
    }
    auto const_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-33",
                        json{{"type", "array"}, {"items", json{{"const", "ready"}}}});
    });
    const auto const_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        const_array_parser.build_grammar(builder);
    });
    std::istringstream const_array_lines(const_array_grammar);
    for (std::string line; std::getline(const_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-33", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto enum_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-31",
                        json{{"type", "array"},
                             {"items", json{{"enum", json::array({"red", "blue"})}}}});
    });
    const auto enum_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        enum_array_parser.build_grammar(builder);
    });
    std::istringstream enum_array_lines(enum_array_grammar);
    for (std::string line; std::getline(enum_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-31", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto union_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-32",
                        json{{"type", "array"},
                             {"items", json{{"anyOf", json::array({json{{"type", "string"}},
                                                                     json{{"type", "integer"}}})}}}});
    });
    const auto union_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        union_array_parser.build_grammar(builder);
    });
    std::istringstream union_array_lines(union_array_grammar);
    for (std::string line; std::getline(union_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-32", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto empty_object_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-26",
                        json{{"type", "object"}});
    });
    const auto empty_object_grammar = build_grammar([&](const common_grammar_builder & builder) {
        empty_object_parser.build_grammar(builder);
    });
    std::istringstream empty_object_lines(empty_object_grammar);
    for (std::string line; std::getline(empty_object_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-26", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto object_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-25",
                        json{
                            {"type", "array"},
                            {"items", json{
                                {"type", "object"},
                                {"properties", json{
                                    {"flag", json{{"type", "boolean"}}},
                                    {"count", json{{"type", "integer"}}}
                                }},
                                {"required", json::array({"flag"})}
                            }},
                            {"minItems", 1}, {"maxItems", 3}
                        });
    });
    const auto object_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        object_array_parser.build_grammar(builder);
    });
    std::istringstream object_array_lines(object_array_grammar);
    for (std::string line; std::getline(object_array_lines, line);) {
        if ((line.rfind("harmony-xml-parameter-value-25", 0) == 0 ||
             line.rfind("space ::= ", 0) == 0) && emitted.insert(line).second)
            std::cout << line << '\n';
    }
    auto array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-13",
                        json{{"type", "array"}, {"items", json{{"type", "integer"}}}});
    });
    const auto array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        array_parser.build_grammar(builder);
    });
    std::istringstream array_lines(array_grammar);
    for (std::string line; std::getline(array_lines, line);) {
        if ((line.rfind("harmony-xml-parameter-value-13", 0) == 0 ||
             line.rfind("space ::= ", 0) == 0) && emitted.insert(line).second)
            std::cout << line << '\n';
    }
    auto bounded_string_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-18",
                        json{{"type", "string"}, {"minLength", 2}, {"maxLength", 4}});
    });
    const auto bounded_string_grammar = build_grammar([&](const common_grammar_builder & builder) {
        bounded_string_parser.build_grammar(builder);
    });
    std::istringstream bounded_string_lines(bounded_string_grammar);
    for (std::string line; std::getline(bounded_string_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-18", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto bounded_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-14",
                        json{{"type", "array"}, {"items", json{{"type", "integer"}}},
                             {"minItems", 1}, {"maxItems", 2}});
    });
    const auto bounded_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        bounded_array_parser.build_grammar(builder);
    });
    std::istringstream bounded_array_lines(bounded_array_grammar);
    for (std::string line; std::getline(bounded_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-14", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto exact_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-15",
                        json{{"type", "array"}, {"items", json{{"type", "integer"}}},
                             {"minItems", 2}, {"maxItems", 2}});
    });
    const auto exact_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        exact_array_parser.build_grammar(builder);
    });
    std::istringstream exact_array_lines(exact_array_grammar);
    for (std::string line; std::getline(exact_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-15", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto optional_item_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-16",
                        json{{"type", "array"}, {"items", json{{"type", "integer"}}},
                             {"minItems", 0}, {"maxItems", 1}});
    });
    const auto optional_item_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        optional_item_array_parser.build_grammar(builder);
    });
    std::istringstream optional_item_array_lines(optional_item_array_grammar);
    for (std::string line; std::getline(optional_item_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-16", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto empty_array_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-17",
                        json{{"type", "array"}, {"items", json{{"type", "integer"}}},
                             {"maxItems", 0}});
    });
    const auto empty_array_grammar = build_grammar([&](const common_grammar_builder & builder) {
        empty_array_parser.build_grammar(builder);
    });
    std::istringstream empty_array_lines(empty_array_grammar);
    for (std::string line; std::getline(empty_array_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-17", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto date_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-19",
                        json{{"type", "string"}, {"format", "date"}});
    });
    const auto date_grammar = build_grammar([&](const common_grammar_builder & builder) {
        date_parser.build_grammar(builder);
    });
    std::istringstream date_lines(date_grammar);
    for (std::string line; std::getline(date_lines, line);) {
        if (line.rfind("date ::= ", 0) == 0 || line.rfind("date-string ::= ", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-19 ::= ", 0) == 0) {
            if (emitted.insert(line).second) std::cout << line << '\n';
        }
    }
    for (const auto & entry : {std::pair<std::string, json>{"time", json{{"type", "string"}, {"format", "time"}}},
                               {"date-time", json{{"type", "string"}, {"format", "date-time"}}}}) {
        const std::string name = entry.first == "time" ? "harmony-xml-parameter-value-20"
                                                        : "harmony-xml-parameter-value-21";
        auto format_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, entry.second);
        });
        const auto format_grammar = build_grammar([&](const common_grammar_builder & builder) {
            format_parser.build_grammar(builder);
        });
        std::istringstream format_lines(format_grammar);
        for (std::string line; std::getline(format_lines, line);) {
            if (line.rfind("date ::= ", 0) == 0 || line.rfind("time ::= ", 0) == 0 ||
                line.rfind("date-time ::= ", 0) == 0 ||
                line.rfind("date-string ::= ", 0) == 0 ||
                line.rfind("time-string ::= ", 0) == 0 ||
                line.rfind("date-time-string ::= ", 0) == 0 ||
                line.rfind(name + " ::= ", 0) == 0) {
                if (emitted.insert(line).second) std::cout << line << '\n';
            }
        }
    }
    auto pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-4",
                        json{{"type", "string"}, {"pattern", "^[A-Z][0-9]$"}});
    });
    const auto pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        pattern_parser.build_grammar(builder);
    });
    std::istringstream pattern_lines(pattern_grammar);
    for (std::string line; std::getline(pattern_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-4", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto repeated_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-0",
                        json{{"type", "string"}, {"pattern", "^[A-Z]{2}[0-9]{3}$"}});
    });
    const auto repeated_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        repeated_pattern_parser.build_grammar(builder);
    });
    std::istringstream repeated_pattern_lines(repeated_pattern_grammar);
    for (std::string line; std::getline(repeated_pattern_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-0", 0) == 0 &&
            emitted.insert(line).second) std::cout << line << '\n';
    }
    auto star_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-star",
                        json{{"type", "string"}, {"pattern", "^[A-Z]*$"}});
    });
    const auto star_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        star_pattern_parser.build_grammar(builder);
    });
    std::istringstream star_pattern_lines(star_pattern_grammar);
    for (std::string line; std::getline(star_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-star ::= ", 0) == 0)
            std::cout << "star\t" << line << '\n';
    }
    auto literal_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-literal",
                        json{{"type", "string"}, {"pattern", "^alpha-42$"}});
    });
    const auto literal_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        literal_pattern_parser.build_grammar(builder);
    });
    std::istringstream literal_pattern_lines(literal_pattern_grammar);
    for (std::string line; std::getline(literal_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-literal ::= ", 0) == 0)
            std::cout << "literal\t" << line << '\n';
    }
    auto escaped_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-escaped",
                        json{{"type", "string"}, {"pattern", "^id\\.json$"}});
    });
    const auto escaped_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        escaped_pattern_parser.build_grammar(builder);
    });
    std::istringstream escaped_pattern_lines(escaped_pattern_grammar);
    for (std::string line; std::getline(escaped_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-escaped ::= ", 0) == 0)
            std::cout << "escaped\t" << line << '\n';
    }
    for (const auto & [label, regex] : std::vector<std::pair<std::string, std::string>>{
             {"class-escaped-hyphen", "^[A\\-Z]$"},
             {"class-escaped-close", "^[\\]]$"},
             {"class-escaped-hex", "^[\\x41-\\x5A]$"}}) {
        const auto name = "harmony-xml-pattern-" + label;
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", regex}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream lines(grammar);
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0)
                std::cout << label << '\t' << line << '\n';
        }
    }
    auto dot_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-dot",
                        json{{"type", "string"}, {"pattern", "^a.b$"}});
    });
    const auto dot_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        dot_pattern_parser.build_grammar(builder);
    });
    std::istringstream dot_pattern_lines(dot_pattern_grammar);
    for (std::string line; std::getline(dot_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-dot ::= ", 0) == 0 ||
            line.rfind("dot ::= ", 0) == 0)
            std::cout << "dot\t" << line << '\n';
    }
    auto alternate_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-alternate",
                        json{{"type", "string"}, {"pattern", "^(?:ab|cd)$"}});
    });
    const auto alternate_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        alternate_pattern_parser.build_grammar(builder);
    });
    std::istringstream alternate_pattern_lines(alternate_pattern_grammar);
    for (std::string line; std::getline(alternate_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-alternate ::= ", 0) == 0)
            std::cout << "alternate\t" << line << '\n';
    }
    auto class_alternate_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-class-alternate",
                        json{{"type", "string"}, {"pattern", "^([A-Z]|[0-9])$"}});
    });
    const auto class_alternate_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        class_alternate_pattern_parser.build_grammar(builder);
    });
    std::istringstream class_alternate_pattern_lines(class_alternate_pattern_grammar);
    for (std::string line; std::getline(class_alternate_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-class-alternate ::= ", 0) == 0)
            std::cout << "class-alternate\t" << line << '\n';
    }
    auto group_dot_star_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-group-dot-star",
                        json{{"type", "string"}, {"pattern", "^(?:ab|cd).*$"}});
    });
    const auto group_dot_star_grammar = build_grammar([&](const common_grammar_builder & builder) {
        group_dot_star_parser.build_grammar(builder);
    });
    std::istringstream group_dot_star_lines(group_dot_star_grammar);
    for (std::string line; std::getline(group_dot_star_lines, line);) {
        if (line.rfind("harmony-xml-pattern-group-dot-star ::= ", 0) == 0 ||
            line.rfind("dot ::= ", 0) == 0)
            std::cout << "group-dot-star\t" << line << '\n';
    }
    auto nested_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-nested",
                        json{{"type", "string"}, {"pattern", "^(?:ab|(?:cd|ef))$"}});
    });
    const auto nested_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        nested_pattern_parser.build_grammar(builder);
    });
    std::istringstream nested_pattern_lines(nested_pattern_grammar);
    for (std::string line; std::getline(nested_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-nested ::= ", 0) == 0)
            std::cout << "nested\t" << line << '\n';
    }
    auto bounded_group_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-group-bounded",
                        json{{"type", "string"}, {"pattern", "^(?:ab|cd){2,3}$"}});
    });
    const auto bounded_group_grammar = build_grammar([&](const common_grammar_builder & builder) {
        bounded_group_parser.build_grammar(builder);
    });
    std::istringstream bounded_group_lines(bounded_group_grammar);
    for (std::string line; std::getline(bounded_group_lines, line);) {
        if (line.rfind("harmony-xml-pattern-group-bounded ::= ", 0) == 0 ||
            line.rfind("harmony-xml-pattern-group-bounded-", 0) == 0)
            std::cout << "group-bounded\t" << line << '\n';
    }
    auto uuid_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-22",
                        json{{"type", "string"}, {"format", "uuid"}});
    });
    const auto uuid_grammar = build_grammar([&](const common_grammar_builder & builder) {
        uuid_parser.build_grammar(builder);
    });
    std::istringstream uuid_lines(uuid_grammar);
    for (std::string line; std::getline(uuid_lines, line);) {
        if (line.rfind("uuid ::= ", 0) == 0 ||
            line.rfind("harmony-xml-parameter-value-22 ::= ", 0) == 0)
            std::cout << "uuid\t" << line << '\n';
    }
    auto pattern_format_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-parameter-value-23",
                        json{{"type", "string"}, {"pattern", "^[A-Z]$"}, {"format", "uuid"}});
    });
    const auto pattern_format_grammar = build_grammar([&](const common_grammar_builder & builder) {
        pattern_format_parser.build_grammar(builder);
    });
    std::istringstream pattern_format_lines(pattern_format_grammar);
    for (std::string line; std::getline(pattern_format_lines, line);) {
        if (line.rfind("harmony-xml-parameter-value-23 ::= ", 0) == 0)
            std::cout << "pattern-format\t" << line << '\n';
    }
    auto lower_open_pattern_parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "harmony-xml-pattern-lower-open",
                        json{{"type", "string"}, {"pattern", "^[0-9]{,3}$"}});
    });
    const auto lower_open_pattern_grammar = build_grammar([&](const common_grammar_builder & builder) {
        lower_open_pattern_parser.build_grammar(builder);
    });
    std::istringstream lower_open_pattern_lines(lower_open_pattern_grammar);
    for (std::string line; std::getline(lower_open_pattern_lines, line);) {
        if (line.rfind("harmony-xml-pattern-lower-open ::= ", 0) == 0 ||
            line.rfind("harmony-xml-pattern-lower-open-", 0) == 0)
            std::cout << "lower-open\t" << line << '\n';
    }
    const std::vector<uint32_t> pattern_seeds = {
        1337, 2025, 24301, 19088743, 124076833, 12648430, 2880249322, 3735928559,
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639, 610839776, 826366246
    };
    const std::vector<std::string> atoms = {
        "[A-Z]", "[0-9]", "[a-z]", "[A\\-Z]", "[\\]]", "[\\x41-\\x5A]",
        "[\\t]", "[\\r]", "[\\n]", "[\\\\]", "[\\\"]",
        "[\\x41]", "[\\u0041]", "[\\U00000041]", "[\\[]",
        "a", "x", "-", ".", "\\.", "\\+", "\\(",
        "\\t", "\\r", "\\n", "\\\\", "\\\"",
        "\\x41", "\\u0041", "\\U00000041"};
    const std::vector<std::string> quantifiers = {"", "*", "+", "?", "{2}", "{1,3}", "{2,4}"};
    size_t case_index = 0;
    for (const auto seed : pattern_seeds) {
        std::mt19937 random(seed);
        for (int iteration = 0; iteration < 48; iteration++) {
            auto choose = [&](size_t size) { return random() % size; };
            std::string pattern;
            if (choose(8) == 0) {
                auto nested_atom = [&]() {
                    auto value = atoms[choose(atoms.size())];
                    if (value != "." && (value.empty() || value.front() != '\\'))
                        value += quantifiers[choose(4)];
                    return value;
                };
                std::string group = nested_atom();
                const int nesting = 1 + choose(6);
                for (int level = 0; level < nesting; level++)
                    group = "(?:" + nested_atom() + "|" + group + ")";
                pattern = "^" + group;
                const int ending = choose(8);
                pattern += ending == 0 ? ".*$" :
                           ending == 1 ? "+$" :
                           ending == 2 ? "*$" :
                           ending == 3 ? "?$" :
                           ending == 4 ? "$" :
                           ending == 5 ? "{2}$" :
                           ending == 6 ? "{1,3}$" : "{,3}$";
            } else if (choose(8) == 1) {
                auto nested_atom = [&]() {
                    auto value = atoms[choose(atoms.size())];
                    if (value != "." && (value.empty() || value.front() != '\\'))
                        value += quantifiers[choose(4)];
                    return value;
                };
                const auto repeated = [&]() {
                    return "(?:" + nested_atom() + "|" + nested_atom() + ")";
                };
                const auto first_group = repeated();
                const auto first_repeat = quantifiers[1 + choose(6)];
                const auto second_group = repeated();
                const auto second_repeat = quantifiers[1 + choose(6)];
                pattern = "^(?:" + nested_atom() + first_group + first_repeat +
                          second_group + second_repeat + nested_atom() +
                          "|" + nested_atom() + ")$";
            } else if (choose(4) == 0) {
                const int branch_count = 2 + choose(2);
                pattern = choose(2) == 0 ? "^(?:" : "^(";
                for (int branch = 0; branch < branch_count; branch++) {
                    if (branch) pattern += "|";
                    const int atom_count = 1 + choose(3);
                    for (int atom = 0; atom < atom_count; atom++) {
                        std::vector<std::string> branch_atoms;
                        for (const auto & atom : atoms) if (atom != ".") branch_atoms.push_back(atom);
                        auto value = branch_atoms[choose(branch_atoms.size())];
                        pattern += value;
                        if (!value.empty() && value.front() != '\\')
                            pattern += quantifiers[choose(4)];
                    }
                }
                const int ending = choose(8);
                pattern += ending == 0 ? ").*$" :
                           ending == 1 ? ")+$" :
                           ending == 2 ? ")*$" :
                           ending == 3 ? ")?$" :
                           ending == 4 ? ")$" :
                           ending == 5 ? "){2}$" :
                           ending == 6 ? "){1,3}$" : "){,3}$";
            } else {
                pattern = "^";
                const int atom_count = 1 + choose(5);
                for (int atom = 0; atom < atom_count; atom++) {
                    const auto value = atoms[choose(atoms.size())];
                    pattern += value;
                    if (value.empty() || value.front() != '\\')
                        pattern += quantifiers[choose(quantifiers.size())];
                }
                pattern += "$";
            }
            const std::string name = "harmony-xml-pattern-random-" + std::to_string(case_index++);
            auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
                return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", pattern}});
            });
            const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
            std::istringstream grammar_lines(grammar);
            std::string selected;
            for (std::string line; std::getline(grammar_lines, line);) {
                if (line.rfind(name + " ::= ", 0) == 0 ||
                    line.rfind(name + "-", 0) == 0 || line.rfind("dot ::= ", 0) == 0) {
                    selected += line + '\n';
                }
            }
            std::cout << "random\t" << seed << '\t' << case_index - 1 << '\t'
                      << hex_text(pattern) << '\t' << hex_text(selected) << '\n';
        }
    }
    {
        const std::string pattern = "^(?=a)a$";
        const std::string name = "harmony-xml-pattern-random-" + std::to_string(case_index++);
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", pattern}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0 ||
                line.rfind("dot ::= ", 0) == 0) {
                selected += line + '\n';
            }
        }
        std::cout << "random\t1337\t" << case_index - 1 << '\t' << hex_text(pattern)
                  << '\t' << hex_text(selected) << '\n';
    }
    {
        const std::string pattern = "^(a)\\1$";
        const std::string name = "harmony-xml-pattern-random-" + std::to_string(case_index++);
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", pattern}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0 ||
                line.rfind("dot ::= ", 0) == 0) {
                selected += line + '\n';
            }
        }
        std::cout << "random\t1337\t" << case_index - 1 << '\t' << hex_text(pattern)
                  << '\t' << hex_text(selected) << '\n';
    }
    {
        const std::string pattern = "^[\\p]$";
        const std::string name = "harmony-xml-pattern-random-" + std::to_string(case_index++);
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", pattern}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0 ||
                line.rfind("dot ::= ", 0) == 0) {
                selected += line + '\n';
            }
        }
        std::cout << "random\t1337\t" << case_index - 1 << '\t' << hex_text(pattern)
                  << '\t' << hex_text(selected) << '\n';
    }
    for (const std::string & pattern : {"^(?i:a)$", "^(?<=a)a$"}) {
        const std::string name = "harmony-xml-pattern-random-" + std::to_string(case_index++);
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, json{{"type", "string"}, {"pattern", pattern}});
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0 ||
                line.rfind("dot ::= ", 0) == 0) {
                selected += line + '\n';
            }
        }
        std::cout << "random\t1337\t" << case_index - 1 << '\t' << hex_text(pattern)
                  << '\t' << hex_text(selected) << '\n';
    }
    const std::vector<uint32_t> schema_seeds = {
        1337, 2025, 24301, 19088743, 124076833, 12648430, 2880249322U,
    };
    for (const uint32_t seed : schema_seeds) {
        std::mt19937 rng(seed);
        for (int case_index = 0; case_index < 47; case_index++) {
            int shape = case_index == 0 ? 3 : case_index == 1 ? 1 : case_index == 2 ? 2 : case_index + 1;
            // The extra-property object union is large; keep its exact reference
            // output once, while sampling an unbounded root integer in the other seeds.
            if (case_index == 8 && seed != 1337) shape = 0;
            const int bound = 1 + static_cast<int>(rng() % 4);
            const std::string name = "harmony-xml-parameter-value-random";
            json object_branch{{"type", "object"},
                               {"properties", json{{"x", json{{"type", "integer"},
                                   {"minimum", bound + 2}, {"maximum", bound + 7}}}}},
                               {"required", json::array({"x"})}};
            json schema;
            switch (shape) {
                case 0: schema = json{{"type", "integer"}, {"minimum", bound * 10 + 8}}; break;
                case 1: schema = json{{"type", "integer"}, {"exclusiveMinimum", 4.1},
                                      {"exclusiveMaximum", 9.8}}; break;
                case 2: schema = json{{"type", "array"},
                                      {"items", json{{"type", "string"},
                                                     {"pattern", "^[A-Z]{2}$"}}}}; break;
                case 3: schema = json{{"type", "array"},
                                      {"items", json{{"anyOf", json::array({
                                          json{{"type", "string"}, {"format", "date-time"}},
                                          json{{"type", "string"}, {"format", "uuid4"}},
                                          json{{"type", "string"}, {"format", "uuid6"}}})}}}}; break;
                case 4:
                    schema = json{{"type", "object"},
                                  {"properties", seed == 1337
                                      ? json{{"additional", json{{"type", "integer"}}},
                                             {"name", json{{"type", "string"}}}}
                                      : json{{"name", json{{"type", "string"}}}}},
                                  {"additionalProperties", json{{"type", "integer"},
                                      {"minimum", bound + 3}, {"maximum", bound + 8}}}};
                    break;
                case 5:
                    schema = json{{"type", "array"},
                                  {"minItems", seed == 1337 ? 4294967296LL : bound % 3},
                                  {"maxItems", seed == 1337 ? 4294967298LL
                                                           : (seed == 2025 ? 2147483647LL : bound + 1)},
                                  {"items", json{{"type", "integer"},
                                      {"minimum", bound + 3}, {"maximum", bound + 8}}}};
                    break;
                case 6: schema = json{{"type", "array"},
                                      {"items", json{{"anyOf", json::array({
                                          json{{"type", "string"}},
                                          json{{"type", "integer"}}})}}}}; break;
                case 7: schema = json{{"type", "array"},
                                      {"items", json{{"oneOf", json::array({
                                          object_branch,
                                          json{{"type", "integer"}}})}}}}; break;
                case 8: schema = json{{"type", "object"},
                                      {"properties", json{{"choice", json{{"anyOf", json::array({
                                          object_branch,
                                          json{{"type", "integer"}}})}}}}},
                                      {"required", json::array({"choice"})}}; break;
                case 9: schema = json{{"type", "object"},
                                      {"properties", json{{"name", json{{"type", "string"}}}}},
                                      {"additionalProperties", json{{"anyOf", json::array({
                                          object_branch,
                                          json{{"type", "integer"}, {"minimum", bound + 3},
                                               {"maximum", bound + 8}}})}}}}; break;
                case 10:
                    if (seed == 1337) {
                        schema = json{{"oneOf", json::array({
                            object_branch,
                            json{{"type", "object"},
                                 {"properties", json{{"label", json{{"type", "string"}}}}},
                                 {"required", json::array({"label"})}}})}};
                    } else {
                        schema = json{{"anyOf", json::array({object_branch,
                                                               json{{"type", "integer"}}})}};
                    }
                    break;
                case 11: schema = json{{"type", "array"},
                                       {"items", json{{"type", "array"},
                                           {"minItems", 1}, {"maxItems", bound},
                                           {"items", json{{"type", "integer"},
                                               {"minimum", bound + 3}, {"maximum", bound + 8}}}}}}; break;
                case 12: schema = json{{"anyOf", json::array({
                                          json{{"const", "ready"}},
                                          json{{"type", "integer"}, {"minimum", bound * 10 + 8},
                                               {"maximum", bound * 10 + 27}}})}}; break;
                case 13: schema = json{{"oneOf", json::array({
                                          json{{"enum", json::array({"red", "blue"})}},
                                          json{{"type", "integer"}, {"minimum", -bound - 5},
                                               {"maximum", bound + 6}}})}}; break;
                case 14: schema = json{{"anyOf", json::array({
                                          json{{"type", "array"}, {"minItems", 1}, {"maxItems", 2},
                                               {"items", json{{"type", "integer"}}}},
                                          json{{"type", "boolean"}}})}}; break;
                case 15: schema = json{{"type", "object"},
                                       {"properties", json{{"choice", json{{"type", "integer"},
                                           {"minimum", bound + 4}, {"maximum", bound + 10}}}}},
                                       {"required", json::array({"choice"})}}; break;
                case 16: schema = json{{"type", "array"},
                                       {"items", json{{"anyOf", json::array({
                                           json{{"const", "ready"}},
                                           json{{"type", "integer"}, {"minimum", bound + 3},
                                                {"maximum", bound + 8}}})}}}}; break;
                case 17: schema = json{{"type", "array"},
                                       {"items", json{{"oneOf", json::array({
                                           json{{"enum", json::array({"red", "blue"})}},
                                           json{{"type", "integer"}, {"minimum", -bound - 14},
                                                {"maximum", -bound - 9}}})}}}}; break;
                case 18: schema = json{{"type", "object"},
                                       {"properties", json{{"items", json{{"type", "array"},
                                           {"items", json{{"anyOf", json::array({
                                               object_branch,
                                               json{{"type", "integer"}, {"minimum", bound + 3},
                                                    {"maximum", bound + 8}}})}}}}}}},
                                       {"required", json::array({"items"})}}; break;
                case 19: schema = json{{"type", "object"},
                                       {"properties", json{{"name", json{{"type", "string"}}}}},
                                       {"additionalProperties", json{{"type", "array"},
                                           {"items", json{{"type", "integer"},
                                               {"minimum", bound + 3}, {"maximum", bound + 8}}}}}}; break;
                case 20: schema = json{{"type", "object"},
                                       {"properties", json{{"choice", json{{"allOf", json::array({
                                           json{{"type", "integer"}, {"minimum", bound + 3},
                                                {"maximum", bound + 8}}})}}}}},
                                       {"required", json::array({"choice"})}}; break;
                case 21: {
                    const json left{{"type", "object"},
                                    {"properties", json{{"left", json{{"type", "integer"}}}}},
                                    {"required", json::array({"left"})}};
                    const json right{{"type", "object"},
                                     {"properties", json{{"right", json{{"type", "string"}}}}},
                                     {"required", json::array({"right"})}};
                    const json third{{"type", "object"},
                                     {"properties", json{
                                         {"left", json{{"type", "string"}}},
                                         {"count", json{{"type", "integer"}}}}},
                                     {"required", json::array({"left", "count"})}};
                    const json fourth{{"type", "object"},
                                      {"properties", json{{"left", json{{"type", "integer"}}}}},
                                      {"required", json::array({"left"})}};
                    if (seed == 1337) {
                        schema = json{{"allOf", json::array({left, right, third, fourth})}};
                    } else if (seed == 2025) {
                        schema = json{{"allOf", json::array({
                            json{{"type", "object"},
                                 {"properties", json{{"left", json{{"type", "integer"}}}}}},
                            right,
                            json{{"type", "object"},
                                 {"properties", json{{"left", json{{"type", "string"}}},
                                                     {"count", json{{"type", "integer"}}}}}}})}};
                    } else {
                        schema = json{{"allOf", json::array({left, right})}};
                    }
                    break;
                }
                case 22: schema = json{{"type", "object"},
                                       {"properties", json{{"choice", json{{"allOf", json::array({
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 10}},
                                           json{{"type", "integer"}, {"minimum", bound + 5},
                                                {"maximum", bound + 20}}})}}}}},
                                       {"required", json::array({"choice"})}}; break;
                case 23: schema = json{{"type", "object"},
                                       {"properties", json{{"choice", json{{"allOf", json::array({
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 10}},
                                           json{{"type", "number"}}})}}}}},
                                       {"required", json::array({"choice"})}}; break;
                case 24: schema = json{{"type", "array"},
                                       {"items", json{{"allOf", json::array({
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 10}},
                                           json{{"type", "integer"}, {"minimum", bound + 5},
                                                {"maximum", bound + 20}}})}}}}; break;
                case 25: schema = json{{"type", "object"},
                                       {"properties", json{{"name", json{{"type", "string"}}}}},
                                       {"additionalProperties", json{{"allOf", json::array({
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 10}},
                                           json{{"type", "integer"}, {"minimum", bound + 5},
                                                {"maximum", bound + 20}}})}}}}; break;
                case 26: schema = json{{"type", "object"},
                                       {"properties", json{{"choice", json{{"$ref", "#/$defs/choice"}}}}},
                                       {"required", json::array({"choice"})},
                                       {"$defs", json{{"choice", json{{"type", "integer"},
                                           {"minimum", bound + 2}, {"maximum", bound + 7}}}}}}; break;
                case 27: schema = json{{"type", "array"},
                                       {"items", json{{"$ref", "#/$defs/choice"}}},
                                       {"$defs", json{{"choice", json{{"type", "integer"},
                                           {"minimum", bound + 2}, {"maximum", bound + 7}}}}}}; break;
                case 28: schema = json{{"type", "object"},
                                       {"properties", json{{"name", json{{"type", "string"}}}}},
                                       {"additionalProperties", json{{"$ref", "#/$defs/choice"}}},
                                       {"$defs", json{{"choice", json{{"type", "integer"},
                                           {"minimum", bound + 2}, {"maximum", bound + 7}}}}}}; break;
                case 29: schema = json{{"type", "object"},
                                       {"properties", json{{"node", json{{"$ref", "#/$defs/node"}}}}},
                                       {"required", json::array({"node"})},
                                       {"$defs", json{{"node", json{{"type", "object"},
                                           {"properties", json{{"value", json{{"type", "integer"}}},
                                                               {"next", json{{"$ref", "#/$defs/node"}}}}},
                                           {"required", json::array({"value"})}}}}}}; break;
                case 30: schema = json{{"$ref", "#/$defs/body"},
                                       {"$defs", json{{"body", json{{"type", "object"},
                                           {"properties", json{{"count", json{{"type", "integer"},
                                               {"minimum", bound + 1}, {"maximum", bound + 5}}}}},
                                           {"required", json::array({"count"})}}}}}}; break;
                case 31: schema = json{{"type", "object"},
                                       {"properties", json{{"fixed", json{{"type", "string"}}}}},
                                       {"allOf", json::array({json{{"type", "object"},
                                           {"properties", json{{"ignored", json{{"type", "integer"}}}}}}})}}; break;
                case 32: schema = json{{"allOf", json::array({
                                           json{{"type", "object"},
                                                {"properties", json{{"left", json{{"type", "integer"}}}}},
                                                {"required", json::array({"left"})}},
                                           json{{"anyOf", json::array({
                                                json{{"type", "object"},
                                                     {"properties", json{{"maybe", json{{"type", "string"}}}}}},
                                                json{{"type", "integer"}}})}}})}}; break;
                case 33: schema = json{{"allOf", json::array({
                                           json{{"type", "object"},
                                                {"properties", json{{"left", json{{"type", "integer"}}}}},
                                                {"required", json::array({"left"})}},
                                           json{{"type", "integer"}, {"minimum", bound}}})}}; break;
                case 34: schema = json{{"allOf", json::array({
                                           json{{"$ref", "#/$defs/value"}},
                                           json{{"type", "integer"}, {"minimum", bound + 2},
                                                {"maximum", bound + 8}}})},
                                       {"$defs", json{{"value", json{{"type", "integer"},
                                           {"minimum", bound}, {"maximum", bound + 10}}}}}}; break;
                case 35: schema = json{{"allOf", json::array({
                                           json{{"$ref", "#/$defs/base"}},
                                           json{{"type", "object"},
                                                {"properties", json{{"extra", json{{"type", "string"}}}}}}})},
                                       {"$defs", json{{"base", json{{"type", "object"},
                                           {"properties", json{{"base", json{{"type", "integer"}}}}},
                                           {"required", json::array({"base"})}}}}}}; break;
                case 36: schema = json{{"type", "array"},
                                       {"items", json::array({
                                           json{{"const", "ready"}},
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 3}}})}}; break;
                case 37: schema = json{{"type", "array"},
                                       {"prefixItems", json::array({
                                           json{{"const", "ready"}},
                                           json{{"type", "integer"}, {"minimum", bound},
                                                {"maximum", bound + 3}}})}}; break;
                case 38: schema = json{{"type", "array"},
                                       {"items", json{{"type", "integer"}}},
                                       {"prefixItems", json::array({json{{"const", "ignored"}}})}}; break;
                case 39: schema = json{{"type", "string"}, {"const", "fixed"},
                                       {"enum", json::array()}}; break;
                case 40: schema = json{{"anyOf", json::array({
                                           json{{"anyOf", json::array({
                                               json{{"type", "string"}},
                                               json{{"type", "integer"}, {"minimum", -2},
                                                    {"maximum", 4}}})}},
                                           json{{"type", "boolean"}}})},
                                       {"enum", json::array()}}; break;
                case 41: schema = json{{"type", "string"}, {"format", "email"}}; break;
                case 42:
                    if (seed == 1337) schema = json{{"type", json::array({"string", "integer"})}};
                    else if (seed == 2025) schema = json{{"type", json::array({"string", "boolean"})}};
                    else if (seed == 24301) schema = json{{"type", json::array({"integer", "number"})}};
                    else if (seed == 19088743) schema = json{{"type", json::array({"string", "null"})}};
                    else if (seed == 124076833) schema = json{{"type", json::array({"integer", "boolean"})}};
                    else if (seed == 12648430) schema = json{{"type", json::array({"number", "string"})}};
                    else schema = json{{"type", json::array({"null", "string"})}};
                    break;
                case 43: schema = json{{"oneOf", json::array({json{{"const", "first"}}})},
                                       {"anyOf", json::array({json{{"const", "second"}}})}}; break;
                case 44:
                    if (seed == 1337) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"string", "integer"})}}}};
                    else if (seed == 2025) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"string", "boolean"})}}}};
                    else if (seed == 24301) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"integer", "number"})}}}};
                    else if (seed == 19088743) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"string", "null"})}}}};
                    else if (seed == 124076833) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"integer", "boolean"})}}}};
                    else if (seed == 12648430) schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"number", "string"})}}}};
                    else schema = json{{"type", "array"},
                        {"items", json{{"type", json::array({"null", "string"})}}}};
                    break;
                case 45: schema = json{{"type", "array"},
                                       {"items", json{{"type", "object"},
                                           {"additionalProperties", json{{"type", "integer"},
                                               {"minimum", 1}, {"maximum", 9}}}}}}; break;
                case 46: schema = json{{"type", "array"},
                                       {"items", json{{"type", "object"},
                                           {"properties", json{{"fixed", json{{"type", "string"}}}}},
                                           {"required", json::array({"fixed"})},
                                           {"additionalProperties", json{{"type", "integer"},
                                               {"minimum", bound}, {"maximum", bound + 3}}}}}}; break;
                case 47: {
                    const std::vector<std::string> unknown_formats = {
                        "email", "hostname", "ipv4", "ipv6", "uri", "uri-reference", "json-pointer",
                    };
                    schema = json{{"type", "string"},
                                  {"format", unknown_formats[seed % unknown_formats.size()]}};
                    break;
                }
                default: schema = json{{"type", "object"},
                                       {"properties", json{{"name", json{{"type", "string"}}}}},
                                       {"additionalProperties", json{{"type", "array"},
                                           {"items", json::array({json{{"const", "ready"}},
                                               json{{"type", "integer"}}})}}}}; break;
            }
            auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
                return p.schema(p.json(), name, schema);
            });
            const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
            std::istringstream grammar_lines(grammar);
            std::string selected;
            for (std::string line; std::getline(grammar_lines, line);) {
                if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0) {
                    selected += line + '\n';
                }
            }
            std::cout << "schema-random\t" << seed << '\t' << case_index << '\t'
                      << hex_text(schema.dump()) << '\t'
                      << hex_text(selected.empty() ? "-" : selected) << '\n';
        }
    }
    const std::vector<uint32_t> fuzz_seeds = {
        833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639,
        610839776, 3735928559U, 826366246, 655894552, 2882400001U, 1985229328,
        4207869677U, 3221344269U, 2416832525U, 1806154430,
    };
    for (const uint32_t seed : fuzz_seeds) {
        std::mt19937 rng(seed);
        for (int case_index = 0; case_index < 16; ++case_index) {
            const json schema = random_schema(rng, 3);
            const std::string name = "harmony-xml-parameter-value-random";
            auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
                return p.schema(p.json(), name, schema);
            });
            const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
            std::istringstream grammar_lines(grammar);
            std::string selected;
            for (std::string line; std::getline(grammar_lines, line);) {
                if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0)
                    selected += line + '\n';
            }
            std::cout << "schema-random\t" << seed << '\t' << (100 + case_index) << '\t'
                      << hex_text(schema.dump()) << '\t'
                      << hex_text(selected.empty() ? "-" : selected) << '\n';
        }
    }
    int composed_index = 0;
    for (const uint32_t seed : fuzz_seeds) {
        std::mt19937 rng(seed ^ 0x9e3779b9U);
        const json schema = random_composed_schema(rng, composed_index++);
        const std::string name = "harmony-xml-parameter-value-random";
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, schema);
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0)
                selected += line + '\n';
        }
        std::cout << "schema-random\t" << seed << '\t' << (200 + composed_index - 1) << '\t'
                  << hex_text(schema.dump()) << '\t'
                  << hex_text(selected.empty() ? "-" : selected) << '\n';
    }
    for (int shape = 16; shape < 32; ++shape) {
        const uint32_t seed = fuzz_seeds[(shape - 16) % fuzz_seeds.size()];
        std::mt19937 rng(seed ^ 0x85ebca6bU);
        const json schema = random_composed_schema(rng, shape);
        const std::string name = "harmony-xml-parameter-value-random";
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            return p.schema(p.json(), name, schema);
        });
        const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder);
        });
        std::istringstream grammar_lines(grammar);
        std::string selected;
        for (std::string line; std::getline(grammar_lines, line);) {
            if (line.rfind(name + " ::= ", 0) == 0 || line.rfind(name + "-", 0) == 0)
                selected += line + '\n';
        }
        std::cout << "schema-random\t" << seed << '\t' << (200 + composed_index++) << '\t'
                  << hex_text(schema.dump()) << '\t'
                  << hex_text(selected.empty() ? "-" : selected) << '\n';
    }
    const json nested_invalid_count{{"type", "object"},
        {"properties", json{{"value", json{{"type", "object"},
            {"properties", json{{"numbers", json{{"type", "array"}, {"minItems", -1},
                                                  {"items", json{{"type", "integer"}}}}}}}}}}}};
    const json nested_false_schema{{"type", "object"},
        {"properties", json{{"value", json{{"type", "object"},
            {"properties", json{{"nested", false}}}}}}}};
    const json nested_bad_format{{"type", "object"},
        {"properties", json{{"value", json{{"type", "object"},
            {"properties", json{{"nested", json{{"type", "string"}, {"format", 1}}}}}}}}}};
    for (const json & schema : {
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"}, {"format", 1}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"},
                                                        {"enum", json::array()}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", json::array()}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", 5}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", json::array({"string", 5})}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"oneOf", json::array()},
                                                        {"anyOf", json::array({
                                                            json{{"type", "string"}}})}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"},
                                                        {"enum", "not-an-array"}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", json::array({"string", "number"})},
                                                        {"enum", json::array()}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"}, {"pattern", 1}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"}, {"minLength", -1}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "string"}, {"maxLength", -1}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "array"}, {"minItems", -1},
                                                       {"items", json{{"type", "integer"}}}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", "array"}, {"maxItems", -1},
                                                       {"items", json{{"type", "integer"}}}}}}}},
             nested_invalid_count,
             json{{"type", "object"}, {"properties", json{{"value", false}}}},
             nested_false_schema,
             nested_bad_format,
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"type", json::array({"string", "integer"})},
                                                       {"format", 1}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"anyOf", json::array({
                      json{{"type", "string"}, {"format", 1}},
                      json{{"type", "integer"}}})}}}}}},
             json{{"type", "object"},
                  {"properties", json{{"value", json{{"oneOf", json::array({
                      json{{"type", "string"}, {"format", 1}},
                      json{{"type", "integer"}}})}}}}}},
         }) {
        std::string reference_error;
        try {
            auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
                return p.schema(p.json(), "schema-error", schema);
            });
            (void) build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
        } catch (const std::exception & error) {
            reference_error = error.what();
        }
        std::cout << "schema-error\t" << hex_text(schema.dump()) << '\t'
                  << hex_text(reference_error) << '\n';
    }
}

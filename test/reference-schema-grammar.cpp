// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Print b13726 schema-wrapper GBNF for small focused schema cases.
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
#include <vector>

static void hex_text(const std::string & text) {
    static constexpr char digits[] = "0123456789abcdef";
    for (unsigned char c : text) {
        std::cout << digits[c >> 4] << digits[c & 15];
    }
}

static std::string relevant_rules(const std::string & grammar) {
    static const std::vector<std::string> primitives = {
        "space", "value", "object", "array", "boolean", "decimal-part",
        "integral-part", "number", "integer", "char", "string", "null",
        "uuid", "date", "time", "date-time", "date-string", "time-string",
        "date-time-string",
    };
    std::string result;
    size_t start = 0;
    while (start < grammar.size()) {
        const size_t end = grammar.find('\n', start);
        const std::string line = grammar.substr(start, end == std::string::npos ? end : end - start);
        const size_t separator = line.find(" ::=");
        const std::string name = separator == std::string::npos ? "" : line.substr(0, separator);
        if (name == "root" || name.rfind("schema-wrapper", 0) == 0 ||
            name.rfind("ref", 0) == 0 ||
            std::find(primitives.begin(), primitives.end(), name) != primitives.end()) {
            result += line + "\n";
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return result;
}

int main() {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"const-string", R"({"const":"ready"})"},
        {"const-number", R"({"const":7})"},
        {"enum-string", R"({"enum":["ready","wait"]})"},
        {"type-string", R"({"type":"string"})"},
        {"type-number", R"({"type":"number"})"},
        {"type-integer", R"({"type":"integer"})"},
        {"type-boolean", R"({"type":"boolean"})"},
        {"type-null", R"({"type":"null"})"},
        {"type-object", R"({"type":"object"})"},
        {"type-array", R"({"type":"array"})"},
        {"any-value", R"({})"},
        {"schema-true", R"(true)"},
        {"schema-false", R"(false)"},
        {"schema-type-empty-array", R"({"type":[]})"},
        {"schema-type-invalid-union-item", R"({"type":["string",5]})"},
        {"schema-type-invalid-scalar", R"({"type":5})"},
        {"schema-enum-empty", R"({"enum":[]})"},
        {"schema-anyof-empty", R"({"anyOf":[]})"},
        {"schema-oneof-empty-precedence", R"({"oneOf":[],"anyOf":[{"const":"ready"}]})"},
        {"schema-properties-invalid", R"({"type":"object","properties":5})"},
        {"schema-additional-invalid", R"({"type":"object","additionalProperties":5})"},
        {"schema-minitems-negative", R"({"type":"array","items":{"type":"integer"},"minItems":-1})"},
        {"schema-maxitems-fractional", R"({"type":"array","items":{"type":"integer"},"maxItems":2.0})"},
        {"schema-minitems-string", R"({"type":"array","items":{"type":"integer"},"minItems":"1"})"},
        {"schema-pattern-invalid", R"({"type":"string","pattern":5})"},
        {"schema-format-invalid", R"({"type":"string","format":false})"},
        {"schema-minlength-negative", R"({"type":"string","minLength":-1})"},
        {"schema-maxlength-fractional", R"({"type":"string","maxLength":2.0})"},
        {"schema-minlength-string", R"({"type":"string","minLength":"1"})"},
        {"schema-object-invalid-format-ignored", R"({"properties":{"a":{"type":"string"}},"format":5})"},
        {"schema-array-invalid-format-ignored", R"({"items":{"type":"string"},"format":5})"},
        {"schema-required-invalid-type-ignored", R"({"type":"object","required":"name","properties":{"name":{"type":"string"}}})"},
        {"schema-required-nonstring-entry-ignored", R"({"type":"object","required":[7],"properties":{"name":{"type":"string"}}})"},
        {"schema-required-unknown-name-ignored", R"({"type":"object","required":["ghost"],"properties":{"name":{"type":"string"}}})"},
        {"ref-invalid-type", R"({"$ref":5})"},
        {"ref-unsupported-uri", R"({"$ref":"https://example.com/schema"})"},
        {"ref-object-missing", R"({"$ref":"#/$defs/missing"})"},
        {"ref-traverse-scalar", R"({"$defs":{"a":1},"$ref":"#/$defs/a/foo"})"},
        {"ref-array-index-out-of-range", R"({"$defs":{"a":[{"type":"string"}]},"$ref":"#/$defs/a/2"})"},
        {"schema-property-missing-ref", R"({"type":"object","properties":{"bad":{"$ref":"#/$defs/missing"}}})"},
        {"schema-property-invalid-pattern", R"({"type":"object","properties":{"text":{"type":"string","pattern":5}}})"},
        {"schema-property-invalid-array-count", R"({"type":"object","properties":{"items":{"type":"array","minItems":-1}}})"},
        {"schema-allof-invalid-descendant", R"({"allOf":[{"type":"object","properties":{"bad":false}}]})"},
        {"schema-allof-object-and-false", R"({"allOf":[{"type":"object","properties":{"known":{"type":"string"}}},false]})"},
        {"schema-anyof-invalid-descendant", R"({"anyOf":[{"type":"object","properties":{"bad":false}}]})"},
        {"schema-minimum-invalid-type", R"({"type":"integer","minimum":"1"})"},
        {"schema-exclusive-minimum-invalid-but-shadowed", R"({"type":"integer","minimum":1,"exclusiveMinimum":"2"})"},
        {"schema-maximum-invalid-type", R"({"type":"integer","maximum":null})"},
        {"schema-exclusive-maximum-invalid-but-shadowed", R"({"type":"integer","maximum":4,"exclusiveMaximum":false})"},
        {"schema-unknown-type", R"({"type":"mystery"})"},
        {"schema-unknown-type-const-precedence", R"({"type":"mystery","const":"fixed"})"},
        {"schema-unknown-type-enum-precedence", R"({"type":"mystery","enum":["fixed","other"]})"},
        {"schema-minitems-overflow-int", R"({"type":"array","minItems":2147483648})"},
        {"schema-minlength-overflow-int", R"({"type":"string","minLength":2147483648})"},
        {"schema-type-array-invalid-integer-bound", R"({"type":["string","integer"],"minimum":"bad"})"},
        {"allof-nonnumeric", R"({"allOf":[{"type":"string"},{"type":"integer"}]})"},
        {"allof-number-only", R"({"allOf":[{"type":"number","minimum":1},{"type":"number","maximum":5}]})"},
        {"allof-disjoint-integers", R"({"allOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":2}]})"},
        {"allof-disjoint-enums", R"({"allOf":[{"enum":["x"]},{"enum":["y"]}]})"},
        {"allof-empty-schemas", R"({"allOf":[{},{}]})"},
        {"type-union", R"({"type":["string","null"]})"},
        {"type-union-integer", R"({"type":["integer","string"]})"},
        {"type-union-length", R"({"type":["integer","string"],"minLength":2,"maxLength":4})"},
        {"type-union-object-array", R"({"type":["object","array"],"properties":{"name":{"type":"string"}},"items":{"type":"integer"}})"},
        {"type-union-anyof-precedence", R"({"type":["string","null"],"anyOf":[{"const":"only"}]})"},
        {"type-invalid-const-precedence", R"({"type":5,"const":"ready"})"},
        {"anyof-invalid-type-precedence", R"({"type":[5],"anyOf":[{"const":"ready"}]})"},
        {"ref-local-definition", R"({"$defs":{"label":{"const":"ready"}},"$ref":"#/$defs/label"})"},
        {"ref-empty-path-segment", R"({"type":"object","properties":{"target":{"$ref":"#/$defs//label"}},"$defs":{"":{"label":{"const":"ready"}}}})"},
        {"ref-array-index-prefix", R"({"type":"object","properties":{"target":{"$ref":"#/$defs/1tail"}},"$defs":[{"const":0},{"const":1}]})"},
        {"ref-array-index-whitespace-sign", R"({"type":"object","properties":{"target":{"$ref":"#/$defs/ +1tail"}},"$defs":[{"const":0},{"const":1}]})"},
        {"ref-array-index-unsigned-wrap", R"({"type":"object","properties":{"target":{"$ref":"#/$defs/-18446744073709551615"}},"$defs":[{"const":0},{"const":1}]})"},
        {"anyof-const", R"({"anyOf":[{"const":"ready"},{"const":"wait"}]})"},
        {"oneof-const", R"({"oneOf":[{"const":"ready"},{"const":"wait"}]})"},
        {"string-bounds", R"({"type":"string","minLength":1,"maxLength":3})"},
        {"object-required", R"({"type":"object","required":["name"],"properties":{"name":{"const":"Ada"}}})"},
        {"object-optional", R"({"type":"object","required":["name"],"properties":{"name":{"const":"Ada"},"flag":{"const":true}}})"},
        {"array-items", R"({"type":"array","items":{"const":"x"},"minItems":1,"maxItems":2})"},
        {"array-optional", R"({"type":"array","items":{"const":"x"},"maxItems":2})"},
        {"array-unbounded", R"({"type":"array","items":{"const":"x"}})"},
        {"array-empty", R"({"type":"array","items":{"const":"x"},"maxItems":0})"},
        {"array-nested-bounded", R"({"type":"array","items":{"type":"array","items":{"type":"integer","minimum":1,"maximum":3},"minItems":1,"maxItems":2},"minItems":2,"maxItems":3})"},
        {"array-inferred", R"({"items":{"const":"x"},"minItems":1,"maxItems":2})"},
        {"string-inferred", R"({"minLength":1,"maxLength":3})"},
        {"tuple-two", R"({"type":"array","items":[{"const":"x"},{"const":2}]})"},
        {"tuple-empty", R"({"type":"array","items":[]})"},
        {"prefix-items", R"({"type":"array","prefixItems":[{"const":"x"},{"const":2}]})"},
        {"allof-single", R"({"allOf":[{"const":"x"}]})"},
        {"allof-objects", R"({"allOf":[{"type":"object","properties":{"left":{"type":"string"}},"required":["left"]},{"type":"object","properties":{"right":{"const":2}}}]})"},
        {"allof-enums", R"({"allOf":[{"enum":["z","same","a"]},{"enum":["same","b"]}]})"},
        {"allof-single-object", R"({"allOf":[{"type":"object","properties":{"optional":{"type":"string"}}}]})"},
        {"allof-object-and-leaf", R"({"allOf":[{"type":"object","properties":{"required":{"type":"string"}}},{"const":7}]})"},
        {"allof-single-enum", R"({"allOf":[{"enum":["z","a"]}]})"},
        {"allof-array-fallback", R"({"allOf":[{"type":"array","items":{"type":"integer"}},{"type":"array","items":{"type":"string"}}]})"},
        {"integer-range", R"({"type":"integer","minimum":12,"maximum":34})"},
        {"integer-negative", R"({"type":"integer","minimum":-14,"maximum":-3})"},
        {"integer-cross-zero", R"({"type":"integer","minimum":-5,"maximum":7})"},
        {"integer-minimum", R"({"type":"integer","minimum":1234})"},
        {"integer-maximum", R"({"type":"integer","maximum":-123})"},
        {"integer-fractional", R"({"type":"integer","minimum":2.3,"maximum":6.1})"},
        {"integer-exclusive", R"({"type":"integer","exclusiveMinimum":10.4,"exclusiveMaximum":20.6})"},
        {"allof-integer-range", R"({"allOf":[{"type":"integer","minimum":10,"maximum":25},{"type":"integer","minimum":17,"maximum":20}]})"},
        {"format-uuid", R"({"type":"string","format":"uuid"})"},
        {"format-date", R"({"type":"string","format":"date"})"},
        {"format-time", R"({"type":"string","format":"time"})"},
        {"format-date-time", R"({"type":"string","format":"date-time"})"},
        {"format-unknown-email", R"({"type":"string","format":"email"})"},
        {"format-unknown-uri", R"({"type":"string","format":"uri"})"},
        {"format-unknown-ipv4", R"({"type":"string","format":"ipv4"})"},
        {"format-unknown-date-time", R"({"type":"string","format":"dateTime"})"},
        {"pattern-literal", R"({"type":"string","pattern":"^hello$"})"},
        {"pattern-digits", R"({"type":"string","pattern":"^[0-9]+$"})"},
        {"pattern-dot-group", R"({"type":"string","pattern":"^(?:ab|cd).*$"})"},
        {"pattern-bounded", R"({"type":"string","pattern":"^x{2,4}$"})"},
        {"pattern-escaped", R"({"type":"string","pattern":"^a\\.b$"})"},
        {"pattern-unanchored", R"({"type":"string","pattern":"hello"})"},
        {"pattern-lookahead", R"({"type":"string","pattern":"^(?=a)a$"})"},
        {"pattern-negative-lookahead", R"({"type":"string","pattern":"^(?!a)b$"})"},
        {"pattern-positive-lookbehind", R"({"type":"string","pattern":"(?<=ab)c"})"},
        {"pattern-negative-lookbehind", R"({"type":"string","pattern":"(?<!ab)c"})"},
        {"pattern-word-boundary", R"({"type":"string","pattern":"^\\bword\\b$"})"},
        {"pattern-inline-case", R"({"type":"string","pattern":"(?i)^abc$"})"},
        {"pattern-inline-multiline", R"({"type":"string","pattern":"(?m)^a$"})"},
        {"pattern-named-capture", R"({"type":"string","pattern":"^(?<word>ab)$"})"},
        {"pattern-backreference", R"({"type":"string","pattern":"^(ab)\\1$"})"},
        {"pattern-lazy-repeat", R"({"type":"string","pattern":"^a+?$"})"},
        {"pattern-possessive-repeat", R"({"type":"string","pattern":"^a++$"})"},
        {"pattern-over-format", R"({"type":"string","pattern":"^x+$","format":"uuid"})"},
        {"pattern-over-length", R"({"type":"string","pattern":"^x+$","minLength":2,"maxLength":4})"},
        {"format-over-length", R"({"type":"string","format":"uuid","minLength":2,"maxLength":4})"},
        {"object-additional-any", R"({"type":"object","required":["name"],"properties":{"name":{"type":"string"}},"additionalProperties":true})"},
        {"object-additional-schema", R"({"type":"object","properties":{"name":{"type":"string"},"flag":{"type":"boolean"}},"additionalProperties":{"type":"integer"}})"},
        {"object-additional-empty", R"({"type":"object","additionalProperties":true})"},
        {"object-additional-false", R"({"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":false})"},
        {"ref-primitive", R"({"$defs":{"Slug":{"type":"string","minLength":1,"maxLength":4}},"$ref":"#/$defs/Slug"})"},
        {"ref-recursive-object", R"({"$defs":{"Node":{"type":"object","required":["value"],"properties":{"value":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/Node"},{"type":"null"}]}}}},"$ref":"#/$defs/Node"})"},
        {"ref-array-index", R"({"$defs":[{"type":"integer","minimum":2,"maximum":5}],"type":"object","properties":{"count":{"$ref":"#/$defs/0"}}})"},
    };
    for (const auto & item : cases) {
        const auto schema = common_json::parse(item.second);
        std::string output;
        try {
            auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
                return p.schema(p.json(), "schema-wrapper", schema);
            });
            const auto grammar = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder);
            });
            output = relevant_rules(grammar);
        } catch (const std::exception & error) {
            output = "ERROR:" + std::string(error.what());
        }
        std::cout << item.first << '\t';
        hex_text(output);
        std::cout << '\n';
    }
}

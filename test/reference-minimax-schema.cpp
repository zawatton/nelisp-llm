// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Emit b13726 common_chat_schema::may_be_string results for MiniMax schemas.
#include "json-schema.h"
#include <iostream>
#include <string>
#include <vector>

int main() {
    const std::vector<std::string> schemas = {
        R"({"type":"string"})",
        R"({"type":"integer"})",
        R"({"const":"literal"})",
        R"({"const":4})",
        R"({"enum":["fast",4]})",
        R"({"enum":[0,4]})",
        R"({"anyOf":[{"type":"null"},{"type":"string"}]})",
        R"({"oneOf":[{"type":"object"},{"type":"integer"}]})",
        R"({"allOf":[{}, {"type":"string"}]})",
        R"({"allOf":[{"type":"string"},{"type":"object"}]})",
        R"({"$defs":{"payload":{"type":"string"}},"$ref":"#/$defs/payload"})",
        R"({"$defs":{"payload":{"type":"integer"}},"$ref":"#/$defs/payload"})",
    };
    for (const auto & text : schemas) {
        auto document = common_chat_schema_from_json(common_json::parse(text));
        std::cout << text << '\t' << (document.root->may_be_string() ? "1" : "0") << '\n';
    }
}

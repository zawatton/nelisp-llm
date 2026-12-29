// Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors
// Probe the b13726 schema wrapper's parse behavior with constrained JSON.
#include "chat-peg-parser.h"
#include <iostream>
#include <string>
#include <vector>

int main() {
    const auto schema = common_json::parse(R"({
        "type":"object",
        "required":["count","mode"],
        "properties":{
            "count":{"type":"integer","minimum":1,"maximum":4},
            "mode":{"enum":["fast","safe"]}
        }
    })");
    const std::vector<std::string> inputs = {
        R"({"count":2,"mode":"fast"})",
        R"({"count":5,"mode":"fast"})",
        R"({"count":2,"mode":"slow"})",
        R"({"count":2})",
        R"({"count":2,"mode":"fast","extra":true})",
        R"([])",
    };
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.schema(p.json(), "schema-wrapper", schema);
    });
    for (const auto & input : inputs) {
        common_peg_parse_context context(input, COMMON_PEG_PARSE_FLAG_NONE);
        const auto result = parser.parse(context);
        std::cout << input << '\t' << (result.success() ? "success" : "fail") << '\n';
    }
}

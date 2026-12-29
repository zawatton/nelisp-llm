#!/usr/bin/env python3
"""Compare scaled adapter parsing with the handlers extracted from b13726."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["LLAMA_REF"]) / "common/arg.cpp"


def body_for(source, option):
    option_at = source.index('{"' + option + '"}')
    start = source.index("[](common_params & params, const std::string & value) {", option_at)
    opening = source.index("{", start)
    depth = 0
    quote = None
    escaped = False
    for index in range(opening, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return source[opening + 1:index]
    raise RuntimeError("unterminated scaled adapter handler")


def function_body(source, signature):
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[opening + 1:index]
    raise RuntimeError("unterminated source function")


def cases_for(seed, count):
    rng = random.Random(seed)
    paths = ["a", "adapter name", "dir/model.gguf", "", "colon:name", 'q"uote']
    scales = ["0", "-0", ".5", "1.", "-2.25e-3tail", "0x1.8p1", "nan", "inf",
              "1e", "1e+", "--1", "3.4028235e38", "1e-45", "1e-46", "  +4.5 rest"]
    cases = []
    for _ in range(count):
        shape = rng.randrange(10)
        if shape == 0:
            items = [f"{rng.choice(paths)}:{rng.uniform(-100, 100):.{rng.randrange(1, 9)}g}"
                     for _ in range(rng.randrange(1, 5))]
        elif shape == 1:
            items = [f"{rng.choice(paths)}:{rng.choice(scales)}"
                     for _ in range(rng.randrange(1, 4))]
        elif shape == 2:
            items = [rng.choice(["", "x", "x:", ":1", "x:1:2", "x::1", "x:nan(payload)"])]
        elif shape == 3:
            items = [f"{rng.choice(paths)}:{rng.choice(scales)}" for _ in range(rng.randrange(1, 4))]
        elif shape == 4:
            items = [f'"{rng.choice(paths)},{rng.choice(paths)}":{rng.choice(scales)}']
        elif shape == 5:
            items = [f'{rng.choice(paths)}:{rng.choice(scales)}', f'{rng.choice(paths)}:{rng.choice(scales)}']
        elif shape == 6:
            items = [f'{rng.choice(paths)}:{rng.choice(scales)}:tail']
        elif shape == 7:
            items = [f'{rng.choice(paths)}:{rng.choice(scales)}', rng.choice(["bad", "x:1:2"])]
        elif shape == 8:
            items = [f'{rng.choice(paths)}:{rng.choice(scales)}' for _ in range(rng.randrange(1, 5))]
        else:
            items = [f'{rng.randrange(1, 100)}:{rng.choice(scales)}']
        value = ",".join(items)
        cases.append((rng.choice(["--lora", "--lora-scaled",
                                  "--control-vector", "--control-vector-scaled"]), value))
    return cases


def compile_oracle(directory):
    source = SOURCE.read_text(encoding="utf-8")
    csv_body = function_body(source, "static std::vector<std::string> parse_csv_row(")
    lora = body_for(source, "--lora")
    scaled_lora = body_for(source, "--lora-scaled")
    control = body_for(source, "--control-vector")
    scaled_control = body_for(source, "--control-vector-scaled")
    code = r'''#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
static std::vector<std::string> parse_csv_row(const std::string & input) {
''' + csv_body + r'''
}
template<class T> static std::vector<T> string_split(const std::string & str, char delim) {
    std::vector<T> parts; size_t begin = 0, end = str.find(delim);
    while (end != std::string::npos) { parts.emplace_back(str.substr(begin, end - begin));
        begin = end + 1; end = str.find(delim, begin); }
    parts.emplace_back(str.substr(begin)); return parts;
}
struct common_params {
    struct lora_adapter { std::string name; float scale; std::string a, b; void * c; };
    struct control_vector { float scale; std::string name; };
    std::vector<lora_adapter> lora_adapters;
    std::vector<control_vector> control_vectors;
};
static void lora_handler(common_params & params, const std::string & value) {
''' + lora + r'''
}
static void scaled_lora_handler(common_params & params, const std::string & value) {
''' + scaled_lora + r'''
}
static void control_handler(common_params & params, const std::string & value) {
''' + control + r'''
}
static void scaled_control_handler(common_params & params, const std::string & value) {
''' + scaled_control + r'''
}
static std::string unhex(const std::string & line) {
    std::string value;
    for (size_t i = 0; i + 1 < line.size(); i += 2)
        value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
    return value;
}
static std::string hex(const std::string & value) {
    static const char * digits = "0123456789abcdef";
    std::string result;
    for (unsigned char c : value) { result += digits[c >> 4]; result += digits[c & 15]; }
    return result;
}
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        auto split = line.find(' ');
        std::string option = line.substr(0, split), value = unhex(line.substr(split + 1));
        common_params params;
        try {
            if (option == "l") lora_handler(params, value);
            else if (option == "ls") scaled_lora_handler(params, value);
            else if (option == "c") control_handler(params, value);
            else scaled_control_handler(params, value);
            std::cout << "OK" << std::setprecision(9);
            if (option[0] == 'l') for (const auto & item : params.lora_adapters)
                std::cout << " L " << hex(item.name) << " " << item.scale;
            else for (const auto & item : params.control_vectors)
                std::cout << " C " << item.scale << " " << hex(item.name);
            std::cout << '\n';
        } catch (const std::exception &) { std::cout << "ERR\n"; }
    }
}
'''
    binary = str(Path(directory) / "scaled-oracle")
    subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-o", binary, "-"],
                   input=code, text=True, check=True, stdout=subprocess.DEVNULL)
    return binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    cases = cases_for(args.seed, args.cases)
    codes = {"--lora": "l", "--lora-scaled": "ls",
             "--control-vector": "c", "--control-vector-scaled": "cs"}
    lines = [codes[option] + " " + value.encode().hex()
             for option, value in cases]
    with tempfile.TemporaryDirectory(prefix="llm-scaled-adapter-") as directory:
        oracle = compile_oracle(directory)
        expected = subprocess.run([oracle], input="\n".join(lines) + "\n", text=True,
                                  check=True, stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join("(" + json.dumps(option) + " " + json.dumps(value) + " " +
                         json.dumps(answer) + ")" for (option, value), answer in zip(cases, expected))
        expression = (
            "(progn "
            "(defun nl-llm-scaled-test-render (option item) "
            "(if (member option '(\"--lora\" \"--lora-scaled\")) "
            "(format \" L %s %s\" (mapconcat (lambda (char) (format \"%02x\" char)) "
            "(string-to-list (aref item 0)) \"\") (nl-llm-scaled-test-number (aref item 1))) "
            "(format \" C %s %s\" (nl-llm-scaled-test-number (aref item 0)) "
            "(mapconcat (lambda (char) (format \"%02x\" char)) "
            "(string-to-list (aref item 1)) \"\")))) "
            "(defun nl-llm-scaled-test-number (value) "
            "(let ((text (format \"%.9g\" value))) "
            "(if (string-prefix-p \"-nan\" text) (substring text 1) text))) "
            "(let ((cases '(" + pairs + ")) (failures 0)) "
            "(dolist (case cases) "
            "(let ((actual (condition-case nil "
            "(let* ((option (car case)) "
            "(parsed (nl-llm-args-parse (list option (cadr case)))) "
            "(items (plist-get parsed (if (member option '(\"--lora\" \"--lora-scaled\")) "
            ":lora_adapters :control_vectors)))) "
            "(concat \"OK\" (mapconcat (lambda (item) "
            "(nl-llm-scaled-test-render option item)) items \"\"))) "
            "(error \"ERR\")))) "
            "(unless (equal actual (caddr case)) (setq failures (1+ failures)) "
            "(when (<= failures 10) (princ (format \"scaled mismatch option=%s value=%S expected=%s actual=%s\\n\" "
            "(car case) (cadr case) (caddr case) actual)))))) "
            f"(princ (format \"scaled_cases=%d seed=%d failures=%d\\n\" (length cases) {args.seed} failures)) "
            "(when (> failures 0) (kill-emacs 1))))")
        result = subprocess.run([args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                                 "--eval", "(setq load-prefer-newer t)", "--eval",
                                 "(require 'nl-llm-args)", "--eval", expression],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

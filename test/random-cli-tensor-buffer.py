#!/usr/bin/env python3
"""Compare tensor-buffer override decoding with the b13726 handler."""

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(os.environ["LLAMA_REF"])
SOURCE = SOURCE_ROOT / "common/arg.cpp"
HEADER = SOURCE_ROOT / "common/common.h"


def function_body(source, signature):
    start = source.index(signature)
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
    raise RuntimeError("unterminated b13726 helper")


def handler_body(source, option):
    match = re.search(r"\{[^}]*" + re.escape('"' + option + '"') + r"[^}]*\}", source)
    if not match:
        raise RuntimeError("could not find reference option " + option)
    start = source.index("[](common_params & params, const std::string & value) {", match.end())
    return function_body(source[start:], "[](common_params & params, const std::string & value) {")


def buffer_types():
    source = SOURCE.read_text(encoding="utf-8")
    block = source[source.index('{"-ot", "--override-tensor"'):]
    types = re.search(r"Available buffer types:\\n\(\(\?:\s\{2\}.*?\)", block, re.S)
    if types:
        return re.findall(r'^  (\S+)\s*$', types.group(0), re.M)
    from_program = subprocess.run(
        [os.environ["LLAMA_CLI_REF"], "--override-tensor", "__probe__=__invalid__", "--help"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    match = re.search(r"Available buffer types:\n((?:  .*\n)+)", from_program.stdout)
    return re.findall(r"^  (\S+)\s*$", match.group(1), re.M) if match else []


def cases_for(seed, count, types):
    rng = random.Random(seed)
    patterns = [r"blk\.\d+", "token_embd", "", "name with spaces", 'quote"pattern', "a=b"]
    cases = []
    for _ in range(count):
        shape = rng.randrange(10)
        option = rng.choice(["--override-tensor", "--spec-draft-override-tensor"])
        if shape == 0:
            value = ",".join(f"{rng.choice(patterns)}={rng.choice(types)}"
                             for _ in range(rng.randrange(1, 5)))
        elif shape == 1:
            value = f"{rng.choice(patterns)}={rng.choice(types)}"
        elif shape == 2:
            value = rng.choice(["", "bad", "=", "name=", "name=UNKNOWN", "name=CPU=extra"])
        elif shape == 3:
            value = rng.choice([f"{rng.choice(patterns)}={rng.choice(types)},",
                                f",{rng.choice(patterns)}={rng.choice(types)}",
                                f"{rng.choice(patterns)}={rng.choice(types)},,"])
        elif shape == 4:
            value = f'"{rng.choice(patterns)},{rng.choice(patterns)}"={rng.choice(types)}'
        elif shape == 5:
            value = ",".join(f"{rng.choice(patterns)}={rng.choice(types)}"
                             for _ in range(rng.randrange(1, 8)))
        elif shape == 6:
            value = rng.choice(["x" * rng.randrange(1, 200), "foo=CPU\n", "foo=CPU\t"])
        elif shape == 7:
            value = f"{rng.choice(patterns)}={rng.choice(types)}"
        elif shape == 8:
            value = ",".join(f"{rng.choice(patterns)}={rng.choice(types)}"
                             for _ in range(rng.randrange(1, 4)))
        else:
            value = rng.choice(["=CPU", "a=CPU", "a=CPU,b=CPU", "a=CPU,,b=CPU"])
        cases.append((option, value))
    return cases


def compile_oracle(directory, types):
    source = SOURCE.read_text(encoding="utf-8")
    handler_common = handler_body(source, "--override-tensor")
    handler_draft = handler_body(source, "--spec-draft-override-tensor")
    helper = function_body(source, "static void parse_tensor_buffer_overrides(")
    split = function_body(HEADER.read_text(encoding="utf-8"),
                          "inline std::vector<std::string> string_split<std::string>")
    type_init = " ".join("g_types.push_back({" + json.dumps(item) + "});" for item in types)
    code = r'''#include <cstdio>
#include <iostream>
#include <list>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>
struct buft { std::string name; };
struct dev { buft * type; };
using ggml_backend_buffer_type_t = buft *;
using ggml_backend_dev_t = dev *;
struct llama_model_tensor_buft_override { const char * pattern; buft * type; };
static std::vector<buft> g_types;
static std::vector<dev> g_devs;
static void ggml_backend_load_all() {}
static size_t ggml_backend_dev_count() { return g_devs.size(); }
static ggml_backend_dev_t ggml_backend_dev_get(size_t i) { return &g_devs[i]; }
static ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t d) { return d->type; }
static const char * ggml_backend_buft_name(ggml_backend_buffer_type_t b) { return b->name.c_str(); }
template<class T> std::vector<T> string_split(const std::string & str, char delim);
template<> inline std::vector<std::string> string_split<std::string>(const std::string & str, char delim) {
''' + split + r'''
}
struct common_params {
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
    struct { struct { std::vector<llama_model_tensor_buft_override> tensor_buft_overrides; } draft; } speculative;
};
static void parse_tensor_buffer_overrides(const std::string & value,
        std::vector<llama_model_tensor_buft_override> & overrides) {
''' + helper + r'''
}
static void common_handler(common_params & params, const std::string & value) {
''' + handler_common + r'''
}
static void draft_handler(common_params & params, const std::string & value) {
''' + handler_draft + r'''
}
static std::string unhex(const std::string & line) {
    std::string value;
    for (size_t i = 0; i + 1 < line.size(); i += 2)
        value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
    return value;
}
static std::string hex(const std::string & value) {
    static const char * digits = "0123456789abcdef"; std::string result;
    for (unsigned char c : value) { result += digits[c >> 4]; result += digits[c & 15]; }
    return result;
}
int main() {
''' + type_init + r'''
    for (auto & type : g_types) g_devs.push_back({&type});
    std::string line;
    while (std::getline(std::cin, line)) {
        auto split = line.find(' '); std::string option = line.substr(0, split);
        std::string value = unhex(line.substr(split + 1)); common_params params;
        int saved = dup(1); std::fflush(stdout); std::freopen("/dev/null", "w", stdout);
        bool ok = true;
        try { if (option == "c") common_handler(params, value); else draft_handler(params, value); }
        catch (const std::exception &) { ok = false; }
        std::fflush(stdout); dup2(saved, 1); close(saved);
        if (!ok) { std::cout << "ERR\n"; continue; }
        const auto & items = option == "c" ? params.tensor_buft_overrides
                                             : params.speculative.draft.tensor_buft_overrides;
        std::cout << "OK";
        for (const auto & item : items) std::cout << " O " << hex(item.pattern)
                                                    << " " << item.type->name;
        std::cout << '\n';
    }
}
'''
    binary = str(Path(directory) / "tensor-buffer-oracle")
    subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-o", binary, "-"],
                   input=code, text=True, check=True, stdout=subprocess.DEVNULL)
    return binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    table = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
    match = re.search(r':names \("-ot" "--override-tensor"\).*?:allowed-values \(([^)]*)\)', table)
    types = re.findall(r'"([^"]+)"', match.group(1)) if match else []
    if not types:
        raise SystemExit("generated reference buffer type list is empty")
    cases = cases_for(args.seed, args.cases, types)
    lines = [("c" if option == "--override-tensor" else "d") + " " + value.encode().hex()
             for option, value in cases]
    with tempfile.TemporaryDirectory(prefix="llm-tensor-buffer-") as directory:
        oracle = compile_oracle(directory, types)
        expected = subprocess.run([oracle], input="\n".join(lines) + "\n", text=True,
                                  check=True, stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join("(" + json.dumps(option) + " " + json.dumps(value) + " " +
                         json.dumps(answer) + ")" for (option, value), answer in zip(cases, expected))
        expression = (
            "(let ((cases '(" + pairs + ")) (failures 0)) (dolist (case cases) "
            "(let ((actual (condition-case nil "
            "(let* ((option (car case)) (parsed (nl-llm-args-parse (list option (cadr case)))) "
            "(items (plist-get parsed (if (equal option \"--override-tensor\") "
            ":tensor_buft_overrides :speculative_draft_tensor_buft_overrides)))) "
            "(concat \"OK\" (mapconcat (lambda (item) "
            "(format \" O %s %s\" (mapconcat (lambda (char) (format \"%02x\" char)) "
            "(string-to-list (aref item 0)) \"\") (aref item 1))) items \"\"))) "
            "(error \"ERR\")))) (unless (equal actual (caddr case)) "
            "(setq failures (1+ failures)) (when (<= failures 10) "
            "(princ (format \"tensor-buffer mismatch option=%s value=%S expected=%s actual=%s\\n\" "
            "(car case) (cadr case) (caddr case) actual)))))) "
            f"(princ (format \"tensor_buffer_cases=%d seed=%d failures=%d\\n\" (length cases) {args.seed} failures)) "
            "(when (> failures 0) (kill-emacs 1)))")
        runner_file = Path(directory) / "compare.el"
        runner_file.write_text(";;; compare.el -*- lexical-binding: t; -*-\n"
                               "(setq load-prefer-newer t)\n(require 'nl-llm-args)\n" + expression,
                               encoding="utf-8")
        result = subprocess.run([args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                                 "-l", str(runner_file)], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

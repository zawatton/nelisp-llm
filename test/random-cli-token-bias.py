#!/usr/bin/env python3
"""Compare token-bias parsing with the handler extracted from b13726."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["LLAMA_REF"]) / "common/arg.cpp"


def handler_body():
    source = SOURCE.read_text(encoding="utf-8")
    option = source.index('{"-l", "--logit-bias"}')
    start = source.index(
        "[](common_params & params, const std::string & value) {", option)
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
    raise RuntimeError("unterminated b13726 logit-bias handler")


def cases_for(seed, count):
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        shape = rng.randrange(8)
        if shape == 0:
            value = f"{rng.randrange(-2**31, 2**31)}{rng.choice(['+', '-'])}{rng.uniform(-1e6, 1e6):.{rng.randrange(1, 9)}g}"
        elif shape == 1:
            value = rng.choice(["1+0", "1-0", "0+1e-6", "7-2.5tail",
                                "2147483647+3.25", "-2147483648-0.5"])
        elif shape == 2:
            value = rng.choice(["", "bad", "1", "1x2", "1*3", "+-1", "1+",
                                "2147483648+1", "-2147483649-1"])
        elif shape == 3:
            value = f" {rng.randrange(-1000, 1000)} {rng.choice(['+', '-'])} {rng.randrange(100)} suffix"
        elif shape == 4:
            value = rng.choice(["1 +2", "1 -2", "1+ 2", "1- 2", "1++2", "1--2"])
        elif shape == 5:
            value = rng.choice(["2+1e", "2+0x1p2", "2+3e", "2+0x1.8p1junk",
                                "2+1.25e-3tail"])
        elif shape == 6:
            value = rng.choice(["1.5+2", "0x10+2", "999999999999999999999+2",
                                "1\n+2", "7\t-3.5"])
        else:
            value = rng.choice(["+1+2", "-1-2", "0007+1", "1-0x1p2",
                                "3+3.4028235e38", "3+1e39"])
        cases.append(value)
    return cases


def compile_oracle(directory):
    source = r'''#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using llama_token = int32_t;
struct common_params {
    struct sampling_params { std::vector<std::pair<llama_token, float>> logit_bias; } sampling;
};
static void reference(common_params & params, const std::string & value) {
''' + handler_body() + r'''
}
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string value;
        for (size_t i = 0; i + 1 < line.size(); i += 2)
            value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
        common_params params;
        try {
            reference(params, value);
            const auto & item = params.sampling.logit_bias.back();
            std::cout << "OK " << item.first << " " << std::setprecision(9)
                      << item.second << '\n';
        } catch (const std::exception &) {
            std::cout << "ERR\n";
        }
    }
}
'''
    binary = str(Path(directory) / "token-bias-oracle")
    subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-o", binary, "-"],
                   input=source, text=True, check=True,
                   stdout=subprocess.DEVNULL)
    return binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    cases = cases_for(args.seed, args.cases)
    encoded = [value.encode("utf-8").hex() for value in cases]
    with tempfile.TemporaryDirectory(prefix="llm-token-bias-") as directory:
        oracle = compile_oracle(directory)
        expected = subprocess.run(
            [oracle], input="\n".join(encoded) + "\n", text=True, check=True,
            stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join("(" + json.dumps(value) + " . " +
                         json.dumps(answer) + ")"
                         for value, answer in zip(cases, expected))
        expression = (
            "(let ((cases '(" + pairs + ")) (failures 0)) "
            "(dolist (case cases) "
            "(let ((actual (condition-case nil "
            "(let* ((parsed (nl-llm-args-parse (list \"--logit-bias\" (car case)))) "
            "(pair (car (last (plist-get parsed :sampling_logit_bias))))) "
            "(if (and (vectorp pair) (= (length pair) 2)) "
            "(format \"OK %d %.9g\" (aref pair 0) (aref pair 1)) \"BAD\")) "
            "(error \"ERR\")))) "
            "(unless (equal actual (cdr case)) "
            "(setq failures (1+ failures)) "
            "(when (<= failures 12) "
            "(princ (format \"token-bias mismatch input=%S expected=%s actual=%s\\n\" "
            "(car case) (cdr case) actual)))))) "
            "(princ (format \"token_bias_cases=%d seed=%d failures=%d\\n\" "
            f"(length cases) {args.seed} failures)) "
            "(when (> failures 0) (kill-emacs 1)))")
        result = subprocess.run(
            [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
             "--eval", "(setq load-prefer-newer t)", "--eval",
             "(require 'nl-llm-args)", "--eval", expression],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

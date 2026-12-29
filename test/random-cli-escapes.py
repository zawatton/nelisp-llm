#!/usr/bin/env python3
"""Compare prompt escape handling with the b13726 common.cpp function."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMMON = Path(os.environ["LLAMA_REF"]) / "common/common.cpp"


def elisp_string(value):
    return json.dumps(value, ensure_ascii=True)


def reference_function():
    source = COMMON.read_text(encoding="utf-8")
    start = source.index("void string_process_escapes(std::string & input) {")
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise RuntimeError("unterminated string_process_escapes in b13726 source")


def cases_for(seed, count):
    randomizer = random.Random(seed)
    alphabet = "abcXYZ0123456789\\nrt'\"xqπ路径"
    cases = []
    for _ in range(count):
        shape = randomizer.randrange(9)
        if shape == 0:
            value = "".join(randomizer.choice(alphabet)
                            for _ in range(randomizer.randrange(0, 40)))
        elif shape == 1:
            value = randomizer.choice([
                r"\n", r"\r", r"\t", r"\\", r"\'", r'\"',
                r"\x00", r"\x09", r"\x20", r"\x41", r"\x5c", r"\x7f",
                r"\x+1", r"\x 1"])
        elif shape == 2:
            value = randomizer.choice([
                r"\x", r"\x0", r"\xg1", r"\x1g", r"\x1 ", r"\X41", r"\q",
                "tail\\", r"\\x41", r"\\n"])
        elif shape == 3:
            value = randomizer.choice(["π/路径", "λ\nπ", "text\\t", "中文\\x41"])
        elif shape == 4:
            value = "prefix" + randomizer.choice([
                r"\n", r"\x21", r"\q", "\\", "\\\\"]) + "suffix"
        elif shape == 5:
            value = "\\" * randomizer.randrange(0, 12) + randomizer.choice("nrtxq\\")
        elif shape == 6:
            value = "".join(randomizer.choice([
                r"\n", r"\r", r"\t", r"\x41", r"\x7f",
                r"\q", "α", "z", "\\"])
                for _ in range(randomizer.randrange(1, 20)))
        elif shape == 7:
            value = randomizer.choice(["a\nb", "a\rb", "a\tb", "\\\n", "\\\r"])
        else:
            value = "".join(randomizer.choice(alphabet)
                            for _ in range(randomizer.randrange(40, 100)))
        cases.append(value)
    return cases


def compile_oracle(directory):
    source = r'''#include <iomanip>
#include <iostream>
#include <string>
''' + reference_function() + r'''
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string value;
        for (size_t i = 0; i + 1 < line.size(); i += 2) {
            value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
        }
        string_process_escapes(value);
        for (unsigned char byte : value) {
            std::cout << std::hex << std::setw(2) << std::setfill('0')
                      << static_cast<unsigned int>(byte);
        }
        std::cout << '\n';
    }
}
'''
    binary = str(Path(directory) / "escape-oracle")
    subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-o", binary, "-"],
                   input=source, text=True, check=True, stdout=subprocess.DEVNULL)
    return binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, default=104729)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    cases = cases_for(args.seed, args.cases)
    inputs = [value.encode("utf-8").hex() for value in cases]
    with tempfile.TemporaryDirectory(prefix="nl-llm-escapes-") as directory:
        oracle = compile_oracle(directory)
        expected = subprocess.run([oracle], input="\n".join(inputs) + "\n",
                                  text=True, check=True, stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join(
            "(" + elisp_string(value) + " . " + elisp_string(result) + ")"
            for value, result in zip(cases, expected))
        expression = (
            "(let ((cases '(" + pairs + ")) (failures 0) (start (float-time))) "
            "(dolist (case cases) "
            "(let* ((result (nl-llm-cli--process-escapes (car case))) "
            "(actual (mapconcat (lambda (byte) (format \"%02x\" byte)) "
            "(append result nil) \"\"))) "
            "(unless (equal actual (cdr case)) "
            "(setq failures (1+ failures)) "
            "(when (<= failures 12) "
            "(princ (format \"escape mismatch input=%S expected=%s actual=%s\\n\" "
            "(car case) (cdr case) actual)))))) "
            "(princ (format \"random_escape_cases=%d seed=%d failures=%d parse_ms=%.3f\\n\" "
            f"(length cases) {args.seed} failures (* 1000 (- (float-time) start)))) "
            "(when (> failures 0) (kill-emacs 1)))")
        result = subprocess.run(
            [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
             "--eval", "(setq load-prefer-newer t)", "--eval",
             "(require 'nl-llm-cli)", "--eval", expression],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

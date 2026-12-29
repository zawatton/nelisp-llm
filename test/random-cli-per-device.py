#!/usr/bin/env python3
"""Compare tensor-split and fit-target vectors with b13726 handlers."""

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["LLAMA_REF"]) / "common/arg.cpp"


def handler_body(source, option):
    match = re.search(r"\{[^}]*" + re.escape('"' + option + '"') + r"[^}]*\}", source)
    if not match:
        raise RuntimeError("could not find reference option " + option)
    at = match.start()
    start = source.index("[](common_params & params, const std::string & value) {", at)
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
    raise RuntimeError("unterminated per-device reference handler")


def cases_for(seed, count):
    rng = random.Random(seed)
    split_values = ["", ",1", "1,", "1,,2", "1/2", "1,2/3", "0x1p2",
                    "nan", "inf", "1e39", "1e-46", "bad", "1tail", "///"]
    fit_values = ["", ",1", "1,", "1,,2", "1/2", "0", "-1", "+2tail",
                  "0x10", "18446744073709551615", "18446744073709551616", "bad"]
    cases = []
    for _ in range(count):
        kind = rng.choice(["tensor", "fit"])
        shape = rng.randrange(10)
        if kind == "tensor":
            if shape == 0:
                value = ",".join(f"{rng.uniform(-10, 10):.{rng.randrange(1, 8)}g}"
                                 for _ in range(rng.randrange(1, 17)))
            elif shape == 1:
                value = "/".join(str(rng.randrange(0, 100)) for _ in range(rng.randrange(1, 17)))
            elif shape == 2:
                value = ",".join([str(rng.randrange(1, 20))] * 17)
            elif shape == 3:
                value = rng.choice(split_values)
            elif shape == 4:
                value = rng.choice(["  +2.5tail", "-0", ".5", "1.", "1e-3rest"])
            elif shape == 5:
                value = rng.choice(["1,,2", "1///2", "1,/2", "1/,,2"])
            elif shape == 6:
                value = rng.choice(["1e", ".", "-", "0x1.8p1", "0x1p2suffix"])
            elif shape == 7:
                value = str(rng.randrange(-10**8, 10**8))
            elif shape == 8:
                value = ",".join(str(rng.randrange(1, 10)) for _ in range(rng.randrange(1, 17)))
            else:
                value = rng.choice(["/1", "//1", ",,1", "", "///"])
            option = "--tensor-split"
        else:
            if shape == 0:
                value = str(rng.randrange(0, 2**32))
            elif shape == 1:
                value = ",".join(str(rng.randrange(0, 2**32)) for _ in range(rng.randrange(2, 17)))
            elif shape == 2:
                value = ",".join(str(rng.randrange(1, 100)) for _ in range(17))
            elif shape == 3:
                value = rng.choice(fit_values)
            elif shape == 4:
                value = rng.choice(["  +2suffix", "-1tail", "0005", "17.5", "0x10"])
            elif shape == 5:
                value = "/".join(str(rng.randrange(0, 1000)) for _ in range(rng.randrange(1, 17)))
            elif shape == 6:
                value = rng.choice(["1,,2", "1///2", "1,/2", "1/,,2"])
            elif shape == 7:
                value = rng.choice(["18446744073709551615", "18446744073709551616", "-2", "0"])
            elif shape == 8:
                value = ",".join(str(rng.randrange(1, 10)) for _ in range(rng.randrange(1, 17)))
            else:
                value = rng.choice(["/1", "//1", ",,1", "", "///"])
            option = "--fit-target"
        cases.append((option, value))
    return cases


def compile_oracle(directory):
    source = SOURCE.read_text(encoding="utf-8")
    tensor = handler_body(source, "--tensor-split")
    fit = handler_body(source, "--fit-target")
    code = r'''#include <cstdio>
#include <iomanip>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
size_t llama_max_devices(void) { return 16; }
bool llama_supports_gpu_offload(void) { return true; }
template<class... T> std::string string_format(const char *, T...) { return ""; }
struct common_params {
    float tensor_split[16] = {};
    std::vector<size_t> fit_params_target = std::vector<size_t>(16, 1073741824);
};
static void tensor_handler(common_params & params, const std::string & value) {
''' + tensor + r'''
}
static void fit_handler(common_params & params, const std::string & value) {
''' + fit + r'''
}
static std::string unhex(const std::string & line) {
    std::string value;
    for (size_t i = 0; i + 1 < line.size(); i += 2)
        value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
    return value;
}
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        auto split = line.find(' ');
        std::string option = line.substr(0, split), value = unhex(line.substr(split + 1));
        common_params params;
        try {
            if (option == "t") tensor_handler(params, value); else fit_handler(params, value);
            std::cout << "OK" << std::setprecision(9);
            if (option == "t") for (float item : params.tensor_split) std::cout << " T " << item;
            else for (size_t item : params.fit_params_target) std::cout << " F " << item;
            std::cout << '\n';
        } catch (const std::exception &) { std::cout << "ERR\n"; }
    }
}
'''
    binary = str(Path(directory) / "per-device-oracle")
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
    lines = [("t" if option == "--tensor-split" else "f") + " " + value.encode().hex()
             for option, value in cases]
    with tempfile.TemporaryDirectory(prefix="llm-per-device-") as directory:
        oracle = compile_oracle(directory)
        expected = subprocess.run([oracle], input="\n".join(lines) + "\n", text=True,
                                  check=True, stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join("(" + json.dumps(option) + " " + json.dumps(value) + " " +
                         json.dumps(answer) + ")" for (option, value), answer in zip(cases, expected))
        expression = (
            "(let ((cases '(" + pairs + ")) (failures 0)) (dolist (case cases) "
            "(let ((actual (condition-case nil "
            "(let* ((option (car case)) (parsed (nl-llm-args-parse (list option (cadr case)))) "
            "(items (plist-get parsed (if (equal option \"--tensor-split\") :tensor_split :fit_params_target)))) "
            "(replace-regexp-in-string \"-nan\" \"nan\" "
            "(concat \"OK\" (mapconcat (lambda (item) "
            "(if (equal option \"--tensor-split\") (format \" T %.9g\" item) (format \" F %d\" item))) items \"\")))) "
            "(error \"ERR\")))) (unless (equal actual (caddr case)) "
            "(setq failures (1+ failures)) (when (<= failures 10) "
            "(princ (format \"per-device mismatch option=%s value=%S expected=%s actual=%s\\n\" "
            "(car case) (cadr case) (caddr case) actual)))))) "
            f"(princ (format \"per_device_cases=%d seed=%d failures=%d\\n\" (length cases) {args.seed} failures)) "
            "(when (> failures 0) (kill-emacs 1)))")
        runner_file = Path(directory) / "compare.el"
        runner_file.write_text(";;; compare.el -*- lexical-binding: t; -*-\n"
                               "(setq load-prefer-newer t)\n(require 'nl-llm-args)\n" +
                               expression, encoding="utf-8")
        result = subprocess.run([args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                                 "-l", str(runner_file)],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

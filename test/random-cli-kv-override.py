#!/usr/bin/env python3
"""Compare KV override parsing with the helpers from the pinned b13726 source."""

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
ARG_CPP = SOURCE_ROOT / "common/arg.cpp"
COMMON_CPP = SOURCE_ROOT / "common/common.cpp"
LLAMA_H = SOURCE_ROOT / "include/llama.h"


def function_body(source, signature):
    start = source.index(signature)
    opening = source.index("{", start)
    depth, quote, escaped = 0, None, False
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
    raise RuntimeError("unterminated source helper")


def cases_for(seed, count):
    rng = random.Random(seed)
    keys = ["tokenizer.ggml.add_bos_token", "general.name", "x", "", "a=b",
            "quote\"key", "unicode-λ"]
    numbers = ["0", "-0", "+17tail", "  -22z", "bad", "0x10", "999999999999999999999999999999",
               "-999999999999999999999999999999", "\t+3rest"]
    floats = ["0", "-0", ".5tail", "1.25e2x", "bad", "0x1.8p+2x", "INFjunk",
              "-infinity", "nan(foo)", "1e999", "-1e999", "  +.25x"]
    values = []
    for index in range(count):
        shape = rng.randrange(14)
        key = rng.choice(keys)
        if shape == 0:
            value = f"{key}=int:{rng.choice(numbers)}"
        elif shape == 1:
            value = f"{key}=float:{rng.choice(floats)}"
        elif shape == 2:
            value = f"{key}=bool:{rng.choice(['true', 'false'])}"
        elif shape == 3:
            value = f"{key}=str:{rng.choice(['', 'space words', 'λ', 'a=b', 'quote\"'])}"
        elif shape == 4:
            value = ",".join([f"{key}=int:{rng.choice(numbers)}",
                              f"{rng.choice(keys)}=bool:{rng.choice(['true', 'false'])}"])
        elif shape == 5:
            value = f'"{key}=str:left,right",{rng.choice(keys)}=int:{rng.choice(numbers)}'
        elif shape == 6:
            value = rng.choice(["", "bad", "key", "=int:3", "key=", "key=wat:1",
                                "key=bool:True", "key=bool:0", "key=str:" + "s" * 128])
        elif shape == 7:
            value = "k" * rng.choice([127, 128, 129]) + "=int:7"
        elif shape == 8:
            value = f"{key}=int:{rng.choice(numbers)},{key}=float:{rng.choice(floats)}"
        elif shape == 9:
            value = rng.choice([f"a=bool:true,,b=int:2", f"a=int:1,", f",a=int:1",
                                f'a=str:"quoted,comma"', 'a=str:x"y,z'])
        elif shape == 10:
            value = f"{key}=float:{rng.choice(['0x.8p1', '0XFFp-2', '3.5e-2', '7.e+2', '.e2'])}"
        elif shape == 11:
            value = f"{key}=int:{rng.choice(['999999999999999999999999999999999999', '-99999999999999999999999999999999999'])}"
        elif shape == 12:
            value = f"{key}=str:" + rng.choice(["é" * 63, "é" * 64, "🙂" * 31, "🙂" * 32])
        else:
            value = f"{key}=float:{rng.choice(['nan', '-nan', '+inf', '-INF', '1e-4000'])}"
        values.append(value)
    return values


def compile_oracle(directory):
    arg_source = ARG_CPP.read_text(encoding="utf-8")
    common_source = COMMON_CPP.read_text(encoding="utf-8")
    helper = function_body(common_source, "bool string_parse_kv_override(")
    csv_parser = function_body(arg_source, "static std::vector<std::string> parse_csv_row(")
    struct = re.search(r"struct llama_model_kv_override\s*\{.*?\n    \};",
                       LLAMA_H.read_text(encoding="utf-8"), re.S).group(0)
    code = r'''#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
enum llama_model_kv_override_type { LLAMA_KV_OVERRIDE_TYPE_INT,
 LLAMA_KV_OVERRIDE_TYPE_FLOAT, LLAMA_KV_OVERRIDE_TYPE_BOOL, LLAMA_KV_OVERRIDE_TYPE_STR };
''' + struct + r'''
#define COM_ERR(...) do {} while (0)
bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
''' + helper + r'''
}
static std::vector<std::string> parse_csv_row(const std::string& input) {
''' + csv_parser + r'''
}
static std::string unhex(const std::string & line) {
    std::string value;
    for (size_t i = 0; i + 1 < line.size(); i += 2)
        value.push_back(static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16)));
    return value;
}
static std::string hex(const char * value) {
    static const char * d = "0123456789abcdef"; std::string out;
    for (const unsigned char * p = (const unsigned char *) value; *p; ++p) {
        out += d[*p >> 4]; out += d[*p & 15];
    }
    return out;
}
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string input = unhex(line); std::vector<llama_model_kv_override> values;
        bool ok = true;
        try { for (const auto & item : parse_csv_row(input))
            if (!string_parse_kv_override(item.c_str(), values)) { ok = false; break; }
        } catch (...) { ok = false; }
        if (!ok) { std::cout << "ERR\n"; continue; }
        std::cout << "OK";
        for (const auto & item : values) {
            std::cout << " O " << hex(item.key) << " ";
            switch (item.tag) {
            case LLAMA_KV_OVERRIDE_TYPE_INT: std::cout << "I " << item.val_i64; break;
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT:
                std::cout << "F ";
                if (std::isnan(item.val_f64)) std::cout << "nan";
                else if (std::isinf(item.val_f64)) std::cout << (std::signbit(item.val_f64) ? "-inf" : "inf");
                else std::cout << std::setprecision(17) << item.val_f64;
                break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL: std::cout << "B " << (item.val_bool ? 1 : 0); break;
            case LLAMA_KV_OVERRIDE_TYPE_STR: std::cout << "S " << hex(item.val_str); break;
            }
        }
        std::cout << '\n';
    }
}
'''
    binary = str(Path(directory) / "kv-override-oracle")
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
    with tempfile.TemporaryDirectory(prefix="llm-kv-override-") as directory:
        oracle = compile_oracle(directory)
        expected = subprocess.run([oracle], input="\n".join(x.encode().hex() for x in cases) + "\n",
                                  text=True, check=True, stdout=subprocess.PIPE).stdout.splitlines()
        pairs = " ".join("(" + json.dumps(value, ensure_ascii=False) + " " +
                         json.dumps(answer) + ")" for value, answer in zip(cases, expected))
        expression = r'''(let ((cases '(CASES)) (failures 0))
 (dolist (case cases)
  (let ((actual (condition-case nil
    (let* ((parsed (nl-llm-args-parse (list "--override-kv" (car case))))
           (items (plist-get parsed :kv_overrides)))
      (concat "OK" (mapconcat (lambda (item)
       (let ((type (aref item 1)) (value (aref item 2)))
        (concat " O " (mapconcat (lambda (char) (format "%02x" char))
         (string-to-list (encode-coding-string (aref item 0) 'utf-8-unix)) "") " "
         (cond ((equal type "int") (format "I %d" value))
               ((equal type "float")
                (format "F %s" (cond ((= value value) (format "%.17g" value))
                                      ((> value 0) "inf") ((< value 0) "-inf") (t "nan"))))
               ((equal type "bool") (format "B %d" (if value 1 0)))
               (t (concat "S " (mapconcat (lambda (char) (format "%02x" char))
                       (string-to-list (encode-coding-string value 'utf-8-unix)) ""))))))) items "")))
    (error "ERR"))))
   (unless (equal actual (cadr case))
    (setq failures (1+ failures))
    (when (<= failures 10) (princ (format "kv override mismatch value=%S expected=%s actual=%s\n"
                                           (car case) (cadr case) actual))))))
 (princ (format "kv_override_cases=%d seed=SEED failures=%d\n" (length cases) failures))
 (when (> failures 0) (kill-emacs 1)))'''
        expression = expression.replace("CASES", pairs).replace("SEED", str(args.seed))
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

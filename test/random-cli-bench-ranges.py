#!/usr/bin/env python3
"""Differentially test llama-bench parse_int_range against its C++ source."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SOURCE = Path("/tmp/llama-ref/tools/llama-bench/llama-bench.cpp")
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)


def extract_reference_function():
    source = REFERENCE_SOURCE.read_text(encoding="utf-8")
    start = source.index("static std::vector<int> parse_int_range(")
    opening = source.index("{", start)
    depth = 0
    for position in range(opening, len(source)):
        if source[position] == "{":
            depth += 1
        elif source[position] == "}":
            depth -= 1
            if depth == 0:
                return source[start:position + 1]
    raise RuntimeError("could not find end of reference parse_int_range")


def make_cases(seed, count):
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        shape = index % 8
        allow_negative = shape == 6 or (shape == 7 and rng.choice((True, False)))
        first = rng.randint(0, 24)
        if shape == 0:
            text = str(first)
        elif shape == 1:
            text = f"{first}-{first + rng.randint(0, 20)}"
        elif shape == 2:
            step = rng.randint(1, 7)
            text = f"{first}-{first + rng.randint(1, 40)}+{step}"
        elif shape == 3:
            multiplier = rng.randint(2, 5)
            text = f"{max(first, 1)}-{rng.randint(30, 800)}*{multiplier}"
        elif shape == 4:
            text = (f"{first},{first + rng.randint(1, 8)}-"
                    f"{first + rng.randint(10, 30)}+{rng.randint(1, 6)}")
        elif shape == 5:
            text = rng.choice(("", "abc", "1,,2", "1-3x", "1-2|1", "3-1+0"))
        elif shape == 6:
            first = -rng.randint(1, 12)
            text = f"{first}-{rng.randint(0, 20)}+{rng.randint(1, 4)}"
        else:
            text = rng.choice((f"{first}-{first + 20}*1", f"{first}-{first + 20}+0",
                               f"-{rng.randint(1, 12)}", f"{first},"))
        cases.append((text, allow_negative))
    return cases


def lisp_string(value):
    return json.dumps(value, ensure_ascii=True)


def compile_reference(directory):
    source = directory / "range-oracle.cpp"
    binary = directory / "range-oracle"
    source.write_text(
        "#include <iostream>\n#include <regex>\n#include <stdexcept>\n"
        "#include <string>\n#include <vector>\n" + extract_reference_function() + "\n"
        "int main() { std::string line; while (std::getline(std::cin, line)) { "
        "auto tab = line.find('\\t'); bool negative = line.substr(0, tab) == \"1\"; "
        "std::string value = line.substr(tab + 1); try { auto parsed = "
        "parse_int_range(value, negative); std::cout << \"OK\"; for (int v : parsed) "
        "std::cout << '\\t' << v; std::cout << '\\n'; } catch (...) { "
        "std::cout << \"ERR\\n\"; } } }\n", encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return binary


def reference_results(binary, cases):
    input_text = "".join(f"{int(negative)}\t{text}\n" for text, negative in cases)
    result = subprocess.run([str(binary)], input=input_text, text=True,
                            stdout=subprocess.PIPE, check=True)
    output = []
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        output.append((fields[0], fields[1:]))
    return output


def run_lisp(runner, cases):
    forms = []
    for text, negative in cases:
        optional = " t" if negative else ""
        forms.append(
            "(condition-case nil (let ((v (nl-llm-cli-bench-parse-int-range "
            + lisp_string(text) + optional + "))) (princ \"CASE\\tOK\") "
            "(dolist (n v) (princ (format \"\\t%d\" n))) (princ \"\\n\")) "
            "(error (princ \"CASE\\tERR\\n\")))")
    source = ("(load-file " + lisp_string(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" +
              "\n".join(forms) + "\n")
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(source)
        file.flush()
        if Path(runner).name == "nelisp":
            command = [runner, "--load", file.name]
        else:
            command = [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                       "-l", file.name]
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    output = []
    for line in result.stdout.splitlines():
        if line.startswith("CASE\t"):
            fields = line.split("\t")
            output.append((fields[1], fields[2:]))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=125)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    with tempfile.TemporaryDirectory(prefix="llm-range-oracle-") as temp:
        binary = compile_reference(Path(temp))
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases)
            expected = reference_results(binary, cases)
            actual = run_lisp(args.runner, cases)
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)}, got {len(actual)}")
            failures = [(index, cases[index], want, got)
                        for index, (want, got) in enumerate(zip(expected, actual))
                        if want != got]
            total += len(cases)
            mismatches += len(failures)
            print(f"bench_range_cases={len(cases)} seed={seed} mismatches={len(failures)}")
            for index, case, want, got in failures[:3]:
                print(f"  case={index} input={case!r} expected={want} actual={got}")
    print(f"bench_range_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

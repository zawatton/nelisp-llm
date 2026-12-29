#!/usr/bin/env python3
"""Differentially test llama-bench sample aggregation against b13726."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/llama-bench/llama-bench.cpp")
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)


def extract(name):
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index(name)
    opening = source.index("{", start)
    depth = 0
    for pos in range(opening, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if not depth:
                return source[start:pos + 1]
    raise RuntimeError(f"cannot find closing brace for {name}")


def make_cases(seed, count):
    rng = random.Random(seed)
    output = []
    for i in range(count):
        shape = i % 8
        length = (0, 1, 2, 3, 7, 16, 31, 64)[shape]
        if shape == 7:
            length = rng.randint(32, 128)
        samples = [rng.randint(1, 10**9) for _ in range(length)]
        if shape == 2 and samples:
            samples = [samples[0]] * length
        elif shape == 3 and samples:
            samples = [1] + samples[1:]
        elif shape == 4 and samples:
            samples = [10**9] + samples[1:]
        tokens = rng.choice((0, 1, 2, 16, 128, 2048))
        output.append((samples, tokens))
    return output


def compile_reference(directory):
    binary = directory / "stats-oracle"
    code = ("#include <cmath>\n#include <cstdint>\n#include <iomanip>\n#include <iostream>\n"
            "#include <numeric>\n#include <vector>\n"
            + extract("template <typename T> static T avg(") + "\n"
            + extract("template <typename T> static T stdev(") + "\n"
            + "int main(){ std::cout<<std::setprecision(17); size_t n; uint64_t tokens; while(std::cin>>n>>tokens){"
            "std::vector<uint64_t> s(n); for(auto &x:s)std::cin>>x;"
            "std::vector<double> ts; for(auto x:s)ts.push_back(1e9*tokens/x);"
            "std::cout<<avg(s)<<' '<<stdev(s)<<' '<<avg(ts)<<' '<<stdev(ts)<<'\\n';}}\n")
    path = directory / "stats-oracle.cpp"
    path.write_text(code, encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O2", str(path), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return binary


def ref_results(binary, cases):
    text = "".join(f"{len(samples)} {tokens} " +
                   " ".join(map(str, samples)) + "\n"
                   for samples, tokens in cases)
    result = subprocess.run([str(binary)], input=text, text=True,
                            stdout=subprocess.PIPE, check=True)
    return [tuple(map(float, line.split())) for line in result.stdout.splitlines()]


def run_lisp(runner, cases):
    forms = []
    for samples, tokens in cases:
        values = "(" + " ".join(map(str, samples)) + ")"
        forms.append(
            f"(let ((r (nl-llm-cli-bench-summarize '{values} {tokens}))) "
            "(princ (format \"CASE\\t%d\\t%d\\t%.17g\\t%.17g\\n\" "
            "(plist-get r :avg-ns) (plist-get r :stddev-ns) "
            "(plist-get r :avg-ts) (plist-get r :stddev-ts))))")
    source = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" +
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
            output.append(tuple(map(float, fields[1:])))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=125)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    with tempfile.TemporaryDirectory(prefix="llm-bench-stats-") as temp:
        binary = compile_reference(Path(temp))
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases)
            expected = ref_results(binary, cases)
            actual = run_lisp(args.runner, cases)
            failures = []
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)} rows, got {len(actual)}")
            for index, (want, got) in enumerate(zip(expected, actual)):
                if (int(want[0]) != int(got[0]) or int(want[1]) != int(got[1]) or
                        any(abs(a - b) > max(1e-7, abs(a) * 1e-12)
                            for a, b in zip(want[2:], got[2:]))):
                    failures.append((index, cases[index], want, got))
            total += len(cases)
            mismatches += len(failures)
            print(f"bench_stats_cases={len(cases)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:3]:
                print(f"  case={failure[0]} input={failure[1]!r} expected={failure[2]} actual={failure[3]}")
    print(f"bench_stats_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

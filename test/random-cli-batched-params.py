#!/usr/bin/env python3
"""Compare batched-bench parameter results to common_params_parse."""

import argparse
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path("/tmp/llama-ref")
SEEDS = (552743, 655817, 823123, 991073, 1234567,
         2345671, 3456787, 4567891, 5678903, 6789019)
PROGRAM = "llama-batched-bench"


def generated_names(parameter):
    """Read option aliases from the generated source table."""
    source = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
    body = source.split("(defconst nl-llm-args-option-table", 1)[1].split(
        "(defconst nl-llm-args-program-option-names", 1)[0]
    for line in body.splitlines():
        if not line.lstrip().startswith("(:names "):
            continue
        if f":parameter :{parameter} " not in line:
            continue
        programs = re.search(r":programs (\([^)]*\))", line)
        if programs and f'"{PROGRAM}"' in programs.group(1):
            names = re.search(r":names \(([^)]*)\)", line)
            return re.findall(r'"([^\"]+)"', names.group(1))
    raise RuntimeError(f"generated row missing for {parameter}")


def compile_probe(directory):
    source = directory / "batched-params-probe.cpp"
    binary = directory / "batched-params-probe"
    source.write_text(r'''#include "arg.h"
#include "common.h"
#include <iostream>
static void emit(const std::vector<int> & v) {
    std::cout << '[';
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << v[i];
    }
    std::cout << ']';
}
int main(int argc, char ** argv) {
    common_params p;
    if (!common_params_parse(argc, argv, p, LLAMA_EXAMPLE_BENCH)) return 2;
    std::cout << "{\"n_pp\":"; emit(p.n_pp);
    std::cout << ",\"n_tg\":"; emit(p.n_tg);
    std::cout << ",\"n_pl\":"; emit(p.n_pl);
    std::cout << ",\"pps\":" << (p.is_pp_shared ? "true" : "false");
    std::cout << ",\"tgs\":" << (p.is_tg_separate ? "true" : "false");
    std::cout << ",\"jsonl\":" << (p.batched_bench_output_jsonl ? "true" : "false");
    std::cout << ",\"batch\":" << p.n_batch << ",\"ubatch\":" << p.n_ubatch;
    std::cout << ",\"gpu\":" << p.n_gpu_layers;
    std::cout << ",\"threads\":" << p.cpuparams.n_threads << "}\n";
}
''', encoding="utf-8")
    command = ["g++", "-std=c++17", "-O1",
               "-I" + str(REFERENCE / "common"),
               "-I" + str(REFERENCE / "include"),
               "-I" + str(REFERENCE / "ggml/include"), str(source),
               "-L" + str(REFERENCE / "build/bin"),
               "-Wl,-rpath," + str(REFERENCE / "build/bin"),
               "-lllama-common", "-lllama", "-lggml", "-lggml-base",
               "-o", str(binary)]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return binary


def make_cases(seed, count):
    rng = random.Random(seed)
    rows = []
    number_shapes = ((1,), (1, 2), (0, -1, 4), (8, 8), (32, 512, 2048))
    scalar_shapes = (1, 2, 8, 32, 512, -1, 0)
    for _ in range(count):
        prompt = rng.choice(number_shapes)
        generation = rng.choice(number_shapes)
        parallel = rng.choice(number_shapes)
        argv = ["-m", "fake.gguf", "-npp", ",".join(map(str, prompt)),
                "-ntg", ",".join(map(str, generation)),
                "-npl", ",".join(map(str, parallel)),
                "-b", str(rng.choice(scalar_shapes)),
                "-ub", str(rng.choice(scalar_shapes)),
                "-ngl", str(rng.choice((-1, 0, 1, 8, 32))),
                "-t", str(rng.choice((1, 2, 4, 8, 32)))]
        pps = bool(rng.randrange(2))
        tgs = bool(rng.randrange(2))
        if pps:
            argv.append("-pps")
        if tgs:
            argv.append("-tgs")
        output = rng.choice(("md", "jsonl"))
        argv.extend(("--output-format", output))
        rows.append((argv, pps, tgs, output == "jsonl"))
    return rows


def lisp_value(value):
    return json.dumps(value, ensure_ascii=True)


def lisp_run(runner, cases):
    encoded = "(" + " ".join("(" + " ".join(map(lisp_value, case[0])) + ")"
                            for case in cases) + ")"
    form = r'''(let ((cases 'CASES))
  (dolist (argv cases)
    (let ((p (nl-llm-args-parse argv "llama-batched-bench")))
      (princ (format "%s|%s|%s|%d|%d|%d|%s|%s|%s|%s\n"
                     (mapconcat #'number-to-string (plist-get p :n_pp) ",")
                     (mapconcat #'number-to-string (plist-get p :n_tg) ",")
                     (mapconcat #'number-to-string (plist-get p :n_pl) ",")
                     (if (plist-get p :is_pp_shared) 1 0)
                     (if (plist-get p :is_tg_separate) 1 0)
                     (if (plist-get p :batched_bench_output_jsonl) 1 0)
                     (plist-get p :n_batch) (plist-get p :n_ubatch)
                     (plist-get p :n_gpu_layers) (plist-get p :cpuparams_n_threads))))))
'''.replace("CASES", encoded)
    script = (";; -*- lexical-binding: t; -*-\n(load-file "
              + json.dumps(str(ROOT / "lisp/nl-llm-args.el")) + ")\n" + form)
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                         "-l", file.name])
        result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return [line for line in result.stdout.splitlines() if "|" in line]


def reference_run(binary, cases):
    values = []
    for argv, *_ in cases:
        result = subprocess.run([str(binary), *argv], text=True,
                                capture_output=True)
        if result.returncode:
            raise RuntimeError(f"reference rejected {argv}: {result.stderr[-300:]}")
        row = json.loads(result.stdout)
        values.append("|".join((
            ",".join(map(str, row["n_pp"])),
            ",".join(map(str, row["n_tg"])),
            ",".join(map(str, row["n_pl"])),
            str(int(row["pps"])), str(int(row["tgs"])), str(int(row["jsonl"])),
            str(row["batch"]), str(row["ubatch"]), str(row["gpu"]),
            str(row["threads"]))))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    for name in ("n_pp", "n_tg", "n_pl", "is_pp_shared", "is_tg_separate",
                 "batched_bench_output_jsonl", "n_batch", "n_ubatch",
                 "n_gpu_layers", "cpuparams_n_threads"):
        generated_names(name)
    mismatches = total = 0
    with tempfile.TemporaryDirectory(prefix="llm-batched-params-") as directory:
        binary = compile_probe(Path(directory))
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases)
            expected = reference_run(binary, cases)
            actual = lisp_run(args.runner, cases)
            failures = [(i, x, y) for i, (x, y) in
                        enumerate(zip(expected, actual)) if x != y]
            if len(expected) != len(actual):
                failures.append((-1, len(expected), len(actual)))
            mismatches += len(failures)
            total += len(cases)
            print(f"batched_params_cases={len(cases)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:3]:
                print(f"  case={failure[0]} expected={failure[1]} actual={failure[2]}")
    print(f"batched_params_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

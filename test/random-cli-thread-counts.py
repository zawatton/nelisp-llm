#!/usr/bin/env python3
"""Compare thread postprocessing to libstdc++ hardware_concurrency()."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)
OPTIONS = (
    ("n_threads", ("--threads", "-t")),
    ("n_threads_batch", ("--threads-batch", "-tb")),
    ("spec_draft_threads", ("--spec-draft-threads", "-td", "--threads-draft")),
    ("spec_draft_threads_batch",
     ("--spec-draft-threads-batch", "-tbd", "--threads-batch-draft")),
)
VALUES = (-999, -64, -4, -2, -1, 0, 1, 2, 3, 8, 64, 1024)
KEYS = tuple(key for key, _ in OPTIONS)


def reference_count(directory):
    source = directory / "thread-count.cpp"
    binary = directory / "thread-count"
    source.write_text(
        "#include <iostream>\n#include <thread>\n"
        "int main() { std::cout << std::thread::hardware_concurrency(); }\n",
        encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", str(source), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return int(subprocess.run([str(binary)], check=True, text=True,
                              stdout=subprocess.PIPE).stdout)


def make_cases(seed, count, hardware):
    rng = random.Random(seed)
    result = []
    for index in range(count):
        shape = index % 5
        if shape == 0:
            choices = [rng.randrange(len(OPTIONS))]
        elif shape == 1:
            choices = rng.sample(range(len(OPTIONS)), 2)
        elif shape == 2:
            choices = list(range(len(OPTIONS)))
            rng.shuffle(choices)
        elif shape == 3:
            repeated = rng.randrange(len(OPTIONS))
            choices = [repeated, repeated, rng.randrange(len(OPTIONS))]
        else:
            choices = [rng.randrange(len(OPTIONS)) for _ in range(rng.randrange(2, 5))]
        argv = []
        expected = {key: -999 for key in KEYS}
        for choice in choices:
            key, aliases = OPTIONS[choice]
            value = rng.choice(VALUES)
            argv.extend((rng.choice(aliases), str(value)))
            expected[key] = hardware if value <= 0 else value
        result.append((argv, expected))
    return result


def lisp_string(value):
    return json.dumps(value)


def run_lisp(runner, cases):
    forms = []
    for argv, _ in cases:
        args = " ".join(lisp_string(value) for value in argv)
        forms.append(
            "(let ((p (nl-llm-args-parse '(" + args + ")))) "
            "(princ (format \"%d\\t%d\\t%d\\t%d\\n\" "
            + " ".join("(or (plist-get p :" + key + ") -999)" for key in KEYS)
            + ")))" )
    program = (";;; -*- lexical-binding: t; -*-\n(progn\n"
               + f'(load-file "{ROOT / "lisp/nl-llm-args.el"}")\n'
               + "\n".join(forms) + "\nnil)\n")
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as source:
        source.write(program)
        source.flush()
        result = subprocess.run(
            [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "--load", source.name],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return [line for line in result.stdout.splitlines()
            if not line.startswith("Loading ") and line != "nil"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--cases", type=int, default=125)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llm-thread-count-") as temporary:
        hardware = reference_count(Path(temporary))
        total = 0
        failures = 0
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases, hardware)
            actual = run_lisp(args.runner, cases)
            expected = ["\t".join(str(case[key]) for key in KEYS) for _, case in cases]
            mismatches = [(index, want, got)
                          for index, (want, got) in enumerate(zip(expected, actual))
                          if want != got]
            if len(actual) != len(expected):
                raise SystemExit(f"seed={seed}: expected {len(expected)} rows, got {len(actual)}")
            failures += len(mismatches)
            total += len(cases)
            print(f"thread_count_cases={len(cases)} seed={seed} "
                  f"reference_hardware_concurrency={hardware} mismatches={len(mismatches)}")
            for index, want, got in mismatches[:3]:
                print(f"  case={index} expected={want!r} actual={got!r}")
        print(f"thread_count_total={total} mismatches={failures}")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

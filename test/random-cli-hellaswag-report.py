#!/usr/bin/env python3
"""Compare HellaSwag cumulative Wilson output to perplexity.cpp formulas."""

import argparse
import math
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537)
Z = 1.95996398454


def cases_for(seed, count):
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        n = rng.choice((1, 2, 3, 10, 31, 99, 1000)) if index % 5 == 0 else rng.randrange(1, 300)
        shape = index % 8
        if shape == 0:
            values = [False] * n
        elif shape == 1:
            values = [True] * n
        elif shape == 2:
            values = [i % 2 == 0 for i in range(n)]
        elif shape == 3:
            values = [i == n - 1 for i in range(n)]
        elif shape == 4:
            values = [i == 0 for i in range(n)]
        elif shape == 5:
            values = [rng.random() < 0.05 for _ in range(n)]
        elif shape == 6:
            values = [rng.random() < 0.95 for _ in range(n)]
        else:
            values = [bool(rng.getrandbits(1)) for _ in range(n)]
        cases.append(values)
    return cases


def expected_lines(values):
    correct = 0
    lines = []
    for done, result in enumerate(values, 1):
        correct += int(result)
        frequency = correct / done
        z = Z * Z / done
        confidence = z * math.sqrt(done * (4.0 * frequency * (1.0 - frequency) + z)) / (Z + Z)
        lower = (frequency + z * 0.5 - confidence) / (1.0 + z)
        upper = (frequency + z * 0.5 + confidence) / (1.0 + z)
        lines.append(f"{done}\t{frequency * 100.0:.8f}%\t[{lower * 100.0:.4f}%, {upper * 100.0:.4f}%]")
    return lines


def run_lisp(runner, cases):
    forms = []
    for values in cases:
        tasks = " ".join("(list :correct " + ("t" if value else "nil") + ")"
                         for value in values)
        forms.append(
            "(mapc #'princ (plist-get (nl-llm-cli-hellaswag-report (list "
            + tasks + ")) :lines))")
    program = (";;; -*- lexical-binding: t; -*-\n(progn\n"
               + f'(load-file "{ROOT / "lisp/nl-llm-cli.el"}")\n'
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
    total = 0
    for seed in map(int, args.seeds.split(",")):
        cases = cases_for(seed, args.cases)
        expected = [line for values in cases for line in expected_lines(values)]
        actual = run_lisp(args.runner, cases)
        if expected != actual:
            for index, (ref, got) in enumerate(zip(expected, actual)):
                if ref != got:
                    raise SystemExit(f"seed={seed} line={index} ref={ref!r} lisp={got!r}")
            raise SystemExit(f"seed={seed}: expected {len(expected)} lines, got {len(actual)}")
        total += len(cases)
        print(f"hellaswag_report_cases={len(cases)} seed={seed} mismatches=0")
    print(f"hellaswag_report_total={total} mismatches=0")


if __name__ == "__main__":
    main()

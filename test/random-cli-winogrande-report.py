#!/usr/bin/env python3
"""Compare WinoGrande rows and final threshold to perplexity.cpp arithmetic."""

import argparse
import random
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def generated_cases(seed, count):
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        n = rng.choice((1, 2, 3, 99, 100, 101)) if index % 4 == 0 else rng.randrange(1, 30)
        tasks = []
        for _ in range(n):
            first = f32(rng.uniform(-5.0, 5.0))
            second = f32(rng.uniform(-5.0, 5.0))
            predicted = 1 if first > second else 2
            answer = predicted if rng.random() < 0.5 else 3 - predicted
            tasks.append((first, second, answer, predicted == answer))
        cases.append(tasks)
    return cases


def lisp_number(value):
    text = format(value, ".17g")
    return text if "." in text or "e" in text else text + ".0"


def expected_lines(tasks):
    done = len(tasks)
    correct = 0
    lines = []
    for index, (first, second, answer, is_correct) in enumerate(tasks, 1):
        correct += int(is_correct)
        predicted = 1 if first > second else 2
        lines.append(f"{index}\t{100.0 * correct / index:.4f}\t{first:10.6f}  {second:10.6f}  {predicted}  {answer}")
    if done >= 100:
        probability = f32(f32(float(correct)) / done)
        complement = f32(1.0 - probability)
        product = f32(probability * complement)
        variance = f32(product / (done - 1))
        sigma = f32(100.0 * f32(variance ** 0.5))
        percent = f32(100.0 * probability)
        lines.append(f"Final Winogrande score({done} tasks): {percent:.4f} +/- {sigma:.4f}")
    return lines


def run_lisp(runner, cases):
    forms = []
    for tasks in cases:
        rows = []
        for first, second, answer, correct in tasks:
            rows.append(
                "(list :correct " + ("t" if correct else "nil")
                + f" :answer {answer} :scores (list (list :selection-score {lisp_number(first)})"
                + f" (list :selection-score {lisp_number(second)})))")
        forms.append(
            "(let ((summary (nl-llm-cli-winogrande-report (list " + " ".join(rows) + ")))) "
            "(mapc #'princ (plist-get summary :lines)) "
            "(when (plist-get summary :final-result) (princ (plist-get summary :final-result))))")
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
        cases = generated_cases(seed, args.cases)
        expected = [line for tasks in cases for line in expected_lines(tasks)]
        actual = run_lisp(args.runner, cases)
        if expected != actual:
            for index, (ref, got) in enumerate(zip(expected, actual)):
                if ref != got:
                    raise SystemExit(f"seed={seed} line={index} ref={ref!r} lisp={got!r}")
            raise SystemExit(f"seed={seed}: expected {len(expected)} lines, got {len(actual)}")
        total += len(cases)
        print(f"winogrande_report_cases={len(cases)} seed={seed} mismatches=0")
    print(f"winogrande_report_total={total} mismatches=0")


if __name__ == "__main__":
    main()

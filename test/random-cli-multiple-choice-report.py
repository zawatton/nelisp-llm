#!/usr/bin/env python3
"""Compare multiple-choice aggregate lines against b13726 source arithmetic."""

import argparse
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def lisp_task(correct, choices):
    return f"(list :correct {'t' if correct else 'nil'} :scores (make-list {choices} nil))"


def generated_cases(seed, count):
    rng = random.Random(seed)
    results = []
    for index in range(count):
        task_count = rng.choice((2, 3, 4, 10, 31, 99)) if index % 4 == 0 else rng.randrange(2, 40)
        shape = index % 8
        tasks = []
        for task in range(task_count):
            if shape == 0:
                correct = False
            elif shape == 1:
                correct = True
            elif shape == 2:
                correct = task % 2 == 0
            elif shape == 3:
                correct = task == task_count - 1
            elif shape == 4:
                correct = task == 0
            else:
                correct = bool(rng.getrandbits(1))
            if shape == 5:
                choices = 2
            elif shape == 6:
                choices = 10
            elif shape == 7:
                choices = 2 + task % 9
            else:
                choices = rng.randrange(2, 11)
            tasks.append((correct, choices))
        results.append(tasks)
    return results


def expected_lines(tasks):
    done = len(tasks)
    correct = sum(1 for result, _choices in tasks if result)
    answer_count = sum(choices for _result, choices in tasks)
    lines = [f"{index}\t{100.0 * sum(1 for result, _ in tasks[:index] if result) / index:.8f}"
             for index in range(1, done + 1)]
    accuracy = f32(f32(float(correct)) / done)
    chance = f32(f32(float(done)) / answer_count)

    def error_percent(probability):
        complement = f32(1.0 - probability)
        product = f32(probability * complement)
        variance = f32(product / (done - 1))
        deviation = f32(math.sqrt(variance))
        return f32(100.0 * deviation)

    lines.insert(0, f"Final result: {f32(100.0 * accuracy):.4f} +/- {error_percent(accuracy):.4f}")
    lines.insert(1, f"Random chance: {f32(100.0 * chance):.4f} +/- {error_percent(chance):.4f}")
    return lines


def run_lisp(runner, cases):
    forms = []
    for tasks in cases:
        result_list = " ".join(lisp_task(*task) for task in tasks)
        forms.append(
            "(let ((summary (nl-llm-cli-multiple-choice-report (list " + result_list + ")))) "
            "(princ (plist-get summary :final-result)) "
            "(princ (plist-get summary :random-chance)) "
            "(mapc #'princ (plist-get summary :progress)))")
    program = (";;; -*- lexical-binding: t; -*-\n(progn\n"
               + f'  (load-file "{ROOT / "lisp/nl-llm-cli.el"}")\n'
               + "\n".join(forms) + "\nnil)\n")
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as source:
        source.write(program)
        source.flush()
        result = subprocess.run(
            [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
             "--load", source.name],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    lines = result.stdout.splitlines()
    # load-file emits a source notice on Emacs; it's not a report line.
    lines = [line for line in lines
             if not line.startswith("Loading ") and line != "nil"]
    return lines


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
        print(f"multiple_choice_report_cases={len(cases)} seed={seed} mismatches=0")
    print(f"multiple_choice_report_total={total} mismatches=0")


if __name__ == "__main__":
    main()

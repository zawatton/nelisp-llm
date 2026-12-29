#!/usr/bin/env python3
"""Compare the llama-eval Wilson interval over varied count and z shapes."""

import argparse
import math
import random
import struct
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537)


def reference(correct, total, z=1.96):
    """Port of wilson_interval from the pinned llama-eval.py reference."""
    if total == 0:
        return 0.0, 1.0
    p = correct / total
    z2 = z * z / total
    center = (p + z2 / 2) / (1 + z2)
    margin = z * math.sqrt((p * (1 - p) + z2 / 4) / total) / (1 + z2)
    return center - margin, center + margin


def cases(seed, count):
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        shape = index % 8
        if shape == 0:
            total, correct, z = 0, 0, 1.96
        elif shape == 1:
            total, correct, z = rng.randrange(1, 10**6), 0, 1.96
        elif shape == 2:
            total = rng.randrange(1, 10**6)
            correct, z = total, 1.96
        elif shape == 3:
            total = rng.randrange(1, 10**6)
            correct, z = rng.randrange(total + 1), 1.96
        elif shape == 4:
            total = rng.choice((1, 2, 3, 10, 100, 10000))
            correct, z = rng.randrange(total + 1), rng.choice((0.0, 0.5, 1.0))
        elif shape == 5:
            total = rng.randrange(10**6, 2**31)
            correct = rng.choice((0, 1, total // 2, total - 1, total))
            z = rng.uniform(0.01, 4.0)
        elif shape == 6:
            total = rng.randrange(1, 2**31)
            correct = rng.randrange(total + 1)
            z = 1.96
        else:
            total = rng.choice((1, 2, 7, 31, 2**31 - 1))
            correct = rng.randrange(total + 1)
            z = rng.choice((0.0, 1.0, 1.959963984540054, 3.2905267314919255))
        rows.append((correct, total, z))
    return rows


def lisp_number(value):
    if not isinstance(value, float):
        return str(value)
    text = format(value, ".17g")
    return text if "." in text or "e" in text else text + ".0"


def run_lisp(runner, rows):
    lisp_rows = " ".join("(" + " ".join(lisp_number(v) for v in row) + ")"
                         for row in rows)
    expression = (
        f'(progn (load-file "{ROOT / "lisp/nl-llm-cli.el"}") '
        f"(dolist (row '({lisp_rows})) "
        "(let ((pair (nl-llm-cli-wilson-interval (nth 0 row) (nth 1 row) "
        "(nth 2 row)))) "
        "(princ (format \"%.17g %.17g\\n\" (car pair) (cadr pair))))))"
    )
    result = subprocess.run(
        [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "--eval", expression],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    lines = result.stdout.splitlines()
    if "nelisp" in Path(runner).name.lower() and lines and lines[-1] == "nil":
        lines.pop()
    values = []
    for line in lines:
        pair = line.split()
        if len(pair) == 2:
            values.append((float(pair[0]), float(pair[1])))
    if len(values) != len(rows):
        raise RuntimeError(f"expected {len(rows)} output rows, got {len(values)}: {result.stdout[-500:]}")
    return values


def same_bits(left, right):
    return struct.pack("<d", left) == struct.pack("<d", right)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    total_cases = 0
    for seed in map(int, args.seeds.split(",")):
        rows = cases(seed, args.cases)
        actual = run_lisp(args.runner, rows)
        for index, (row, pair) in enumerate(zip(rows, actual)):
            expected = reference(*row)
            if not all(same_bits(a, b) for a, b in zip(expected, pair)):
                raise SystemExit(f"seed={seed} case={index} input={row} ref={expected} lisp={pair}")
        total_cases += len(rows)
        print(f"wilson_cases={len(rows)} seed={seed} mismatches=0")
    print(f"wilson_total={total_cases} mismatches=0")


if __name__ == "__main__":
    main()

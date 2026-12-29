#!/usr/bin/env python3
"""Compare every advertised numeric option with llama-cli across input shapes."""

import argparse
import importlib.machinery
import json
import os
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ["LLAMA_CLI_REF"])
GENERATOR = importlib.machinery.SourceFileLoader(
    "cli_option_generator", str(ROOT / "test/generate-cli-options.py")).load_module()


def values(kind, rng):
    """Return values from syntactically and semantically distinct shapes."""
    if kind == "token-bias":
        return [
            lambda: f"{rng.randrange(-2**31, 2**31)}{rng.choice(['+', '-'])}{rng.uniform(-100, 100):.6g}",
            lambda: rng.choice(["1+0", "1-0", "0+1e-6", "7-2.5tail",
                                "-4+inf", "9-nan", "2147483647+3.25"]),
            lambda: rng.choice(["", "bad", "1", "1x2", "1*3", "+-1", "1+",
                                "2147483648+1", "-2147483649-1"]),
            lambda: f" {rng.randrange(-1000, 1000)} {rng.choice(['+', '-'])} {rng.randrange(100)} suffix",
            lambda: rng.choice(["1 +2", "1 -2", "1+ 2", "1- 2", "1++2", "1--2"]),
            lambda: rng.choice(["2+1e", "2+0x1p2", "2+3e", "2+0x1.8p1junk", "2+nan(payload)"]),
            lambda: rng.choice(["1.5+2", "0x10+2", "999999999999999999999+2", "1\n+2"]),
        ]
    if kind == "float":
        return [
            lambda: f"{rng.uniform(-1e6, 1e6):.{rng.randrange(1, 10)}g}",
            lambda: f"{rng.uniform(-1e30, 1e30):.{rng.randrange(1, 9)}e}tail",
            lambda: rng.choice([".5", "1.", "1e", "1e+", ".", "--1", " "]),
            lambda: rng.choice(["0", "-0", "+0.0", "nan", "-inf", "+infinity"]),
            lambda: rng.choice(["3.4028234e38", "3.4028235e38", "1e39",
                                "1e-37", "1e-38", "1e-45", "1e-46"]),
            lambda: f"  {rng.choice(['+', '-'])}{rng.randrange(1, 10**9)}.{rng.randrange(10**8)}suffix",
            lambda: f"{rng.randrange(10**8)}e{rng.randrange(-50, 50)}rest",
            lambda: f"{rng.choice(['', '+', '-'])}{rng.randrange(10**10)}",
            lambda: rng.choice(["0x1p2", "-0x1.8p+1tail", "0x1e", "0x.p3"]),
        ]
    return [
        lambda: str(rng.choice([-1, 0, 1, 2, 64, 511, 512, 1024])),
        lambda: rng.choice(["", "bad", ".", "1e2", "--1", "++3"]),
        lambda: str(rng.randrange(-2**31 - 2, 2**31 + 3)),
        lambda: rng.choice(["2147483647", "2147483648", "-2147483648",
                            "-2147483649", "18446744073709551615",
                            "18446744073709551616"]),
        lambda: f"{rng.randrange(-100, 100)}tail",
        lambda: f"  {rng.choice(['+', '-'])}{rng.randrange(10000)}suffix",
        lambda: rng.choice(["-0", "+0", "0007", "  9", "9 "]),
        lambda: str(rng.randrange(0, 1025)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    help_text = GENERATOR.reference_output(REFERENCE, "--help")
    numeric_kinds = GENERATOR.reference_numeric_kinds()
    validators = GENERATOR.reference_custom_validators()
    rows = GENERATOR.options_from_help(help_text)
    options = []
    for names, _, _ in rows:
        kind = next((numeric_kinds[name] for name in names
                     if name in numeric_kinds), None)
        if kind:
            options.append((names[0], kind))
        elif next((validators[name] for name in names if name in validators), None) == "token-bias":
            options.append((names[0], "token-bias"))
    if not options:
        raise SystemExit("reference help had no numeric options")

    rng = random.Random(args.seed)
    cases = []
    for _ in range(args.cases):
        option, kind = rng.choice(options)
        shape = rng.choice(values(kind, rng))
        if option in {"-ncmoe", "--n-cpu-moe", "-ncffn", "--n-cpu-ffn",
                      "--spec-draft-n-cpu-moe",
                      "--spec-draft-ncmoe", "--n-cpu-moe-draft"}:
            value = rng.choice(["-1", "0", "1", "2", "64", "512", "1024",
                                "4096", "bad", "1tail"])
        else:
            value = shape()
        argv = [option, value]
        if option == "--control-vector-layer-range":
            argv.append(shape())
        cases.append((argv, kind))

    expected = []
    for argv, _ in cases:
        result = subprocess.run([str(REFERENCE), *argv, "--help"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, check=False)
        expected.append(result.returncode == 0)
    entries = " ".join(
        "(" + "(" + " ".join(json.dumps(arg) for arg in argv) + ") . "
        + ("t" if accepted else "nil") + ")"
        for (argv, _), accepted in zip(cases, expected))
    expression = (
        "(let ((cases '(" + entries + ")) (failures 0)) "
        "(dolist (case cases) "
        "(let ((accepted (condition-case nil "
        "(progn (nl-llm-args-parse (car case)) t) (error nil)))) "
        "(unless (eq accepted (cdr case)) "
        "(setq failures (1+ failures)) "
        "(princ (format \"mismatch argv=%S expected=%S actual=%S\\n\" "
        "(car case) (cdr case) accepted))))) "
        "(princ (format \"numeric_cases=%d options=%d seed=%d failures=%d\\n\" "
        f"(length cases) {len(options)} {args.seed} failures)) "
        "(when (> failures 0) (kill-emacs 1)))")
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("LLAMA_ARG_")}
    result = subprocess.run(
        [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "--eval", "(require 'nl-llm-args)", "--eval", expression],
        env=environment, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare randomized option acceptance with the pinned llama-cli."""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("LLAMA_CLI_REF", "/tmp/llama-ref/build/bin/llama-cli"))
SEED = 104743


def elisp_string(value):
    return json.dumps(value, ensure_ascii=True)


def cpu_range_value(randomizer):
    shape = randomizer.randrange(8)
    endpoint = lambda: randomizer.choice([
        "", "0", "1", "4", "511", "512", "+2", "-0", "-1", "2tail",
        " 3", "\t7", "999999999999999999999999", "x", "π"])
    if shape == 0:
        return randomizer.choice(["-", "--", "-1", "-511", "0-", "511-"])
    if shape == 1:
        return endpoint() + "-" + endpoint()
    if shape == 2:
        return randomizer.choice(["1-2,3", "1-2,abc", "0-3,4-7", "1-2x"])
    if shape == 3:
        return randomizer.choice(["3--4", "1--", "--2", "1-2-3", "--", "---"])
    if shape == 4:
        return randomizer.choice([" 1- 2", "+1-+2", "\t3-4", "3-\t4", "  -  "])
    if shape == 5:
        return randomizer.choice(["4-2", "511-511", "512-512", "999-999"])
    if shape == 6:
        return "".join(randomizer.choice("0123456789+-x, \t")
                       for _ in range(randomizer.randrange(0, 18)))
    return randomizer.choice(["0x10-20", "01-0002", "-999-4", "4--0", "1-2z"])


def cpu_mask_value(randomizer):
    alphabet = "0123456789abcdefABCDEF"
    shape = randomizer.randrange(9)
    if shape == 0:
        return ""
    if shape == 1:
        return "0x" + "".join(randomizer.choice(alphabet)
                              for _ in range(randomizer.randrange(0, 140)))
    if shape == 2:
        return "".join(randomizer.choice(alphabet)
                       for _ in range(randomizer.choice([1, 2, 31, 32, 127, 128, 129, 256])))
    if shape == 3:
        length = randomizer.choice([1, 8, 127, 128, 129, 140])
        text = "".join(randomizer.choice(alphabet) for _ in range(length))
        position = randomizer.randrange(min(length, 128))
        return text[:position] + "z" + text[position + 1:]
    if shape == 4:
        return randomizer.choice(["0Xff", "0xg", "g", "0x-1", "0 x", "0x "])
    if shape == 5:
        return "".join(randomizer.choice(alphabet + "gZx, ")
                       for _ in range(randomizer.randrange(0, 180)))
    if shape == 6:
        return "".join(randomizer.choice(alphabet) for _ in range(128)) + "!ignored"
    if shape == 7:
        return "0x" + "f" * 128 + "xignored"
    return randomizer.choice(["0", "00", "deadbeef", "0xDEADBEEF", "x0x1"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    randomizer = random.Random(args.seed)
    cases = []
    for _ in range(args.cases):
        family = randomizer.randrange(23)
        if family == 0:
            value = randomizer.choice(["-1", "0", "1", "2", "8", "64", "bad"])
            argv = ["--threads", value]
        elif family == 1:
            value = randomizer.choice(["0", "1", "16", "256", "4096", "bad"])
            argv = ["--ctx-size", value]
        elif family == 2:
            argv = [randomizer.choice(["--perf", "--no-perf", "--kv-offload",
                                       "--no-kv-offload", "--no-host",
                                       "-nkvo", "-kvo"])]
        elif family == 3:
            argv = ["--prompt", randomizer.choice(["hello", "two words", "π prompt"])]
        elif family == 4:
            argv = ["--not-a-reference-option"]
        elif family == 5:
            argv = ["--cpu-range", cpu_range_value(randomizer)]
        elif family == 6:
            option, value = randomizer.choice([
                ("--moe-cache-cpu-share", "0.5"),
                ("--moe-cache-cpu-share", "1.1"),
                ("--moe-cache-cpu-share", "bad"),
                ("--spec-draft-p-split", "2.0"),
                ("--spec-draft-p-split", "bad")])
            argv = [option, value]
        elif family == 7:
            option, value = randomizer.choice([
                ("--flash-attn", "auto"), ("--flash-attn", "yes"),
                ("--flash-attn", "enabled"), ("--flash-attn", "-1"),
                ("--flash-attn", "disabled"),
                ("--rope-scaling", "yarn"), ("--rope-scaling", "bad"),
                ("--split-mode", "row"), ("--split-mode", "bad")])
            argv = [option, value]
        elif family == 8:
            option, value = randomizer.choice([
                ("--color", "enabled"), ("--color", "yes"),
                ("--color", "-1"), ("--reasoning", "disabled"),
                ("--reasoning", "yes"),
                ("--spec-draft-sampling", "probabilistic"),
                ("--spec-draft-sampling", "random")])
            argv = [option, value]
        elif family == 9:
            argv = ["--cpu-mask", cpu_mask_value(randomizer)]
        elif family == 10:
            argv = ["--threads", str(randomizer.choice([-1, 0, 2, 8])),
                    "--ctx-size", str(randomizer.choice([0, 16, 64, 512]))]
        elif family == 11:
            argv = ["--threads", str(randomizer.choice([1, 2, 4])),
                    "-t", str(randomizer.choice([3, 5, 7])),
                    "--ctx-size", str(randomizer.choice([0, 32]))]
        elif family == 12:
            argv = ["--perf", "--no-perf", "--color",
                    randomizer.choice(["auto", "enabled", "off"]),
                    "--prompt", randomizer.choice(["plain", "--value", "two words"])]
        elif family == 13:
            argv = ["--threads_batch", "3", "--ctx_size", "64",
                    "--cpu_mask", randomizer.choice(["0x", "deadbeef"])]
        elif family == 14:
            argv = [randomizer.choice(["--threads=3", "--ctx-size=64",
                                       "--prompt=word", "--perf=true"])]
        elif family == 15:
            argv = randomizer.choice([["plain prompt"], ["--", "plain"],
                                      ["prompt", "--threads", "3"]])
        elif family == 16:
            argv = ["--threads", "3",
                    randomizer.choice(["--bad-option", "--ctx-size=8",
                                       "--missing_value"])]
        elif family == 17:
            argv = ["--prompt", randomizer.choice(["--threads", "-t", "-1", ""]),
                    "--threads", str(randomizer.choice([1, 2, 4]))]
        elif family == 18:
            parts = [["--threads", "4"], ["--ctx-size", "128"],
                     ["--prompt", "mixed shape"]]
            randomizer.shuffle(parts)
            argv = [part for group in parts for part in group]
        elif family == 19:
            argv = ["--threads", str(randomizer.choice(["bad", "3"])),
                    "--cpu-range", cpu_range_value(randomizer),
                    "--cpu-mask", cpu_mask_value(randomizer)]
        elif family == 20:
            argv = [randomizer.choice(["--threads", "--ctx-size", "--temp",
                                       "--moe-cache-cpu-share"]),
                    randomizer.choice(["  +2tail", "1.5suffix", "1e2rest",
                                       "nan", "-inf", "1e39", "2147483648",
                                       "bad", "1e", ".", "-0.25tail"])]
        elif family == 21:
            argv = [randomizer.choice([
                "--prio", "--prio-batch", "--spec-draft-prio",
                "--spec-draft-prio-batch", "--prio-batch-draft"]),
                randomizer.choice([
                    "-2", "-1", "-1tail", "0", "3", "3tail", "4",
                    "2147483648", "bad", "1e2", "  +2suffix"])]
        else:
            argv = [randomizer.choice([
                "--n-cpu-moe", "--moe-cache-mib", "--n-cpu-ffn",
                "--repeat-last-n", "--dry-penalty-last-n",
                "--spec-ngram-simple-min-hits", "--spec-ngram-map-k-size-n",
                "--spec-ngram-map-k-min-hits", "--reasoning-budget"]),
                randomizer.choice([
                    "-2", "-1", "0", "1", "2", "1024", "1025",
                    "2147483648", "bad", "1tail", "  +1suffix"])]
        ref = subprocess.run([str(REFERENCE), *argv, "--help"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             check=False)
        cases.append((argv, ref.returncode == 0))

    entries = " ".join(
        "(" + "(" + " ".join(elisp_string(arg) for arg in argv) + ") . "
        + ("t" if accepted else "nil") + ")"
        for argv, accepted in cases)
    expression = (
        "(let ((cases '(" + entries + ")) (failures 0) (started (float-time))) "
        "(dolist (case cases) "
        "(let ((accepted (condition-case nil "
        "(progn (nl-llm-args-parse (car case)) t) (error nil)))) "
        "(unless (eq accepted (cdr case)) "
        "(setq failures (1+ failures)) "
        "(princ (format \"mismatch argv=%S expected=%S actual=%S\\n\" "
        "(car case) (cdr case) accepted))))) "
        "(princ (format \"random_option_cases=%d seed=%d failures=%d parse_ms=%.3f\\n\" "
        f"(length cases) {args.seed} failures (* 1000 (- (float-time) started)))) "
        "(when (> failures 0) (kill-emacs 1)))"
    )
    environment = os.environ.copy()
    environment = {key: value for key, value in environment.items()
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

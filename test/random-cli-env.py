#!/usr/bin/env python3
"""Compare the generated environment pass with pinned b13726 programs."""

import argparse
import importlib.util
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("LLAMA_CLI_REF", "/tmp/llama-ref/build/bin/llama-cli"))


def load_option_harness():
    path = ROOT / "test/random-cli-options.py"
    spec = importlib.util.spec_from_file_location("random_cli_options", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment_value(randomizer, row):
    if not row["takes"]:
        return randomizer.choice([
            "true", "false", "on", "off", "enabled", "disabled", "1", "0", "auto", "bad"])
    return load_option_harness().random_value(randomizer, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--program", default="llama-cli",
                        choices=("llama-cli", "llama-completion", "llama-perplexity",
                                 "llama-imatrix", "llama-bench", "llama-gguf-split",
                                 "llama-batched-bench", "llama-server"))
    parser.add_argument("--seed", type=int, default=104729)
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    options = load_option_harness()
    randomizer = random.Random(args.seed)
    rows = [row for row in options.option_rows_from_source(args.program)
            if row["environment"] and row["environment"] != "LLAMA_ARG_DOCKER_REPO"]
    if not rows:
        raise SystemExit(f"{args.program} has no generated environment rows")
    reference = REFERENCE.with_name(args.program)
    reference_cwd = tempfile.mkdtemp(prefix="nl-llm-cli-env-")
    cases = []
    for _ in range(args.cases):
        row = randomizer.choice(rows)
        name, value = row["environment"], environment_value(randomizer, row)
        shutil.rmtree(reference_cwd)
        os.mkdir(reference_cwd)
        env = {key: val for key, val in os.environ.items()
               if not key.startswith("LLAMA_ARG_")}
        env[name] = value
        ref = subprocess.run([str(reference), "--help"], env=env, cwd=reference_cwd,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             check=False)
        cases.append((name, value, ref.returncode == 0))

    entries = " ".join(
        f"({options.elisp_string(name)} {options.elisp_string(value)} "
        f"{'t' if accepted else 'nil'})"
        for name, value, accepted in cases)
    expression = (
        "(let ((cases '(" + entries + ")) (failures 0) (started (float-time))) "
        "(dolist (case cases) "
        "(let ((accepted (let ((process-environment (copy-sequence process-environment))) "
        "(setenv (nth 0 case) (nth 1 case)) "
        "(condition-case nil (progn (nl-llm-args-parse '(\"--help\") "
        + options.elisp_string(args.program) + ") t) (error nil))))) "
        "(unless (eq accepted (nth 2 case)) "
        "(setq failures (1+ failures)) "
        "(princ (format \"mismatch env=%s value=%S expected=%S actual=%S\\n\" "
        "(nth 0 case) (nth 1 case) (nth 2 case) accepted))))) "
        "(princ (format \"random_env_cases=%d seed=%d rows=%d failures=%d parse_ms=%.3f\\n\" "
        f"(length cases) {args.seed} {len(rows)} failures (* 1000 (- (float-time) started)))) "
        "(when (> failures 0) (kill-emacs 1)))"
    )
    shutil.rmtree(reference_cwd)
    os.mkdir(reference_cwd)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_ARG_")}
    result = subprocess.run(
        [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "--eval", "(setq load-prefer-newer t)",
         "--eval", "(require 'nl-llm-args)", "--eval",
         "(setq default-directory " + options.elisp_string(reference_cwd + "/") + ")",
         "--eval", expression], env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    shutil.rmtree(reference_cwd)
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

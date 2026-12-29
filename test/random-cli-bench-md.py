#!/usr/bin/env python3
"""Compare markdown column selection with b13726 llama-bench output."""

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get(
    "LLAMA_BENCH_REF", "/tmp/llama-ref/build/bin/llama-bench"))
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)
OPTIONS = (
    ("n-threads", "-t", (5, 1, 2, 4, 8, 16), "int"),
    ("n-batch", "-b", (2048, 64, 128, 256, 512, 1024), "int"),
    ("n-ubatch", "-ub", (512, 32, 64, 128, 256), "int"),
    ("cpu-mask", "-C", ("0x0", "0x1", "0x3", "ff"), "str"),
    ("cpu-strict", "--cpu-strict", (0, 1), "int"),
    ("poll", "--poll", (50, 0, 25, 75, 100), "int"),
    ("n-gpu-layers", "-ngl", (-1, 0, 8, 24), "int"),
    ("n-cpu-moe", "-ncmoe", (0, 1, 4), "int"),
    ("split-mode", "-sm", ("layer", "row", "none", "tensor"), "str"),
    ("main-gpu", "-mg", (0, 1, 2), "int"),
    ("no-kv-offload", "-nkvo", (0, 1), "int"),
    ("flash-attn", "-fa", ("auto", "on", "off"), "str"),
    ("devices", "-dev", ("auto",), "str"),
    ("tensor-split", "-ts", ("0", "1", "1/0"), "str"),
    ("load-mode", "-lm", ("auto", "none", "mmap", "mlock"), "str"),
    ("lazy-mode", "-lzm", ("auto", "on", "off"), "str"),
    ("embeddings", "-embd", (0, 1), "int"),
    ("no-op-offload", "-nopo", (0, 1), "int"),
    ("no-host", "--no-host", (0, 1), "int"),
    ("repack", "--repack", (0, 1), "int"),
    ("fit-target", "-fitt", (0, 32, 64, 128), "int"),
    ("fit-min-ctx", "-fitc", (0, 512, 1024, 2048), "int"),
)
ALIASES = {
    "ngl": "n_gpu_layers", "sm": "split_mode", "threads": "n_threads",
    "nkvo": "no_kv_offload", "fa": "flash_attn", "lm": "load_mode",
    "embd": "embeddings", "nopo": "no_op_offload", "noh": "no_host",
    "rpk": "repack", "dev": "devices", "ts": "tensor_split",
    "ot": "tensor_buft_overrides", "fitt": "fit_target", "fitc": "fit_min_ctx",
}


def lisp_value(value):
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "(" + " ".join(lisp_value(item) for item in value) + ")"
    return str(value)


def make_cases(seed, count):
    rng = random.Random(seed)
    output = []
    for index in range(count):
        shape = index % 6
        if shape == 0:
            chosen = [rng.randrange(len(OPTIONS))]
        elif shape == 1:
            chosen = rng.sample(range(len(OPTIONS)), 2)
        elif shape == 2:
            chosen = list(range(len(OPTIONS)))
            rng.shuffle(chosen)
        elif shape == 3:
            chosen = rng.sample(range(len(OPTIONS)), rng.randint(3, 6))
        elif shape == 4:
            chosen = rng.sample(range(len(OPTIONS)), rng.randint(7, 12))
        else:
            chosen = rng.sample(range(len(OPTIONS)), rng.randint(13, len(OPTIONS)))
        options = {}
        argv = []
        for option_index in chosen:
            key, flag, choices, kind = OPTIONS[option_index]
            length = rng.randint(1, min(3, len(choices)))
            values = [rng.choice(choices) for _ in range(length)]
            options[key] = values if length > 1 else values[0]
            argv.extend((flag, ",".join(map(str, values))))
        output.append((options, argv))
    return output


def reference_fields(argv):
    command = [str(REFERENCE), "--output", "md", "--model",
               "/tmp/nelisp-cli-md-missing.gguf", "--repetitions", "1",
               "--n-prompt", "4", "--n-gen", "0", *argv]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    header = next((line for line in result.stdout.splitlines()
                   if line.startswith("| model")), None)
    if header is None:
        raise RuntimeError("llama-bench did not print markdown header: " +
                           result.stdout[-600:])
    cells = [cell.strip() for cell in header.strip("|").split("|")]
    return [ALIASES.get(cell, cell) for cell in cells]


def reference_default_threads():
    result = subprocess.run([str(REFERENCE), "--help"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False)
    match = re.search(r"--threads[^\n]*\(default: (\d+)\)", result.stdout)
    if not match:
        raise RuntimeError("could not read llama-bench default thread count")
    return int(match.group(1))


def run_lisp(runner, cases, default_threads):
    forms = []
    for options, _argv in cases:
        plist = []
        for key, value in options.items():
            if key == "devices" and value == "auto":
                value = []
            if key == "tensor-split" and value == "0":
                value = []
            plist.extend((":" + key, lisp_value(value)))
        plist.append(f":default-n-threads {default_threads}")
        forms.append("(princ (concat \"FIELDS\\t\" (mapconcat #'identity "
                     "(nl-llm-cli-bench-md-fields '(" + " ".join(plist) +
                     ") \"CPU\") \"\\t\") \"\\n\"))")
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
        raise RuntimeError(result.stderr[-800:])
    return [line.split("\t")[1:] for line in result.stdout.splitlines()
            if line.startswith("FIELDS\t")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    default_threads = reference_default_threads()
    for seed in map(int, args.seeds.split(",")):
        cases = make_cases(seed, args.cases)
        expected = [reference_fields(argv) for _, argv in cases]
        actual = run_lisp(args.runner, cases, default_threads)
        if len(actual) != len(expected):
            raise SystemExit(f"seed={seed}: expected {len(expected)} cases, got {len(actual)}")
        failures = [(i, want, got) for i, (want, got) in enumerate(zip(expected, actual))
                    if want != got]
        total += len(cases)
        mismatches += len(failures)
        print(f"benchmark_md_cases={len(cases)} seed={seed} mismatches={len(failures)}")
        for index, want, got in failures[:3]:
            print(f"  case={index} expected={want} actual={got}")
    print(f"benchmark_md_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sweep every CLI tool's generated options over independent random seeds."""

import argparse
import subprocess
import sys
from pathlib import Path


PROGRAMS = (
    "llama-cli", "llama-completion", "llama-perplexity", "llama-imatrix",
    "llama-bench", "llama-gguf-split", "llama-batched-bench", "llama-server",
)
SEEDS = (552743, 655817, 823123, 991073, 1234567,
         2345671, 3456787, 4567891, 5678903, 6789019)
SCRIPT = Path(__file__).with_name("random-cli-options.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--programs", default=",".join(PROGRAMS))
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    programs = args.programs.split(",")
    total = 0
    for program in programs:
        for seed in seeds:
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--runner", args.runner,
                 "--program", program, "--seed", str(seed),
                 "--cases", str(args.cases), "--diagnostics"],
                check=False)
            if result.returncode:
                raise SystemExit(
                    f"random option sweep failed for {program} seed {seed}")
            total += args.cases
    print(f"random_option_sweep_tools={len(programs)} seeds={len(seeds)} "
          f"cases={total} mismatches=0")


if __name__ == "__main__":
    main()

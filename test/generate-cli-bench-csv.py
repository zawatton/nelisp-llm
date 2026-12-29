#!/usr/bin/env python3
"""Capture the b13726 llama-bench CSV field header."""

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = Path("/tmp/llama-ref/build/bin/llama-bench")
DEFAULT_OUTPUT = ROOT / "test/fixtures/llama-bench-csv-header.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = subprocess.run(
        [str(args.reference), "--output", "csv", "--model",
         "/tmp/llm-cli-header-probe-does-not-exist.gguf", "--n-prompt", "1",
         "--n-gen", "0", "--repetitions", "1"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    lines = result.stdout.splitlines()
    if not lines or not lines[0].startswith("build_commit,build_number,"):
        raise SystemExit(f"reference did not print the CSV header: {result.stdout!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(lines[0] + "\n", encoding="utf-8")
    print(f"reference_csv_header_fields={len(lines[0].split(','))}")


if __name__ == "__main__":
    main()

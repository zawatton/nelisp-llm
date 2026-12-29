#!/usr/bin/env python3
"""Capture the b13726 default llama-bench markdown table header."""

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = Path("/tmp/llama-ref/build/bin/llama-bench")
DEFAULT_OUTPUT = ROOT / "test/fixtures/llama-bench-md-header.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = subprocess.run(
        [str(args.reference), "--output", "md", "--model",
         "/tmp/llm-cli-md-probe-does-not-exist.gguf", "--n-prompt", "1",
         "--n-gen", "0", "--repetitions", "1"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    lines = result.stdout.splitlines()
    if len(lines) < 2 or not lines[0].startswith("| model"):
        raise SystemExit(f"reference did not print the markdown header: {result.stdout!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    print(f"reference_markdown_header_fields={lines[0].count('|') - 1}")


if __name__ == "__main__":
    main()

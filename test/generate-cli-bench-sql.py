#!/usr/bin/env python3
"""Capture the b13726 llama-bench SQL schema."""

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = Path("/tmp/llama-ref/build/bin/llama-bench")
DEFAULT_OUTPUT = ROOT / "test/fixtures/llama-bench-sql-header.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = subprocess.run(
        [str(args.reference), "--output", "sql", "--model",
         "/tmp/llm-cli-sql-probe-does-not-exist.gguf", "--n-prompt", "1",
         "--n-gen", "0", "--repetitions", "1"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if not result.stdout.startswith("CREATE TABLE IF NOT EXISTS llama_bench (\n"):
        raise SystemExit(f"reference did not print the SQL schema: {result.stdout!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result.stdout, encoding="utf-8")
    print(f"reference_sql_schema_fields={result.stdout.count('  ')}")


if __name__ == "__main__":
    main()

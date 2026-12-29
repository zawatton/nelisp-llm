#!/usr/bin/env python3
"""Exercise help aliases against the pinned reference with reproducible draws."""

import os
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = int(os.environ.get("LLM_CLI_RANDOM_SEED", "104729"))
REFERENCE = Path(os.environ["LLAMA_CLI_REF"])
EXPECTED = (ROOT / "test/fixtures/llama-cli-help.txt").read_bytes()
ALIASES = ("-h", "--help", "--usage")


def main():
    rng = random.Random(SEED)
    counts = dict.fromkeys(ALIASES, 0)
    for case in range(1000):
        alias = rng.choice(ALIASES)
        result = subprocess.run([str(REFERENCE), alias], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, check=False)
        actual = result.stdout.replace(
            (str(REFERENCE.parent) + os.sep).encode(), b"")
        counts[alias] += 1
        if result.returncode != 0 or actual != EXPECTED:
            raise SystemExit(f"seed={SEED} case={case} alias={alias!r} "
                             f"status={result.returncode} bytes={len(actual)}")
    print(f"random_reference_cases=1000 seed={SEED} aliases={counts}")


if __name__ == "__main__":
    main()

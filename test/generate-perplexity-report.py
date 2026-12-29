#!/usr/bin/env python3
"""Generate final perplexity lines by compiling the pinned reference formula."""

import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/perplexity/perplexity.cpp")
FIXTURE = ROOT / "test/fixtures/perplexity-report.txt"


def formula():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "nll2 /= count;")
    finish = next(i for i in range(start, len(lines))
                  if 'Unexpected negative standard deviation of log(prob)' in lines[i])
    result = "\n".join(lines[start:finish + 2])
    return result.replace("LOG_INF(", "std::printf(").replace("LOG_ERR(", "std::printf(")


def main():
    code = """#include <cmath>
#include <cstdio>
#include <iostream>
int main() {
  double nll, nll2;
  int count;
  while (std::cin >> nll >> nll2 >> count) {
""" + "\n".join("    " + line for line in formula().splitlines()) + """
  }
}
"""
    with tempfile.TemporaryDirectory(prefix="llm-ppl-ref-") as temporary:
        source = Path(temporary) / "reference.cpp"
        binary = Path(temporary) / "reference"
        source.write_text(code, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", str(source), "-o", str(binary)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        values = "6 14 3\n3 3 3\n"
        result = subprocess.run([str(binary)], input=values, text=True,
                                stdout=subprocess.PIPE, check=True).stdout
    FIXTURE.write_text(result, encoding="utf-8")
    print(f"perplexity_reference_lines={len(result.splitlines())} fixture={FIXTURE.name}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate perplexity chunk lines from the pinned reference C++ branch."""

import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/perplexity/perplexity.cpp")
FIXTURE = ROOT / "test/fixtures/perplexity-chunk-report.txt"


def reference_branch():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    target = next(i for i, line in enumerate(lines)
                  if 'LOG("[%d]%.4lf,"' in line and "seq" in line)
    start = next(i for i in range(target, -1, -1)
                 if "if (params.ppl_output_type == 0)" in lines[i])
    indent = len(lines[start]) - len(lines[start].lstrip())
    else_line = next(i for i in range(start, len(lines)) if "} else {" in lines[i])
    finish = next(i for i in range(else_line + 1, len(lines))
                  if lines[i].strip() == "}"
                  and len(lines[i]) - len(lines[i].lstrip()) == indent)
    block = "\n".join(lines[start:finish + 1])
    return block.replace("params.ppl_output_type", "output_type") \
                .replace("LOG(", "std::printf(")


def main():
    branch = reference_branch()
    code = """#include <cmath>
#include <cstdio>
int main() {
  int i=2, seq=0, n_ctx=2048, count=3;
  double nll=6, nll2=14;
  int output_type=0;
""" + "\n".join("  " + line for line in branch.splitlines()) + """
  output_type=1;
""" + "\n".join("  " + line for line in branch.splitlines()) + """
}
"""
    with tempfile.TemporaryDirectory(prefix="llm-ppl-chunk-") as temporary:
        source = Path(temporary) / "reference.cpp"
        binary = Path(temporary) / "reference"
        source.write_text(code, encoding="utf-8")
        built = subprocess.run(["g++", "-std=c++17", str(source), "-o", str(binary)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if built.returncode:
            raise RuntimeError(built.stderr)
        output = subprocess.run([str(binary)], text=True, stdout=subprocess.PIPE,
                                check=True).stdout
    FIXTURE.write_text(output, encoding="utf-8")
    print(f"perplexity_chunk_reference_lines={len(output.splitlines())} fixture={FIXTURE.name}")


if __name__ == "__main__":
    main()

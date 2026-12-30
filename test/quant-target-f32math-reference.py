#!/usr/bin/env python3
"""Compare target estimator float helpers with host float math on raw f32 bits."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    rng = random.Random(88017)
    bit_patterns = [0x00800000, 0x00800001, 0x3eaaaaab, 0x3f000000,
                    0x3f7fffff, 0x3f800000, 0x3f800001, 0x40000000,
                    0x7f000000, 0x7f7fffff]
    bit_patterns.extend(rng.randrange(0x00800000, 0x7f800000)
                        for _ in range(3000))
    raw = struct.pack("<" + "I" * len(bit_patterns), *bit_patterns)
    with tempfile.TemporaryDirectory(prefix="nl-quant-target-f32math-") as td:
        td = Path(td)
        raw_path = td / "values.f32le"
        raw_path.write_bytes(raw)
        helper = td / "math.c"
        executable = td / "math"
        helper.write_text(r'''#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
  FILE * input = fopen(argv[1], "rb"); uint32_t bits;
  while (fread(&bits, sizeof(bits), 1, input) == 1) {
    float x, root, logarithm; uint32_t root_bits, log_bits;
    memcpy(&x, &bits, sizeof(x));
    root = sqrtf(x); logarithm = logf(x);
    memcpy(&root_bits, &root, sizeof(root_bits));
    memcpy(&log_bits, &logarithm, sizeof(log_bits));
    printf("%u %u\n", root_bits, log_bits);
  }
}
''')
        subprocess.run([os.environ.get("CC", "cc"), "-O2", "-ffp-contract=off",
                        str(helper), "-lm", "-o", str(executable)], check=True)
        expected = subprocess.run([str(executable), str(raw_path)], text=True,
                                  stdout=subprocess.PIPE, check=True).stdout.splitlines()
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
                 f"(defconst math-raw (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(raw_path))}) (buffer-string)))"]
        for index in range(len(bit_patterns)):
            forms.append(
                f"(let* ((x (aref (nl-llm-ggml-decode 'f32 "
                f"(substring math-raw (* {index} 4) (* {index + 1} 4)) 1) 0)) "
                f"(root (nl-llm-quantize-target--f32-sqrt x)) "
                f"(logarithm (nl-llm-quantize-target--f32-log x))) "
                f"(princ (format \"%d %d\\n\" "
                f"(nl-llm-ggml--float-to-f32-bits root) "
                f"(nl-llm-ggml--float-to-f32-bits logarithm))))")
        script = td / "math.el"
        script.write_text("\n".join(forms) + "\n")
        failures = []
        runtimes = (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch",
                       "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                        "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        )
        for label, runtime in runtimes:
            result = subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"),
                                                "-l", str(script)], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            actual = result.stdout.splitlines()
            if result.returncode or actual != expected:
                mismatch = next((i for i, pair in enumerate(zip(actual, expected))
                                 if pair[0] != pair[1]), min(len(actual), len(expected)))
                got = actual[mismatch] if mismatch < len(actual) else "missing"
                want = expected[mismatch] if mismatch < len(expected) else "missing"
                print(f"{label} target f32 math mismatch at raw case {mismatch}: "
                      f"got={got} want={want}")
                if result.returncode and mismatch == min(len(actual), len(expected)):
                    print(result.stderr[-800:])
                failures.append(label)
            else:
                print(f"{label} target f32 math pass: {len(expected)} shared raw-f32 values")
        if failures:
            raise SystemExit("target f32 math mismatch on " + ", ".join(failures))


if __name__ == "__main__":
    main()

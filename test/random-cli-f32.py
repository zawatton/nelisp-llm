#!/usr/bin/env python3
"""Compare generated float option values with b13726 std::stof bits."""

import argparse
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309)


def cases(seed, count):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        shape = rng.randrange(9)
        if shape == 0:
            value = f"{rng.choice(['', '-', '+'])}{rng.randrange(0, 10**12)}.{rng.randrange(0, 10**12)}"
        elif shape == 1:
            value = f"{rng.uniform(-1e30, 1e30):.{rng.randrange(1, 9)}e}tail"
        elif shape == 2:
            value = rng.choice(["  +0.123456789suffix", "-3.1415926535x", ".5rest", "1.e2tail"])
        elif shape == 3:
            value = rng.choice(["1e", "1e+", "1e-", "2.5.7", "--1", ".", " "])
        elif shape == 4:
            value = rng.choice(["3.4028234e38", "3.4028235e38", "3.5e38",
                                "1e-37", "1e-38", "1e-40", "1e-45", "1e-46"])
        elif shape == 5:
            base = rng.choice([1.0, -1.0, 2.0, 0.5, 1024.0])
            value = format(base + rng.uniform(-1e-6, 1e-6), ".17g")
        elif shape == 6:
            value = f"{rng.randrange(0, 10**8)}e{rng.randrange(-50, 50)}more"
        elif shape == 7:
            value = rng.choice(["0", "-0", "+0.0", "0001.2500", "7e2", "-8.25E-3"])
        else:
            value = rng.choice(["0x1p2", "-0x1.8p+1tail", "0x1e", "0x.p3"])
        result.append(value)
    return result


def reference_binary(directory):
    source = directory / "reference.cpp"
    binary = directory / "reference"
    source.write_text("""#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
int main() {
  std::string value;
  while (std::getline(std::cin, value)) {
    try {
      float parsed = std::stof(value);
      std::uint32_t bits;
      std::memcpy(&bits, &parsed, sizeof(bits));
      std::printf("%08x\\n", bits);
    } catch (...) {
      std::puts("ERR");
    }
  }
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O0", "-std=c++17", str(source), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return binary


def lisp_values(runner, values):
    strings = " ".join(json.dumps(value) for value in values)
    expression = (
        "(progn (require 'nl-llm-args) "
        f"(dolist (text '({strings})) "
        "(let ((value (condition-case nil "
        "(plist-get (nl-llm-args-parse (list \"--rope-freq-base\" text)) "
        ":rope_freq_base) (error nil)))) "
        "(princ (if (numberp value) (format \"%.17g\" value) \"ERR\")) "
        "(princ \"\\n\"))))")
    result = subprocess.run([runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                             "--eval", expression], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    lines = result.stdout.splitlines()
    # NeLisp prints the final value of --eval; the loop result is nil.
    if "nelisp" in Path(runner).name.lower() and lines and lines[-1] == "nil":
        lines.pop()
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llm-f32-") as temporary:
        reference = reference_binary(Path(temporary))
        total = 0
        for seed in map(int, args.seeds.split(",")):
            values = cases(seed, args.cases)
            expected = subprocess.run([str(reference)], input="\n".join(values) + "\n",
                                      text=True, stdout=subprocess.PIPE,
                                      check=True).stdout.splitlines()
            actual = lisp_values(args.runner, values)
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed} row count ref={len(expected)} lisp={len(actual)}")
            for index, (ref, got) in enumerate(zip(expected, actual)):
                if ref == "ERR":
                    equal = got == "ERR"
                elif got == "ERR":
                    equal = False
                else:
                    bits = int(ref, 16)
                    expected_value = struct.unpack("<f", struct.pack("<I", bits))[0]
                    try:
                        equal = struct.pack("<f", float(got)) == struct.pack("<f", expected_value)
                    except (ValueError, OverflowError):
                        equal = False
                if not equal:
                    raise SystemExit(f"seed={seed} case={index} input={values[index]!r} "
                                     f"ref={ref!r} lisp={got!r}")
            total += len(values)
        print(f"float32_cases={total} seeds={args.seeds} shapes=9 mismatches=0")


if __name__ == "__main__":
    main()

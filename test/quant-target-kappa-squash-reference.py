#!/usr/bin/env python3
"""Compare the target condition-number squash with b13726 float32 math."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc, char ** argv) {
  std::ifstream input(argv[1], std::ios::binary);
  std::vector<float> values;
  float value;
  while (input.read((char *)&value, sizeof(value))) values.push_back(value);
  for (float kappa : values) {
    float result = !std::isfinite(kappa) ? 5.0f
        : 1.0f + 4.0f * std::tanh(0.15f * std::log(kappa));
    uint32_t bits;
    std::memcpy(&bits, &result, sizeof(bits));
    std::cout << bits << '\n';
  }
}
'''


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def main():
    seeds = (0, 1, 2, 3, 4, 5, 7, 11, 17, 29, 33, 64, 99, 100,
             257, 1024, 2581, 4099, 7851, 918273, 271828, 424242,
             657520, 8675309, 20250308)
    values = [1.0, f32(1.0000001192092896), f32(0.5), f32(2.0),
              f32(1.0e-45), f32(1.1754943508222875e-38),
              f32(3.4028234663852886e38), float("inf")]
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(50):
            value = f32(10.0 ** rng.uniform(-44.5, 38.4))
            if value == 0.0:
                value = f32(1.401298464324817e-45)
            values.append(value)
    raw = struct.pack("<" + "f" * len(values), *values)
    with tempfile.TemporaryDirectory(prefix="nl-quant-target-kappa-") as td:
        td = Path(td)
        raw_path = td / "kappas.f32le"
        raw_path.write_bytes(raw)
        cpp = td / "kappa.cpp"
        exe = td / "kappa"
        cpp.write_text(SOURCE)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        str(cpp), "-o", str(exe)], check=True)
        expected = [int(line) for line in subprocess.run(
            [str(exe), str(raw_path)], text=True, stdout=subprocess.PIPE,
            check=True).stdout.splitlines()]
        script = td / "kappa.el"
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
                 f"(defconst kappas (nl-llm-ggml-decode 'f32 (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(raw_path))}) (buffer-string)) {len(values)}))"]
        for index, bits in enumerate(expected):
            forms.append(
                f"(unless (= (nl-llm-ggml--float-to-f32-bits "
                f"(nl-llm-quantize-target-squash-kappa (aref kappas {index})) "
                f") {bits}) (error \"kappa squash case {index}: input=%S expected=%x got=%x\" "
                f"(aref kappas {index}) {bits} "
                f"(nl-llm-ggml--float-to-f32-bits (nl-llm-quantize-target-squash-kappa (aref kappas {index})))))")
        forms.append(f'(princ "KAPPA SQUASH PASS values={len(values)} seeds={seeds}\\n")')
        script.write_text("\n".join(forms) + "\n")
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)
            print(f"{label} kappa squash pass: {len(values)} raw-f32 values; seeds={seeds}")


if __name__ == "__main__":
    main()

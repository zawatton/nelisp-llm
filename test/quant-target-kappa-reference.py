#!/usr/bin/env python3
"""Compare target condition estimation with the b13726 nested C++ routine."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"


def extract_lambda(source):
    start = source.index("auto randomized_svd_condition_number = [&]")
    opening = source.index("{", source.index("-> float", start))
    depth = 0
    for end in range(opening, len(source)):
        if source[end] == "{":
            depth += 1
        elif source[end] == "}":
            depth -= 1
            if depth == 0:
                body = source[opening + 1:end]
                break
    else:
        raise RuntimeError("unterminated randomized SVD lambda")
    paren = source.index("(", start)
    arrow = source.index("-> float", paren)
    parameters = source[paren + 1:arrow].strip()
    if parameters.endswith(")"):
        parameters = parameters[:-1]
    body = body.replace("TBT_EPSILON", "1e-12")
    body = body.replace("TBT_INFINITY", "std::numeric_limits<float>::infinity()")
    return ("static float randomized_svd_condition_number(" + parameters + ") {" +
            body + "}\n")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def main():
    seeds = (0, 1, 2, 3, 4, 5, 7, 11, 17, 29, 33, 64, 99, 100,
             257, 1024, 2581, 4099, 7851, 918273, 271828, 424242,
             657520, 8675309, 20250308)
    cases = [(1, 4), (2, 8), (20, 9), (21, 20), (24, 24),
             (25, 6), (29, 30), (24, 32), (10, 48), (32, 28)]
    values = []
    case_rows = []
    for case_index, (rows, width) in enumerate(cases):
        matrix = [[f32((row == column) * 1.0 + 0.001 * (row + column + case_index))
                   for column in range(width)] for row in range(rows)]
        case_rows.append((rows, width, matrix))
        values.extend(value for row in matrix for value in row)
    for seed in seeds:
        rng = random.Random(seed)
        for shape in range(8):
            if shape % 4 == 0:
                rows, width = rng.randrange(2, 25), rng.randrange(2, 25)
            elif shape % 4 == 1:
                rows, width = rng.randrange(25, 34), rng.randrange(20, 39)
            elif shape % 4 == 2:
                rows, width = rng.randrange(4, 25), rng.randrange(25, 43)
            else:
                rows, width = rng.randrange(25, 32), rng.randrange(4, 20)
            matrix = []
            for row in range(rows):
                if shape == 7 and row % 3 == 0:
                    matrix.append([0.0] * width)
                elif shape == 6 and row % 2:
                    matrix.append([f32((column % 3) - 1) for column in range(width)])
                else:
                    matrix.append([f32(rng.gauss(0.0, rng.choice((0.01, 0.2, 1.0, 8.0))))
                                   for _column in range(width)])
            case_rows.append((rows, width, matrix))
            values.extend(value for row in matrix for value in row)
    raw = struct.pack("<" + "f" * len(values), *values)
    with tempfile.TemporaryDirectory(prefix="nl-quant-target-kappa-estimate-") as td:
        td = Path(td)
        raw_path = td / "sample.f32le"
        raw_path.write_bytes(raw)
        reference_cpp = extract_lambda(SOURCE.read_text())
        helper = td / "estimate.cpp"
        executable = td / "estimate"
        helper.write_text(r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
''' + reference_cpp + r'''
int main(int argc, char ** argv) {
  std::ifstream file(argv[1], std::ios::binary);
  std::vector<float> raw; float x;
  while (file.read((char *)&x, sizeof(x))) raw.push_back(x);
  int count; std::cin >> count; size_t cursor = 0;
  while (count--) {
    int rows, width; std::cin >> rows >> width;
    std::vector<float> matrix(raw.begin() + cursor, raw.begin() + cursor + (size_t)rows * width);
    cursor += (size_t)rows * width;
    float kappa = randomized_svd_condition_number(matrix, width, rows);
    uint32_t bits; std::memcpy(&bits, &kappa, sizeof(bits));
    if (std::isfinite(kappa)) std::cout << bits << '\n'; else std::cout << "infinity\n";
  }
}
''')
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        "-ffp-contract=off", str(helper), "-o", str(executable)], check=True)
        request = [str(len(case_rows))]
        request.extend(f"{rows} {width}" for rows, width, _matrix in case_rows)
        reference = subprocess.run([str(executable), str(raw_path)],
                                   input="\n".join(request) + "\n", text=True,
                                   stdout=subprocess.PIPE, check=True).stdout.splitlines()
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
                 f"(defconst kappa-raw (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(raw_path))}) (buffer-string)))",
                 "(defun kappa-vector (offset count) (nl-llm-ggml-decode 'f32 (substring kappa-raw (* 4 offset) (* 4 (+ offset count))) count))"]
        cursor = 0
        for index, ((rows, width, _matrix), wanted) in enumerate(zip(case_rows, reference)):
            vector_forms = []
            for _row in range(rows):
                vector_forms.append(f"(kappa-vector {cursor} {width})")
                cursor += width
            row_list = "(list " + " ".join(vector_forms) + ")"
            if wanted == "infinity":
                condition = f"(eq (nl-llm-quantize-target-estimate-kappa {row_list}) 'infinity)"
                detail = f"(error \"target kappa case {index} shape={rows}x{width}\")"
            else:
                bits = int(wanted)
                condition = ("(= got-bits expected-bits)")
                detail = (f"(error \"target kappa case {index} shape={rows}x{width}: got=%x want=%x\" got-bits expected-bits)")
            if wanted == "infinity":
                forms.append(f"(unless {condition} {detail})")
            else:
                forms.append(
                    f"(let* ((got (nl-llm-quantize-target-estimate-kappa {row_list})) "
                    f"(got-bits (nl-llm-ggml--float-to-f32-bits got)) "
                    f"(expected-bits {bits})) (unless {condition} {detail}))")
        forms.append(f'(princ "KAPPA ESTIMATE PASS cases={len(case_rows)} seeds={seeds}\\n")')
        script = td / "estimate.el"
        script.write_text("\n".join(forms) + "\n")
        failures = []
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            result = subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
            if result.returncode:
                detail = next((line.strip() for line in reversed(result.stderr.splitlines())
                               if "target kappa case" in line), "runtime failed")
                print(f"{label} target kappa estimator mismatch: {detail}")
                failures.append(label)
            else:
                print(f"{label} target kappa estimator pass: {len(case_rows)} raw-f32 shapes; seeds={seeds}")
        if failures:
            raise SystemExit("unresolved target kappa reference mismatch on " + ", ".join(failures))


if __name__ == "__main__":
    main()

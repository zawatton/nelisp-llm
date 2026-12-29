#!/usr/bin/env python3
"""Compare Lisp row-type fallbacks with the exact b13726 C++ functions."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SOURCE = LLAMA / "src/src/llama-quant.cpp"
COLUMNS = (0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512, 1024)

def extract_function(source, signature):
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise RuntimeError(f"unterminated reference function {signature}")

source = SOURCE.read_text()
fallback = extract_function(source, "static ggml_type fallback_type_for(")
fallback = fallback.replace(
    'throw std::runtime_error(format("no tensor type fallback is defined for type %s", ggml_type_name(target_type)));',
    'throw std::runtime_error("no tensor type fallback is defined");')
compatible = extract_function(source, "static ggml_type compatible_type_for(")

with tempfile.TemporaryDirectory(prefix="nl-quant-fallback-") as directory:
    temp = Path(directory)
    helper_cpp = temp / "fallback-reference.cpp"
    helper = temp / "fallback-reference"
    helper_cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n#include <stdexcept>\n'
        + fallback + "\n" + compatible + "\n"
        + "int main() { int type; long long columns; while (std::cin >> type >> columns) { "
        + "ggml_tensor tensor{}; tensor.ne[0] = columns; try { std::cout << (int)compatible_type_for(&tensor, (ggml_type)type) << '\\n'; } "
        + "catch (...) { std::cout << -1 << '\\n'; } } }\n")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(helper_cpp), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    adapter_cpp = ROOT / "test/quant-reference.c"
    adapter = temp / "ggml-types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
                    str(adapter_cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(adapter)], check=True)
    rows = subprocess.run([str(adapter), "--types"], text=True,
                          stdout=subprocess.PIPE, check=True).stdout.splitlines()
    ids = {}
    pairs = []
    for row in rows:
        type_id, name, _block, _size = row.split("\t")
        symbol = name.replace("-", "_")
        ids[symbol] = int(type_id)
        for columns in COLUMNS:
            pairs.append((int(type_id), columns, symbol))
    request = "".join(f"{type_id} {columns}\n" for type_id, columns, _ in pairs)
    reference = subprocess.run([str(helper)], input=request, text=True,
                               stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for (type_id, columns, symbol), expected in zip(pairs, reference):
        expected_id = int(expected)
        forms.append(
            f"(let ((actual (condition-case nil "
            f"(car (rassq (nl-llm-quantize-compatible-type-for '{symbol} {columns}) "
            f"nl-llm-ggml--enum-names)) (error -1)))) "
            f"(unless (= actual {expected_id}) "
            f"(error \"type={symbol} columns={columns} expected=%d got=%d\" "
            f"{expected_id} actual)))")
    forms.append(f'(princ "tensor fallback PASS cases={len(pairs)} types={len(rows)} widths={len(COLUMNS)}\\n")')
    script = temp / "fallback.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
    ):
        subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)

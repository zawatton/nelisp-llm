#!/usr/bin/env python3
"""Compare target candidate compatibility filtering with llama.cpp b13726."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SOURCE = LLAMA / "src/src/llama-quant.cpp"
quant_source = SOURCE.read_text()
quant_pool_body = quant_source.split(
    "static constexpr ggml_type quant_types[] = {", 1)[1].split("};", 1)[0]
POOL = tuple(name.lower() for name in re.findall(r"GGML_TYPE_(\w+)", quant_pool_body))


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


def main():
    source = SOURCE.read_text()
    fallback = extract_function(source, "static ggml_type fallback_type_for(")
    fallback = fallback.replace(
        'throw std::runtime_error(format("no tensor type fallback is defined for type %s", ggml_type_name(target_type)));',
        'throw std::runtime_error("no tensor type fallback is defined");')
    compatible = extract_function(source, "static ggml_type compatible_type_for(")
    is_iq = r'''static bool is_iq(enum ggml_type type) {
      switch (type) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
        default: return false;
      }
    }'''
    helper_source = '''#include "ggml.h"
#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>
''' + fallback + "\n" + compatible + "\n" + is_iq + r'''
int main() {
  int count; std::cin >> count;
  while (count--) {
    long long columns; int has_values, ntypes, nignored;
    std::cin >> columns >> has_values >> ntypes >> nignored;
    std::vector<int> types(ntypes), ignored_values(nignored);
    for (int & value : types) std::cin >> value;
    for (int & value : ignored_values) std::cin >> value;
    std::set<int> ignored(ignored_values.begin(), ignored_values.end());
    std::set<int> accepted;
    for (int raw : types) {
      ggml_type type = (ggml_type) raw;
      if (ignored.count(raw) || (is_iq(type) && !has_values)) continue;
      ggml_tensor tensor{}; tensor.ne[0] = columns;
      ggml_type compat = compatible_type_for(&tensor, type);
      const int64_t block = ggml_blck_size(compat);
      if (!ignored.count((int)compat) && (block <= 1 || columns % block == 0))
        accepted.insert((int)compat);
    }
    std::cout << accepted.size();
    for (int type : accepted) std::cout << ' ' << type;
    std::cout << '\n';
  }
}
'''
    seeds = (0, 1, 2, 3, 4, 5, 7, 11, 17, 29, 33, 64, 99, 100,
             257, 1024, 2581, 4099, 7851, 918273, 271828, 424242,
             657520, 8675309, 20250308)
    cases = []
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(60):
            count = rng.randrange(0, 25)
            types = [rng.choice(POOL) for _ in range(count)]
            ignored = rng.sample(POOL, rng.randrange(0, min(len(POOL), 7) + 1))
            columns = rng.choice((1, 2, 31, 32, 33, 63, 64, 65, 96, 127,
                                  128, 192, 255, 256, 257, 512, 1024))
            cases.append((columns, bool(rng.randrange(2)), types, ignored))
    with tempfile.TemporaryDirectory(prefix="nl-quant-target-candidate-compat-") as td:
        td = Path(td)
        cpp = td / "compat.cpp"
        exe = td / "compat"
        cpp.write_text(helper_source)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        "-I", str(LLAMA / "src/ggml/include"), str(cpp),
                        "-L", str(LIB), "-lggml-base", f"-Wl,-rpath,{LIB}",
                        "-o", str(exe)], check=True)
        reference_types = subprocess.run(
            [os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
             str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
             f"-Wl,-rpath,{LIB}", "-o", str(td / "ggml-types")], check=True)
        del reference_types
        rows = subprocess.run([str(td / "ggml-types"), "--types"], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
        ids = {row.split("\t")[1].replace("-", "_").lower(): int(row.split("\t")[0])
               for row in rows}
        records = [str(len(cases))]
        for columns, has_values, types, ignored in cases:
            records.append(" ".join(map(str, (columns, int(has_values), len(types), len(ignored)))))
            records.append(" ".join(str(ids[name]) for name in types))
            records.append(" ".join(str(ids[name]) for name in ignored))
        expected = subprocess.run([str(exe)], input="\n".join(records) + "\n",
                                  text=True, stdout=subprocess.PIPE,
                                  check=True).stdout.splitlines()
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
        pool_form = "(" + " ".join(POOL) + ")"
        forms.append(
            f"(unless (equal nl-llm-quantize-target-candidate-type-pool '{pool_form}) "
            "(error \"target candidate pool differs from b13726\"))")
        for index, ((columns, has_values, types, ignored), line) in enumerate(zip(cases, expected)):
            values = list(map(int, line.split()))
            want = values[1:1 + values[0]]
            type_form = "(" + " ".join(str(ids[name]) for name in types) + ")"
            ignored_form = "(" + " ".join(str(ids[name]) for name in ignored) + ")"
            want_form = "(" + " ".join(map(str, want)) + ")"
            forms.append(
                f"(unless (equal (nl-llm-quantize-target-compatible-candidate-types "
                f"{columns} '{type_form} {'t' if has_values else 'nil'} "
                f"'{ignored_form}) '{want_form}) "
                f"(error \"target compatible candidates case {index}\"))")
        forms.append(f'(princ "TARGET COMPAT PASS cases={len(cases)} seeds={seeds}\\n")')
        script = td / "compat.el"
        script.write_text("\n".join(forms) + "\n")
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)
            print(f"{label} compatible target candidates pass: {len(cases)} random cases; seeds={seeds}")


if __name__ == "__main__":
    main()

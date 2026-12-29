#!/usr/bin/env python3
"""Compare layer_info parsing with the exact b13726 lambda."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
match = re.search(
    r"auto layer_info = \[n_expert\] \(int i_layer, int n_layer, const char \* tname\) \{(.*?)\n    \};",
    source,
    re.S,
)
if not match:
    raise SystemExit("could not extract b13726 layer_info lambda")
body = match.group(1)
body = body.replace(
    'format("Failed to determine layer for tensor %s", tname)',
    'std::string("Failed to determine layer")',
)
body = re.sub(
    r'format\("Bad layer %d for tensor %s\. Must be in \[0, %d\)", i_layer, tname, n_layer\)',
    'std::string("Bad layer")',
    body,
)

cases = [
    (0, 12, 0, "ordinary"), (7, 12, 1, "ordinary"),
    (8, 12, 8, "ordinary"), (0, 12, 2, "blk.0.attn_q.weight"),
    (0, 12, 2, "blk.11.ffn_down.weight"), (0, 12, 2, "blk.12.attn_v.weight"),
    (0, 12, 2, "blk.-1.attn_k.weight"), (0, 12, 2, "dec.blk.99.ffn_up.weight"),
    (0, 12, 2, "dec.blk.-9.ffn_up.weight"), (0, 12, 2, "blk.3"),
    (0, 12, 2, "blk.3suffix"), (0, 12, 2, "blk.+4.attn_q.weight"),
    (0, 12, 2, "blk.+5.attn_q.weight"), (0, 12, 2, "blk.x.attn_q.weight"),
    (0, 12, 2, "dec.blk.x.ffn_up.weight"), (0, 0, 2, "blk.0.x"),
]
rng = random.Random(1562026)
for _ in range(800):
    layer_count = rng.randrange(0, 80)
    expert_count = rng.choice((0, 1, 2, 4, 8, 64))
    layer = rng.randrange(-4, 84)
    number = str(rng.randrange(-8, 88))
    selector = rng.choice(("blk", "dec.blk", "bad", "blkx", "dec.blkx"))
    separator = rng.choice((".", "..", "x", ""))
    name = f"{selector}{separator}{number}{rng.choice(('', '.', 'tail', '.attn_v.weight'))}"
    cases.append((layer, layer_count, expert_count, name))

with tempfile.TemporaryDirectory(prefix="nl-quant-layer-info-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n#include <string>\n#include <stdexcept>\n"
        "#include <cstdio>\n#include <utility>\n"
        "static std::string format(const char *, ...) { return \"format\"; }\n"
        "int main() {\n"
        "  int i_layer, n_layer, n_expert; std::string name;\n"
        "  while (std::cin >> i_layer >> n_layer >> n_expert >> name) {\n"
        "    auto layer_info = [n_expert] (int i_layer, int n_layer, const char * tname) {\n"
        + body + "\n    };\n"
        "    try { auto result = layer_info(i_layer, n_layer, name.c_str());\n"
        "      std::cout << \"OK \" << result.first << ' ' << result.second << '\\n';\n"
        "    } catch (...) { std::cout << \"ERR\\n\"; }\n"
        "  }\n}\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{layer} {count} {experts} {name}\n"
                     for layer, count, experts, name in cases)
    actual = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(actual) != len(cases):
        raise SystemExit("reference returned the wrong number of layer results")

    def elisp_string(value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    rows = []
    for case, result in zip(cases, actual):
        if result == "ERR":
            rows.append("(" + " ".join(map(str, case[:3])) + " " + elisp_string(case[3]) + " nil nil)")
        else:
            _ok, parsed, count = result.split()
            rows.append("(" + " ".join(map(str, case[:3])) + " " + elisp_string(case[3])
                        + f" t {parsed} {count})")
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({' '.join(rows)}))\n"
        "  (let ((result (condition-case nil\n"
        "                    (nl-llm-quantize-layer-info (nth 0 case) (nth 1 case)\n"
        "                                               (nth 2 case) (nth 3 case))\n"
        "                  (error nil))))\n"
        "    (if (nth 4 case)\n"
        "        (unless (and result (= (car result) (nth 5 case))\n"
        "                     (= (cdr result) (nth 6 case)))\n"
        "          (error \"layer info mismatch: %S got=%S\" case result))\n"
        "      (when result (error \"expected layer parse failure: %S got=%S\" case result)))))\n"
        f'(princ "layer info PASS cases={len(cases)}\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)

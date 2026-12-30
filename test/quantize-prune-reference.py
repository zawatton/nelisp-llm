#!/usr/bin/env python3
"""Differential-test layer pruning against b13726 remap_layer()."""
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = LLAMA / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
match = re.search(r"static std::string remap_layer\([^\n]+\) \{.*?^}",
                  source, re.MULTILINE | re.DOTALL)
if not match:
    raise SystemExit("could not extract b13726 remap_layer")
function = match.group(0)

cases = [
    ([2], [f"blk.{i}.attn_q.weight" for i in range(6)]),
    ([0, 3], [f"blk.{i}.attn_q.weight" for i in range(8)]),
    ([1, 4, 7], ["tok_embeddings.weight", *[f"blk.{i}.x" for i in range(9)]]),
    ([3], ["blk.3.a", "blk.0.a", "blk.1.a", "blk.2.a", "blk.4.a"]),
    ([2, 4], ["x", "blk.0.a", "blk.1.a", "blk.2.a", "blk.3.a", "blk.4.a", "blk.5.a"]),
]
for block in range(55):
    cases.append(([block], [f"blk.{i}.tensor" for i in range(60)]))
for seed in (7, 101, 657520, 7851, 0x1A2B3C):
    rng = random.Random(seed)
    for _ in range(20):
        blocks = list(range(rng.randrange(1, 25)))
        rng.shuffle(blocks)
        names = [f"blk.{block}.{rng.choice(('attn_q.weight', 'ffn_down.weight', 'x'))}"
                 for block in blocks]
        names += ["token_embd.weight", "other.blk.3.name", "blk.2x.attn"]
        prune = sorted(set(rng.sample(range(0, 30), rng.randrange(0, 7))))
        cases.append((prune, names))

forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
def lisp_string(value):
    return json.dumps(value, ensure_ascii=False)

with tempfile.TemporaryDirectory(prefix="nl-quant-prune-") as directory:
    helper = Path(directory) / "remap-layer-reference"
    cxx = os.environ.get("CXX", "c++")
    harness = Path(directory) / "ref.cpp"
    harness.write_text("""#include <algorithm>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <vector>
using namespace std;
""" + function + """
int main() {
    string line; getline(cin, line);
    vector<int> prune; size_t start = 0;
    while (start < line.size()) { size_t end = line.find(',', start); if (end == string::npos) end = line.size(); if (end > start) prune.push_back(stoi(line.substr(start, end-start))); start = end + 1; }
    int count; cin >> count; getline(cin, line);
    map<int, string> mapped; int next_id = 0;
    for (int i = 0; i < count; ++i) { getline(cin, line); cout << "R " << remap_layer(line, prune, mapped, next_id) << "\\n"; }
    cout << "B " << next_id << "\\n";
    for (const auto & entry : mapped) cout << "M " << entry.first << " " << entry.second << "\\n";
}
""")
    subprocess.run([cxx, "-std=c++17", "-O2", str(harness), "-o", str(helper)], check=True)
    checked = 0
    for prune, names in cases:
        args = (",".join(map(str, prune)) + "\n" + str(len(names)) + "\n"
                + "\n".join(names) + "\n")
        output = subprocess.run([str(helper)], input=args, text=True,
                                stdout=subprocess.PIPE, check=True).stdout.splitlines()
        remapped = [line[2:] for line in output if line.startswith("R ")]
        block_count = int(next(line[2:] for line in output if line.startswith("B ")))
        layer_map = []
        for line in output:
            if line.startswith("M "):
                _, key, value = line.split(" ", 2)
                layer_map.append((int(key), value))
        kept = [name for name in remapped if name]
        lisp_map = "(" + " ".join(f"({key} . {lisp_string(value)})"
                                  for key, value in layer_map) + ")"
        lisp_names = "(" + " ".join(lisp_string(name) for name in kept) + ")"
        expected_count = str(block_count) if prune else "nil"
        expected_metadata = (f"'((\"llama.block_count\" :type 4 :value {block_count}))"
                             if prune else "nil")
        tensor_forms = "(" + " ".join(f"(:name {lisp_string(name)})" for name in names) + ")"
        prune_form = "(" + " ".join(map(str, prune)) + ")"
        forms.append(
            f"(let* ((r (nl-llm-quantize-prune-gguf-directory "
            f"(list :metadata '((\"general.architecture\" :type 8 :value \"llama\") "
            f"(\"llama.block_count\" :type 4 :value 60)) :tensors '{tensor_forms}) "
            f"'{prune_form})) "
            f"(names (mapcar (lambda (x) (plist-get x :name)) "
            f"(plist-get (plist-get r :directory) :tensors))) "
            f"(actual-map (plist-get r :layer-map))) "
            f"(unless (and (equal names '{lisp_names}) "
            f"(equal actual-map '{lisp_map}) "
            f"(equal (plist-get r :block-count) {expected_count}) "
            f"(equal (plist-get r :metadata-overrides) {expected_metadata})) "
            f"(error \"prune case {checked} mismatch: %S %S %S %S\" "
            f"names actual-map (plist-get r :block-count) (plist-get r :metadata-overrides))))")
        checked += 1
    forms.append(f'(princ "quantize prune PASS remap_layer-cases={checked}\\n")')
    script = Path(directory) / "prune.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                       check=True)

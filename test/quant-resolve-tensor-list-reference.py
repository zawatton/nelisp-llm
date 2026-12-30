#!/usr/bin/env python3
"""Compare ordered mix-context assembly with the b13726 Q4_K_M rules."""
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
    r"auto use_more_bits = \[\]\(const int i_layer, const int n_layers\) -> bool \{(.*?)\n    \};",
    source,
    re.S,
)
if not match:
    raise SystemExit("could not extract b13726 use_more_bits lambda")
lambda_body = match.group(1)
for snippet in (
    "if (category_is_attn_v(tm.category)) { ++qs.n_attention_wv; }",
    "qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)qs.model.hparams.n_layer_all;",
    "++qs.i_attention_wv;",
    "++qs.i_ffn_down;",
):
    if snippet not in source:
        raise SystemExit(f"could not locate b13726 counter source: {snippet}")

categories = {"attention_v": 0, "attention_q": 1, "ffn_down": 2, "attention_k": 3, "other": 4}
scenarios = [
    (1, 8, False, [
        ("blk.0.attn_v.weight", "attention_v", 0),
        ("blk.0.attn_q.weight", "attention_q", 0),
        ("blk.1.attn_v.weight", "attention_v", 1),
        ("blk.0.ffn_down.weight", "ffn_down", 0),
        ("blk.2.ffn_down.weight", "ffn_down", 1),
        ("blk.2.attn_v.weight", "attention_v", 2),
        ("blk.3.ffn_down.weight", "ffn_down", 2),
        ("misc.weight", "other", 0),
    ]),
    (2, 16, True, [
        ("blk.7.attn_v.weight", "attention_v", 0),
        ("blk.0.ffn_down_exps.weight", "ffn_down", 0),
        ("blk.5.attn_v.weight", "attention_v", 1),
        ("blk.5.ffn_down_exps.weight", "ffn_down", 1),
        ("blk.6.ffn_down_exps.weight", "ffn_down", 2),
        ("blk.12.attn_v.weight", "attention_v", 2),
        ("blk.15.ffn_down_exps.weight", "ffn_down", 3),
        ("blk.3.attn_k.weight", "attention_k", 0),
    ]),
]
random_categories = ("attention_v", "attention_q", "attention_k", "ffn_down", "other")
RANDOM_SEEDS = (973148, 32203, 61061, 820447, 741)
for seed in RANDOM_SEEDS:
    rng = random.Random(seed)
    for _ in range(16):
        count = rng.randrange(1, 65)
        experts = rng.choice((1, 2, 8))
        falcon = bool(rng.randrange(2))
        items = []
        attention_index = 0
        down_index = 0
        for ordinal in range(rng.randrange(12, 36)):
            category = rng.choice(random_categories)
            if category == "attention_v":
                name = f"blk.{rng.randrange(count)}.attn_v.weight"
                index = attention_index
                attention_index += 1
            elif category == "ffn_down":
                layer = rng.randrange(count) if experts > 1 else down_index
                suffix = "ffn_down_exps" if experts > 1 else "ffn_down"
                name = f"blk.{layer}.{suffix}.weight"
                index = down_index
                down_index += 1
            elif category == "attention_q":
                name, index = f"blk.{rng.randrange(count)}.attn_q.weight", 0
            elif category == "attention_k":
                name, index = f"blk.{rng.randrange(count)}.attn_k.weight", 0
            else:
                name, index = f"misc.{ordinal}.weight", 0
            items.append((name, category, index))
        scenarios.append((experts, count, falcon, items))

tensors = []
expected_rows = []
with tempfile.TemporaryDirectory(prefix="nl-quant-resolve-list-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_q, ffn_down, attention_k, other };\n"
        "enum Type { Q4_K, Q6_K, Q8_0, Q5_K };\n"
        "static bool use_more_bits(int i_layer, int n_layers) {\n"
        + lambda_body + "\n}\n"
        "static Type select(Category category, int layer, int count, bool falcon, int experts) {\n"
        "  Type type = Q4_K;\n"
        "  if (category == attention_v) { if (experts == 8) type = Q8_0; else if (use_more_bits(layer, count)) type = Q6_K; }\n"
        "  else if (category == ffn_down) {\n"
        "    if (falcon) type = layer < count/16 ? Q6_K : use_more_bits(layer, count) ? Q5_K : Q4_K;\n"
        "    else if (use_more_bits(layer, count)) type = Q6_K;\n"
        "  } else if (category == attention_k && experts == 8) type = Q8_0;\n"
        "  return type;\n}\n"
        "int main() { int category, layer, count, falcon, experts;\n"
        "  while (std::cin >> category >> layer >> count >> falcon >> experts)\n"
        "    std::cout << select((Category)category, layer, count, falcon, experts) << '\\n';\n}\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    request = []
    for experts, count, falcon, items in scenarios:
        attention_count = sum(category == "attention_v" for _, category, _ in items)
        for name, category, index in items:
            tensors.append((experts, count, falcon, name, category))
            # Expert FFN-down follows layer_info's parsed `blk.N` index. The
            # tested names are valid model names, so this is the reference i_layer.
            layer = int(re.match(r"(?:dec\.)?blk\.(\d+)\.", name).group(1)) if category == "ffn_down" and experts > 1 else index
            rule_count = attention_count if category == "attention_v" else count
            request.append(f"{categories[category]} {layer} {rule_count} {int(falcon)} {experts}\n")
    got = subprocess.run([str(exe)], input="".join(request), text=True,
                         capture_output=True, check=True).stdout.splitlines()
    types = ("q4_K", "q6_K", "q8_0", "q5_K")
    if len(got) != len(tensors):
        raise SystemExit("reference returned the wrong tensor count")
    expected_rows = [
        (name, category, types[int(value)])
        for (_experts, _count, _falcon, name, category), value in zip(tensors, got)
    ]
    manual_expected = subprocess.run(
        [str(exe)], input="0 0 2 0 1\n", text=True, capture_output=True,
        check=True,
    ).stdout.strip()
    script = temp / "test.el"
    # Run separate model contexts so the reference receives the same expert and
    # Falcon metadata as each scenario.
    forms = [
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize-options)",
    ]
    cursor = 0
    for experts, count, falcon, items in scenarios:
        rows = expected_rows[cursor:cursor + len(items)]
        cursor += len(items)
        entries = " ".join(
            f'(:name "{name}" :source-type f16 :default-type q4_K)'
            for name, _category, _index in items
        )
        wanted = " ".join(
            f'("{name}" {category} {type_name})'
            for name, category, type_name in rows
        )
        forms.append(
            f"(let* ((actual (nl-llm-quantize-resolve-tensor-list\n"
            f"                '({entries}) nil\n"
            f"                '(:ftype q4_k_m :mix-context (:expert-count {experts}\n"
            f"                  :falcon {'t' if falcon else 'nil'} :ffn-down-count {count}))))\n"
            f"       (expected '({wanted})))\n"
            "  (while expected\n"
            "    (let ((want (pop expected)) (got (pop actual)))\n"
            "      (unless (and (equal (plist-get got :name) (nth 0 want))\n"
            "                   (eq (plist-get got :category) (nth 1 want))\n"
            "                   (eq (plist-get got :type) (nth 2 want)))\n"
            "        (error \"ordered mix context mismatch: wanted=%S got=%S\" want got)))))"
        )
    forms.append(
        "(let ((actual (nl-llm-quantize-resolve-tensor-list\n"
        "               '((:name \"blk.0.attn_v.weight\" :source-type f16 :default-type q4_K)\n"
        "                 (:name \"blk.1.attn_v.weight\" :source-type f16 :default-type q4_K))\n"
        "               '((\"blk\\\\.0\\\\.attn_v\" . q8_0))\n"
        "               '(:ftype q4_k_m :mix-context (:expert-count 1 :ffn-down-count 8)))))\n"
        f"  (unless (equal (mapcar (lambda (entry) (plist-get entry :type)) actual)\n"
        f"                 '(q8_0 {types[int(manual_expected)]}))\n"
        "    (error \"manual tensor override did not preserve reference counters: %S\" actual)))"
    )
    forms.append(
        "(let ((actual (nl-llm-quantize-resolve-tensor-list\n"
        "               '((:name \"blk.0.attn_v.weight\" :source-type f16 :default-type q4_K)\n"
        "                 (:name \"blk.1.attn_v.weight\" :source-type f16 :default-type q4_K))\n"
        "               nil '(:pure t :ftype q4_k_m :mix-context (:expert-count 1 :ffn-down-count 8)))))\n"
        "  (unless (equal (mapcar (lambda (entry) (plist-get entry :type)) actual)\n"
        "                 '(q4_K q4_K))\n"
        "    (error \"pure mode incorrectly ran the tensor mix: %S\" actual)))"
    )
    forms.append(
        "(let ((actual (nl-llm-quantize-resolve-tensor-list\n"
        "               '((:name \"blk.0.attn_v.weight\" :source-type f16 :default-type q4_K\n"
        "                  :allows-quantization nil)\n"
        "                 (:name \"blk.1.attn_v.weight\" :source-type f16 :default-type q4_K))\n"
        "               nil '(:ftype q4_k_m :mix-context (:expert-count 1 :ffn-down-count 8)))))\n"
        f"  (unless (equal (mapcar (lambda (entry) (plist-get entry :type)) actual)\n"
        f"                 '(f16 {types[int(manual_expected)]}))\n"
        "    (error \"ineligible tensor changed reference counters: %S\" actual)))"
    )
    forms.append(f'(princ "ordered tensor-list mix PASS seeds={",".join(map(str, RANDOM_SEEDS))} cases={len(tensors)} each\\n")')
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)

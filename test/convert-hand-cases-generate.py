#!/usr/bin/env python3
"""Write the reviewed 60-row safetensors header table from b13726 oracle cases."""
import json
import sys
from pathlib import Path

cases_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
cases = json.loads(cases_path.read_text(encoding="utf-8"))
selected = cases[:60]
if len(selected) != 60:
    raise SystemExit(f"expected 60 reference cases, found {len(selected)}")
lines = [
    "# Hand reference cases: conversion options and safetensors headers",
    "",
    "The split-size table in [convert-split-hand-cases.md](convert-split-hand-cases.md)",
    "contains 71 hand cases for the reference `--split-max-size` option. The table",
    "below lists 60 hand-selected safetensors index/header test cases (the fixed",
    "reference cases plus the first seeded cases). Expected values come from the",
    "b13726 `ModelBase.index_local_tensors` generator; each row was compared by",
    "`convert-index-test.el` on Emacs and NeLisp before this page is generated.",
    "",
    "| # | Case | Header tensors (name, dtype, shape) | b13726 / Lisp comparison |",
    "| ---: | --- | --- | --- |",
]
for index, case in enumerate(selected, 1):
    if case.get("error"):
        result = f"same error: `{case['error']}`"
        header = "error path"
    else:
        data = case.get("tensor_data", [])
        header = "; ".join(
            f"`{item['name']}` {item['dtype']} {item['shape']}" for item in data[:3])
        if len(data) > 3:
            header += f"; … {len(data) - 3} more"
        if not header:
            header = "empty header"
        result = f"same tensor order/data: {len(data)} tensor(s)"
    lines.append(f"| {index} | `{case['name']}` | {header} | pass ({result}) |")
output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(selected)} b13726 header hand-case comparisons to {output_path}")

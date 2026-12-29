#!/usr/bin/env python3
"""Build split-size cases by extracting the pinned b13726 function."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/convert_hf_to_gguf.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
function = next(node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "split_str_to_n_bytes")
module = ast.Module(body=[function], type_ignores=[])
namespace = {}
exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
reference = namespace["split_str_to_n_bytes"]

cases = []
hand = ["0", "1", "32", "999", "1000", "1K", "2K", "0K", "3M",
        "10M", "1G", "0G", "1k", "1m", "1g", "", "K", "M", "G",
        "-1", "+1", "1.0", "1KB", "1 K", "01", "0007", "999K",
        "1000K", "7M", "25M", "2G", "001G", "12kk", "12MG", "12KM",
        "0.1G", "-2M", "+2M", " 4",
        "4 ", "4\n", "0x10", "1e3", "K1", "1T", "1B", "--", "00K",
        "000M", "000G", "999999999", "999999999K", "1K2", "1_M", "NaN",
        "True", "None", "8T", "0M", "123G", "１２", "１２K", "١٢",
        "١٢K", "²", "²K", "Ⅻ", " ٤K", "+٤_٠K", "4_2M", "_4G"]
for value in hand:
    cases.append(("hand", value))
for seed in range(64):
    rng = random.Random(seed)
    suffixes = ["", "K", "M", "G", "k", "x", ".", " "]
    for _ in range(8):
        prefix = "".join(rng.choice("0123456789+-abc") for _ in range(rng.randrange(0, 12)))
        cases.append((f"seed-{seed}", prefix + rng.choice(suffixes)))
    for _ in range(8):
        alphabet = "０１２٣٤٥٦٧٨٩²Ⅻ\u00a0\u2003\t_+-abc"
        prefix = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 8)))
        cases.append((f"unicode-seed-{seed}", prefix + rng.choice(suffixes)))

out = []
for source, value in cases:
    try:
        result = {"ok": True, "value": reference(value)}
    except Exception as error:  # parity includes the reference exception text
        result = {"ok": False, "error": str(error)}
    out.append({"source": source, "input": value, **result})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} split-size cases from b13726")

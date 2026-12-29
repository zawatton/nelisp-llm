#!/usr/bin/env python3
"""Check generated source option rows against every add_opt in arg.cpp."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "test/generate-cli-options.py"
spec = importlib.util.spec_from_file_location("cli_option_generator", GENERATOR)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)

source = generator.reference_source_options()
expected = generator.source_option_lisp_rows(source)
text = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
begin = text.index("(defconst nl-llm-args-source-option-table\n")
begin = text.index("  '(\n", begin) + len("  '(\n")
end = text.index("  )\n  \"Every common_arg row", begin)
actual = text[begin:end].rstrip("\n").splitlines()
if actual != expected:
    for index, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            raise SystemExit(
                f"generated option row {index} differs from common/arg.cpp:\n"
                f"expected: {want}\nactual:   {got}")
    raise SystemExit(
        f"generated source option row count differs: expected {len(expected)}, "
        f"found {len(actual)}")
if [row["names"] + row["negated"] for row in source] == []:
    raise SystemExit("common/arg.cpp source scanner found no option names")
print(f"source-options={len(source)} every add_opt row and field matches arg.cpp")

#!/usr/bin/env python3
"""Check generated source option rows against every add_opt in arg.cpp."""

import importlib.util
import re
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
main_table = text.split("(defconst nl-llm-args-option-table\n", 1)[1].split(
    "(defconst nl-llm-args-program-option-names\n", 1)[0]
actual_program_names = {}
for line in main_table.splitlines():
    names_match = re.search(r":names \(([^)]*)\)", line)
    programs_match = re.search(r":programs \(([^)]*)\)", line)
    if not (names_match and programs_match):
        continue
    names = re.findall(r'"([^\"]+)"', names_match.group(1))
    programs = re.findall(r'"([^\"]+)"', programs_match.group(1))
    for program in programs:
        actual_program_names.setdefault(program, set()).update(names)
programs = ("llama-cli", "llama-completion", "llama-perplexity", "llama-imatrix",
            "llama-bench", "llama-gguf-split", "llama-batched-bench")
# gguf-split options are local to its parser rather than common/arg.cpp.
# Keep their arity generated from that parser's option branches.
gguf_arities = generator.reference_gguf_split_argument_kinds()
for name, takes_value in gguf_arities.items():
    row = next((line for line in main_table.splitlines()
                if f'"{name}"' in line and '"llama-gguf-split"' in line), None)
    expected = ":takes-value t" if takes_value else ":takes-value nil"
    if row is None or expected not in row:
        raise SystemExit(f"gguf-split parser arity mismatch for {name}: expected {expected}")
for program in programs:
    reference_program = generator.DEFAULT_REF.with_name(program)
    help_text = generator.reference_output(reference_program, "--help")
    required = {name for names, _syntax, _description
                in generator.options_from_help(help_text) for name in names}
    missing = sorted(required - actual_program_names.get(program, set()))
    if missing:
        raise SystemExit(f"{program} source table is missing help names: {missing[:10]}")
print(f"source-options={len(source)} every add_opt row and field matches arg.cpp")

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
templates = generator.reference_builtin_chat_templates(
    generator.reference_output(generator.DEFAULT_REF, "--help"))
text = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
template_line = next((line for line in text.splitlines()
                      if line.startswith("(defconst nl-llm-args--builtin-chat-templates ")), None)
if template_line is None or not all(f'"{name}"' in template_line for name in templates):
    raise SystemExit("compiled built-in chat template list differs from reference help")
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
_numeric_kinds, numeric_parsers = generator.reference_numeric_kinds()
for name, parser in numeric_parsers.items():
    option_rows = [line for line in main_table.splitlines()
                   if f'"{name}"' in line]
    if option_rows and not any(f':numeric-parser "{parser}"' in line
                               for line in option_rows):
        raise SystemExit(f"numeric parser for {name} differs from common/arg.cpp")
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
bench_options = generator.reference_llama_bench_options(
    generator.reference_device_names(generator.DEFAULT_REF),
    generator.reference_tensor_buffer_types(generator.DEFAULT_REF))
bench_rows = [line for line in main_table.splitlines()
              if '"llama-bench"' in line]
bench_help_names = {name for names, _syntax, _description in
                    generator.options_from_help(generator.reference_output(
                        generator.DEFAULT_REF.with_name("llama-bench"), "--help"))
                    for name in names}
for name, row in bench_options.items():
    if name not in bench_help_names:
        continue
    generated = next((line for line in bench_rows
                      if f'"{name}"' in line), None)
    takes = ":takes-value t" if row["takes_value"] else ":takes-value nil"
    parameter = ":parameter :" + row["parameter"]
    validator = (f':validator "{row["validator"]}"' if row["validator"]
                 else ":validator nil")
    if generated is None or takes not in generated or parameter not in generated:
        raise SystemExit(f"llama-bench source mapping mismatch for {name}")
    if validator not in generated:
        raise SystemExit(f"llama-bench source validator mismatch for {name}")
for name, parameter in (("-npp", "n_pp"), ("-ntg", "n_tg"), ("-npl", "n_pl")):
    generated = next((line for line in main_table.splitlines()
                      if f'"{name}"' in line
                      and '"llama-batched-bench"' in line), None)
    if generated is None or f":parameter :{parameter}" not in generated:
        raise SystemExit(f"batched-bench parameter mapping mismatch for {name}")
output_rows = [line for line in main_table.splitlines()
               if '"--output-format"' in line
               and '"llama-batched-bench"' in line]
if not any(':allowed-values ("md" "jsonl")' in line
           and ':value-transform "batched-output-format"' in line
           for line in output_rows):
    raise SystemExit("batched-bench output format mapping differs from source")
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
    if name == "--split-max-size" and ':validator "gguf-size"' not in row:
        raise SystemExit("gguf-split size handler validation is missing")
for program in programs:
    reference_program = generator.DEFAULT_REF.with_name(program)
    help_text = generator.reference_output(reference_program, "--help")
    required = {name for names, _syntax, _description
                in generator.options_from_help(help_text) for name in names}
    missing = sorted(required - actual_program_names.get(program, set()))
    if missing:
        raise SystemExit(f"{program} source table is missing help names: {missing[:10]}")
if any(':names ("-m" "-f")' in line and '"llama-imatrix"' in line
       for line in main_table.splitlines()):
    raise SystemExit("llama-imatrix indented usage example was emitted as an option row")
print(f"source-options={len(source)} every add_opt row and field matches arg.cpp")

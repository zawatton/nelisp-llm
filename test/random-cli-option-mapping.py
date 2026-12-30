#!/usr/bin/env python3
"""Check every option plist key against its b13726 common_params handler."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "test/generate-cli-options.py"
TABLE = ROOT / "lisp/nl-llm-args.el"
PROGRAMS = ("llama-cli", "llama-completion", "llama-perplexity",
            "llama-imatrix", "llama-bench", "llama-gguf-split",
            "llama-batched-bench")


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_cli_options", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generated_rows(source):
    table = source.split("(defconst nl-llm-args-option-table", 1)[1].split(
        "(defconst nl-llm-args-program-option-names", 1)[0]
    rows = {}
    for line in table.splitlines():
        match = re.search(r"\(:names \(([^)]*)\).*?:parameter :([A-Za-z0-9_-]+) "
                          r":parameter-keys (nil|\([^)]*\)) "
                          r"(?::unsigned-parameter (?:t|nil) )?"
                          r"(?::append-values (t) )?"
                          r":constant-assignments \(.*?\) :programs (\([^)]*\))", line)
        if not match:
            continue
        names = re.findall(r'"([^\"]+)"', match.group(1))
        keys = tuple(re.findall(r":([A-Za-z0-9_-]+)", match.group(3)))
        programs = tuple(re.findall(r'"([^\"]+)"', match.group(5)))
        if "llama-cli" not in programs:
            continue
        for name in names:
            rows[name] = (match.group(2), keys, programs, bool(match.group(4)))
    return rows


def expected_rows(generator):
    help_text = generator.reference_output(generator.DEFAULT_REF, "--help")
    options = generator.options_from_help(help_text)
    handler_fields = generator.reference_parameter_names()
    append_options = generator.reference_appending_options(handler_fields)
    program_options = {"llama-cli": {name for names, _, _ in options for name in names}}
    for program in PROGRAMS[1:]:
        program_help = generator.reference_output(
            generator.DEFAULT_REF.with_name(program), "--help")
        program_options[program] = {
            name for names, _, _ in generator.options_from_help(program_help)
            for name in names}
    result = {}
    for names, syntax, _description in options:
        hint = syntax
        for name in sorted(names, key=len, reverse=True):
            hint = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(name) +
                          r"(?![A-Za-z0-9_-])", " ", hint)
        hint = re.sub(r"[ ,]+", " ", hint).strip()
        value_count = (len(hint.split()) if " " in hint and
                       "," not in syntax and ":" not in syntax else 1)
        override = next((generator.PARAMETER_OVERRIDES[name] for name in names
                         if name in generator.PARAMETER_OVERRIDES), None)
        fields = next((handler_fields[name] for name in names
                       if name in handler_fields), ())
        first_long = next((name for name in names if name.startswith("--") and
                           not name.startswith("--no-")), None)
        fallback = (first_long or next((name for name in names
                                        if name.startswith("--no-")), names[0]))
        fallback = fallback.lstrip("-").removeprefix("no-").replace("-", "_")
        parameter = override or (fields[0] if fields else fallback)
        keys = fields if value_count > 1 and len(fields) == value_count else ()
        programs = tuple(program for program in PROGRAMS
                         if any(name in program_options[program] for name in names))
        for name in names:
            result[name] = (parameter, keys, programs,
                            any(option in append_options for option in names))
    return result


def main():
    generator = load_generator()
    actual = generated_rows(TABLE.read_text(encoding="utf-8"))
    expected = expected_rows(generator)
    failures = [(name, value, actual.get(name)) for name, value in expected.items()
                if (actual.get(name) is None or
                    actual[name][0] != value[0] or
                    actual[name][1] != value[1] or
                    actual[name][3] != value[3])]
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    print(f"option_parameter_rows={len(expected)} missing={len(missing)} "
          f"extra={len(extra)} mismatches={len(failures)}")
    for failure in failures[:12]:
        print(f"  {failure[0]}: reference={failure[1]} table={failure[2]}")
    if missing or extra or failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

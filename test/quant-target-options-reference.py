#!/usr/bin/env python3
"""Compare target BPW and size parsing with llama-quantize b13726."""
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
quantize = llama / "build/bin/llama-quantize"
source = (llama / "src/tools/quantize/quantize.cpp").read_text()
bpw_values = (
    "0", "16", "1.25", "+2.5", " 3.125", "1x", "0x1p2",
    "16.0000001", "16.0001", "-0.1", "nan", "inf", "", "foo", "1e99",
    "1e-38", "1e-40", "1e-99", "1e-999", "0e-999", "0x1p-149",
)
size_values = (
    "0", "7", "1b", "1K", "1kib", "1.5mib", "1.25G", "2TiB",
    " 3.5g", "0x1p2k", "", "-1", "nan", "inf", "1kb", "2 kib",
    "foo", "1e999", "9000000000000000000", "1.0B ",
)
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(12):
        value = rng.uniform(-1.0, 17.0)
        bpw_values += (f"{value:.9g}", f" {value:.8e}", f"{value:.7g}tail")
        amount = rng.uniform(0.0, 8.0)
        suffix = rng.choice(("", "b", "K", "kib", "M", "mib", "G", "tib", "kb", "bytes"))
        size_values += (f"{amount:.8g}{suffix}", f"{rng.randrange(100000)}{suffix}")
number_re = re.compile(
    r"^[\t\n\r\f\v ]*([+-]?(?:0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?))"
)


def prefix_number(text):
    match = number_re.match(text)
    if not match:
        raise ValueError(text)
    token = match.group(1)
    return float.fromhex(token) if "0x" in token.lower() else float(token), match.end(1)


def reference_accepts(option, value, directory):
    proc = subprocess.run(
        [str(quantize), option, value, str(directory / "missing-model.gguf"),
         str(directory / "out.gguf"), "Q4_0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    return "failed to load model" in proc.stdout.lower()


def reference_scoring_accepts(value, directory):
    proc = subprocess.run(
        [str(quantize), "--target-scoring", value, str(directory / "missing-model.gguf"),
         str(directory / "out.gguf"), "Q4_0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    return "invalid scoring" not in proc.stdout.lower()


def reference_target_combo(has_bpw, has_size, has_scoring, directory):
    args = [str(quantize)]
    if has_bpw:
        args += ["--target-bpw", "4"]
    if has_size:
        args += ["--target-size", "1k"]
    if has_scoring:
        args += ["--target-scoring", "auto"]
    args += [str(directory / "missing-model.gguf"), str(directory / "out.gguf"), "Q4_0"]
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, check=False)
    output = proc.stdout.lower()
    return "needs --target-bpw" not in output and "usage:" not in output


with tempfile.TemporaryDirectory(prefix="nl-target-options-") as tmp:
    directory = Path(tmp)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    cases = 0
    option_rows = []
    for text in bpw_values:
        accepted = reference_accepts("--target-bpw", text, directory)
        expected = None
        try:
            value, _end = prefix_number(text)
            expected = struct.unpack("<f", struct.pack("<f", value))[0]
            match = number_re.match(text)
            mantissa = re.split("[eEpP]", match.group(1), maxsplit=1)[0]
            input_nonzero = any(char in "123456789abcdefABCDEF" for char in mantissa)
            computed = (math.isfinite(expected) and 0.0 <= expected <= 16.0
                        and (not input_nonzero or abs(expected) >= 2 ** -126
                             or (value != 0.0 and value == expected)))
        except (OverflowError, ValueError, struct.error):
            computed = False
        if accepted != computed:
            raise AssertionError(f"b13726 bpw classifier mismatch for {text!r}: {accepted} / {computed}")
        option_rows.append(("--target-bpw", text,
                            f"accept; float32={expected!r}" if accepted else "reject"))
        if accepted:
            forms.append(
                f"(let ((actual (nl-llm-quantize-parse-target-bpw {json.dumps(text)}))) "
                f"(unless (= actual {expected!r}) "
                f"(error \"target-bpw {text!r}: actual=%S expected=%S\" actual {expected!r})))")
        else:
            forms.append(
                f"(unless (condition-case nil "
                f"(progn (nl-llm-quantize-parse-target-bpw {json.dumps(text)}) nil) "
                f"(error t)) (error \"target-bpw accepted {text!r}\"))")
        cases += 1
    multipliers = {"": 1, "b": 1, "k": 1024, "kib": 1024,
                   "m": 1024 ** 2, "mib": 1024 ** 2,
                   "g": 1024 ** 3, "gib": 1024 ** 3,
                   "t": 1024 ** 4, "tib": 1024 ** 4}
    for text in size_values:
        accepted = reference_accepts("--target-size", text, directory)
        expected = None
        try:
            value, end = prefix_number(text)
            suffix = text[end:].lower()
            product = value * multipliers[suffix]
            computed = math.isfinite(product) and value >= 0 and product < 2 ** 63
            if computed:
                expected = int(product)
        except (KeyError, OverflowError, ValueError):
            computed = False
        if accepted != computed:
            raise AssertionError(f"b13726 size classifier mismatch for {text!r}: {accepted} / {computed}")
        option_rows.append(("--target-size", text,
                            f"accept; bytes={expected}" if accepted else "reject"))
        if accepted:
            forms.append(
                f"(unless (= (nl-llm-quantize-parse-target-size {json.dumps(text)}) {expected}) "
                f"(error \"target-size {text!r} expected={expected}\"))")
        else:
            forms.append(
                f"(unless (condition-case nil "
                f"(progn (nl-llm-quantize-parse-target-size {json.dumps(text)}) nil) "
                f"(error t)) (error \"target-size accepted {text!r}\"))")
        cases += 1
    ftype_match = re.search(
        r"static const char \* get_ftype\(const float bpw\) \{.*?\n\}", source, re.S)
    if not ftype_match:
        raise SystemExit("could not extract b13726 get_ftype")
    thresholds = (1.5625, 1.75, 2.0625, 2.3125, 2.5625, 2.625,
                  3.0625, 3.4375, 4.25, 4.5, 5.5, 6.5625, 8.5, 16.0)
    bpw_cases = [0.0, 16.0]
    for threshold in thresholds:
        bits = struct.unpack("<I", struct.pack("<f", threshold))[0]
        bpw_cases.extend((struct.unpack("<f", struct.pack("<I", bits - 1))[0], threshold))
        if threshold < 16.0:
            bpw_cases.append(struct.unpack("<f", struct.pack("<I", bits + 1))[0])
    for seed in (11, 29, 7851, 657520, 987654321):
        rng = random.Random(seed)
        bpw_cases.extend(rng.uniform(0.0, 16.0) for _ in range(200))
    cpp = directory / "get-ftype-reference.cpp"
    exe = directory / "get-ftype-reference"
    cpp.write_text(
        "#include <algorithm>\n#include <iostream>\n#include <map>\n"
        + ftype_match.group(0) + "\n"
        "int main() { float bpw; while (std::cin >> bpw) "
        "std::cout << get_ftype(bpw) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    str(cpp), "-o", str(exe)], check=True)
    request = "".join(f"{value:.17g}\n" for value in bpw_cases)
    expected_ftypes = subprocess.run([str(exe)], input=request, text=True,
                                     stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(expected_ftypes) != len(bpw_cases):
        raise SystemExit("b13726 get_ftype returned the wrong number of rows")
    for value, expected_ftype in zip(bpw_cases, expected_ftypes):
        forms.append(
            f"(unless (equal (plist-get (nl-llm-quantize-ftype-for-target-bpw {value!r}) :name) "
            f"{json.dumps(expected_ftype)}) "
            f"(error \"get_ftype bpw={value!r} expected={expected_ftype}\"))")
    cases += len(bpw_cases)
    scoring_values = (
        ("auto", "auto"), ("AUTO", "auto"), ("estimated", "estimated"),
        ("EsTiMaTeD", "estimated"), ("measured", "measured"),
        ("MEASURED", "measured"), ("", None), ("automatic", None),
        ("estimate", None), (" measured", None), ("measured ", None),
        ("auto\t", None),
    )
    for text, expected_scoring in scoring_values:
        accepted = reference_scoring_accepts(text, directory)
        if accepted != (expected_scoring is not None):
            raise AssertionError(f"b13726 scoring classifier mismatch for {text!r}")
        option_rows.append(("--target-scoring", text,
                            f"accept; mode={expected_scoring}" if accepted else "reject"))
        if accepted:
            forms.append(
                f"(unless (equal (nl-llm-quantize-parse-target-scoring {json.dumps(text)}) "
                f"{json.dumps(expected_scoring)}) (error \"target-scoring {text!r}\"))")
        else:
            forms.append(
                f"(unless (condition-case nil "
                f"(progn (nl-llm-quantize-parse-target-scoring {json.dumps(text)}) nil) "
                f"(error t)) (error \"target-scoring accepted {text!r}\"))")
        cases += 1
    for has_bpw in (False, True):
        for has_size in (False, True):
            for has_scoring in (False, True):
                accepted = reference_target_combo(has_bpw, has_size, has_scoring, directory)
                expected = not (has_bpw and has_size) and not (has_scoring and not (has_bpw or has_size))
                if accepted != expected:
                    raise AssertionError(
                        f"b13726 target flag combination mismatch: {has_bpw} {has_size} {has_scoring}")
                option_rows.append(("flag combination",
                                    f"bpw={int(has_bpw)},size={int(has_size)},scoring={int(has_scoring)}",
                                    "accept" if accepted else "reject"))
                options = []
                if has_bpw:
                    options.extend((":target-bpw", "4.0"))
                if has_size:
                    options.extend((":target-size", "1024"))
                if has_scoring:
                    options.extend((":target-scoring", '"auto"'))
                plist = "'(" + " ".join(options) + ")"
                if expected:
                    forms.append(
                        f"(unless (nl-llm-quantize-validate-target-options {plist}) "
                        f"(error \"target flag combination rejected {has_bpw} {has_size} {has_scoring}\"))")
                else:
                    forms.append(
                        f"(unless (condition-case nil "
                        f"(progn (nl-llm-quantize-validate-target-options {plist}) nil) "
                        f"(error t)) (error \"target flag combination accepted {has_bpw} {has_size} {has_scoring}\"))")
                cases += 1
    forms.append(f'(princ "TARGET OPTIONS PASS cases={cases} source=b13726\\n")')
    script = directory / "target-options.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp"),
         "-L", str(root / "tools"), "-l", str(root / "tools/quantize.el")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp"), "-L", str(root / "tools"),
         "-l", str(root / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
    output_path = os.environ.get("QUANT_OPTION_CASES_OUT")
    if output_path:
        size_start = len(bpw_values)
        scoring_start = size_start + len(size_values)
        combo_start = scoring_start + len(scoring_values)
        selected = (option_rows[:20]
                    + option_rows[size_start:size_start + 20]
                    + option_rows[scoring_start:scoring_start + 12]
                    + option_rows[combo_start:combo_start + 8])
        if len(selected) < 60:
            raise SystemExit("reference option table has fewer than 60 cases")
        lines = ["| # | Reference option/input | b13726 result |",
                 "|---:|---|---|"]
        lines.extend(f"| {index} | `{option}` `{text}` | {result} |"
                     for index, (option, text, result) in enumerate(selected, 1))
        Path(output_path).write_text("\n".join(lines) + "\n")

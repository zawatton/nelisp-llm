#!/usr/bin/env python3
"""Compare randomized option acceptance with the pinned llama-cli."""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("LLAMA_CLI_REF", "/tmp/llama-ref/build/bin/llama-cli"))
SEED = 104743


def option_rows_from_source(program):
    """Read the complete generated option table, not a curated option list."""
    source = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
    body = source.split("(defconst nl-llm-args-option-table", 1)[1].split(
        "(defconst nl-llm-args-program-option-names", 1)[0]
    rows = []
    for line in body.splitlines():
        if not line.lstrip().startswith("(:names "):
            continue
        names = re.search(r":names \(([^)]*)\)", line)
        count = re.search(r":value-count ([0-9]+)", line)
        takes = re.search(r":takes-value (t|nil)", line)
        kind = re.search(r":numeric-kind (nil|\"[^\"]*\")", line)
        hint = re.search(r":value-hint (nil|\"[^\"]*\")", line)
        environment = re.search(r":environment (nil|\"[^\"]*\")", line)
        allowed = re.search(r":allowed-values \(([^)]*)\)", line)
        programs = re.search(r":programs (\([^)]*\))", line)
        if not (names and count and takes and kind and hint and allowed and programs
                and environment):
            continue
        program_names = re.findall(r'"([^\"]+)"', programs.group(1))
        if program not in program_names:
            continue
        rows.append({
            "names": re.findall(r'"([^\"]+)"', names.group(1)),
            "count": int(count.group(1)),
            "takes": takes.group(1) == "t",
            "kind": kind.group(1).strip('"') if kind.group(1) != "nil" else "",
            "hint": hint.group(1).strip('"') if hint.group(1) != "nil" else "",
            "allowed": re.findall(r'"([^\"]+)"', allowed.group(1)),
            "programs": program_names,
            "environment": (environment.group(1).strip('"')
                            if environment.group(1) != "nil" else None),
        })
    if not rows:
        raise RuntimeError("generated option table was not readable")
    return rows


def random_value(randomizer, row):
    """Choose among heterogeneous values and syntax shapes for one option."""
    allowed = row["allowed"]
    if allowed and randomizer.randrange(3) == 0:
        return randomizer.choice(allowed)
    if row["kind"] in ("int", "unsigned"):
        return randomizer.choice([
            "0", "-1", "1", "2", "8", "64", "511", "512",
            "1024", "-1024", "1tail",
            "  +2suffix", "1e2", "0x10", "", "bad", "π"])
    if row["kind"] in ("float", "double"):
        return randomizer.choice([
            "0", "-0", "0.5", "-1", "1.0", "1e-3", "1e39",
            "0x1p2", "nan", "inf", "-inf", "1.5suffix", "1e",
            ".", "", "bad", "π"])
    return randomizer.choice([
        "", "x", "plain text", "two words", "--threads", "-1",
        "auto", "on", "off", "enabled", "disabled", "none", "0x",
        "1-4", "1,2,3", "1:0.5", "a=b", "π/路径", "bad-value"])


def elisp_string(value):
    return json.dumps(value, ensure_ascii=True)


def cpu_range_value(randomizer):
    shape = randomizer.randrange(8)
    endpoint = lambda: randomizer.choice([
        "", "0", "1", "4", "511", "512", "+2", "-0", "-1", "2tail",
        " 3", "\t7", "999999999999999999999999", "x", "π"])
    if shape == 0:
        return randomizer.choice(["-", "--", "-1", "-511", "0-", "511-"])
    if shape == 1:
        return endpoint() + "-" + endpoint()
    if shape == 2:
        return randomizer.choice(["1-2,3", "1-2,abc", "0-3,4-7", "1-2x"])
    if shape == 3:
        return randomizer.choice(["3--4", "1--", "--2", "1-2-3", "--", "---"])
    if shape == 4:
        return randomizer.choice([" 1- 2", "+1-+2", "\t3-4", "3-\t4", "  -  "])
    if shape == 5:
        return randomizer.choice(["4-2", "511-511", "512-512", "999-999"])
    if shape == 6:
        return "".join(randomizer.choice("0123456789+-x, \t")
                       for _ in range(randomizer.randrange(0, 18)))
    return randomizer.choice(["0x10-20", "01-0002", "-999-4", "4--0", "1-2z"])


def cpu_mask_value(randomizer):
    alphabet = "0123456789abcdefABCDEF"
    shape = randomizer.randrange(9)
    if shape == 0:
        return ""
    if shape == 1:
        return "0x" + "".join(randomizer.choice(alphabet)
                              for _ in range(randomizer.randrange(0, 140)))
    if shape == 2:
        return "".join(randomizer.choice(alphabet)
                       for _ in range(randomizer.choice([1, 2, 31, 32, 127, 128, 129, 256])))
    if shape == 3:
        length = randomizer.choice([1, 8, 127, 128, 129, 140])
        text = "".join(randomizer.choice(alphabet) for _ in range(length))
        position = randomizer.randrange(min(length, 128))
        return text[:position] + "z" + text[position + 1:]
    if shape == 4:
        return randomizer.choice(["0Xff", "0xg", "g", "0x-1", "0 x", "0x "])
    if shape == 5:
        return "".join(randomizer.choice(alphabet + "gZx, ")
                       for _ in range(randomizer.randrange(0, 180)))
    if shape == 6:
        return "".join(randomizer.choice(alphabet) for _ in range(128)) + "!ignored"
    if shape == 7:
        return "0x" + "f" * 128 + "xignored"
    return randomizer.choice(["0", "00", "deadbeef", "0xDEADBEEF", "x0x1"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--program", default="llama-cli",
                        choices=("llama-cli", "llama-completion", "llama-perplexity",
                                 "llama-imatrix", "llama-bench", "llama-gguf-split",
                                 "llama-batched-bench", "llama-server"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--diagnostics", action="store_true",
                        help="also compare the first reference error line")
    parser.add_argument("--mismatch-json", type=Path,
                        help="write every mismatch as a JSON reference case")
    args = parser.parse_args()
    randomizer = random.Random(args.seed)
    cases = []
    reference = REFERENCE.with_name(args.program)
    option_rows = option_rows_from_source(args.program)
    reference_cwd = tempfile.mkdtemp(prefix="nl-llm-cli-options-")
    for _ in range(args.cases):
        skip_help = False
        family = randomizer.randrange(24)
        if randomizer.randrange(4) != 0:
            family = 23
        if family == 0:
            value = randomizer.choice(["-1", "0", "1", "2", "8", "64", "bad"])
            argv = ["--threads", value]
        elif family == 1:
            value = randomizer.choice(["0", "1", "16", "256", "4096", "bad"])
            argv = ["--ctx-size", value]
        elif family == 2:
            argv = [randomizer.choice(["--perf", "--no-perf", "--kv-offload",
                                       "--no-kv-offload", "--no-host",
                                       "-nkvo", "-kvo"])]
        elif family == 3:
            argv = ["--prompt", randomizer.choice(["hello", "two words", "π prompt"])]
        elif family == 4:
            argv = ["--not-a-reference-option"]
        elif family == 5:
            argv = ["--cpu-range", cpu_range_value(randomizer)]
        elif family == 6:
            option, value = randomizer.choice([
                ("--moe-cache-cpu-share", "0.5"),
                ("--moe-cache-cpu-share", "1.1"),
                ("--moe-cache-cpu-share", "bad"),
                ("--spec-draft-p-split", "2.0"),
                ("--spec-draft-p-split", "bad")])
            argv = [option, value]
        elif family == 7:
            option, value = randomizer.choice([
                ("--flash-attn", "auto"), ("--flash-attn", "yes"),
                ("--flash-attn", "enabled"), ("--flash-attn", "-1"),
                ("--flash-attn", "disabled"),
                ("--rope-scaling", "yarn"), ("--rope-scaling", "bad"),
                ("--split-mode", "row"), ("--split-mode", "bad")])
            argv = [option, value]
        elif family == 8:
            option, value = randomizer.choice([
                ("--color", "enabled"), ("--color", "yes"),
                ("--color", "-1"), ("--reasoning", "disabled"),
                ("--reasoning", "yes"),
                ("--spec-draft-sampling", "probabilistic"),
                ("--spec-draft-sampling", "random")])
            argv = [option, value]
        elif family == 9:
            argv = ["--cpu-mask", cpu_mask_value(randomizer)]
        elif family == 10:
            argv = ["--threads", str(randomizer.choice([-1, 0, 2, 8])),
                    "--ctx-size", str(randomizer.choice([0, 16, 64, 512]))]
        elif family == 11:
            argv = ["--threads", str(randomizer.choice([1, 2, 4])),
                    "-t", str(randomizer.choice([3, 5, 7])),
                    "--ctx-size", str(randomizer.choice([0, 32]))]
        elif family == 12:
            argv = ["--perf", "--no-perf", "--color",
                    randomizer.choice(["auto", "enabled", "off"]),
                    "--prompt", randomizer.choice(["plain", "--value", "two words"])]
        elif family == 13:
            argv = ["--threads_batch", "3", "--ctx_size", "64",
                    "--cpu_mask", randomizer.choice(["0x", "deadbeef"])]
        elif family == 14:
            argv = [randomizer.choice(["--threads=3", "--ctx-size=64",
                                       "--prompt=word", "--perf=true"])]
        elif family == 15:
            argv = randomizer.choice([["plain prompt"], ["--", "plain"],
                                      ["prompt", "--threads", "3"]])
        elif family == 16:
            argv = ["--threads", "3",
                    randomizer.choice(["--bad-option", "--ctx-size=8",
                                       "--missing_value"])]
        elif family == 17:
            argv = ["--prompt", randomizer.choice(["--threads", "-t", "-1", ""]),
                    "--threads", str(randomizer.choice([1, 2, 4]))]
        elif family == 18:
            parts = [["--threads", "4"], ["--ctx-size", "128"],
                     ["--prompt", "mixed shape"]]
            randomizer.shuffle(parts)
            argv = [part for group in parts for part in group]
        elif family == 19:
            argv = ["--threads", str(randomizer.choice(["bad", "3"])),
                    "--cpu-range", cpu_range_value(randomizer),
                    "--cpu-mask", cpu_mask_value(randomizer)]
        elif family == 20:
            argv = [randomizer.choice(["--threads", "--ctx-size", "--temp",
                                       "--moe-cache-cpu-share"]),
                    randomizer.choice(["  +2tail", "1.5suffix", "1e2rest",
                                       "nan", "-inf", "1e39", "2147483648",
                                       "bad", "1e", ".", "-0.25tail"])]
        elif family == 21:
            argv = [randomizer.choice([
                "--prio", "--prio-batch", "--spec-draft-prio",
                "--spec-draft-prio-batch", "--prio-batch-draft"]),
                randomizer.choice([
                    "-2", "-1", "-1tail", "0", "3", "3tail", "4",
                    "2147483648", "bad", "1e2", "  +2suffix"])]
        elif family == 22:
            argv = [randomizer.choice([
                "--n-cpu-moe", "--moe-cache-mib", "--n-cpu-ffn",
                "--repeat-last-n", "--dry-penalty-last-n",
                "--spec-ngram-simple-min-hits", "--spec-ngram-map-k-size-n",
                "--spec-ngram-map-k-min-hits", "--reasoning-budget"]),
                randomizer.choice([
                    "-2", "-1", "0", "1", "2", "1024", "1025",
                    "bad", "1tail", "  +1suffix"])]
        else:
            row = randomizer.choice(option_rows)
            option = randomizer.choice(row["names"])
            if option in ("--docker-repo", "-dr"):
                # Any supplied value triggers a real Docker model download.
                argv = [option]
                skip_help = True
            else:
                argv = [option]
                if row["takes"]:
                    if option in ("--hf-repo", "--model-url", "--mmproj-url"):
                        argv.extend(randomizer.choice(["invalid", "not-a-url", "https://"])
                                    for _ in range(row["count"]))
                    else:
                        argv.extend(random_value(randomizer, row)
                                    for _ in range(row["count"]))
        # Reference callbacks can create a cache lock or path while parsing.
        # Give each input the same clean cwd the Lisp side will get.
        shutil.rmtree(reference_cwd)
        os.mkdir(reference_cwd)
        ref = subprocess.run([str(reference), *argv] + ([] if skip_help else ["--help"]),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             check=False, cwd=reference_cwd)
        reference_output = ref.stderr + b"\n" + ref.stdout
        diagnostic_lines = [line.strip() for line in reference_output.splitlines()
                            if line.strip()
                            and not re.match(rb"^[0-9:.]+ E cmn ", line.strip())]
        if ref.returncode and diagnostic_lines:
            error_line = next((line for line in diagnostic_lines
                               if b"error while handling argument " in line),
                              diagnostic_lines[0])
            first_error = re.sub(
                rb"^[0-9:.]+ (?:E )?(?=error while handling argument )", b"",
                error_line)
            try:
                diagnostic = first_error.decode("utf-8")
            except UnicodeDecodeError:
                diagnostic = "<non-UTF8 diagnostic bytes: " + first_error.hex() + ">"
        else:
            diagnostic = ""
        cases.append((argv, ref.returncode == 0, not skip_help, diagnostic))

    entries = " ".join(
        "(" + "(" + " ".join(elisp_string(arg) for arg in argv) + ") "
        + ("t" if accepted else "nil") + " "
        + ("t" if with_help else "nil") + " " + elisp_string(diagnostic) + ")"
        for argv, accepted, with_help, diagnostic in cases)
    expression = (
        "(let ((cases '(" + entries + ")) (failures 0) (started (float-time))) "
        "(dolist (case cases) "
        "(let ((diagnostic \"\")) "
        "(let ((accepted (condition-case err "
        "(progn (nl-llm-args-parse (if (and (nth 2 case) (not (member \"--help\" (car case)))) (append (car case) '(\"--help\")) (car case)) " + elisp_string(args.program) + ") t) "
        "(error (let ((message (cadr err))) "
        "(setq diagnostic (if (and (stringp message) (not (multibyte-string-p message)) "
        "(cl-some (lambda (byte) (> byte 127)) (string-to-list message))) "
        "(concat \"<non-UTF8 diagnostic bytes: \" "
        "(mapconcat (lambda (byte) (format \"%02x\" byte)) (string-to-list message) \"\") \">\") "
        "(error-message-string err)))) nil)))) "
        "(unless (and (eq accepted (nth 1 case)) "
        "(or (not " + ("t" if args.diagnostics else "nil") + ") "
        "(equal (car (split-string diagnostic \"\\n\")) (nth 3 case)))) "
        "(setq failures (1+ failures)) "
        "(when " + ("t" if args.mismatch_json else "nil") + " "
        "(princ (concat \"MISMATCH_JSON:\" (json-encode (vector (car case) (nth 1 case) accepted (nth 3 case) diagnostic)) \"\\n\"))) "
        "(when (< failures 25) (princ (format \"mismatch argv=%S expected=%S actual=%S expected_error=%S actual_error=%S\\n\" "
        "(car case) (nth 1 case) accepted (nth 3 case) diagnostic))))))) "
        "(princ (format \"random_option_cases=%d seed=%d failures=%d parse_ms=%.3f\\n\" "
        f"(length cases) {args.seed} failures (* 1000 (- (float-time) started)))) "
        "(when (> failures 0) (kill-emacs 1)))"
    )
    # Reference callbacks may leave files behind. Run Lisp in a fresh directory
    # so a preceding --output or --save option cannot make a later file check pass.
    shutil.rmtree(reference_cwd)
    os.mkdir(reference_cwd)
    environment = os.environ.copy()
    environment = {key: value for key, value in environment.items()
                   if not key.startswith("LLAMA_ARG_")}
    result = subprocess.run(
        [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "--eval", "(setq load-prefer-newer t)",
         "--eval", "(require 'nl-llm-args)", "--eval",
         "(setq default-directory " + elisp_string(reference_cwd + "/") + ")",
         "--eval", expression],
        env=environment, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False)
    shutil.rmtree(reference_cwd)
    print(result.stdout, end="")
    if args.mismatch_json:
        mismatches = [json.loads(line.removeprefix("MISMATCH_JSON:"))
                      for line in result.stdout.splitlines()
                      if line.startswith("MISMATCH_JSON:")]
        args.mismatch_json.write_text(json.dumps(mismatches, ensure_ascii=False,
                                                 indent=2) + "\n",
                                      encoding="utf-8")
        print(f"mismatch_cases_written={len(mismatches)} file={args.mismatch_json.name}")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

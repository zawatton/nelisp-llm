#!/usr/bin/env python3
"""Compare hand-picked option edge cases with the pinned CLI programs."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("LLAMA_CLI_REF", "/tmp/llama-ref/build/bin/llama-cli"))
FIXTURE = str(ROOT / "test/fixtures/llama-cli-help.txt")
CASES = [
    ("llama-cli", ["--help"], "help spelling"),
    ("llama-cli", ["-h"], "help short alias"),
    ("llama-cli", ["--usage"], "usage alias"),
    ("llama-cli", ["--version"], "version flag"),
    ("llama-cli", ["--completion-bash"], "completion flag"),
    ("llama-cli", ["--threads", "4"], "positive integer"),
    ("llama-cli", ["-t", "-1"], "negative thread sentinel"),
    ("llama-cli", ["--threads", "bad"], "invalid integer"),
    ("llama-cli", ["--ctx-size", "0"], "zero context sentinel"),
    ("llama-cli", ["--batch-size", "1024"], "batch integer"),
    ("llama-cli", ["--ubatch-size", "512"], "ubatch integer"),
    ("llama-cli", ["--keep", "-1"], "keep sentinel"),
    ("llama-cli", ["--cpu-range", "1-4"], "valid CPU range"),
    ("llama-cli", ["--cpu-range", "512-512"], "CPU range boundary"),
    ("llama-cli", ["--cpu-mask", "0x"], "empty CPU mask digits"),
    ("llama-cli", ["--cpu-mask", "0xg"], "invalid CPU mask digit"),
    ("llama-cli", ["--cpu-strict", "1"], "boolean integer"),
    ("llama-cli", ["--prio", "3"], "priority maximum"),
    ("llama-cli", ["--prio", "4"], "priority overflow"),
    ("llama-cli", ["--poll", "101"], "polling has no parser range"),
    ("llama-cli", ["--flash-attn", "auto"], "flash attention enum"),
    ("llama-cli", ["--flash-attn", "invalid"], "invalid flash enum"),
    ("llama-cli", ["--perf"], "positive bool flag"),
    ("llama-cli", ["--no-perf"], "negative bool flag"),
    ("llama-cli", ["--rope-scaling", "yarn"], "rope enum"),
    ("llama-cli", ["--rope-scaling", "invalid"], "invalid rope enum"),
    ("llama-cli", ["--moe-cache-cpu-share", "0.5"], "bounded float in range"),
    ("llama-cli", ["--moe-cache-cpu-share", "1.5suffix"], "bounded float out of range"),
    ("llama-cli", ["--temp", "0.75"], "sampling float"),
    ("llama-cli", ["--top-k", "40"], "sampling integer"),
    ("llama-cli", ["--logit-bias", "12+0.5"], "token bias pair"),
    ("llama-cli", ["--logit-bias", "bad"], "invalid token bias"),
    ("llama-cli", ["--json-schema", '{"type":"object"}'], "JSON schema object"),
    ("llama-cli", ["--json-schema", "not json"], "invalid JSON schema"),
    ("llama-cli", ["--hf-repo", "owner/model"], "valid HF repository"),
    ("llama-cli", ["--hf-repo", "invalid"], "invalid HF repository"),
    ("llama-cli", ["--model-url", "https://"], "URL without authority"),
    ("llama-cli", ["--chat-template", "0x"], "help bypasses template check"),
    ("llama-cli", ["--jinja", "--chat-template", "0x"], "jinja template"),
    ("llama-completion", ["--chat-template", "gemma"], "built-in template"),
    ("llama-completion", ["--chat-template", "0x"], "unsupported template"),
    ("llama-cli", ["--single-turn"], "single turn flag"),
    ("llama-cli", ["--multiline-input"], "multiline flag"),
    ("llama-cli", ["--prompt", "two words"], "prompt with spaces"),
    ("llama-cli", ["--system-prompt", "be concise"], "system prompt"),
    ("llama-cli", ["--reverse-prompt", "STOP"], "reverse prompt"),
    ("llama-cli", ["--display-prompt"], "display prompt flag"),
    ("llama-cli", ["--no-display-prompt"], "hide prompt flag"),
    ("llama-cli", ["--file", FIXTURE], "readable prompt file"),
    ("llama-cli", ["--file", "missing-prompt-file"], "missing prompt file"),
    ("llama-cli", ["--grammar-file", FIXTURE], "readable grammar file"),
    ("llama-cli", ["--kv-offload-dir", "/tmp"], "K/V offload directory"),
    ("llama-cli", ["-ctk", "q8_0"], "cache type enum"),
    ("llama-cli", ["--cache-type-k", "invalid"], "invalid cache type"),
    ("llama-cli", ["--load-mode", "mmap"], "load mode enum"),
    ("llama-cli", ["--load-mode", "invalid"], "invalid load mode"),
    ("llama-cli", ["--lazy-mode", "auto"], "lazy mode enum"),
    ("llama-cli", ["--lazy-mode", "invalid"], "invalid lazy mode"),
    ("llama-perplexity", ["--ppl-stride", "2"], "perplexity stride"),
    ("llama-perplexity", ["--ppl-stride", "bad"], "invalid perplexity stride"),
    ("llama-imatrix", ["--in-file", FIXTURE], "readable imatrix input"),
    ("llama-imatrix", ["--in-file", "missing-imatrix-file"], "missing imatrix input"),
    ("llama-imatrix", ["-m", "model.gguf"], "model path does not load under help"),
    ("llama-bench", ["--repetitions", "1"], "benchmark repetitions"),
    ("llama-bench", ["--output", "csv"], "benchmark CSV format"),
    ("llama-bench", ["--output", "invalid"], "deferred benchmark format"),
    ("llama-bench", ["--device", "none"], "benchmark CPU device"),
    ("llama-batched-bench", ["-npp", "1,2"], "batched prompt lengths"),
    ("llama-batched-bench", ["-npp", "1,bad"], "invalid batched prompt lengths"),
    ("llama-batched-bench", ["--output-format", "jsonl"], "batched JSONL"),
    ("llama-batched-bench", ["--output-format", "invalid"], "invalid batched format"),
    ("llama-gguf-split", ["--split-max-size", "10M"], "valid split size"),
    ("llama-gguf-split", ["--split-max-size", "10"], "split size without unit"),
    ("llama-gguf-split", ["--split-max-tensors", "10"], "split tensor count"),
    ("llama-gguf-split", ["--merge"], "merge mode"),
    ("llama-gguf-split", ["-h"], "split parser rejects short help"),
    ("llama-server", ["--host", "127.0.0.1"], "server host address"),
    ("llama-server", ["--host", ","], "server host list requires an address"),
    ("llama-server", ["--parallel", "4"], "server parallelism"),
    ("llama-server", ["--parallel", "0"], "server parallelism rejects zero"),
    ("llama-server", ["--parallel", "bad"], "server parallelism integer error"),
    ("llama-cli", ["--parallel", "0"], "CLI parallel accepts zero"),
    ("llama-server", ["--service-sock", "llama.sock"], "service socket suffix"),
    ("llama-server", ["--service-sock", "llama.socket"], "invalid service socket suffix"),
    ("llama-server", ["--agent"], "enable all server tools and MCP proxy"),
    ("llama-server", ["--no-agent"], "disable server tools and MCP proxy"),
    ("llama-server", ["--pooling", "rank"], "server pooling rank enum"),
    ("llama-server", ["--tools", "read_file,grep_search"], "server tool list"),
    ("llama-server", ["--cache-prompt"], "server prompt cache flag"),
    ("llama-server", ["--slot-save-path", "."], "server slot save directory"),
    ("llama-server", ["--slot-save-path", "missing-directory"], "missing server slot directory"),
    ("llama-server", ["--connect-code", "0123456789abcdef0123456789abcdef01234567"], "40-character connect code"),
    ("llama-server", ["--connect-code", "short"], "invalid connect code length"),
]
INI_CASES = [
    ("llama-cli", "[default]\nparallel = 0\n", "config.ini parallel zero for CLI"),
    ("llama-server", "[default]\nparallel = 0\n", "config.ini parallel zero for server"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    args = parser.parse_args()
    reference_cwd = tempfile.mkdtemp(prefix="nl-llm-cli-hand-")
    expected = []
    for program, argv, label in CASES:
        shutil.rmtree(reference_cwd)
        os.mkdir(reference_cwd)
        reference = REFERENCE.with_name(program)
        with_help = argv if any(arg in ("-h", "--help", "--usage") for arg in argv) else [*argv, "--help"]
        ref = subprocess.run([str(reference), *with_help], cwd=reference_cwd,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             check=False)
        expected.append(ref.returncode == 0)

    ini_expected = []
    for program, contents, _label in INI_CASES:
        with tempfile.TemporaryDirectory(prefix="nl-llm-cli-ini-ref-") as config_home:
            config = Path(config_home) / "llama/config.ini"
            config.parent.mkdir(parents=True)
            config.write_text(contents, encoding="utf-8")
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith("LLAMA_ARG_")}
            env["XDG_CONFIG_HOME"] = config_home
            ref = subprocess.run(
                [str(REFERENCE.with_name(program)), "--help"], env=env,
                cwd=reference_cwd, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, check=False)
            ini_expected.append(ref.returncode == 0)

    entries = " ".join(
        "(" + json.dumps(program) + " (" + " ".join(json.dumps(item) for item in argv)
        + ") " + ("t" if accepted else "nil") + ")"
        for (program, argv, _label), accepted in zip(CASES, expected))
    ini_entries = " ".join(
        "(" + json.dumps(program) + " " + json.dumps(contents)
        + " " + ("t" if accepted else "nil") + ")"
        for (program, contents, _label), accepted in zip(INI_CASES, ini_expected))
    expression = (
        "(let ((cases '(" + entries + ")) (ini-cases '(" + ini_entries
        + ")) (fails 0)) (dolist (case cases) "
        "(let ((arguments (nth 1 case))) "
        "(unless (cl-some (lambda (arg) (member arg '(\"-h\" \"--help\" \"--usage\"))) arguments) "
        "(setq arguments (append arguments '(\"--help\")))) "
        "(let ((got (condition-case nil (progn (nl-llm-args-parse arguments (nth 0 case)) t) (error nil)))) "
        "(unless (eq got (nth 2 case)) (setq fails (1+ fails)) "
        "(princ (format \"hand_mismatch %S expected=%S got=%S\\n\" case (nth 2 case) got)))))) "
        "(dolist (case ini-cases) (let* ((base (make-temp-file \"nl-llm-ini-\" t)) "
        "(config-home (expand-file-name \"config\" base)) "
        "(config (expand-file-name \"llama/config.ini\" config-home))) "
        "(unwind-protect (progn (make-directory (file-name-directory config) t) "
        "(with-temp-file config (insert (nth 1 case))) "
        "(let ((process-environment (copy-sequence process-environment))) "
        "(setenv \"HOME\" base) (setenv \"XDG_CONFIG_HOME\" config-home) "
        "(setenv \"LLAMA_ARG_N_PARALLEL\" nil) "
        "(let ((got (condition-case nil (progn "
        "(nl-llm-args-parse '(\"--help\") (car case)) t) (error nil)))) "
        "(unless (eq got (nth 2 case)) (setq fails (1+ fails)) "
        "(princ (format \"hand_ini_mismatch %S expected=%S got=%S\\n\" case (nth 2 case) got)))))) "
        "(delete-directory base t)))) "
        "(princ (format \"hand_cases=%d ini_cases=%d failures=%d\\n\" (length cases) (length ini-cases) fails)) "
        "(when (> fails 0) (kill-emacs 1)))"
    )
    shutil.rmtree(reference_cwd)
    os.mkdir(reference_cwd)
    result = subprocess.run(
        [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "--eval", "(setq load-prefer-newer t)", "--eval", "(require 'nl-llm-args)",
         "--eval", "(setq default-directory " + json.dumps(reference_cwd + "/") + ")",
         "--eval", expression], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
        env={key: val for key, val in os.environ.items() if not key.startswith("LLAMA_ARG_")})
    shutil.rmtree(reference_cwd)
    if result.returncode:
        print(result.stdout, end="")
        raise SystemExit(result.returncode)
    rows = ["| # | Tool | argv | Reference | Lisp | Case |",
            "|---:|---|---|---|---|---|"]
    for index, ((program, argv, label), accepted) in enumerate(zip(CASES, expected), 1):
        outcome = "accept" if accepted else "reject"
        display_argv = [item.replace(str(ROOT) + "/", "") for item in argv]
        rows.append(f"| {index} | `{program}` | `{json.dumps(display_argv, ensure_ascii=False)}` | {outcome} | {outcome} | {label} |")
    for index, ((program, _contents, label), accepted) in enumerate(
            zip(INI_CASES, ini_expected), len(CASES) + 1):
        outcome = "accept" if accepted else "reject"
        rows.append(f"| {index} | `{program}` | `[default] parallel=0` | {outcome} | {outcome} | {label} |")
    doc = ROOT / "docs/cli.md"
    text = doc.read_text(encoding="utf-8")
    marker = "## Hand reference option cases\n"
    section = marker + "\n" + "\n".join(rows) + "\n"
    text = text.split(marker, 1)[0].rstrip() + "\n\n" + section if marker in text else text.rstrip() + "\n\n" + section
    doc.write_text(text, encoding="utf-8")
    print(result.stdout, end="")
    print(f"hand_case_table={len(CASES) + len(INI_CASES)} reference comparisons=matched")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the CLI option index from the pinned llama-cli reference."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF = Path("/tmp/llama-ref/build/bin/llama-cli")
FLAG = re.compile(r"(?<!\S)(--?[A-Za-z0-9][A-Za-z0-9-]*)")


def reference_help(program):
    result = subprocess.run([str(program), "--help"], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8")
    if result.returncode:
        raise SystemExit(f"reference --help exited {result.returncode}")
    return result.stdout


def options_from_help(help_text):
    options = []
    for line in help_text.splitlines():
        names = FLAG.findall(line[:40])
        if names:
            options.append((names, line[40:].rstrip()))
    if not options:
        raise SystemExit("reference help contained no option rows")
    return options


def lisp_string(value):
    return json.dumps(value, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=Path,
                        default=Path(os.environ.get("LLAMA_CLI_REF", DEFAULT_REF)))
    parser.add_argument("--help-fixture", type=Path,
                        default=ROOT / "test/fixtures/llama-cli-help.txt")
    args = parser.parse_args()
    help_text = reference_help(args.ref)
    options = options_from_help(help_text)
    args.help_fixture.parent.mkdir(parents=True, exist_ok=True)
    args.help_fixture.write_text(help_text, encoding="utf-8")
    rows = []
    for names, description in options:
        names_lisp = " ".join(lisp_string(name) for name in names)
        rows.append(f"   (:names ({names_lisp}) :description {lisp_string(description)})")
    generated = "\n".join([
        ";;; nl-llm-args.el --- llama.cpp command-line argument metadata  -*- lexical-binding: t; -*-",
        ";; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.",
        ";; Generated option rows: python3 test/generate-cli-options.py.",
        "",
        "(require 'cl-lib)",
        "",
        f"(defconst nl-llm-args--reference-help {lisp_string(help_text)}",
        '  "Exact `llama-cli --help` text from the pinned reference build.")',
        "",
        "(defconst nl-llm-args-option-table",
        "  '(",
        *rows,
        "  )",
        '  "Option rows generated from the pinned reference program output.")',
        "",
        "(defun nl-llm-args-option-names ()",
        '  "Return all option spellings advertised by the reference CLI."',
        "  (let (names)",
        "    (dolist (row nl-llm-args-option-table (nreverse names))",
        "      (dolist (name (plist-get row :names))",
        "        (push name names)))))",
        "",
        "(defun nl-llm-args-missing-options (advertised parsed)",
        '  "Return names in ADVERTISED absent from PARSED, preserving order."',
        "  (let ((seen (make-hash-table :test 'equal)) missing)",
        "    (dolist (name parsed) (puthash name t seen))",
        "    (dolist (name advertised)",
        "      (unless (gethash name seen) (push name missing)))",
        "    (nreverse missing)))",
        "",
        "(defun nl-llm-args-help ()",
        '  "Return the pinned reference CLI help text without starting a process."',
        "  nl-llm-args--reference-help)",
        "",
        "(defun nl-llm-args-parse (arguments)",
        '  "Parse the initial help-only CLI case from ARGUMENTS.',
        "Return a plist on success, or signal `user-error' for an unknown option.",
        "The option table comes from the pinned reference's own help output.",
        '"',
        "  (let ((remaining arguments) (result nil))",
        "    (while remaining",
        "      (let ((arg (pop remaining)))",
        '        (cond ((member arg \'("-h" "--help" "--usage"))',
        "               (setq result (plist-put result :help t)))",
        '              ((string-prefix-p "-" arg)',
        '               (user-error "Unknown option: %s" arg))',
        "              (t (setq result (plist-put result :positionals",
        "                                     (append (plist-get result :positionals)",
        "                                             (list arg))))))))",
        "    result))",
        "",
        "(provide 'nl-llm-args)",
        ";;; nl-llm-args.el ends here",
        "",
    ])
    (ROOT / "lisp/nl-llm-args.el").write_text(generated, encoding="utf-8")
    print(f"options={len(options)} unique_names={len(set(n for row, _ in options for n in row))}")


if __name__ == "__main__":
    main()

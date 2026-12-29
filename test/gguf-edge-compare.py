#!/usr/bin/env python3
"""Verify runtime verdicts and write the required reference case table."""

import json
import re
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-edge")
    cases = json.loads((outdir / "expected.json").read_text(encoding="utf-8"))
    runtimes = {}
    for runtime in ("emacs", "nelisp"):
        runtimes[runtime] = json.loads(
            (outdir / f"results-{runtime}.json").read_text(encoding="utf-8"))
        actual = runtimes[runtime]
        if len(actual) != len(cases):
            raise SystemExit(f"{runtime}: {len(actual)} results for {len(cases)} cases")
        for expected, result in zip(cases, actual):
            if expected["name"] != result["name"] or expected["reference"] != result["accepted"]:
                raise SystemExit(
                    f"{runtime}: {expected['name']} reference={expected['reference']} "
                    f"runtime={result['accepted']}")

    lines = [
        f"## {len(cases)} hand-picked header cases",
        "",
        "The expected column comes from the b13726 `llama-gguf FILE r 1` reader. "
        "The Emacs and NeLisp columns are the results of the test harness against "
        "the same generated files.",
        "",
        "| Case | b13726 | Emacs | NeLisp |",
        "| --- | --- | --- | --- |",
    ]
    for index, case in enumerate(cases):
        emacs = runtimes["emacs"][index]["accepted"]
        nelisp = runtimes["nelisp"][index]["accepted"]
        verdict = lambda value: "accept" if value else "reject"
        lines.append(f"| {case['name']} | {verdict(case['reference'])} | "
                     f"{verdict(emacs)} | {verdict(nelisp)} |")
    lines.append("")
    doc = root / "docs" / "gguf.md"
    contents = doc.read_text(encoding="utf-8")
    contents = re.sub(
        r"(?ms)^## [0-9]+ hand-picked header cases\n.*?(?=^## |\Z)",
        "", contents)
    contents = contents.rstrip() + "\n\n"
    doc.write_text(contents + "\n".join(lines), encoding="utf-8")
    print(f"all {len(cases)} edge cases match b13726 in Emacs and NeLisp")


if __name__ == "__main__":
    main()

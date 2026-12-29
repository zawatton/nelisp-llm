#!/usr/bin/env python3
"""Capture lazy trigger positions from llama.cpp b13726's grammar library."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


CASES = [
    ("tool:([a-z]+)", "call tool:open"),
    ("^JSON:(.*)$", "JSON:{\"ok\":true}"),
    ("x()([a-z]+)", "xabc"),
    ("^tool:(.*)$", "prefix tool:open"),
    ("^tool:([a-z]+)$", "tool:open\n"),
    ("trigger", "prefix trigger suffix"),
    ("日", "prefix 日 suffix"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--fixture", default="test/fixtures/grammar-lazy-reference-fixture.el")
    args = parser.parse_args()
    root = Path(args.reference_root)
    source = Path("test/grammar-lazy-reference.cpp")
    library_dir = root / "build/bin"
    with tempfile.TemporaryDirectory(prefix="grammar-lazy-") as directory:
        executable = Path(directory) / "grammar-lazy-reference"
        command = [os.environ.get("CXX", "c++"), "-std=c++17",
                   "-I", str(root / "src/src"), "-I", str(root / "src/include"),
                   "-I", str(root / "src/ggml/include"),
                   str(source), str(library_dir / "libllama.so.1.2.0"),
                   f"-Wl,-rpath,{library_dir}", "-o", str(executable)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        payload = "".join(f"{pattern.encode().hex()}\n{text.encode().hex()}\n"
                          for pattern, text in CASES)
        output = subprocess.run([str(executable)], input=payload, text=True,
                                capture_output=True, check=True).stdout.splitlines()
    if len(output) != len(CASES) + 2:
        raise RuntimeError("reference returned the wrong number of trigger rows")
    target = Path(args.fixture)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fixture:
        fixture.write(";;; grammar-lazy-reference-fixture.el --- b13726 trigger data -*- lexical-binding: t; -*-\n")
        fixture.write("(setq nl-llm-grammar-lazy-reference-fixture\n  '(\n")
        for (pattern, text), start in zip(CASES, output[:len(CASES)]):
            fixture.write(f"    ({json.dumps(pattern)} {json.dumps(text)} {int(start)})\n")
        fixture.write("    ))\n")
        fixture.write("(setq nl-llm-grammar-lazy-token-reference-fixture\n  '(\n")
        for expected in output[len(CASES):]:
            name, value = expected.split()
            fixture.write(f"    ({json.dumps(name)} {int(value)})\n")
        fixture.write("    ))\n")
    print(f"reference lazy trigger cases: {len(CASES)}; fixture bytes: {target.stat().st_size}")


if __name__ == "__main__":
    main()

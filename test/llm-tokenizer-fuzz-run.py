#!/usr/bin/env python3
"""Run generated tokenizer cases against b13726, Emacs Lisp, and NeLisp."""
import os
import subprocess
import sys
from pathlib import Path

seed = int(sys.argv[1])
variants = int(sys.argv[2]) if len(sys.argv) > 2 else 40
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 120
root = Path(__file__).resolve().parents[1]
outdir = Path(f"/tmp/llm-tokenizer-fuzz-{seed}")
env = os.environ.copy()
env["LLAMA_REF"] = "/tmp/llama-ref"
subprocess.run([sys.executable, str(root / "test/llm-tokenizer-fuzz-gen.py"),
                str(seed), str(outdir), str(variants), str(cases)],
               check=True, env=env, stdout=subprocess.DEVNULL)
models = sorted(outdir.glob("*.gguf"), key=lambda p: int(p.stem))
totals = {"emacs": [0, 0], "nelisp": [0, 0]}
failures = []
for model in models:
    inp = model.with_suffix(".in")
    desc = model.with_suffix(".desc").read_text(errors="replace")
    ref = subprocess.run(["/tmp/llm-tokenizer-fuzz-ref", str(model)],
                         input=inp.read_text(), text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if ref.stdout.strip() == "NOLOAD" or ref.returncode:
        reason = ("reference NOLOAD" if ref.stdout.strip() == "NOLOAD"
                  else "reference abort: " + ref.stderr.splitlines()[-1][:120])
        failures.append((model.stem, reason, desc[:100]))
        continue
    expected = ref.stdout.splitlines()
    for name, command in (
        ("emacs", ["emacs", "-Q", "--batch", "-L", "lisp", "-l",
                   "test/llm-tokenizer-fuzz.el"]),
        ("nelisp", ["/tmp/llm/nelisp/target/nelisp", "-L", "lisp", "-L",
                    "/tmp/llm/nelisp-photon/lisp", "--load",
                    "test/llm-tokenizer-fuzz.el"])):
        runenv = env | {"LLM_TOKENIZER_FUZZ_MODEL": str(model),
                        "LLM_TOKENIZER_FUZZ_INPUT": str(inp)}
        got = subprocess.run(command, cwd=root, env=runenv, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        actual = got.stdout.splitlines()
        differences = sum(a != b for a, b in zip(expected, actual)) + abs(len(expected) - len(actual))
        totals[name][0] += len(expected)
        totals[name][1] += differences
        if got.returncode or differences:
            failures.append((model.stem, name + " " + str(differences), desc[:100]))
print(f"seed={seed} models={len(models)} cases={totals['emacs'][0]} "
      f"emacs_diffs={totals['emacs'][1]} nelisp_diffs={totals['nelisp'][1]}")
for failure in failures[:12]:
    print("FAIL " + " ".join(failure))

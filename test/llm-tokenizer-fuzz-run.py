#!/usr/bin/env python3
"""Run generated tokenizer cases against b13726, Emacs Lisp, and NeLisp."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

seed = int(sys.argv[1])
variants = int(sys.argv[2]) if len(sys.argv) > 2 else 40
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 120
only = int(sys.argv[4]) if len(sys.argv) > 4 else None
root = Path(__file__).resolve().parents[1]
outdir = Path(f"/tmp/llm-tokenizer-fuzz-{seed}")
env = os.environ.copy()
env["LLAMA_REF"] = "/tmp/llama-ref"
shutil.rmtree(outdir, ignore_errors=True)
subprocess.run([sys.executable, str(root / "test/llm-tokenizer-fuzz-gen.py"),
                str(seed), str(outdir), str(variants), str(cases)],
               check=True, env=env, stdout=subprocess.DEVNULL)
models = sorted(outdir.glob("*.gguf"), key=lambda p: int(p.stem))
if only is not None:
    models = [model for model in models if int(model.stem) == only]
totals = {name: [0, 0, 0, 0] for name in ("emacs", "nelisp")}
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
        print(f"vocab {model.stem}/{len(models)} reference skipped: {reason}",
              flush=True)
        continue
    expected = ref.stdout.splitlines()
    case_inputs = inp.read_text().splitlines()
    ids_only = bool(env.get("LLM_TOKENIZER_IDS_ONLY"))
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
        if actual and actual[-1] == "nil":
            actual.pop()  # NeLisp prints the top-level load result.
        id_differences = 0
        unparse_differences = 0
        plain_differences = 0
        first_detail = None
        first_index = None
        for case_index, (left, right) in enumerate(zip(expected, actual)):
            left_fields, right_fields = left.split("|"), right.split("|")
            if len(left_fields) != 3 or len(right_fields) != 3:
                id_differences += 1
                unparse_differences += 1
                plain_differences += 1
                continue
            id_differences += left_fields[0] != right_fields[0]
            if not ids_only:
                unparse_differences += left_fields[1] != right_fields[1]
                plain_differences += left_fields[2] != right_fields[2]
            if (first_detail is None
                    and (left_fields[0] != right_fields[0]
                         or (not ids_only
                             and (left_fields[1] != right_fields[1]
                                  or left_fields[2] != right_fields[2])))):
                first_detail = (left, right)
                first_index = case_index
        missing = abs(len(expected) - len(actual))
        id_differences += missing
        unparse_differences += missing
        plain_differences += missing
        totals[name][0] += len(expected)
        totals[name][1] += id_differences
        totals[name][2] += unparse_differences
        totals[name][3] += plain_differences
        differences = id_differences + unparse_differences + plain_differences
        if got.returncode or differences:
            detail = ""
            if first_detail is not None:
                detail = " first=" + repr(first_detail)
                if first_index is not None and first_index < len(case_inputs):
                    detail += " input=" + case_inputs[first_index][:180]
            failures.append((model.stem, name + " " + str(differences), desc[:100] + detail))
    print(f"vocab {model.stem}/{len(models)} checked", flush=True)
print(f"seed={seed} models={len(models)} cases={totals['emacs'][0]} "
      f"emacs_ids={totals['emacs'][1]} emacs_unparse={totals['emacs'][2]} "
      f"emacs_plain={totals['emacs'][3]} nelisp_ids={totals['nelisp'][1]} "
      f"nelisp_unparse={totals['nelisp'][2]} nelisp_plain={totals['nelisp'][3]}")
for failure in failures[:12]:
    print("FAIL " + " ".join(failure))

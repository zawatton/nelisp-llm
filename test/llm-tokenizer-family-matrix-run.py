#!/usr/bin/env python3
"""Compare every b13726 pre type on Qwen2, Llama BPE, and GPT-2 vocabularies."""
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

seed = int(sys.argv[1])
cases = int(sys.argv[2]) if len(sys.argv) > 2 else 20200
root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
source = (llama / "src/src/llama-vocab.cpp").read_text()
pres = sorted(set(["default", *re.findall(
    r'tokenizer_pre == "([^"]*)"', source)]))
families = ("ggml-vocab-qwen2.gguf", "ggml-vocab-llama-bpe.gguf",
            "ggml-vocab-gpt-2.gguf")
jobs = [(pre, family) for pre in pres for family in families]
totals = [0, 0, 0, 0, 0, 0, 0]
failures = []
skips = []


def run(index, pre, family):
    run_seed = seed + index
    env = os.environ | {
        "LLAMA_REF": str(llama),
        "LLM_TOKENIZER_PRE_MATRIX": "1",
        "LLM_TOKENIZER_PRE_MATRIX_PRE": pre,
        "LLM_TOKENIZER_PRE_MATRIX_BASE": family,
    }
    if pre == "kimi-k2" and family == "ggml-vocab-llama-bpe.gguf":
        env["LLM_TOKENIZER_PRE_MATRIX_FLAGS"] = (
            "add_eos_token=1,remove_extra_whitespaces=1")
    result = subprocess.run([
        sys.executable, str(root / "test/llm-tokenizer-fuzz-run.py"),
        str(run_seed), "0", str(cases)], cwd=root, env=env,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    shutil.rmtree(Path(f"/tmp/llm-tokenizer-fuzz-{run_seed}"),
                  ignore_errors=True)
    lines = result.stdout.splitlines()
    summary = next((line for line in lines if line.startswith("seed=")), "")
    values = re.search(r"cases=(\d+) emacs_ids=(\d+) emacs_unparse=(\d+) "
                       r"emacs_plain=(\d+) nelisp_ids=(\d+) "
                       r"nelisp_unparse=(\d+) nelisp_plain=(\d+)", summary)
    model = Path(family).stem
    known_skip = (pre == "whitespace" and any(
        "reference skipped:" in line for line in lines))
    no_unknown = (pre == "soprano" and "cases=0" in summary and
                  any("SKIP soprano without unknown token" in line
                      for line in lines))
    if known_skip or no_unknown:
        return index, pre, model, run_seed, "SKIP", summary, result.returncode, lines
    if not values:
        return index, pre, model, run_seed, "FAIL", summary, result.returncode, lines
    counts = list(map(int, values.groups()))
    return index, pre, model, run_seed, "OK", counts, result.returncode, lines


with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(run, i, pre, family)
               for i, (pre, family) in enumerate(jobs)]
    for future in as_completed(futures):
        index, pre, model, run_seed, status, result, code, lines = future.result()
        if status == "OK":
            n, *counts = result
            totals[0] += n
            for at, value in enumerate(counts):
                totals[at + 1] += value
            if code or any(line.startswith("FAIL ") for line in lines):
                status = "FAIL"
                failures.append((pre, model, run_seed, lines[-2:]))
            print(f"pre={pre} vocab={model} seed={run_seed} cases={n} "
                  f"emacs={counts[:3]} nelisp={counts[3:]} {status}",
                  flush=True)
        elif status == "SKIP":
            skips.append((pre, model, run_seed))
            print(f"pre={pre} vocab={model} seed={run_seed} {result}", flush=True)
        else:
            failures.append((pre, model, run_seed, lines[-3:]))
            print(f"pre={pre} vocab={model} seed={run_seed} FAIL "
                  f"{result!r} rc={code}", flush=True)

print(f"TOTAL cases={totals[0]} emacs_ids={totals[1]} "
      f"emacs_unparse={totals[2]} emacs_plain={totals[3]} "
      f"nelisp_ids={totals[4]} nelisp_unparse={totals[5]} "
      f"nelisp_plain={totals[6]} skips={len(skips)} failures={len(failures)}")
for skip in skips:
    print("SKIP " + " ".join(map(str, skip)))
for failure in failures[:12]:
    print("FAIL " + repr(failure))
sys.exit(bool(failures))

#!/usr/bin/env python3
"""Compare 20,000 short and 200 long regex inputs for each b13726 pre type."""
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

seed = int(sys.argv[1])
root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
source = (llama / "src/src/llama-vocab.cpp").read_text()
pres = sorted(set(["default", *re.findall(
    r'tokenizer_pre == "([^"]*)"', source)]))
selected = os.environ.get("LLM_TOKENIZER_REGEX_GRID_PRE_LIST")
if selected:
    wanted = set(selected.split(","))
    unknown = wanted.difference(pres)
    if unknown:
        raise RuntimeError("unknown regex-grid pre-tokenizer(s): "
                           + ", ".join(sorted(unknown)))
    pres = [pre for pre in pres if pre in wanted]
totals = [0, 0, 0, 0, 0, 0, 0]
skips = []

def run_pre(index, pre):
    run_seed = seed + index
    env = os.environ | {
        "LLAMA_REF": str(llama),
        "LLM_TOKENIZER_REGEX_GRID": "1",
        "LLM_TOKENIZER_REGEX_GRID_PRE": pre,
        "LLM_TOKENIZER_IDS_ONLY": "1",
    }
    result = subprocess.run([
        sys.executable, str(root / "test/llm-tokenizer-fuzz-run.py"),
        str(run_seed), "0", "20200"],
        cwd=root, env=env, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT)
    lines = result.stdout.splitlines()
    summary = next((line for line in lines if line.startswith("seed=")), "")
    failed = [line for line in lines if line.startswith("FAIL ")]
    skipped = [line for line in lines if "reference skipped:" in line]
    shutil.rmtree(Path(f"/tmp/llm-tokenizer-fuzz-{run_seed}"),
                  ignore_errors=True)
    return index, pre, result.returncode, summary, failed, skipped, result.stdout

with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(run_pre, index, pre)
               for index, pre in enumerate(pres)]
    for future in as_completed(futures):
        index, pre, code, summary, failed, skipped, output = future.result()
        if summary:
            print(f"pre={pre} {summary}", flush=True)
            values = re.search(r"cases=(\d+) emacs_ids=(\d+) emacs_unparse=(\d+) "
                               r"emacs_plain=(\d+) nelisp_ids=(\d+) "
                               r"nelisp_unparse=(\d+) nelisp_plain=(\d+)", summary)
            if values:
                n, *counts = map(int, values.groups())
                totals[0] += n
                for at, value in enumerate(counts):
                    totals[at + 1] += value
                if pre == "soprano" and n == 0:
                    skipped.append("reference vocab lacks the required unknown token")
        else:
            print(f"pre={pre} runner-exit={code} "
                  f"output={output[-300:]!r}", flush=True)
            failed.append("runner did not produce summary")
        if failed:
            print(f"pre={pre} FAILS={failed[:4]}", flush=True)
        if skipped:
            skips.extend((pre, line) for line in skipped)
print("TOTAL cases=%d emacs_ids=%d emacs_unparse=%d emacs_plain=%d "
      "nelisp_ids=%d nelisp_unparse=%d nelisp_plain=%d" % tuple(totals),
      flush=True)
for pre, line in skips:
    print(f"SKIP pre={pre} {line}", flush=True)

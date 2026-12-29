#!/usr/bin/env python3
"""Compare selected option spellings in b13726 help and generated Lisp data."""

import importlib.machinery
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("LLAMA_CLI_REF", "/tmp/llama-ref/build/bin/llama-cli"))
CASES = [
    ("-h", "help short alias"), ("--help", "help long alias"),
    ("--usage", "help alias"), ("--version", "version output"),
    ("-cl", "short cache alias"), ("--cache-list", "long cache alias"),
    ("--completion-bash", "generated shell completion"),
    ("-t", "short integer option"), ("--threads", "default and environment"),
    ("-tb", "short batch alias"), ("--threads-batch", "batch default"),
    ("-C", "short mask alias"), ("--cpu-mask", "mask value hint"),
    ("-Cr", "short range alias"), ("--cpu-range", "range value hint"),
    ("--cpu-strict", "boolean domain"), ("--prio", "enumerated priority"),
    ("--poll", "bounded integer domain"), ("-Cb", "batch mask alias"),
    ("--cpu-mask-batch", "batch mask default"), ("-Crb", "batch range alias"),
    ("--cpu-range-batch", "batch range value"),
    ("--cpu-strict-batch", "batch boolean default"),
    ("--prio-batch", "batch priority domain"), ("--poll-batch", "batch polling"),
    ("-c", "short context alias"), ("--ctx-size", "context default"),
    ("-n", "short generation alias"), ("--predict", "generation alias"),
    ("--n-predict", "generation long alias"),
    ("-b", "short batch alias"), ("--batch-size", "logical batch default"),
    ("-ub", "short ubatch alias"), ("--ubatch-size", "physical batch default"),
    ("--keep", "keep sentinel"), ("--swa-full", "boolean flag"),
    ("--kv-offload-dir", "directory option"),
    ("--moe-cache-cpu-share", "bounded float option"),
    ("-fa", "flash attention short alias"), ("--flash-attn", "enum option"),
    ("-p", "prompt short alias"), ("--prompt", "prompt value"),
    ("--perf", "positive boolean alias"), ("--no-perf", "negative boolean alias"),
    ("-f", "prompt file short alias"), ("--file", "prompt file value"),
    ("-bf", "binary prompt alias"), ("--binary-file", "binary prompt file"),
    ("-e", "escape short alias"), ("--escape", "positive escape alias"),
    ("--no-escape", "negative escape alias"),
    ("--rope-scaling", "enum value hint"), ("--rope-scale", "float value"),
    ("--rope-freq-base", "rope default"), ("--rope-freq-scale", "rope scale"),
    ("--yarn-orig-ctx", "YaRN integer option"),
    ("--yarn-ext-factor", "YaRN default"), ("--yarn-attn-factor", "YaRN scale"),
    ("--yarn-beta-slow", "YaRN correction value"),
    ("--yarn-beta-fast", "YaRN beta value"),
    ("-kvo", "positive offload short alias"), ("--kv-offload", "positive offload"),
    ("-nkvo", "negative offload short alias"),
    ("--no-kv-offload", "negative offload long alias"),
    ("--repack", "positive repack"), ("-nr", "negative repack short alias"),
    ("--no-repack", "negative repack long alias"), ("--no-host", "negative host flag"),
    ("--spec-draft-p-split", "speculative float option"),
    ("--split-mode", "split mode enum"),
    ("-ctk", "cache type short alias"), ("--cache-type-k", "cache type value"),
    ("-ctv", "cache V type alias"), ("--cache-type-v", "cache V type value"),
]


def main():
    start = time.perf_counter()
    ref = subprocess.run([str(REFERENCE), "--help"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, check=True, text=True).stdout
    loader = importlib.machinery.SourceFileLoader("option_generator", str(ROOT / "test/generate-cli-options.py"))
    generator = loader.load_module()
    names = {name for row, _, _ in generator.options_from_help(ref)
             for name in row}
    source = (ROOT / "lisp/nl-llm-args.el").read_text(encoding="utf-8")
    table = source.split("(defconst nl-llm-args-option-table", 1)[1].split(
        "(defconst nl-llm-args--option-names", 1)[0]
    table_names = set(re.findall(r'"(--?[A-Za-z0-9][A-Za-z0-9-]*)"', table))
    rows = ["| # | Option | Reference help | Lisp table | Case |",
            "|---:|---|---|---|---|"]
    for index, (name, reason) in enumerate(CASES, 1):
        ref_has = name in names
        lisp_has = name in table_names
        if not (ref_has and lisp_has):
            raise SystemExit(f"case {index} {name}: reference={ref_has} lisp={lisp_has}")
        rows.append(f"| {index} | `{name}` | present | present | {reason} |")
    if len(CASES) < 60:
        raise SystemExit("edge case inventory must contain at least 60 cases")
    doc = ROOT / "docs/cli.md"
    text = doc.read_text(encoding="utf-8") if doc.exists() else "# CLI parity\n"
    marker = "## Reference option edge cases\n"
    section = marker + "\n" + "\n".join(rows) + "\n"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n\n" + section
    else:
        text = text.rstrip() + "\n\n" + section
    doc.write_text(text, encoding="utf-8")
    print(f"edge_cases={len(CASES)} seed=not-random elapsed={time.perf_counter()-start:.3f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail
ref=${LLAMA_REF:-/tmp/llama-ref}
tmp=${TMPDIR:-/tmp}/llm-sampler-reference.$$
trap 'rm -f "$tmp"' EXIT
g++ -std=c++17 -O2 -I"$ref/src/include" -I"$ref/src/ggml/include" test/sampler-reference.cpp \
  "$ref/build/bin/libllama.so" -Wl,-rpath,"$ref/build/bin" -o "$tmp"
fixture=test/fixtures/sampler-reference.tsv
: > "$fixture"
while IFS='|' read -r mode logits; do
  [ -n "$mode" ] || continue
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done <<'CASES'
greedy|1,2,3
greedy|3,2,1
greedy|0,-1,-2,7
greedy|-9,-8,-7,-6
top-k:1|1,2,3
top-k:2|1,5,4,0
top-k:3|1,5,4,0
top-k:20|1,5,4,0
CASES

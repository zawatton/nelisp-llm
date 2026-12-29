#!/usr/bin/env bash
set -euo pipefail
. /tmp/nelisp-cloud/env
. /tmp/llm/env.sh
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-peg-lookahead-grammar.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
  -o /tmp/llama-peg-lookahead-reference
/tmp/llama-peg-lookahead-reference > test/fixtures/llama-b13726-peg-lookahead-grammar.tsv

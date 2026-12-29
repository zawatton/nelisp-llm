#!/usr/bin/env bash
set -euo pipefail
. /tmp/nelisp-cloud/env
. /tmp/llm/env.sh
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-minimax-schema.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
  -o /tmp/llama-minimax-schema-reference
/tmp/llama-minimax-schema-reference > test/fixtures/llama-b13726-minimax-schema.tsv

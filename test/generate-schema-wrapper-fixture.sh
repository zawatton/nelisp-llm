#!/usr/bin/env bash
set -euo pipefail
. /tmp/nelisp-cloud/env
. /tmp/llm/env.sh
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-schema-wrapper.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
  -o /tmp/llm-schema-wrapper-reference
/tmp/llm-schema-wrapper-reference > test/fixtures/llama-b13726-schema-wrapper.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-schema-grammar.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
  -o /tmp/llm-schema-grammar-reference
/tmp/llm-schema-grammar-reference > test/fixtures/llama-b13726-schema-grammar.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-schema-grammar-random.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
  -o /tmp/llm-schema-grammar-random-reference
/tmp/llm-schema-grammar-random-reference > test/fixtures/llama-b13726-schema-grammar-random.tsv

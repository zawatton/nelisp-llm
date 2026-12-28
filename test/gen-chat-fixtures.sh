#!/bin/sh
set -eu
REF=${LLAMA_REF:-/tmp/llama-ref}
mkdir -p test/fixtures
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-literal.json \
  --output test/fixtures/chat-literal.expected test/chat-literal.jinja \
  >/dev/null 2>&1

#!/bin/sh
set -eu
REF=${LLAMA_REF:-/tmp/llama-ref}
mkdir -p test/fixtures
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-literal.json \
  --output test/fixtures/chat-literal.expected test/chat-literal.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-name.json \
  --output test/fixtures/chat-name.expected test/chat-name.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-missing.json \
  --output test/fixtures/chat-missing.expected test/chat-missing.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-path.json \
  --output test/fixtures/chat-path.expected test/chat-path.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-index.json \
  --output test/fixtures/chat-index.expected test/chat-index.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-upper.json \
  --output test/fixtures/chat-upper.expected test/chat-upper.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-length.json \
  --output test/fixtures/chat-length.expected test/chat-length.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-if.json \
  --output test/fixtures/chat-if.expected test/chat-if.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-for.json \
  --output test/fixtures/chat-for.expected test/chat-for.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-api.json \
  --output test/fixtures/chat-api.expected test/chat-api.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-kwargs.json \
  --output test/fixtures/chat-kwargs.expected test/chat-kwargs.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tojson.json \
  --output test/fixtures/chat-tojson.expected test/chat-tojson.jinja \
  >/dev/null 2>&1
for case in arithmetic compare concat boolean; do
  "$REF/build/bin/test-chat-template" --no-common \
    --json "test/chat-$case.json" \
    --output "test/fixtures/chat-$case.expected" "test/chat-$case.jinja" \
    >/dev/null 2>&1
done

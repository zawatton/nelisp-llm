# Server implementation notes

## Decision

The HTTP layer is an Emacs network process with one filter per accepted
connection. Request bodies are buffered only up to a fixed limit; complete
requests are consumed in order, so persistent connections can send more than
one request without blocking the accept loop. The execution seam is a plist
with `:model-info`, `:tokenize`, `:detokenize`, `:render`, `:generate`, and
`:embed`. The deterministic backend is the only backend in this change.

Both new Elisp files carry the requested llama.cpp b13726 MIT attribution.
This is an initial transport and backend seam, not a claim of complete
llama.cpp server compatibility.

## Implemented here

`nl-llm-http.el` parses HTTP/1.1 request lines and headers, content-length
bodies, and chunked bodies, with 32 KiB header and 16 MiB body limits. The
server uses `make-network-process`, reuses accepted connections, provides a
path prefix, bearer key check, CORS headers, optional static files, and a
small deterministic implementation for health, props, models, completion,
chat completion (non-streaming), responses, messages token counting,
tokenize, detokenize, apply-template, embeddings, rerank, slots, adapters,
and metrics routes. Request data is passed to the backend as a plist.

The endpoint payloads beyond health remain contract scaffolding. `/health`
and `/v1/health` now match response status and JSON from b13726 with an API
key configured (health is public in the reference). Completion endpoints do
not yet implement stop sequences, `n`, logprobs, usage accounting from a real
backend, tool execution, streaming, or resumable streams. `slots` is a
placeholder. There is no queue, client-disconnect cancellation, timeout
policy, unix socket, or router/preset management. The `/v1/messages` response
is placeholder output.

## Blocked reference work

The prescribed `tools/ai/llm-cloud-start.sh` from `cloud/llm-probe` now
completes, and `/tmp/llama-ref` contains the b13726 source and CPU binaries.
The setup could not download the optional SmolLM2 model because
`huggingface.co` returned HTTP 403. A 13 KiB one-layer test GGUF is generated
by `test/generate-tiny-server-model.py` with b13726's `GGUFWriter`; llama-server
loads it and serves requests. Its zero weights are suitable for protocol and
HTTP tests, not language-quality or production-generation comparisons.

`test/generate-server-fixtures.py` captured `/health` and `/v1/health` status
and JSON from that reference server into `test/fixtures/server-health.json`.
Those two fixture cases pass on both runtimes. Differential comparisons for
the other endpoints, 1,000 randomized cases, 60 hand cases, and the reference
Python suite have not yet been run.

`make test-server` and `make test-server-nelisp` run four tests: content-length
parsing, chunked parsing, deterministic completion, and the two reference
health fixtures. The Emacs test bodies completed in under 1 ms; NeLisp took
about 7 ms for the test bodies. Those timings cover only small requests, not
throughput, large bodies, or a 150,000-entry vocabulary. Production token
lookup has not been implemented or timed.

## Hooks wanted

- Add async request scheduling, bounded slots, client disconnect cancellation,
  per-connection/request timers, and unix-domain listening.
- Match every request/response/error field in llama.cpp b13726 and run its
  Python server tests with the deterministic backend where applicable.
- Implement OpenAI and Anthropic SSE byte-for-byte, `Last-Event-ID` resume,
  stop sequences, `n`, logprobs, and correct usage/timings.
- Implement slot save/restore/erase, LoRA adapter state, router presets and
  load/unload using backend hooks.
- Extend reference-produced fixtures, then add randomized and 60 hand-picked
  differential cases.

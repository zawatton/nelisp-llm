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

The endpoint payloads beyond health, props, model listing, and test-vocabulary
tokenize/detokenize remain contract scaffolding. `/health` and `/v1/health`
match reference status and JSON with an API key configured (health is public
in b13726). `/props`, `/models`, and `/v1/models` match reference fixtures for
the generated test model, including all captured metadata fields.
`/tokenize` and `/detokenize` match the b13726 test vocabulary for the small
captured cases and the random suite below. `/completion` matches the complete
reference response for a zero-token request, including the normalized default
generation settings and zero timing fields (`server-completion-zero.json`).
The backend timing contract supplies the values for requests that generate
tokens; no tolerance is used in this fixture comparison.
Completion endpoints do not yet implement non-empty generation parity, stop sequences, `n`, logprobs,
usage accounting from a real backend, tool execution, streaming, or resumable
streams. `slots` is a placeholder. There is no queue, client-disconnect
cancellation, timeout policy, unix socket, or router/preset management. The
`/v1/messages` response is placeholder output.

## Blocked reference work

The prescribed `tools/ai/llm-cloud-start.sh` from `cloud/llm-probe` now
completes, and `/tmp/llama-ref` contains the b13726 source and CPU binaries.
The setup could not download the optional SmolLM2 model because
`huggingface.co` returned HTTP 403. A 13 KiB one-layer test GGUF is generated
by `test/generate-tiny-server-model.py` with b13726's `GGUFWriter`; llama-server
loads it and serves requests. Its zero weights are suitable for protocol and
HTTP tests, not language-quality or production-generation comparisons.

`test/generate-server-fixtures.py` captured health, auth errors, `/props`,
`/models`, `/v1/models`, `/tokenize`, and `/detokenize` status and JSON from
the reference server into `test/fixtures/server-basic.json`. The test backend takes the captured
creation timestamp as a fixed clock input, so the complete model response is
compared exactly. These fixture cases pass on both runtimes. Differential
comparisons for other endpoints, 1,000 randomized cases, and the reference
Python suite have not yet been run.

`make test-server` and `make test-server-nelisp` run six tests: content-length
parsing, chunked parsing, deterministic completion, health/auth/model/detokenize fixtures,
and 80 real HTTP comparisons against the reference. The 80 rows vary the
health routes, query strings, and Accept, User-Agent, Origin, Authorization,
Connection, and Host headers. The latest test bodies took about 1.7 seconds
on each runtime. A seeded 1,000-case tokenizer differential suite also runs:
`test/generate-server-token-random.py` printed seed `13726`, captured all
responses from b13726 in `test/fixtures/server-token-random.json` (214 KiB),
and both runtimes passed every case. The suite took about 81 ms on Emacs and
205 ms on NeLisp. These timings cover the 8-token test vocabulary, not
throughput, large bodies, or a 150,000-entry production vocabulary. Production
token lookup has not been implemented or timed.

## Hooks wanted

- Add async request scheduling, bounded slots, client disconnect cancellation,
  per-connection/request timers, and unix-domain listening.
- Match non-empty completion response settings and run llama.cpp b13726
  generation option cases; the current completion fixture covers only `n_predict: 0`.
- Match every remaining request/response/error field and run its
  Python server tests with the deterministic backend where applicable.
- Implement OpenAI and Anthropic SSE byte-for-byte, `Last-Event-ID` resume,
  stop sequences, `n`, logprobs, and correct usage/timings.
- Implement slot save/restore/erase, LoRA adapter state, router presets and
  load/unload using backend hooks.
- Extend the random differential suite to remaining endpoints. The 80-row
  HTTP table below covers health paths and header variants; it does not cover
  the required 60 hand-picked generation options or server Python tests yet.

## Reference HTTP hand-case table

These 80 hand-selected route/header combinations were captured from the b13726 reference with `test/generate-server-http-cases.py`. The Emacs and NeLisp HTTP integration test replays each row and compares status and every JSON field. All rows passed.

| Case | Request | Header variation | Reference status and JSON | Local comparison |
| --- | --- | --- | --- | --- |
| path-00-headers-00 | `GET /health` | `(none)` | `200 {"status":"ok"}` | pass |
| path-00-headers-01 | `GET /health` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-00-headers-02 | `GET /health` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-00-headers-03 | `GET /health` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-00-headers-04 | `GET /health` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-00-headers-05 | `GET /health` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-00-headers-06 | `GET /health` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-00-headers-07 | `GET /health` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-01-headers-00 | `GET /v1/health` | `(none)` | `200 {"status":"ok"}` | pass |
| path-01-headers-01 | `GET /v1/health` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-01-headers-02 | `GET /v1/health` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-01-headers-03 | `GET /v1/health` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-01-headers-04 | `GET /v1/health` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-01-headers-05 | `GET /v1/health` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-01-headers-06 | `GET /v1/health` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-01-headers-07 | `GET /v1/health` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-02-headers-00 | `GET /health?check=1` | `(none)` | `200 {"status":"ok"}` | pass |
| path-02-headers-01 | `GET /health?check=1` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-02-headers-02 | `GET /health?check=1` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-02-headers-03 | `GET /health?check=1` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-02-headers-04 | `GET /health?check=1` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-02-headers-05 | `GET /health?check=1` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-02-headers-06 | `GET /health?check=1` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-02-headers-07 | `GET /health?check=1` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-03-headers-00 | `GET /v1/health?check=1` | `(none)` | `200 {"status":"ok"}` | pass |
| path-03-headers-01 | `GET /v1/health?check=1` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-03-headers-02 | `GET /v1/health?check=1` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-03-headers-03 | `GET /v1/health?check=1` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-03-headers-04 | `GET /v1/health?check=1` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-03-headers-05 | `GET /v1/health?check=1` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-03-headers-06 | `GET /v1/health?check=1` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-03-headers-07 | `GET /v1/health?check=1` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-04-headers-00 | `GET /health?model=test` | `(none)` | `200 {"status":"ok"}` | pass |
| path-04-headers-01 | `GET /health?model=test` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-04-headers-02 | `GET /health?model=test` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-04-headers-03 | `GET /health?model=test` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-04-headers-04 | `GET /health?model=test` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-04-headers-05 | `GET /health?model=test` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-04-headers-06 | `GET /health?model=test` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-04-headers-07 | `GET /health?model=test` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-05-headers-00 | `GET /v1/health?model=test` | `(none)` | `200 {"status":"ok"}` | pass |
| path-05-headers-01 | `GET /v1/health?model=test` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-05-headers-02 | `GET /v1/health?model=test` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-05-headers-03 | `GET /v1/health?model=test` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-05-headers-04 | `GET /v1/health?model=test` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-05-headers-05 | `GET /v1/health?model=test` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-05-headers-06 | `GET /v1/health?model=test` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-05-headers-07 | `GET /v1/health?model=test` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-06-headers-00 | `GET /health?empty=` | `(none)` | `200 {"status":"ok"}` | pass |
| path-06-headers-01 | `GET /health?empty=` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-06-headers-02 | `GET /health?empty=` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-06-headers-03 | `GET /health?empty=` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-06-headers-04 | `GET /health?empty=` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-06-headers-05 | `GET /health?empty=` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-06-headers-06 | `GET /health?empty=` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-06-headers-07 | `GET /health?empty=` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-07-headers-00 | `GET /v1/health?empty=` | `(none)` | `200 {"status":"ok"}` | pass |
| path-07-headers-01 | `GET /v1/health?empty=` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-07-headers-02 | `GET /v1/health?empty=` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-07-headers-03 | `GET /v1/health?empty=` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-07-headers-04 | `GET /v1/health?empty=` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-07-headers-05 | `GET /v1/health?empty=` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-07-headers-06 | `GET /v1/health?empty=` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-07-headers-07 | `GET /v1/health?empty=` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-08-headers-00 | `GET /health?path=%2F` | `(none)` | `200 {"status":"ok"}` | pass |
| path-08-headers-01 | `GET /health?path=%2F` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-08-headers-02 | `GET /health?path=%2F` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-08-headers-03 | `GET /health?path=%2F` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-08-headers-04 | `GET /health?path=%2F` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-08-headers-05 | `GET /health?path=%2F` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-08-headers-06 | `GET /health?path=%2F` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-08-headers-07 | `GET /health?path=%2F` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |
| path-09-headers-00 | `GET /v1/health?path=%2F` | `(none)` | `200 {"status":"ok"}` | pass |
| path-09-headers-01 | `GET /v1/health?path=%2F` | `Accept: application/json` | `200 {"status":"ok"}` | pass |
| path-09-headers-02 | `GET /v1/health?path=%2F` | `Accept: */*` | `200 {"status":"ok"}` | pass |
| path-09-headers-03 | `GET /v1/health?path=%2F` | `User-Agent: llm-server-case` | `200 {"status":"ok"}` | pass |
| path-09-headers-04 | `GET /v1/health?path=%2F` | `Origin: http://localhost` | `200 {"status":"ok"}` | pass |
| path-09-headers-05 | `GET /v1/health?path=%2F` | `Authorization: Bearer incorrect` | `200 {"status":"ok"}` | pass |
| path-09-headers-06 | `GET /v1/health?path=%2F` | `Connection: close` | `200 {"status":"ok"}` | pass |
| path-09-headers-07 | `GET /v1/health?path=%2F` | `Host: test.invalid` | `200 {"status":"ok"}` | pass |

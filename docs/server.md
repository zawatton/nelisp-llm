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

The current endpoint payloads are contract scaffolding. They have not been
compared against the reference JSON fields, status codes, or errors, and the
two completion endpoints do not yet implement stop sequences, `n`, logprobs,
usage accounting from a real backend, tool execution, streaming, or resumable
streams. `slots` is a placeholder. There is no queue, client-disconnect
cancellation, timeout policy, unix socket, router/preset management, or
reference server-test run. The `/v1/messages` response is placeholder output.

## Blocked reference work

The prescribed `tools/ai/llm-cloud-start.sh` from `cloud/llm-probe` was run.
It stopped while cloning `https://github.com/zawatton/nelisp-llm.git` into its
own `/tmp/llm/nelisp-llm` child directory with `fatal: could not read Username
for 'https://github.com': No such device or address`. A separate shallow clone
of the public llama.cpp `b13726` tag failed with the same credential error.
Consequently `/tmp/llama-ref` has no source or binaries and its
`tools/server/README.md`, Python server tests, and program outputs are
unavailable. This makes the required reference-generated fixtures, 1,000
random differential cases, 60 reference edge cases, and exact SSE parity
impossible to produce or assert in this environment. No expected reference
result has been invented in place of those outputs.

`make test-server` and `make test-server-nelisp` run the same three local
smoke tests. They cover content-length parsing, chunked parsing, and the
deterministic completion backend. They do not establish reference parity.
On this environment the Emacs tests passed in under 1 ms total. The NeLisp
test bodies took about 3.4 ms total (the batch process reported about 10 ms).
Those short timings cover only these three
small tests, not throughput, large request bodies, or 150,000-token
vocabularies. Tokenization in the test backend is linear in text length;
production vocabulary lookup has not been implemented or timed.

## Hooks wanted

- Add async request scheduling, bounded slots, client disconnect cancellation,
  per-connection/request timers, and unix-domain listening.
- Match every request/response/error field in llama.cpp b13726 and run its
  Python server tests with the deterministic backend where applicable.
- Implement OpenAI and Anthropic SSE byte-for-byte, `Last-Event-ID` resume,
  stop sequences, `n`, logprobs, and correct usage/timings.
- Implement slot save/restore/erase, LoRA adapter state, router presets and
  load/unload using backend hooks.
- Add reference-produced fixture generation plus randomized and hand-picked
  differential suites after the b13726 binaries are available.

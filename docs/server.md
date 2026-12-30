# Server implementation notes

## Decision

The HTTP layer is an Emacs network process with one filter per accepted
connection. Request bodies are buffered only up to a fixed limit; complete
requests are consumed in order, so persistent connections can send more than
one request without blocking the accept loop. The execution seam is a plist
with `:model-info`, `:tokenize`, `:detokenize`, `:render`, `:generate`, and
`:embed`. Optional `:generate-start`, `:generate-poll`, and `:generate-cancel`
hooks let a model backend yield to other connections and cancel work after a
client disconnect; synchronous `:generate` remains the fallback. The
deterministic backend is the only backend in this change.

Both new Elisp files carry the requested llama.cpp b13726 MIT attribution.
This is an initial transport and backend seam, not a claim of complete
llama.cpp server compatibility.

`tools/server.el` accepts `LLM_PORT`, `LLM_SOCKET_PATH`, `LLM_API_KEY`,
`LLM_PATH_PREFIX`, `LLM_CORS_ORIGINS`, `LLM_CORS_CREDENTIALS`,
`LLM_CORS_METHODS`, `LLM_CORS_HEADERS`,
`LLM_CONNECTION_TIMEOUT`, `LLM_HOST`, `LLM_TOOLS_ENABLED`,
`LLM_STATIC_DIRECTORY`, and `LLM_SLOT_SAVE_DIRECTORY`. The entry point loaded
these settings on Emacs and NeLisp in a port-zero smoke check.
`--api-prefix /api` health routes match b13726, and an unmatched unprefixed
route returns the reference `File Not Found` error. Static files serve from
the configured directory; traversal above that directory returns 404.

## Implemented here

`nl-llm-http.el` parses HTTP/1.1 request lines and headers, content-length
bodies, and chunked bodies, with 32 KiB header and 16 MiB body limits. Client connections have a
configurable inactivity timeout (`nl-llm-server-connection-timeout`, 3600 seconds
by default), including while a request is incomplete. The
server uses `make-network-process`, reuses accepted connections, provides a
path prefix, bearer key check, reflected-origin CORS preflight, optional static
files, and a
small deterministic implementation for health, props, models, completion,
chat completion (streaming and non-streaming), responses, messages token counting,
tokenize, detokenize, apply-template, embeddings, rerank, slots, adapters,
and metrics routes. POST-only completion and tokenize routes return exact reference 404 responses
for GET requests. Missing required completion, chat, template, count-token, Messages API fields, and
selected token utility type errors return exact reference
400 errors. `/detokenize` also returns the reference's 500 range-check object
for negative and out-of-vocabulary token IDs. The disabled `/props` update and
Disabled `/rerank` responses match the reference, and enabled rerank requests
validate query and document string/object/array shapes before calling the
backend; `server-rerank-validation.json` captures 1245 b13726 cases across 41
printed seeds. `top_n` now follows b13726 integer conversion, including boolean
conversion, fractional truncation, signed 32-bit integer wrapping, out-of-range
float conversion, and document-count fallback for nonnumeric types. Rerank
scores and media decoding still require the model backend.
The `:rerank` hook returns worker rank rows; the default test backend uses a
deterministic lexical-overlap scorer, while the route sorts rows, applies
`top_n`, totals evaluated tokens, and formats both standard and TEI responses.
The test scorer does not claim model-score parity.
OpenAI `n` now follows b13726's `n_cmpl` schema: null leaves the default,
booleans and fractional numbers convert to `int32_t`, integer widths wrap as
the C++ JSON conversion does, and values outside `1..n-slots` return the
reference error. `server-n.json` compares 23 captured reference cases covering
those boundaries and string, array, and object type errors.
The `n_predict` field uses the reference's alias order
`n_predict` > `max_completion_tokens` > `max_tokens`; null falls through,
integer conversion and `-1..INT32_MAX` validation match the schema, and
`server-n-predict-schema.json` compares 23 captured effective settings and
errors.
The completion `n_probs` field follows its alias order `n_probs` > `logprobs`,
including null fallthrough and `int32_t` conversion; the 16-case
`server-n-probs-schema.json` fixture compares settings and type errors.
Chat `top_logprobs` follows b13726 `json_value` fallback (20 for null or
unconvertible shapes), and only literal `logprobs: true` selects that field.
`server-chat-logprobs.json` compares 23 captured cases, including numeric
`logprobs`, top-count truncation, wrong-type fallbacks, and tools with streams.
Enabled embedding requests validate
required content, encoding format, empty input cases, and prompt shapes against
b13726 with mean pooling. The fixture has nine varied cases.
OpenAI chat SSE honors `n` with independently generated indexed choices and
emits an empty-choices usage chunk after each choice when
`stream_options.include_usage` is true. The SSE shape fixture comes from the
b13726 server with `n=2`; both runtimes replay all nine frames. These frames
are buffered until the backend job returns. The async path cancels after a
client disconnect, while live token delivery and reconnecting to an active
stream remain open under Hooks wanted.
The deterministic backend batches string prompts and detokenizes numeric token
arrays before calling its embedding hook. OpenAI embedding responses count
prompt tokens and encode `encoding_format: "base64"` as little-endian float32
data with the reference's per-item format field.
`/apply-template` and `/v1/messages/count_tokens` match the test model
conversation template and token count. `/infill` returns the exact b13726
unsupported-model error
when the backend exposes no infill hook; FIM-capable generation is not wired yet. Request data is passed to the backend as a plist.
Anthropic `system` prompts now convert to a leading system message for
`/v1/messages`, its SSE variant, and `count_tokens`. Text blocks concatenate,
non-text blocks are skipped, and the b13726 `cch` billing header is normalized.
Four input shapes are captured from the b13726 reference in
`server-anthropic-count-tokens.json` and replayed on both runtimes. The
generation converter also ports b13726's max-token default, common sampling
fields, tools, tool-choice, thinking/output metadata, and `extra_params` merge;
`nl-llm-server-anthropic-generation-parameter-conversion` checks the converted
backend plist including override precedence. Anthropic message arrays convert
text, thinking, images, tool calls, tool results, and tool references before
rendering; a block-shape test checks their b13726 output representation. Tool
argument JSON preserves object insertion order and empty objects, matching the
reference's compact JSON dump. `server-anthropic-conversion.json` is generated
by calling b13726's exported `server_chat_convert_anthropic_to_oai` function;
the replay test compares converted messages and generation options across six
input shapes. `test/differential-server-anthropic.py` creates ten distinct
request shapes and compares 1,100 inputs across 11 printed seeds directly with
the b13726 library; this run matched all cases.
`/v1/responses` matches the missing, null, and numeric `input` validation
errors, and the reference error for arrays with unrecognized items. Recognized
input messages are rendered through the backend, and `max_output_tokens` and
`tools` reach the generation callback. Response item errors cover input
text/image/file and output text or refusal shapes captured from b13726. Function
calls require string arguments, call IDs, and names; function call outputs
require string call IDs plus string or array output values.
GET requests to all documented POST-only routes now return the captured
reference 404 body, including detokenize, templates, messages, responses,
infill, embeddings, rerank, and slot actions.
Authentication accepts the reference's raw key, `Bearer` key, and `X-Api-Key`
forms. A wrong nonempty Authorization header takes precedence over a correct
`X-Api-Key`, matching b13726.

Router dispatch uses `:router-model-state` (model name -> `(:name STRING
:status "loaded"|"unloaded")`, or nil for unknown), `:router-child-backend`
(canonical model name -> backend plist or nil), and `:router-autoload` (boolean
default). `:router-model-list` receives the query string and returns the JSON
plist for `/models` and `/v1/models`; `:router-load` receives a request body
plist and `:router-unload` receives body plist plus query string. Both lifecycle
callbacks return the ordinary route tuple `(STATUS DATA CONTENT-TYPE)`. The
callbacks own child-process startup, shutdown, and lookup, so separate loaded
children can be selected without putting process management into the HTTP
layer. Model-targeted POST routes read `model` from the JSON body; GET routes
read it from the query string. A nonempty `autoload` query value overrides the
default and enables loading only for `true` or `1`. Missing, unknown, and
unloaded models return the b13726 router errors. The fake router test uses two
independent backends, exercises status through both model-list paths, routes
completion and props to the requested child, unloads one while keeping the
other live, and explicitly autoloads the first again.

The HTTP response formatter now emits standard reason phrases for 501 and
other supported error statuses; the disabled-feature path no longer says
`501 OK`. Both runtime suites cover the 501 phrase.

The chunked request decoder consumes both an empty trailer section and named
trailers, then leaves any following keep-alive request at the correct byte
offset. A b13726 HTTP probe with `X-Probe: yes` returned HTTP 200; parser tests
check a trailer followed by a second request on both runtimes.
Malformed request lines receive the reference's HTTP 400 empty-body response
and the connection closes. The response is captured by
`test/generate-server-malformed-http-fixture.py` and compared byte for byte.
Invalid or negative content lengths, unsupported transfer encodings, and bad
chunk sizes or data terminators signal the same protocol error instead of
being treated as empty requests; the b13726 probe returned HTTP 400 for each
framing case.
Repeated identical `Content-Length` values are accepted, while conflicting
values receive the captured b13726 HTTP 400 close response.

The HTTP keep-alive test sends two sequential requests over one TCP connection;
both Emacs and NeLisp return two responses (about 1 ms and 14 ms in the latest
run). A second test keeps one request incomplete while a peer gets a health
response, confirming the incomplete client does not stall accepts or peers.

Health, props, model listing, tokenization, aliases, token counting, completion,
chat, Responses, Anthropic messages, stream lookup, and HTTP error routes are
implemented. The table below records every route family registered by the
b13726 server, including optional feature routes. Entries marked “backend hook
wanted” have request handling and validation in Lisp but need the named model
or feature callback for successful model-specific work.
`/health` and `/v1/health` match reference status and JSON with an API key
configured (health is public in b13726). `/props`, `/models`, and `/v1/models`
match reference fixtures for the generated test model, including all captured
metadata fields.
`/tokenize` and `/detokenize` match the b13726 test vocabulary for the small
captured cases and the random suite below. `/completion` matches the complete
reference response for a zero-token request, including the normalized default
generation settings and zero timing fields (`server-completion-zero.json`). A second exact zero-token
fixture covers seed, stop, top-k, top-p, min-p, n_probs, and ignore_eos options.
The backend timing contract supplies the values for requests that generate
tokens; no tolerance is used in this fixture comparison.
`--api-key` accepts the reference's CSV key list syntax, including quoted
commas and doubled quotes. A fixture captured from b13726 verifies first and
later keys through Bearer and `X-Api-Key`, plus invalid and missing keys;
`nl-llm-server-api-key-list-csv-parser` covers the parser's quote edge cases.
OpenAI completion routes now produce the requested `n` choices through the
backend and validate its 1..slot-count range; two tests cover choices, usage,
and reference type/range errors captured by
`test/generate-server-completion-n-fixture.py` in
`test/fixtures/server-completion-n.json`. Streaming also emits `n` choices in
reference order and includes per-token logprobs when requested; the captured
frame shape is checked by `test/generate-server-completion-stream-n-fixture.py`.
Stop strings now accept the b13726 string and array shapes, stop at the first
completed sequence across token-piece boundaries, remove the stop text, and
report `stop_type`, `stopping_word`, token usage, and OpenAI/Anthropic finish
reasons. `test/generate-server-stop-fixture.py` compares 1,109 b13726
completion cases (including three type errors) plus five Messages cases
(including three type errors) across 11 printed seeds, with overlapping and
nonmatching sequences. It also preserves b13726's handling of null, object,
and array members in a stop array. The fixture is 262 KB. Its replay took 0.17
seconds on Emacs and 0.81 seconds on NeLisp in the latest full-suite run. Stop
handling scans each new token piece with a rolling suffix and uses linear
storage in generated text.
Completion streaming usage appears only when
`stream_options.include_usage` is true for chat completions; text completions
include per-choice usage in their final stream frame regardless of that flag.
Non-streaming generation parity, stop
sequences, exact usage accounting, and tool execution remain open.
`/v1/completions` accepts b13726 prompt strings, batches of subprompts, flat
integer token lists, mixed string/token lists, and objects with `prompt_string`.
Batch choices and streaming choice indices follow the reference order. The
captured shape fixtures cover 11 direct cases and 154 randomized prompt cases
across 11 printed seeds. Text-only backends return the reference error when
`multimodal_data` is supplied.
OpenAI `max_tokens` now maps to the backend `n_predict` limit, covered by
zero and one token deterministic cases.
Chat logprobs requests match b13726 validation for `top_logprobs` without
`logprobs: true` and for tools combined with streaming logprobs. The per-token
callback probability can be a chosen probability number or a plist with
`:prob` and `:top` candidate plists (`:id`, `:piece`, `:prob`). OpenAI chat and
completion responses convert these to UTF-8 byte arrays and log probabilities.
Fractional `top_logprobs` values are truncated for both chat response modes;
captured b13726 cases verify 1.5 returns one top candidate and 2.9 returns two.
`/v1/completions` also matches b13726's `logprobs` type errors for string,
array, and object values; numeric and boolean values remain accepted. The
fixture is captured by `test/generate-server-completion-logprobs-types.py`.
Fractional numeric values are truncated before limiting top candidates (1.5
produces one top candidate and 2.9 produces two), verified by
`test/generate-server-completion-logprobs-counts.py`.
Both OpenAI completion routes now return the reference's typed 400 error for
string, array, or object `max_tokens`; fixture cases cover all three shapes on
both routes.
Non-streaming OpenAI responses also include reference-shaped fingerprint,
timing, and prompt cache detail fields; the deterministic test checks their
presence and zero cache count.
`/v1/chat/completions` with `stream: true` now emits SSE role, token, finish,
timing, and `[DONE]` frames in the b13726 event shape. A deterministic test
checks frame order, decoded token data, and the `max_tokens` limit. IDs, fingerprints, timings, and
token text are test-backend values, so the stream is not byte-identical to a
model-backed reference response yet. `/v1/messages` streaming emits the
Anthropic message, content block, delta, and stop events. Its six event names
match the captured sequence in `test/fixtures/server-messages-sse.json`, made
by `test/generate-server-messages-sse-fixture.py`; generated values and timings
remain backend-specific. It also omits empty text blocks and carries the
matched stop sequence into the final message delta, compared with the
seeded b13726 fixture `server-messages-stop-stream.json`. Its start event
stop fields serialize as JSON `null`, captured in `server-messages-sse.json`.
`/v1/completions` streaming now emits token chunks,
a final usage/timings chunk, and `[DONE]`; a deterministic test checks that
sequence. IDs, timestamps, and generation text remain backend-specific.
Chat SSE includes per-token `logprobs.content` entries when callback
probabilities are available. A b13726 fixture compares the streamed field
layout, including chosen-token and top-token byte/logprob keys.
Chat SSE suppresses an empty text delta when the generated stop token is
removed; `server-chat-stop-stream.json`, captured by
`test/generate-server-chat-stop-stream-fixture.py`, compares the reference
role, stop, usage, and terminal frames.
`/v1/responses` streaming emits the created, in-progress, item, content-part,
text-delta, done, and completed/incomplete event sequence for simple text
responses. A deterministic test checks the event order and usage count. Tool
calls remain open; IDs, timestamps, and timings are backend-specific. Completed
chat streams with `X-Conversation-Id` retain up to 4 MiB of replay data per
session and expire after the reference's 300 second TTL.
`GET /v1/stream?conv_id=...&from=N` replays bytes, `DELETE` evicts the session
and cancels a registered async backend job, and `POST /v1/streams/lookup`
reports active and completed sessions. Async generation can finish and retain
the replay after its original client disconnects. Active `GET /v1/stream`
starts a chunked response with the buffered prefix and follows later SSE bytes
until generation finishes or the session is deleted. The live-reader test
decodes the chunked response and compares its SSE bytes with the POST stream.
Non-stream Responses now returns the reference envelope,
output text item, usage, and incomplete reason from backend generation. Its
reference fixture test checks the item/content shape and output token count;
IDs, timestamp, input token count, and generated text remain backend-specific.
`GET /slots`
matches the reference idle response for the test backend. The
`fail_on_no_slot` query returns the reference 503 object when every backend
slot is busy; a reference fixture holds a generation open to capture that
case. Backends can provide `:slot-list` for live slot state. The server also
tracks active generation jobs against each backend's `:n-slots`. Requests that
arrive when all model slots are occupied keep their parsed HTTP request and
wait in arrival order; when a job finishes, its slot is granted to the oldest
waiter. A disconnected queued request is removed by the HTTP process sentinel,
and a disconnected active non-resumable request invokes `:generate-cancel`.
The async fake-backend test drives three clients through one slot and checks
start order and successful responses; separate tests check FIFO slot transfer,
waiter cancellation, active-job cancellation, and the all-busy 503. POST slot
actions return the exact b13726 501 error when no slot save path is configured.
Enabled save/restore/erase remains backend-specific. There is no timeout policy,
for real KV state. Idle `/slots` entries now encode `speculative` and `is_processing` as JSON
`false`, matching b13726 instead of emitting `null`; the fixture test preserves
boolean typing. The b13726 Python security checks for public health, API-key
headers, and CORS options passed 14 cases. The metrics disabled/Prometheus
checks and idle-slot check passed after this correction (17 selected Python
tests total). Another 24 reference Python CORS cases passed for localhost
preflights, explicit origin lists, simple requests, and DNS-rebinding hosts.

The
`/v1/messages` non-streaming route now renders the input, calls the injected
generator, returns generated text blocks, token usage, stop reason, and timing
fields. Two deterministic tests cover generated and zero-token responses. Its
JSON shape follows a captured b13726 response; random IDs and model-derived
generation/timing behavior have not been compared exactly yet. Messages
streaming is implemented and its event sequence is fixture-tested. OpenAI
function tools are passed through the generation callback and tested with a
fake backend; executing generated tools still belongs to the model/tool
runtime.
The `/completions` and `/chat/completions` aliases route to the legacy
completion and chat handlers, respectively; the OpenAI client and API-key
header Python tests cover those paths.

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
compared exactly. These fixture cases pass on both runtimes. New reference
fixtures cover completion `n` validation, 13 hand-selected message JSON shapes,
and Anthropic SSE event ordering. `test/generate-server-message-random-fixture.py`
queried b13726 with seven printed seeds (`13726,2026,17,91,65537,424242,9001`),
generated 455 varied message inputs, and captured 397 invalid cases for exact
status/body comparison. This differential run covers validation shapes, not
random generation outputs or the remaining endpoint families.
`test/server-fuzz.py` compares status for successful requests and exact JSON
error bodies for failures. Earlier 1,000-request runs on seeds 928 and 929
found no semantic differences; the 31 differences on each run were only
reference-side `TimeoutError` results for generation requests whose tiny model
did not emit an end token within the harness's six-second timeout. The fake
backend used by `tools/server.el` now exposes async start/poll/cancel hooks to
model that behavior: omitted or negative generation limits stay pending, and
large positive budgets wait for simulated per-token time before returning.
Small finite requests still finish promptly, and disconnected requests cancel
the fake job. A manual `/v1/messages` request with the default 4096-token
budget timed out against both b13726 and the NeLisp server after two seconds,
with both processes remaining available. The invalid 100-request seed-930 run
was discarded. Five valid 1,000-request NeLisp runs on seeds 931–935 completed
before the latest fixes: seed 932 had zero differences; seeds 931, 933, and 934
each had one valid generation request where b13726 returned 200 and the fake
backend timed out. Seed 934's request had an empty prompt; empty prompts now
complete immediately, and the exact request returns 200 on both runtimes. Seed
935 had one validation precedence difference: b13726 reports unknown
`reasoning_format` before an invalid `echo` type. That schema order is now
ported and covered by a regression test.

The remaining seed 931 completion and seed 933 streamed chat outcomes vary with
reference generation and queue timing. Repeating the seed 931 completion input
against b13726 produced three timeouts after the earlier run had returned 200.
The same streamed chat input returned 200 in three runs, taking 39.35, 25.74,
and 4.55 seconds. A fresh Emacs 1,000-request run on seed 936, before the latest
chat-order fix, found four more b13726 200 versus fake-backend timeout cases
(`/v1/responses` with `ignore_eos: false`, two `/v1/responses` requests without
an output limit, and `/v1/messages` without `max_tokens`) plus one validation
precedence difference. The validation difference is now covered by a test for
`reasoning_format` preceding `top_logprobs`. The latest Emacs runs on seeds
951–955 each completed 1,000 requests with zero differences after the parser
and backend fixes. The NeLisp run on seed 951 completed all 1,000 requests with
33 differences; every one was a reference `TimeoutError` versus a successful
fake-backend response for an otherwise valid request without a generation
limit. The same `/v1/completions` request `{"prompt":"hello"}` returned 200
once in 5.992 seconds and timed out twice at 6.01 seconds on the reference
server. That six-second boundary is variable model runtime, so the deterministic
fake backend cannot reproduce the exact timeout set. No validation-body or
status differences remained in that NeLisp run. The Emacs and NeLisp suites now
pass all 140 tests each; strict Emacs byte-compilation passes with warnings
treated as errors.

The `/tokenize` route now matches b13726 for absent, scalar, object, and mixed
string/token-array content. Its fixture covers 17 input shapes, including
boolean and numeric token IDs, invalid array items, and type errors. `/detokenize`
matches another 17 captured shapes, covering absent/null/non-array inputs,
numeric/boolean IDs, invalid array items, and out-of-vocabulary IDs.
Malformed request JSON now returns HTTP 400 with an `invalid_request_error`
and keeps the connection alive. The response envelope and status match b13726;
the message is currently generic (`Malformed JSON request body`) and does not
reproduce nlohmann's syntax-specific parse message. Probed reference shapes
included empty input, truncated objects/arrays, invalid literals, missing
separators, and trailing data; these remain exact-message differences.

`make test-server` and `make test-server-nelisp` run 140 tests covering HTTP
framing and connection behavior, deterministic backend behavior, and reference
fixtures for endpoint validation. The tests also replay 80 real HTTP
comparisons against the reference. The 80 rows vary the
health routes, query strings, and Accept, User-Agent, Origin, Authorization,
Connection, and Host headers. The latest full runs took 8.1 seconds on Emacs
and 53.6 seconds on NeLisp. A seeded 1,000-case tokenizer differential suite also runs:
`test/generate-server-token-random.py` printed seed `13726`, captured all
responses from b13726 in `test/fixtures/server-token-random.json` (214 KiB),
and both runtimes passed every case. The suite took about 90 ms on Emacs and
215 ms on NeLisp. These timings cover the 8-token test vocabulary, not
throughput, large bodies, or a 150,000-entry production vocabulary. Production
token lookup has not been implemented or timed.

A second seeded differential generator combines completion option values and
prompt shapes across seven printed seeds (`13726,2026,17,91,65537,424242,9001`).
It captured and compared 560 zero-token completion cases against b13726; each
seed fixture is about 140 KiB. All seven seeds passed on both runtimes.

The idle slot fixture matches the reference four-slot response exactly.
With `--slot-save-path`, b13726 saves an empty slot with `n_saved: 0` and a
36-byte file, restores it with `n_restored: 0`, and erases it with
`n_erased: 0`. The deterministic backend now round-trips that empty state and
the test confirms the file size and counts. Its save/restore timings are fixed
at zero; reference timings are measured and therefore differ. Real KV cache
serialization still belongs in the model backend callback.

The local socket listener was exercised with one complete `/health` request on
both runtimes; the socket path is removed by `nl-llm-server-stop`. `/lora-adapters`
matches the b13726 empty-list GET, successful POST result, and non-array error.
The backend hooks expose and accept adapter state, but the deterministic backend
has no loaded adapter files and its scale update is a no-op.
When metrics are disabled, `/metrics` returns the exact b13726 501 error. An
enabled metrics response uses the b13726 Prometheus names and help strings,
tracks prompt and generated token totals plus decode steps through the shared
backend callback, uses the reference content type, and includes
`Process-Start-Time-Unix`. A backend can override `:metrics` for model-specific
cache and slot data. The deterministic backend tracks exact repeated prompts in
a bounded 1,024-entry cache. `test_metrics_prometheus_format` and
`test_metrics_prompt_processed_and_cached` pass. Prefix reuse and actual KV
cache metrics still require the model backend. The remaining named metrics
failure is `test_metrics_generation_rate_excludes_first_token`: its second
request requires 16 generated tokens, while the deterministic backend emits at
most two.

CORS preflight responses now follow b13726's wildcard, credentials, and
comma-separated origin-list rules. Ordinary requests also apply the reference
origin and DNS-rebinding checks; `localhost` permits only local Host values and
same-origin requests, and cross-site fetches are blocked except navigation to
the root UI route. The reference's nine `test_cors_options` cases and 36
additional CORS origin, simple-request, same-origin navigation, and
DNS-rebinding cases passed when local test requests bypass the environment
HTTP proxy. When tools or MCP are enabled without explicit origins, the
launcher now selects `localhost`, matching b13726's argument post-processing.
The accepted socket's local address is checked through `process-contact`,
matching the reference's loopback/DNS-rebinding distinction.

## Python server test status

The reference Python suite now runs through `test/nelisp-server-test-launcher`,
which ignores model-loading flags and starts the deterministic backend. These
cases passed:

- `unit/test_basic.py::test_server_start_simple` (HTTP health startup)
- `unit/test_security.py::test_access_public_endpoint` (public health with API key configured)
- `unit/test_security.py::test_incorrect_api_key` (both absent and invalid key cases)
- `unit/test_security.py::test_correct_api_key` (legacy `/completions` alias)
- `unit/test_security.py::test_correct_api_key_anthropic_header` (`X-Api-Key`)
- `unit/test_security.py::test_openai_library_correct_api_key` (legacy `/chat/completions` alias)
- `unit/test_metrics.py::test_metrics_disabled` (disabled metrics error)
- `unit/test_metrics.py::test_metrics_prometheus_format` (enabled Prometheus names, types, and help)
- `unit/test_metrics.py::test_metrics_prompt_processed_and_cached` (identical-prompt cache hit)
- `unit/test_stream.py::test_stream_resume_and_stop_with_slashed_model_name` (completed stream replay and delete)
- `unit/test_security.py::test_cors_options` (all nine preflight cases)
- `unit/test_security.py::test_cors_origins_defaults_to_localhost` (tools and MCP proxy)
- CORS, simple-request, same-origin navigation, and DNS-rebinding cases (36 passed)
- Custom CORS methods, headers, origin, and credentials match the captured b13726 preflight fixture

The remaining Python tests were not run. Generation, sampling, streaming,
generation and ranking values, audio, tools, model directory discovery, LoRA,
metrics, real slot cache, and lifecycle tests need model state, assets, CLI
controls, or service behavior that the test backend does not provide. The
Python harness otherwise launches
an external `llama-server`, so the test launcher is needed to target this
implementation. ERT remains the detailed protocol suite, including the 80
HTTP header/path cases, 60 tokenizer option cases, and 1,000 seeded tokenizer
cases above.

## Reference route status

| Route | Method | Status |
| --- | --- | --- |
| `/health` | GET | done |
| `/v1/health` | GET | done |
| `/metrics` | GET | done (`:metrics` backend hook) |
| `/props` | GET | done (`:props` or `:model-info`) |
| `/props` | POST | done (`:props-update` backend hook) |
| `/models` | GET | done (`:router-model-list` or `:model-info`) |
| `/v1/models` | GET | done (`:router-model-list` or `:model-info`) |
| `/completion` | POST | done (`:generate`, async hooks supported) |
| `/completions` | POST | done (alias of `/completion`) |
| `/v1/completions` | POST | done (`:generate`, async hooks supported) |
| `/chat/completions` | POST | done (alias of `/v1/chat/completions`) |
| `/v1/chat/completions` | POST | done (`:render`, `:generate`) |
| `/v1/chat/completions/control` | POST | backend hook wanted (`:control`) |
| `/v1/responses` | POST | done (`:render`, `:generate`) |
| `/responses` | POST | done (alias of `/v1/responses`) |
| `/v1/audio/transcriptions` | POST | backend hook wanted (`:audio-transcriptions`) |
| `/audio/transcriptions` | POST | backend hook wanted (alias of `:audio-transcriptions`) |
| `/tts` | POST | backend hook wanted (`:tts`) |
| `/v1/audio/speech` | POST | backend hook wanted (`:audio-speech`) |
| `/audio/speech` | POST | backend hook wanted (alias of `:audio-speech`) |
| `/v1/realtime` | WebSocket | backend hook wanted (WebSocket transport and audio model) |
| `/v1/messages` | POST | done (`:render`, `:generate`) |
| `/infill` | POST | done (`:infill` backend hook) |
| `/embedding` | POST | done (legacy alias of `/embeddings`) |
| `/embeddings` | POST | done (`:tokenize`, `:embed`; `:embeddings-enabled`) |
| `/v1/embeddings` | POST | done (`:tokenize`, `:embed`; `:embeddings-enabled`) |
| `/rerank` | POST | done (`:rerank` backend hook) |
| `/reranking` | POST | done (alias of `/rerank`) |
| `/v1/rerank` | POST | done (alias of `/rerank`) |
| `/v1/reranking` | POST | done (alias of `/rerank`) |
| `/v1/systemone` | POST | backend hook wanted (`:systemone`) |
| `/tokenize` | POST | done (`:tokenize`, optional `:detokenize` pieces) |
| `/detokenize` | POST | done (`:detokenize`) |
| `/apply-template` | POST | done (`:render`) |
| `/chat/completions/input_tokens` | POST | done (`:render`, `:tokenize`) |
| `/v1/chat/completions/input_tokens` | POST | done (`:render`, `:tokenize`) |
| `/responses/input_tokens` | POST | done (Responses conversion, `:render`, `:tokenize`) |
| `/v1/responses/input_tokens` | POST | done (Responses conversion, `:render`, `:tokenize`) |
| `/v1/messages/count_tokens` | POST | done (Anthropic conversion, `:render`, `:tokenize`) |
| `/lora-adapters` | GET | done (`:lora-get` backend hook) |
| `/lora-adapters` | POST | done (`:lora-set` backend hook) |
| `/slots` | GET | done (`:slot-list`, FIFO scheduler status) |
| `/slots/:id_slot` | POST | done (`:slot-action` backend hook) |
| `/v1/stream` | GET | done (resumable SSE reader) |
| `/v1/stream` | DELETE | done (delete session and cancel job) |
| `/v1/streams/lookup` | POST | done (session metadata) |
| `/models` | POST | backend hook wanted (`:router-model-add`) |
| `/models/load` | POST | done (`:router-load`) |
| `/models/unload` | POST | done (`:router-unload`) |
| `/models/sse` | GET | backend hook wanted (`:router-model-events`) |
| `/models` | DELETE | backend hook wanted (`:router-model-remove`) |
| `/cors-proxy` | GET, POST | backend hook wanted (bounded URL fetch policy) |
| `/storage/settings` | GET, POST | backend hook wanted (UI settings store) |
| `/tools` | GET, POST | backend hook wanted (tool manager) |
| `/tools/tasks/events` | GET | backend hook wanted (tool task event stream) |
| `/tools/tasks/output` | GET | backend hook wanted (tool task output) |
| `/tools/tasks` | POST, DELETE | backend hook wanted (tool task manager) |
| `$AIP_HEALTH_ROUTE` | GET, when configured | backend hook wanted (GCP compatibility) |
| `$AIP_PREDICT_ROUTE` | POST, when configured | backend hook wanted (GCP compatibility) |

Backend callback contracts used by these rows:

- `:rerank` receives one plist containing the request fields with normalized
  integer `:top_n`; it returns a sequence of plists with integer `:index`,
  numeric `:score`, and optional numeric `:tokens_evaluated`. The route formats
  and sorts those rows. `nl-llm-server-rerank-formats-and-sorts-reference-ranks`
  supplies a fake scorer.
- `:embed` receives one prompt string and returns a numeric sequence. The route
  batches inputs, returns float vectors or base64 according to
  `:encoding_format`, and counts prompt tokens through `:tokenize`.
  `nl-llm-server-embeddings-batches-and-token-prompts` checks the fake hook.
- `:infill` receives the complete request plist and returns a response-body
  plist. The route supplies HTTP 200 around that body;
  `nl-llm-server-infill-hook-receives-request-plist` checks the handoff.
- `:slot-action` receives `(ACTION SLOT-ID FILENAME SAVE-DIRECTORY)` where the
  action is `"save"`, `"restore"`, or `"erase"`, the ID is an integer, and the
  filename is nil only for erase. It returns `(STATUS BODY CONTENT-TYPE)`.
  Empty-cache fake save/restore/erase responses are covered by
  `nl-llm-server-test-slot-empty-cache-actions`; real KV bytes remain the
  coordinator's model hook.
- `:control` receives `(COMPLETION-ID "reasoning_end")` and returns a plist
  with `:success` boolean and optional `:message` string. The route handles
  missing IDs and unknown actions without invoking a model.
- `:audio-transcriptions`, `:tts`, `:audio-speech`, and `:systemone` each
  receive a request plist and return `(STATUS BODY CONTENT-TYPE)`. Realtime
  needs a transport callback that owns the WebSocket session.
- Router model management callbacks are `:router-model-add` (body plist),
  `:router-model-remove` (query string), and `:router-model-events` (no
  arguments); they return the ordinary route tuple.

## Hooks wanted

- Connect async generation and the implemented FIFO slot queue to the real
  model workers. The backend contract supports `:generate-start`,
  `:generate-poll`, and `:generate-cancel`; the server yields while polling,
  handles other socket events, and cancels queued or active work when its HTTP
  client disconnects. ERT covers normal completion, FIFO saturation across
  three clients, queued disconnect removal, and active disconnect cancellation.
  The remaining case is model-side cancellation latency with the real engine.
  Conversation replay buffers append token frames while generation runs, and
  attached readers receive the live chunked response.
- Match non-empty completion generation and response behavior. The 63-case
  option table compares the b13726 `generation_settings` projection at
  `n_predict: 0`; it does not prove sampled token output.
- Match every remaining request/response/error field and run its
  Python server tests with the deterministic backend where applicable.
- Finish enabled `/rerank` score calculation and media handling. The route
  validates 1245 b13726 cases, calls `:rerank`, and formats returned rank rows,
  but no real model ranker or media loader is present. The named unverified cases are scores for
  valid document lists, successful remote image retrieval, and private-host,
  redirect, timeout, and over-size URL failures. These require the model
  backend plus a bounded media loader that implements b13726's URL policy.
- The reference `test_rerank.py` harness starts its C++ `ServerPreset`, so it
  cannot run directly against this Lisp process. ERT covers the request-error,
  rank-order, standard/TEI-shape, and top_n cases with the deterministic backend.
  `test_rerank_usage`'s exact prompt-token totals and
  `test_rerank_skips_prompt_cache`'s KV-cache log assertions remain unverified:
  the test backend has no model template or KV cache. The real-score assertions
  in `test_rerank` and `test_rerank_tei_format` also need the model ranker.
- Match the remaining OpenAI and Anthropic SSE fields byte-for-byte, including
  generated IDs, tool and stop metadata, and model-derived usage/timings.
- Implement real KV cache serialization in the model backend's slot callback.
  The HTTP slot queue, fair request order, disconnect cancellation, and
  `fail_on_no_slot` behavior are implemented. The deterministic callback covers
  empty slots and static status; slot ID checks, action checks, and safe
  filename checks match b13726. Missing, null, and non-string filenames return
  their exact reference errors.
- Connect `:lora-get` and `:lora-set` to loaded adapter metadata, global scale
  changes, and KV cache clearing.
- Connect the metrics backend to actual KV cache, slot load, and disk-cache
  counters; the deterministic implementation reports zero for these gauges.
- Extend random differential coverage to remaining endpoints and run the
  applicable reference Python server tests. Random generators cover tokenizer,
  message validation, and zero-token completion option combinations; sampled
  generation outputs remain untested with this deterministic backend.
- Empty prompts that tokenize to zero tokens (`""`, `{"prompt_string": []}`,
  and `[[], []]`) did not produce a response from b13726 with the tiny test model
  within a 20-second request timeout. The deterministic backend does complete
  those inputs, so this edge cannot yet be compared as a stable response.

The reference `tools/server/tests` pytest harness is not an adapter for this
server: its autouse `load_server_presets` fixture starts `ServerProcess` and
the compiled C++ `llama-server`, and has no option to direct requests to
`tools/server.el`. Protocol cases that a fake backend can answer are run in
`test/server-test.el` against reference-generated fixtures instead. The
remaining Python test families that require the real engine are `test_completion.py`
and `test_chat_completion.py` (sampled output and timing), `test_embedding.py`
and `test_rerank.py` (real vectors/ranks and media), `test_slot_save.py` (KV
bytes), `test_infill.py` (model completion), `test_lora.py` (loaded adapters),
`test_metrics.py` (live engine counters), and `test_router.py` (real child
process lifecycle). `test_realtime.py`, transcription/speech tests, vision
tests, tool-runtime tests, and MCP tests need their transport, model, or
external service implementations. These are named integration gaps rather
than passing pytest results.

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

## Reference completion option table

These 63 hand-selected `/completion` option cases were captured from b13726 by
`test/generate-server-completion-option-cases.py`. The deterministic test compares
the status and complete `generation_settings` projection for each case on Emacs
and NeLisp. All 63 cases passed. The full response differs in `tokens_cached`
for the empty prompt: the reference reports 11 while the test backend reports 0.

| Case | Request option | Reference status and normalized setting | Local comparison |
| --- | --- | --- | --- |
| 00 | `seed=0` | `200; seed=0` | pass |
| 01 | `seed=123456` | `200; seed=123456` | pass |
| 02 | `temperature=0.0` | `200; temperature=0.0` | pass |
| 03 | `temperature=0.35` | `200; temperature=0.3499999940395355` | pass |
| 04 | `dynatemp_range=0.25` | `200; dynatemp_range=0.25` | pass |
| 05 | `dynatemp_exponent=1.5` | `200; dynatemp_exponent=1.5` | pass |
| 06 | `top_k=0` | `200; top_k=0` | pass |
| 07 | `top_k=17` | `200; top_k=17` | pass |
| 08 | `top_p=0.5` | `200; top_p=0.5` | pass |
| 09 | `top_p=1.0` | `200; top_p=1.0` | pass |
| 10 | `min_p=0.0` | `200; min_p=0.0` | pass |
| 11 | `min_p=0.2` | `200; min_p=0.20000000298023224` | pass |
| 12 | `top_n_sigma=2.5` | `200; top_n_sigma=2.5` | pass |
| 13 | `xtc_probability=0.3` | `200; xtc_probability=0.30000001192092896` | pass |
| 14 | `xtc_threshold=0.4` | `200; xtc_threshold=0.4000000059604645` | pass |
| 15 | `typical_p=0.65` | `200; typical_p=0.6499999761581421` | pass |
| 16 | `repeat_last_n=0` | `200; repeat_last_n=0` | pass |
| 17 | `repeat_last_n=32` | `200; repeat_last_n=32` | pass |
| 18 | `repeat_penalty=1.2` | `200; repeat_penalty=1.2000000476837158` | pass |
| 19 | `presence_penalty=-0.2` | `200; presence_penalty=-0.20000000298023224` | pass |
| 20 | `frequency_penalty=0.4` | `200; frequency_penalty=0.4000000059604645` | pass |
| 21 | `dry_multiplier=0.7` | `200; dry_multiplier=0.699999988079071` | pass |
| 22 | `dry_base=2.1` | `200; dry_base=2.0999999046325684` | pass |
| 23 | `dry_allowed_length=4` | `200; dry_allowed_length=4` | pass |
| 24 | `dry_penalty_last_n=24` | `200; dry_penalty_last_n=24` | pass |
| 25 | `dry_sequence_breakers=[";","!"]` | `200; dry_sequence_breakers=[";","!"]` | pass |
| 26 | `mirostat=2` | `200; mirostat=2` | pass |
| 27 | `mirostat_tau=6.0` | `200; mirostat_tau=6.0` | pass |
| 28 | `mirostat_eta=0.2` | `200; mirostat_eta=0.20000000298023224` | pass |
| 29 | `adaptive_target=1.25` | `200; adaptive_target=1.0` | pass |
| 30 | `adaptive_decay=0.75` | `200; adaptive_decay=0.75` | pass |
| 31 | `stop=["STOP","END"]` | `200; stop=["STOP","END"]` | pass |
| 32 | `max_tokens=0` | `200; max_tokens=0` | pass |
| 33 | `n_keep=3` | `200; n_keep=3` | pass |
| 34 | `n_discard=2` | `200; n_discard=2` | pass |
| 35 | `ignore_eos=true` | `200; ignore_eos=true` | pass |
| 36 | `stream=false` | `200; stream=false` | pass |
| 37 | `logit_bias={"12":-1.5}` | `200; logit_bias=[]` | pass |
| 38 | `n_probs=3` | `200; n_probs=3` | pass |
| 39 | `min_keep=2` | `200; min_keep=2` | pass |
| 40 | `grammar="root ::= \"x\""` | `200; grammar="root ::= \"x\""` | pass |
| 41 | `grammar_lazy=true` | `200; grammar_lazy=true` | pass |
| 42 | `grammar_triggers=[{"type":0,"token":3,"value":"go"}]` | `200; grammar_triggers=[{"type":0,"value":"go","token":3}]` | pass |
| 43 | `preserved_tokens=["<x>"]` | `200; preserved_tokens=[2]` | pass |
| 44 | `chat_format="chatml"` | `200; chat_format="Content-only"` | pass |
| 45 | `reasoning_format="none"` | `200; reasoning_format="none"` | pass |
| 46 | `reasoning_in_content=true` | `200; reasoning_in_content=false` | pass |
| 47 | `generation_prompt="assistant:"` | `200; generation_prompt=""` | pass |
| 48 | `samplers=["top_k","temperature"]` | `200; samplers=["top_k","temperature"]` | pass |
| 49 | `timings_per_token=true` | `200; timings_per_token=true` | pass |
| 50 | `post_sampling_probs=true` | `200; post_sampling_probs=true` | pass |
| 51 | `backend_sampling=true` | `200; backend_sampling=true` | pass |
| 52 | `lora=["adapter-a"]` | `200; lora=[{"id":-1,"scale":0.0}]` | pass |
| 53 | `n_predict=0` | `200; n_predict=0` | pass |
| 54 | `n_predict=1` | `200; n_predict=1` | pass |
| 55 | `top_k=1` | `200; top_k=1` | pass |
| 56 | `top_p=0.95` | `200; top_p=0.949999988079071` | pass |
| 57 | `min_p=0.05` | `200; min_p=0.05000000074505806` | pass |
| 58 | `typical_p=1.0` | `200; typical_p=1.0` | pass |
| 59 | `repeat_penalty=1.0` | `200; repeat_penalty=1.0` | pass |
| 60 | `presence_penalty=0.0` | `200; presence_penalty=0.0` | pass |
| 61 | `frequency_penalty=0.0` | `200; frequency_penalty=0.0` | pass |
| 62 | `adaptive_decay=1.0` | `400; adaptive_decay="<field absent>"` | pass |

## Reference tokenizer hand-case table

These 60 text/option combinations were selected from tokenizer edge cases and
`/tokenize` options in the b13726 README. Reference responses were captured by
`test/generate-server-token-edge.py` and replayed on Emacs and NeLisp with exact
JSON comparison. Every row passed.

| # | Content | add_special | parse_special | with_pieces | Reference IDs / piece mode | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `` | false | false | false | `[]` | pass |
| 2 | `` | false | false | true | `[]` | pass |
| 3 | `a` | true | false | false | `[1]` | pass |
| 4 | `a` | true | false | true | `[{"id":1,"piece":"1"}]` | pass |
| 5 | `A` | false | true | false | `[1]` | pass |
| 6 | `A` | false | true | true | `[{"id":1,"piece":"1"}]` | pass |
| 7 | `0` | true | true | false | `[0]` | pass |
| 8 | `0` | true | true | true | `[{"id":0,"piece":"0"}]` | pass |
| 9 | ` ` | false | false | false | `[0]` | pass |
| 10 | ` ` | false | false | true | `[{"id":0,"piece":"0"}]` | pass |
| 11 | `\t` | true | false | false | `[1]` | pass |
| 12 | `\t` | true | false | true | `[{"id":1,"piece":"1"}]` | pass |
| 13 | `\n` | false | true | false | `[2]` | pass |
| 14 | `\n` | false | true | true | `[{"id":2,"piece":"2"}]` | pass |
| 15 | `\r\n` | true | true | false | `[5]` | pass |
| 16 | `\r\n` | true | true | true | `[{"id":5,"piece":"5"}]` | pass |
| 17 | `abc` | false | false | false | `[2]` | pass |
| 18 | `abc` | false | false | true | `[{"id":2,"piece":"2"}]` | pass |
| 19 | `abcd` | true | false | false | `[2]` | pass |
| 20 | `abcd` | true | false | true | `[{"id":2,"piece":"2"}]` | pass |
| 21 | `abcde` | false | true | false | `[3]` | pass |
| 22 | `abcde` | false | true | true | `[{"id":3,"piece":"3"}]` | pass |
| 23 | `abcdef` | true | true | false | `[3,6]` | pass |
| 24 | `abcdef` | true | true | true | `[{"id":3,"piece":"3"},{"id":6,"piece":"6"}]` | pass |
| 25 | `abcdefghij` | false | false | false | `[3,0]` | pass |
| 26 | `abcdefghij` | false | false | true | `[{"id":3,"piece":"3"},{"id":0,"piece":"0"}]` | pass |
| 27 | `hello world` | true | false | false | `[2,2,4]` | pass |
| 28 | `hello world` | true | false | true | `[{"id":2,"piece":"2"},{"id":2,"piece":"2"},{"id":4,"piece":"4"}]` | pass |
| 29 | `one two three` | false | true | false | `[2,4,2]` | pass |
| 30 | `one two three` | false | true | true | `[{"id":2,"piece":"2"},{"id":4,"piece":"4"},{"id":2,"piece":"2"}]` | pass |
| 31 | `<s>` | true | true | false | `[7]` | pass |
| 32 | `<s>` | true | true | true | `[{"id":7,"piece":"7"}]` | pass |
| 33 | `</s>` | false | false | false | `[6]` | pass |
| 34 | `</s>` | false | false | true | `[{"id":6,"piece":"6"}]` | pass |
| 35 | `<\|im_start\|>user` | true | false | false | `[3,2,5,2]` | pass |
| 36 | `<\|im_start\|>user` | true | false | true | `[{"id":3,"piece":"3"},{"id":2,"piece":"2"},{"id":5,"piece":"5"},{"id":2,"piece":"2"}]` | pass |
| 37 | `<\|im_end\|>` | false | true | false | `[3,5]` | pass |
| 38 | `<\|im_end\|>` | false | true | true | `[{"id":3,"piece":"3"},{"id":5,"piece":"5"}]` | pass |
| 39 | `é` | true | true | false | `[6]` | pass |
| 40 | `é` | true | true | true | `[{"id":6,"piece":"6"}]` | pass |
| 41 | `ñ` | false | false | false | `[6]` | pass |
| 42 | `ñ` | false | false | true | `[{"id":6,"piece":"6"}]` | pass |
| 43 | `漢` | true | false | false | `[4]` | pass |
| 44 | `漢` | true | false | true | `[{"id":4,"piece":"4"}]` | pass |
| 45 | `🙂` | false | true | false | `[0]` | pass |
| 46 | `🙂` | false | true | true | `[{"id":0,"piece":"0"}]` | pass |
| 47 | `é` | true | true | false | `[2]` | pass |
| 48 | `é` | true | true | true | `[{"id":2,"piece":"2"}]` | pass |
| 49 | `a\0b` | false | false | false | `[3]` | pass |
| 50 | `a\0b` | false | false | true | `[{"id":3,"piece":"3"}]` | pass |
| 51 | `quote: "x"` | true | false | false | `[4,6]` | pass |
| 52 | `quote: "x"` | true | false | true | `[{"id":4,"piece":"4"},{"id":6,"piece":"6"}]` | pass |
| 53 | `backslash \` | false | true | false | `[4,6,4]` | pass |
| 54 | `backslash \` | false | true | true | `[{"id":4,"piece":"4"},{"id":6,"piece":"6"},{"id":4,"piece":"4"}]` | pass |
| 55 | `[1,2,3]` | true | true | false | `[0,2]` | pass |
| 56 | `[1,2,3]` | true | true | true | `[{"id":0,"piece":"0"},{"id":2,"piece":"2"}]` | pass |
| 57 | `line1\nline2` | false | false | false | `[5,6,2]` | pass |
| 58 | `line1\nline2` | false | false | true | `[{"id":5,"piece":"5"},{"id":6,"piece":"6"},{"id":2,"piece":"2"}]` | pass |
| 59 | ` ` | true | false | false | `[6]` | pass |
| 60 | ` ` | true | false | true | `[{"id":6,"piece":"6"}]` | pass |

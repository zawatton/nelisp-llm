# Sampler

`nl-llm-sampler.el` is a standalone sampler API shared by Emacs 31.1 and
NeLisp. The implementation accepts vector logits and little-endian f32 bytes.
`nl-llm-sampler-make` takes a plist whose keys are llama.cpp parameter names
written as keywords. `:samplers` and `:sampling-seq` accept semicolon or
whitespace separated sampler names. `:grammar-mask` is a function receiving a
candidate token id and returning non-nil when that id is allowed.

Implemented paths: greedy selection, distribution sampling, top-k, top-p,
min-p, temperature, repeat/frequency/presence penalties, logit bias, ignore-eos,
history accept/reset/clone, and candidate probabilities. Top-k uses a bounded
heap, O(V log K), rather than sorting all V candidates. The other filters and
probability calculation currently process the candidate list in linear time
except where sorting is needed for top-p.

## Compatibility gap

This task is incomplete. The source-only sampler does not yet implement typical,
dynamic temperature, XTC, top-n-sigma, adaptive-p, mirostat 1/2, DRY, infill,
reasoning budget, or the other options in b13726 `src/llama-sampler.cpp` and
`common/sampling.cpp`. Sampler order is honored for the implemented operations;
unimplemented names are ignored. The PRNG is local xorshift32 and does not
match `std::mt19937` plus `std::uniform_real_distribution<double>`; sampled ids
therefore do not claim seeded parity with the C++ reference. These named gaps
remain unimplemented because the setup did not provide a sampling reference
fixture or test harness and did not make an inference model available; no
reference-derived expected outputs or 1,000-case differential run can be
reported honestly. `llm-cloud-start.sh` also reported the reference target
`test-grammar` unavailable. A complete task needs a C++ sampler oracle that
accepts synthetic logits and returns ids/probabilities, then generated fixture
cases for each sampler and the specified random and 60-case differential runs.

## Checks

`make test-sampler` and `make test-sampler-nelisp` pass basic API and 150,000
candidate top-k smoke checks. The smoke suite is not a reference differential
suite. Timings have not been recorded, so no performance number is claimed.

## Hooks wanted

None currently known. No existing Lisp files were changed.

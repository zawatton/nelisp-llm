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

The source-only sampler does not yet implement typical, dynamic temperature,
XTC, top-n-sigma, adaptive-p, mirostat 1/2, DRY, infill, reasoning budget, or
the other options in b13726 `src/llama-sampler.cpp` and `common/sampling.cpp`.
Sampler order is honored for implemented operations; unimplemented names are
ignored. The PRNG is local xorshift32 and does not match `std::mt19937` plus
`std::uniform_real_distribution<double>`, so seeded distribution parity is not
implemented yet. A b13726 C++ probe now generates synthetic-logit fixtures for
greedy and top-k; the initial reference cases pass on both Lisp runtimes.
`llm-cloud-start.sh` reported reference target `test-grammar` unavailable. The
1,000-case random comparison and 60-case option table remain to be added.

## Checks

`make test-sampler` and `make test-sampler-nelisp` generate reference fixtures,
then pass API checks, 150,000 candidate top-k smoke checks, and the initial
greedy/top-k differential cases. Timings have not been recorded yet.

## Hooks wanted

None currently known. No existing Lisp files were changed.

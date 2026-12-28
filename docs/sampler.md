# Sampler

`nl-llm-sampler.el` is a standalone sampler API shared by Emacs 31.1 and
NeLisp. The implementation accepts vector logits and little-endian f32 bytes.
`nl-llm-sampler-make` takes a plist whose keys are llama.cpp parameter names
written as keywords. `:samplers` accepts semicolon, comma, or whitespace
separated names and aliases. `:sampling-seq` accepts the compact b13726 sampler
characters. `:grammar-mask` is a function receiving a
candidate token id and returning non-nil when that id is allowed.

Implemented paths: greedy selection, distribution sampling, top-k, top-p,
min-p, typical, temperature and dynamic temperature, top-n-sigma, XTC, adaptive-p,
repeat/frequency/presence penalties, logit bias, ignore-eos, history
accept/reset/clone, and candidate probabilities. Distribution sampling
uses a local MT19937 and libstdc++'s two-draw canonical double conversion. Top-k uses a bounded
heap, O(V log K), rather than sorting all V candidates. The other filters and
probability calculation currently process the candidate list in linear time
except where sorting is needed for top-p.

## Compatibility gap

The source-only sampler does not yet implement mirostat 1/2, DRY, infill, reasoning budget, or
the other options in b13726 `src/llama-sampler.cpp` and `common/sampling.cpp`.
Sampler order is honored for implemented operations; unimplemented names are
ignored. A b13726 C++ probe generates synthetic-logit fixtures. Greedy, top-k,
top-p support, min-p support, typical support, temperature, dynamic temperature,
top-n-sigma, XTC, adaptive-p, and 1,000 seeded dist cases (seeds 0 through 999)
pass on both Lisp runtimes. Two hundred dynamic-temperature and two hundred
adaptive-p seeded cases also pass. `llm-cloud-start.sh`
reported reference target `test-grammar` unavailable. The full 60-case option
table remains to be added.

## Checks

`make test-sampler` and `make test-sampler-nelisp` generate reference fixtures,
then pass API checks, 150,000 candidate top-k smoke checks, greedy/top-k and
filter support differential cases, 1,000 seeded dist comparisons, 200
dynamic-temperature comparisons, and 200 adaptive-p sequence comparisons.
Timings
have not been recorded yet.

## Hooks wanted

None currently known. No existing Lisp files were changed.

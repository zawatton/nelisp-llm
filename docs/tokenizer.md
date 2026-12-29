# GGUF tokenizer

The tokenizer code is in `lisp/nl-llm-vocab.el`; Unicode category ranges are
generated into `lisp/nl-llm-unicode-data.el` by
`tools/gen-llm-unicode-data.py`.  The code header names llama.cpp b13726 and
its MIT copyright statement.  The GGUF reader is not part of this change: the
public API consumes a key/value getter.  `test/llm-tokenizer-test.el` contains
a small metadata-only GGUF reader until the project reader is available.

## Decision

Tokenizer metadata is indexed once at vocabulary construction.  Encoding does
not scan the vocabulary to find pieces or merges.  The implementation keeps
token bytes unibyte and builds the GPT-2 byte-to-Unicode map for the byte-level
BPE families.  Generated Unicode tables keep character classification stable
between Emacs and NeLisp.  New runtime code is limited to the two requested
Lisp files.

## API and current coverage

`nl-llm-vocab-from-gguf-metadata` accepts `tokenizer.ggml.*` keys and builds
piece, merge, special-token, byte-token, and EOG indexes.  `encode` recognizes
control/user-defined token spellings when `PARSE-SPECIAL` is non-nil and
applies the metadata BOS/EOS flags when `ADD-SPECIAL` is non-nil.  `decode`
returns UTF-8 text; `piece` returns an unibyte token piece.  `stream` returns a
closure that accepts ID vectors and retains a trailing incomplete UTF-8
sequence.

The parity probe covers GPT-2 with 63 hand-selected edge inputs and 1,000
seeded random Unicode inputs, plus 46 BERT WordPiece inputs from the b13726
vocab test data.  The random seed is `86059539583824`; fixtures are generated
by `llama-tokenize` and exact ID vectors are compared.  It does not yet
reproduce all b13726 behavior.  In particular, the full ordered BPE
pre-tokenizer regex families and their exceptions, SPM score-queue
segmentation, full WPM normalization compatibility, UGM precompiled
normalization and Viterbi scoring, PLaMo2/3 suffix-score algorithm, and all
`tokenizer.ggml.*` special-token defaults are not implemented.  RWKV longest
byte matching and escaped byte spellings are implemented from b13726 source,
but no RWKV vocabulary fixture is available here to establish parity.  A
mismatch is a failure; tests do not relax their comparisons.

The SPM score-queue path is implemented and is exercised against 1,063 inputs
from `llama-tokenize` using `ggml-vocab-llama-spm.gguf`.  It currently has 530
differences.  Named edge failures include `edge-04` (single space), `edge-05`
(double space), `edge-07` (newline), `edge-08` (CRLF), `edge-11` (punctuation),
`edge-14` (contraction), `edge-32`, `edge-35`, and `edge-58` through `edge-60`
(Unicode and whitespace).  The test reports the first ten mismatches; all
random cases are still compared exactly.

On this cloud environment, encoding 100 KB of repeated ASCII text with the
GPT-2 vocabulary took 0.939 seconds in GNU Emacs 31.1 and 2.049 seconds in
NeLisp.  These are single-run measurements, not a benchmark distribution.
All-model `.inp`/`.out` parity has not been established.  Do not treat this
implementation as feature-complete for the llama.cpp goal.

## Test commands

`make test-tokenizer` runs the Emacs parity probe.  The fixture generators
`test/llm-tokenizer-fixtures.py` and `test/llm-tokenizer-wpm-fixtures.py` call
the b13726 `llama-tokenize` executable; the GPT-2 generator prints the random
seed.  `make test-tokenizer-nelisp` runs the same fixtures in NeLisp.  Reference
tools and vocab-only GGUFs are expected under `/tmp/llama-ref` in the cloud
setup.

## NeLisp notes

The `cl-lib` structure, Unicode normalization call, and byte-vector operations
compile and run under both GNU Emacs 31.1 and NeLisp.  The NeLisp target remains
required for every new tokenizer path.

## Hooks wanted

None requested.  The tokenizer uses the metadata getter boundary so the GGUF
reader can connect without changing an existing Lisp file.

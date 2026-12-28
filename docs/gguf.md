# GGUF work

## Reader status

`lisp/nl-llm-gguf.el` is a first reader implementation against the pinned
`llama.cpp` b13726 `gguf.cpp`. It parses version 2/3 headers, scalar metadata,
metadata arrays (materialized by `nl-llm-gguf-get`), and tensor names, shapes,
types, and relative offsets. Tensor payload is not read by `nl-llm-gguf-open`.
The source header carries the requested MIT attribution.

The smoke check used the reference tree's `ggml-vocab-bert-bge.gguf`. The
reference `llama-gguf FILE r 1` reports version 3 and 20 metadata entries;
the reader reports the same counts, `tokenizer.ggml.model` is `bert`, and the
token array contains 30,522 entries. The fixture is in the reference checkout
(627,549 bytes), so it is not copied into this repository. The Emacs check
passed. The NeLisp check passed when invoked with `NELISP=/workspace/nelisp/target/nelisp`;
the default Makefile path is only valid in a full sibling checkout.

No timing claim is recorded: only one metadata array smoke test has been run,
and it is not a meaningful throughput benchmark.

## Known gaps

This implementation is not yet a complete port of b13726 `gguf.cpp`. In
particular, tensor byte sizes and complete tensor extent/overlap checks are
missing; the reader does not yet reproduce all C++ validation and error cases;
the float edge cases need reference comparisons; and the random 1,000-case
comparison and 60-case edge table have not been run. The writer, split/merge,
metadata override, hash/dump/metadata tools, safetensors/Hugging Face
conversion, and legacy converters have not been implemented.

## Hooks wanted

None identified yet.

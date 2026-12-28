# GGML quantization work

The implementation is being ported against llama.cpp b13726. The type IDs,
block widths, and encoded sizes in `nl-llm-ggml-types.el` come from that tag's
`ggml.h`, `ggml-common.h`, and `ggml.c`. The reference adapter in
`test/quant-reference.c` calls the same tag's public `to_float` type traits;
`test/quant-reference-fixtures.py` generates the committed fixture bytes from
that adapter.

## Implemented

- GGML type descriptors for the b13726 enum entries that have data layouts.
- Scalar F16 and BF16 decoding to float vectors and little-endian F32 bytes.
- F32 decoding and byte-preserving F32 conversion.
- Q4_0 and Q4_1 block decoding, including binary16 scales and offset.
- Q5_0, Q5_1, and Q8_0 block decoding.
- Q1_0 and Q2_0 block decoding.
- Seeded random comparisons: 1,000 blocks per run (`seed=3263527`), run on both
  Emacs and NeLisp by `test/quant-random-reference.py`.
- Reference-generated fixtures for F16 normal, negative, subnormal, and large
  finite values, and BF16 normal, negative, subnormal, and large finite values.
- `make test-quant` and `make test-quant-nelisp`.

## Open items

- Quantized, FP8, and double decoding, including all block layouts and edge
  encodings.
- Encoding, importance-matrix quantization, row int8 conversion, quantize
  tensor mixes, command-line overrides, and imatrix parsing/merge/statistics.
- The 1,000-case randomized reference run and the 60-case hand-case table.
- Runtime benchmarks and optimization on Emacs and NeLisp.

No speed result is claimed yet. The current fixture files total under 1 KB.

## Hooks wanted

The requested Make targets require a small addition to the existing Makefile.
No existing Lisp source file has been changed. Additional integration hooks
may be needed for weight-table metadata once the row converter is implemented.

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
- Hand-selected edge comparisons are generated and run by
  `test/quant-edge-reference.py`.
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


## Hand-selected b13726 edge cases

These 90 cases are compared byte-for-byte with the reference `to_float` output by `test/quant-edge-reference.py`.

| # | Type | Header-derived edge pattern | Result |
|---:|---|---|---|
| 1 | `f16` | zero | exact reference match |
| 2 | `f16` | all-ones | exact reference match |
| 3 | `f16` | alternating-55 | exact reference match |
| 4 | `f16` | alternating-aa | exact reference match |
| 5 | `f16` | low-nibble | exact reference match |
| 6 | `f16` | high-nibble | exact reference match |
| 7 | `f16` | ascending | exact reference match |
| 8 | `f16` | descending | exact reference match |
| 9 | `f16` | first-bit | exact reference match |
| 10 | `f16` | last-bit | exact reference match |
| 11 | `bf16` | zero | exact reference match |
| 12 | `bf16` | all-ones | exact reference match |
| 13 | `bf16` | alternating-55 | exact reference match |
| 14 | `bf16` | alternating-aa | exact reference match |
| 15 | `bf16` | low-nibble | exact reference match |
| 16 | `bf16` | high-nibble | exact reference match |
| 17 | `bf16` | ascending | exact reference match |
| 18 | `bf16` | descending | exact reference match |
| 19 | `bf16` | first-bit | exact reference match |
| 20 | `bf16` | last-bit | exact reference match |
| 21 | `q1_0` | zero | exact reference match |
| 22 | `q1_0` | all-ones | exact reference match |
| 23 | `q1_0` | alternating-55 | exact reference match |
| 24 | `q1_0` | alternating-aa | exact reference match |
| 25 | `q1_0` | low-nibble | exact reference match |
| 26 | `q1_0` | high-nibble | exact reference match |
| 27 | `q1_0` | ascending | exact reference match |
| 28 | `q1_0` | descending | exact reference match |
| 29 | `q1_0` | first-bit | exact reference match |
| 30 | `q1_0` | last-bit | exact reference match |
| 31 | `q2_0` | zero | exact reference match |
| 32 | `q2_0` | all-ones | exact reference match |
| 33 | `q2_0` | alternating-55 | exact reference match |
| 34 | `q2_0` | alternating-aa | exact reference match |
| 35 | `q2_0` | low-nibble | exact reference match |
| 36 | `q2_0` | high-nibble | exact reference match |
| 37 | `q2_0` | ascending | exact reference match |
| 38 | `q2_0` | descending | exact reference match |
| 39 | `q2_0` | first-bit | exact reference match |
| 40 | `q2_0` | last-bit | exact reference match |
| 41 | `q4_0` | zero | exact reference match |
| 42 | `q4_0` | all-ones | exact reference match |
| 43 | `q4_0` | alternating-55 | exact reference match |
| 44 | `q4_0` | alternating-aa | exact reference match |
| 45 | `q4_0` | low-nibble | exact reference match |
| 46 | `q4_0` | high-nibble | exact reference match |
| 47 | `q4_0` | ascending | exact reference match |
| 48 | `q4_0` | descending | exact reference match |
| 49 | `q4_0` | first-bit | exact reference match |
| 50 | `q4_0` | last-bit | exact reference match |
| 51 | `q4_1` | zero | exact reference match |
| 52 | `q4_1` | all-ones | exact reference match |
| 53 | `q4_1` | alternating-55 | exact reference match |
| 54 | `q4_1` | alternating-aa | exact reference match |
| 55 | `q4_1` | low-nibble | exact reference match |
| 56 | `q4_1` | high-nibble | exact reference match |
| 57 | `q4_1` | ascending | exact reference match |
| 58 | `q4_1` | descending | exact reference match |
| 59 | `q4_1` | first-bit | exact reference match |
| 60 | `q4_1` | last-bit | exact reference match |
| 61 | `q5_0` | zero | exact reference match |
| 62 | `q5_0` | all-ones | exact reference match |
| 63 | `q5_0` | alternating-55 | exact reference match |
| 64 | `q5_0` | alternating-aa | exact reference match |
| 65 | `q5_0` | low-nibble | exact reference match |
| 66 | `q5_0` | high-nibble | exact reference match |
| 67 | `q5_0` | ascending | exact reference match |
| 68 | `q5_0` | descending | exact reference match |
| 69 | `q5_0` | first-bit | exact reference match |
| 70 | `q5_0` | last-bit | exact reference match |
| 71 | `q5_1` | zero | exact reference match |
| 72 | `q5_1` | all-ones | exact reference match |
| 73 | `q5_1` | alternating-55 | exact reference match |
| 74 | `q5_1` | alternating-aa | exact reference match |
| 75 | `q5_1` | low-nibble | exact reference match |
| 76 | `q5_1` | high-nibble | exact reference match |
| 77 | `q5_1` | ascending | exact reference match |
| 78 | `q5_1` | descending | exact reference match |
| 79 | `q5_1` | first-bit | exact reference match |
| 80 | `q5_1` | last-bit | exact reference match |
| 81 | `q8_0` | zero | exact reference match |
| 82 | `q8_0` | all-ones | exact reference match |
| 83 | `q8_0` | alternating-55 | exact reference match |
| 84 | `q8_0` | alternating-aa | exact reference match |
| 85 | `q8_0` | low-nibble | exact reference match |
| 86 | `q8_0` | high-nibble | exact reference match |
| 87 | `q8_0` | ascending | exact reference match |
| 88 | `q8_0` | descending | exact reference match |
| 89 | `q8_0` | first-bit | exact reference match |
| 90 | `q8_0` | last-bit | exact reference match |

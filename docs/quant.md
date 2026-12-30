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
- F64 and signed integer scalar storage decoding. b13726 has no `to_float`
  callback for these non-quantized types, so their test checks little-endian
  storage interpretation rather than a GGML trait result.
- Q4_0 and Q4_1 block decoding, including binary16 scales and offset.
- Q5_0, Q5_1, and Q8_0 block decoding.
- Q1_0 and Q2_0 block decoding.
- MXFP4, NVFP4, and F8_E4M3 decoding.
- TQ1_0, TQ2_0, and PTQ1_0 ternary block decoding.
- IQ1_S table-driven block decoding.
- IQ2_XXS grid and sign table block decoding.
- IQ2_XS grid, packed sign index, and per-pair scale block decoding.
- IQ3_XXS grid pairs and packed sign block decoding.
- IQ3_S low and high index planes, sign bytes, and scale nibbles.
- IQ2_S grid high bits, sign plane, and paired scales.
- IQ1_M embedded fp16 scale, packed 3-bit subgroup scales, and grid shifts.
- IQ4_NL lookup-table decoding.
- IQ4_XS super-block decoding.
- Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Q8_1, Q8_K, TQ1_0, TQ2_0, PTQ1_0, IQ4_NL, F8_E4M3, MXFP4, and NVFP4 encoding without an importance
  matrix.
- IQ1_S weighted encoding ports the 32-value exhaustive split search,
  three-distance-shell grid neighbors, float32 scale refit, and packed index
  planes from b13726. `test/quant-iq1-s-imatrix-reference.py` compares 32
  generated inputs spanning eight seeds, four row shapes, eight value
  families, and zero plus nonuniform weights. Both Emacs and NeLisp match all
  bytes using the same raw little-endian float32 files as the C reference. The
  32-case differential harness took 3m21s end-to-end, including C reference
  grid setup and both Lisp runtimes; this is not an isolated encoder rate.
- F16 encoding with IEEE binary16 round-to-nearest-even.
- BF16 encoding with exact upper binary32 bits.
- Per-row int8 conversion with the `nl-llm-wts-v1` exporter’s four-lane
  payload padding and little-endian f32 row scales.
- Q4_0 importance-matrix encoding through b13726 `quantize_row_q4_0_impl`,
  checked over 24 cases from six seeds, four row shapes, six input families,
  and five weight patterns on both runtimes.
- Q4_1 importance-matrix encoding through b13726 `quantize_row_q4_1_impl`,
  checked over 24 cases from six seeds, four row shapes, six input families,
  and five weight patterns on both runtimes.
- Q5_0 importance-matrix encoding through b13726 `quantize_row_q5_0_impl`,
  checked over 24 cases from six seeds, four row shapes, six input families,
  and five weight patterns on both runtimes.
- Q5_1 importance-matrix encoding through b13726 `quantize_row_q5_1_impl`,
  checked over 24 cases from six seeds, four row shapes, six input families,
  and five weight patterns on both runtimes.
- Importance matrices are accepted and ignored for the 13 b13726 quantizers
  that do not use the pointer (`f16`, `bf16`, Q1_0/Q2_0/Q8_0/Q8_1, F8_E4M3,
  Q8_K, MXFP4, NVFP4, TQ1_0/TQ2_0, PTQ1_0). `test/quant-ignored-imatrix-reference.py`
  compares 78 shared-raw-f32 cases across two seeds and three shapes, on both
  runtimes.
- The `ggml_quantize_requires_imatrix` predicate is ported: IQ2_XXS, IQ2_XS,
  and IQ1_S require a matrix; all other 34 type descriptors do not. The test
  compares all 37 b13726 type descriptors on Emacs and NeLisp.
- IQ4_NL and IQ4_XS imatrix encoders apply the b13726 block variance and
  variance-adjusted weights before the shared IQ4 scale search. Their
  differential test compares 48 shared-raw-f32 cases across six seeds and
  four block shapes on both runtimes.
- The legacy imatrix reader parses tensor names, call counts, f32 sums, and
  optional chunk-count/dataset tails in Lisp. A C++ harness calls b13726
  `common_imatrix_load` for three generated files (no tail, chunk only, and
  chunk plus dataset); all four entries match on Emacs and NeLisp. The legacy
  `llama-quantize` sum normalization also matches exact f32 bits, including
  positive and zero call-count behavior. The legacy `imatrix.cpp` merge branch
  also matches exact f32 bits across overlapping and disjoint entries, with
  its chunk-size scaling. Modern merge behavior matches the reference loop for
  first contribution, single-count expansion, activation accumulation and
  activation clearing, plus a sum-size rejection case.
- Token embedding ftype rules from b13726 `llama-quant.cpp`, including
  explicit `token_embedding_type` pins and the IQ2/IQ1, IQ3_XXS, ternary,
  Q2_0, and PTQ1_0 default mix adjustments. The reference differential
  harness sweeps every GGML candidate type, all affected ftypes, default
  types, and every valid type pin on Emacs and NeLisp.
- `MXFP4_MOE` selection uses b13726's exact `_exps.`/`_chexps.` expert
  markers: expert tensors become `mxfp4`, other tensors become `q8_0`, and
  non-MoE ftypes preserve their candidate. Its reference test compares all
  GGML candidate types across expert and nonexpert names on both runtimes.
- Tensor compatibility fallbacks from b13726 `fallback_type_for` and
  `compatible_type_for` are ported in `tools/quantize.el`. The differential
  test extracts those exact C++ functions from the pinned source, links them
  against `libggml-base`, and compares all 37 GGML types at 16 first-dimension
  widths (592 cases) on Emacs and NeLisp.
- User pin precedence is ported in `nl-llm-quantize-resolve-tensor-type`:
  target sizing and non-quantizable tensors retain source type; token and
  output pins beat named overrides; the `per_layer_token_embd.weight`
  exception allows an explicit override; manual overrides beat the mix
  callback; pure mode skips the callback; shape fallback runs last. Resolver
  options `:ftype` and `:mix-context` construct the family callback, while an
  explicitly supplied callback keeps precedence. Unused ftype metadata is
  skipped in target and pure modes. Automatic token embedding, output, and
  tied-embedding choices now use the same option path; `:columns` and
  `:tied-embeddings` join the mix context before shape fallback. A tied token
  uses the explicit output-type pin unless an earlier token pin applies.
  Sixteen pin
  cases and the type/ftype matrices pass on both runtimes alongside b13726
  `type_flags` (20 assertions).
- The b13726 automatic-mix layer predicate is ported as
  `nl-llm-quantize-use-more-bits-p`. A test extracts the exact lambda from
  `llama-quant.cpp`, compiles it as a reference helper, and compares all
  32,896 valid `(layer, layer-count)` pairs for counts 0 through 256 on both
  Emacs and NeLisp.
- The exact b13726 tensor category precedence, expert-name substring checks,
  and attention-v-like category predicate are ported in `tools/quantize.el`.
  The differential test compiles those source functions and compares 1,034
  option-shaped and seeded randomized tensor names on both runtimes.
- Expert-model `layer_info` parsing is ported from the lambda in
  `llama-quant.cpp`, including decision-head numbering and the normal-layer
  range check. A reference-helper test compares 816 hand-picked and seeded
  varied inputs on both runtimes.
- The `tensor_name_match_unused_kv` helper is ported with its exact anchored
  block-name regex and cutoff behavior; 3,672 reference comparisons pass on
  both runtimes.
- The low-bit IQ1/IQ2 family mix is ported for token embeddings,
  attention-v, attention-K, FFN-down, and attention-output tensors. It applies
  GQA, expert-count, and FFN-down position branches across all six ftypes;
  18,492 source-guarded reference cases pass on both runtimes.
- The RAON1 Mini type floor is ported for the Q4/Q5_K and low-bit IQ/K ftype
  families. It checks category and exact tensor-name substring floors using
  b13726 GGML type bit rates; its differential suite covers every GGML type,
  every listed ftype/category pair, seven special names, and seeded cases;
  19,317 cases pass on both runtimes.
- The attention-output selector is ported as a single ftype-aware rule,
  including Q2_K, IQ3_XXS, Q3_K_M/L/S, IQ3_M, the listed eight-expert
  overrides, and Falcon's Q3_K_L case. 8,216 varied default-type/ftype/
  architecture/expert cases pass against the b13726 source rule on both
  runtimes.
- GLM5_NEXT name floors, MUSE_SPARK category floors, and RAON1_MINI
  source-precision exceptions are ported in source order. 11,880 tests span
  every GGML candidate and original type for RAON cases, all GGML types for
  each architecture branch, and seeded cross-branch combinations.
- The exact b13726 `tensor_allows_quantization` name and rank predicate is
  ported, including all architecture-specific exclusion lists, output-weight
  control, and caller-supplied `LLM_TN` positional/token names. 5,576 cases
  compare against the extracted C++ function on both runtimes.
- Q4_K_M's attention-v and FFN-down layer adjustments are ported, including
  the Falcon first-sixteenth rule and eight-expert attention-v/K overrides.
  For expert models, the resolver now parses `blk.N.` and `dec.blk.N.` from
  FFN-down tensor names before applying the family mix, matching b13726's
  `layer_info` call. The Q4_K_M resolver test checks `blk.5`, `blk.6`, and
  `dec.blk.5` against its source-derived mix rule; the category-only generated
  tests leave expert FFN-down resolver calls out because their synthetic
  placeholder names are not valid layer names.
- `nl-llm-quantize-resolve-tensor-list` now assembles attention-v and FFN-down
  counters in tensor order for an already loaded metadata list. A source-checked
  1,876-tensor sequence across five printed seeds covers dense and expert FFN-down names, attention-v
  ordering, Falcon selection, eight-expert attention-v/K, and unrelated
  categories on both runtimes. Manual overrides, pure mode, and per-tensor
  quantization exclusions follow `llama_tensor_get_type`'s early exits and do
  not consume automatic mix counters.
  Source-extracted predicate and branch checks cover 35,788 boundary and
  seeded varied cases on both runtimes.
- Q5_K_M's attention-v and FFN-down layer adjustments are ported against the
  matching b13726 branches, including eight-expert attention-v/K; 14,104
  boundary and seeded varied cases pass on both runtimes.
- Q4_K_S's first-four attention-v and first-eighth FFN-down adjustments are
  ported, with Falcon's FFN-down exception and eight-expert attention-v/K; 32,096 boundary and seeded varied
  cases pass on both runtimes.
- Q3_K_M attention-v, FFN-down, attention-output, and fused-QKV adjustment
  branches are ported, including the 70B and eight-expert attention-v and
  attention-K overrides; 12,823 source-rule boundary and seeded cases pass
  on both runtimes.
- Q3_K_L attention-v, attention-output, and fused-QKV branches are ported,
  including Falcon and eight-expert attention-v and attention-K handling;
  1,056 source-rule cases pass on both runtimes.
- Q2_K and Q2_K_S attention-v, FFN-down, and attention-output adjustments are
  ported with GQA, Falcon, and expert-count conditions, including the
  eight-expert attention-v/K override; 6,121 source-rule boundary and seeded
  cases pass on both runtimes.
- The Q4_0/Q5_0 imatrix safeguard on the first eighth of FFN-down layers is
  ported with the eight-expert attention-v/K override; 8,080 boundary and
  seeded cases match on both runtimes.
- IQ3_XS attention K/Q, attention-v, middle FFN-up/gate, and eight-expert
  attention-output adjustments are ported, including the attention-v and
  attention-K expert overrides; 5,055 source-rule boundary and seeded cases pass on both runtimes.
- IQ3_XXS attention-v, attention K/Q, FFN-down, and attention-output rules are
  ported with imatrix and expert conditions; 3,988 source-rule boundary and
  seeded cases pass on both runtimes.
- IQ3_S/IQ3_M attention-v, attention-output, and fused-QKV rules are ported
  with GQA, 70B, Falcon, and expert overrides, including attention-K; 2,948
  source-rule cases pass on both runtimes.
- IQ4_NL/IQ4_XS attention-v, FFN-down imatrix, and attention-output rules are
  ported with GQA, Falcon, and expert conditions, including attention-K;
  5,556 source-rule cases pass on both runtimes.
- Q2_K super-block decoding.
- Q3_K super-block decoding.
- Q4_K, Q5_K, and Q6_K super-block decoding.
- Seeded random comparisons: 1,000 blocks per run (`seed=3263527`), run on both
  Emacs and NeLisp by `test/quant-random-reference.py`.
- Encoder comparisons write a raw little-endian f32 input file shared by the
  C reference and both Lisp runtimes for each type/seed case. The generator
  queries b13726 block lengths and varies the number of blocks by type and
  seed (the current five-seed matrix covers 1 to 13 blocks per type), over
  input scales from 1e-6 to 1e3. Mismatches report block and byte. The
  generator cycles through uniform, Gaussian, sparse, ramp, bimodal,
  constant-magnitude, and two-level plateau blocks.
  `QUANT_ENCODER_SEED` selects the
  deterministic seed and `QUANT_ENCODER_BLOCKS` reduces the run for quick
  checks.
- Q3_K passed 1,000 varied blocks on seed 657520 on both runtimes. The run took
  3.86 s in Emacs and 31.15 s in NeLisp (including startup and byte comparison).
- Q8_K, Q8_0, and Q8_1 each passed 1,000 varied blocks at seed 657520 on both
  runtimes. Emacs took 0.31–0.33 s; NeLisp took 2.14–3.53 s.
- Q4_K and Q5_K each passed seven varied blocks on seed 657520 and ten more
  seven-block seeds (1, 2, 3, 4, 5, 17, 29, 101, 65537, 987654321) on both
  runtimes.
- In the earlier seven-block differential, all 18 then-tested encoder types
  matched on seed 657520 in both runtimes; subsequent 1,000-block runs exposed
  the IQ4_NL all-zero-subgroup case below.
- Broader random-shape preflight: Q4_0 passed 10 seeds (1, 2, 3, 4, 5, 17, 29,
  101, 65537, 987654321), 7 varied 256-float blocks per seed, both runtimes.
  Q4_0 also passed 1,000 varied blocks on seed 657520. This does not establish
  coverage for the other formats.
- The current cross-type raw-f32 sweep (`test/quant-encode-random-reference.py`)
  passed all 120 type/seed comparisons: 24 encoder types over seeds 1, 7, 33,
  4099, and 2581. Every case uses the type's reference block size and a
  type/seed-varying block count; Emacs and NeLisp matched b13726 exactly. The
  generator uses seven value patterns and per-block scales sampled from
  1e-6 to 1e3.
- The encoder harness reports aggregate differential throughput in MiB/s for
  each runtime, counting one full input traversal per tested type; the number
  includes Lisp startup and reference byte comparison.
- Observed on 2026-12-29 for 16 encoder types and a 256,000-float shared input:
  Emacs 1.88 MiB/s (8.32 s); NeLisp 0.22 MiB/s (70.53 s). The 24-type
  all-encoder matrix at 100 blocks/type (25,600 floats) measured 0.05 MiB/s
  (45.37–45.39 s) in Emacs and 0.01 MiB/s (342.35–351.88 s) in NeLisp across
  the two full targets on 2026-12-30. These are end-to-end differential harness
  measurements, not isolated kernel rates.
- 290 hand-selected edge comparisons generated from the GGML layouts and
  compared byte-for-byte by `test/quant-edge-reference.py`.
- Reference-generated fixtures for F16 normal, negative, subnormal, and large
  finite values, and BF16 normal, negative, subnormal, and large finite values.
- `QUANT_ENCODER_BLOCKS=100 make test-quant` and
  `QUANT_ENCODER_BLOCKS=100 make test-quant-nelisp` both pass. The environment
  override bounds only the 24-type aggregate encoder matrix; both runs still
  execute the five-seed varied-shape random encoder suite. The Emacs target
  also runs the 35-case `quant-test.el`; the NeLisp target runs the same 35
  cases under NeLisp.
- The full unbounded `make test-quant` and `make test-quant-nelisp` targets
  also passed in the checked workspace. Both completed the 1,000-case random
  quantizer comparison, 290 edge cases, the 120-pair/5-seed randomized
  cross-type encoder matrix, weighted encoder suites, GGUF/CLI checks, and all
  35 core decoder/type tests. Each target's 100,000-iteration parser benchmark
  measured 1.81 s and 1.13 s in Emacs, and 17.55 s and 18.86 s in NeLisp.

## Differential results and remaining limits

- IQ3_XXS now matches b13726 after moving candidate fitting outside its
  per-subgroup loop. Its unweighted shared-raw-f32 comparison passed six seeds
  (657520, 1, 7, 33, 4099, 2581) with 29 varied blocks total on Emacs and
  NeLisp. Its weighted encoder passed 24 cases across six seeds and four block
  counts on both runtimes through `test/quant-iq3-xxs-imatrix-reference.py`.
- IQ3_S encodes with b13726's 32-value, 19-trial fitting path and 512-entry
  grid. Its unweighted shared-raw-f32 test passed five seeds with 1, 2, or 8
  varied blocks (27 total blocks) on Emacs and NeLisp. Weighted IQ3_S passed
  24 cases across six seeds and four block counts on both runtimes through
  `test/quant-iq3-s-imatrix-reference.py`.
- IQ1_S's weighted encoder passes 32 shared-raw-f32 comparisons on both
  runtimes, covering zero, constant-positive, Gaussian, sparse, ramp,
  alternating-sign, discrete-tie, and uniform random blocks. The test groups
  11 blocks into each reference invocation to amortize b13726 IQ grid
  initialization.
- IQ2_S now has weighted and unweighted 16-value encoders, a source-extracted
  1024-entry search grid, and a shared-raw-f32 test. The reference comparison
  `test/quant-iq2-s-reference.py` passes 48 cases on both runtimes. The seed
  7851 mismatch was traced at raw float-bit level: for block 1, group 4,
  subgroup 1, trial `is=-1`, C's code-1 neighbor list has nine entries
  (`0 1 2 5 13 34 81 206 471`), while Lisp returned only grid 0. The source uses
  `nwant=1`, meaning all candidates in the first equal-distance band, not only
  its first entry. Lisp's loop condition stopped as soon as it added that
  first entry; it now scans ties through the band and stops at the next
  distance. The first differing choice, grid 13, now matches and all test rows
  pass on Emacs and NeLisp.
- IQ1_M now passes shared-raw-f32 comparisons on both runtimes. Its existing
  zero-row, default random-weight, all-one-weight, and all-zero-weight checks
  also pass. The failing seed-11 off-grid case was traced to the shared
  three-shell IQ1 grid neighbor scan, which stopped at the first member of
  shell three instead of retaining every tie in that shell.

- All currently enumerated IQ block decoders pass the fixture, 1,000-case random,
  and 290-case edge suites on both runtimes.
- Q8_1 has no `to_float` callback in the b13726 `ggml_type_traits` table; its
  `d * qs` block interpretation is checked by the C adapter. Q8_K is checked
  against its public `dequantize_row_q8_K` function.
- IQ4_NL and IQ4_XS unweighted encoder comparisons now pass. The reference
  callback for IQ4_NL uses the single initial scale trial (`ntry = -1`), while
  the IQ4_XS callback uses the 16-trial path. `test/quant-encode-random-reference.py`
  compares all 22 implemented encoders across five seeds and varied block
  counts (110 seed/type pairs), all exact on both runtimes. An additional
  eight-seed run for both IQ4 types also passed.
- Q2_K's fitted group helper had candidate evaluation nested in its per-value
  accumulation loop. Moving it to the loop boundary fixed the fitted minimum
  mismatch. The final quantization also preserves the fitted codes when a
  quantized group scale is zero, as b13726 does. Seven varied blocks pass on
  seeds 657520, 1, 2, 3, 4, 5, 17, 29, 101, 65537, and 987654321 on both
  runtimes.
- The K-quant fitted group helper had candidate evaluation nested in its
  per-value accumulation loop. Moving it to the loop boundary fixed the Q5_K
  ramp mismatch at `seed=657520`, block 3, byte 0. Q4_K and Q5_K each pass
  seven varied blocks on seeds 657520, 1, 2, 3, 4, 5, 17, 29, 101, 65537, and
  987654321 on both runtimes.
- Q6_K passed 1,000 varied 256-float blocks at seed 657520 and seven blocks
  per seed for 1, 2, 3, 4, 5, 17, 29, 101, 65537, and 987654321 on both
  runtimes. Each run used identical raw f32 input for the C reference and Lisp.
  The latest 1,000-block run took 27.33 s in Emacs (0.04 MiB/s) and 229.83 s
  in NeLisp (0.004 MiB/s), including startup and byte comparison.
- An additional Q4_K run compared 100 varied 256-float blocks from seed
  657520 against the shared raw-f32 reference on both runtimes. It passed;
  elapsed time was 5.12 s in Emacs (0.019 MiB/s) and 37.89 s in NeLisp
  (0.0026 MiB/s), including startup and comparison. A 1,000-block run also
  passed: 41.94 s in Emacs (0.024 MiB/s) and 376.01 s in NeLisp
  (0.0027 MiB/s), including startup and comparison.
- IQ4_NL and IQ4_XS unweighted encoders pass the shared-raw-f32 differential.
  The b13726 `from_float_ref` callbacks differ: IQ4_NL uses only the initial
  scale trial, while IQ4_XS uses the 16-trial shared-scale search. The random
  cross-type test passes all 110 seed/type pairs; eight additional seeds for
  both IQ4 types also pass with varying block counts. Both weighted variants
  pass their 48-case differential suite. The broad sparse input keeps one
  nonzero per 32-value block because the IQ4_NL reference callback leaves its
  lane scratch uninitialized for an all-zero block. Two repeated C reference
  calls on that input produced different bytes, so exact encoding of that
  case has no defined expected byte sequence.
- IQ4_NL passed 1,000 varied 256-value blocks at seed 657520 on both runtimes
  (1.62 s / 0.60 MiB/s Emacs; 15.38 s / 0.06 MiB/s NeLisp). IQ4_XS passed the
  same 1,000-block input (14.91 s / 0.07 MiB/s Emacs; 118.25 s / 0.01 MiB/s
  NeLisp), including startup and byte comparison.
- Q6_K importance-matrix encoding now passes its shared-raw-f32 reference test
  on Emacs and NeLisp: six seeds, five row sizes, six value shapes, and five
  weight patterns (30 cases per runtime). The sparse mismatch came from scale
  quantization running inside the group fitting loop before all 16 group
  scales were ready.
- Q3_K importance-matrix encoding now passes its shared-raw-f32 reference test
  on Emacs and NeLisp: six seeds, five row sizes, six value shapes, and five
  weight patterns (30 cases per runtime). The pass followed fixes to scale-bit
  packing and separation of scale and lane loops. See
  `test/quant-q3-imatrix-reference.py`.
- Q5_K importance-matrix encoding now passes its shared-raw-f32 test on both
  runtimes: six seeds, five row sizes, six value shapes, and five weight
  patterns. This pass followed the float32 arithmetic correction in the shared
  weighted fitting helper.
- Q4_K importance-matrix encoding now passes its shared-raw-f32 reference test
  on Emacs and NeLisp: six seeds, five row sizes, six value shapes, and five
  weight patterns (30 cases per runtime). The recorded mismatch at seed 7851,
  block 0, byte 17 came from scale fitting running inside the per-group loop;
  the fitted scales now use all eight groups before final code packing.
- Q2_K importance-matrix encoding now passes its shared-raw-f32 test on both
  runtimes: six seeds, five row sizes, six value shapes, and five weight
  patterns. This pass followed the float32 arithmetic correction in the shared
  weighted fitting helper.
- The remaining IQ1/IQ2 encoder paths and importance-matrix variants listed
  above are implemented and covered by shared-raw-f32 comparisons. b13726
  requires an importance matrix for IQ2_XXS, IQ2_XS, and IQ1_S; their C
  `from_float_ref` callbacks are null, and the direct chunk quantizers assert
  when passed no weights. `nl-llm-ggml-encode` now rejects calls for those
  three types when the matrix is omitted, checked against the b13726 predicate
  table for all 37 types on both runtimes. The family mix functions and an
  ordered tensor-list resolver are implemented and compared against b13726.
  A file-level GGUF conversion API now resolves tensor choices and converts
  changed rows with optional importance vectors. It accepts legacy or modern
  imatrix files, preserves the selected dataset and writes b13726
  `quantize.imatrix.*` provenance metadata. Its weighted Q4_0 case passes
  against b13726 on both runtimes. The in-process CLI dispatcher now connects
  this path and returns the pinned build/timing report fields; exact native
  stdout is outside this adapter's result-plist API, and runtime-dependent
  durations cannot be byte-identical across hosts. The legacy imatrix reader
  and legacy sum normalization are implemented. Legacy and modern entry
  merging plus b13726 vector statistics are
  implemented. A pure-Lisp GGUF imatrix reader now matches b13726 for a file
  with tensor sums, activations, counts, stats, datasets, chunk metadata, and
  probe arrays/scalars. GGUF model-level planning and conversion are now
  integrated; checkpoint save, load, and partial-cache resume are implemented
  and covered below. The adapter exposes structured results and report text;
  it does not launch a separate executable or reproduce process-level stdout.
- DKL probe preparation now follows b13726 `prepare_imatrix`: substring
  include/exclude filtering, exact `ggml_type_name` mapping, target-required
  activation, and auto/estimated/measured behavior are exposed by
  `nl-llm-quantize-prepare-probes`. A C++ adapter using the pinned
  `ggml_type_name` compares 400 varied cases on Emacs and NeLisp. The same
  literal substring filters now apply to the file converter's weight table;
  empty filtered tables no longer set the automatic-mix `has-imatrix` flag.
- The target byte-budget boundary from `target_bpw_type` is ported: BPW to
  rounded byte count, fixed GGUF/non-quantized/pinned bytes, candidate min/max,
  clamp, and pinned-size reachability. A compiled reference adapter compares
  806 deterministic and varied cases on Emacs and NeLisp.
- The target Lagrangian relaxation now chooses each tensor candidate from
  byte/error records for a multiplier, including boost scaling and the
  epsilon/smaller-byte tie rule. Its source-expression adapter passes 804
  varied cases on Emacs and NeLisp. Multiplier search, under-budget upgrades,
  over-budget reductions, and fallback choices are composed in the auction;
  its b13726 adapter passes 504 cases on Emacs and NeLisp. The complete planner
  and expert-down cap each pass another 500 and 504 cases respectively.
- Encoder throughput is measured and reported in MiB/s above on both runtimes.
  The current 24-type matrix at 100 blocks/type measured 0.05 MiB/s in Emacs
  and 0.01 MiB/s in NeLisp; this reports the actual result without weakening
  comparisons. `make test-quant` and `make test-quant-nelisp` both pass in the
  checked workspace. Their 100,000-iteration parser benchmark measured
  1.81/1.13 seconds in Emacs and 17.55/18.86 seconds in NeLisp across the two
  targets.

The current fixture files total under 3 KB.

## Hooks wanted

No existing Lisp source file has been changed. Additional integration hooks
may be needed for weight-table metadata once the row converter is implemented.

## Hand-selected b13726 quantizer option cases

The 60 option cases below are fixed inputs from the CLI parser tests. The
`b13726 result` column was generated from `llama-quantize` by
`test/quant-target-options-reference.py`; the script checks each result before
writing the table. Cases cover target BPW float parsing, target-size suffixes,
scoring mode names, and mutually dependent option combinations.

| # | Reference option/input | b13726 result |
|---:|---|---|
| 1 | `--target-bpw` `0` | accept; float32=0.0 |
| 2 | `--target-bpw` `16` | accept; float32=16.0 |
| 3 | `--target-bpw` `1.25` | accept; float32=1.25 |
| 4 | `--target-bpw` `+2.5` | accept; float32=2.5 |
| 5 | `--target-bpw` ` 3.125` | accept; float32=3.125 |
| 6 | `--target-bpw` `1x` | accept; float32=1.0 |
| 7 | `--target-bpw` `0x1p2` | accept; float32=4.0 |
| 8 | `--target-bpw` `16.0000001` | accept; float32=16.0 |
| 9 | `--target-bpw` `16.0001` | reject |
| 10 | `--target-bpw` `-0.1` | reject |
| 11 | `--target-bpw` `nan` | reject |
| 12 | `--target-bpw` `inf` | reject |
| 13 | `--target-bpw` `` | reject |
| 14 | `--target-bpw` `foo` | reject |
| 15 | `--target-bpw` `1e99` | reject |
| 16 | `--target-bpw` `1e-38` | reject |
| 17 | `--target-bpw` `1e-40` | reject |
| 18 | `--target-bpw` `1e-99` | reject |
| 19 | `--target-bpw` `1e-999` | reject |
| 20 | `--target-bpw` `0e-999` | accept; float32=0.0 |
| 21 | `--target-size` `0` | accept; bytes=0 |
| 22 | `--target-size` `7` | accept; bytes=7 |
| 23 | `--target-size` `1b` | accept; bytes=1 |
| 24 | `--target-size` `1K` | accept; bytes=1024 |
| 25 | `--target-size` `1kib` | accept; bytes=1024 |
| 26 | `--target-size` `1.5mib` | accept; bytes=1572864 |
| 27 | `--target-size` `1.25G` | accept; bytes=1342177280 |
| 28 | `--target-size` `2TiB` | accept; bytes=2199023255552 |
| 29 | `--target-size` ` 3.5g` | accept; bytes=3758096384 |
| 30 | `--target-size` `0x1p2k` | accept; bytes=4096 |
| 31 | `--target-size` `` | reject |
| 32 | `--target-size` `-1` | reject |
| 33 | `--target-size` `nan` | reject |
| 34 | `--target-size` `inf` | reject |
| 35 | `--target-size` `1kb` | reject |
| 36 | `--target-size` `2 kib` | reject |
| 37 | `--target-size` `foo` | reject |
| 38 | `--target-size` `1e999` | reject |
| 39 | `--target-size` `9000000000000000000` | accept; bytes=9000000000000000000 |
| 40 | `--target-size` `1.0B ` | reject |
| 41 | `--target-scoring` `auto` | accept; mode=auto |
| 42 | `--target-scoring` `AUTO` | accept; mode=auto |
| 43 | `--target-scoring` `estimated` | accept; mode=estimated |
| 44 | `--target-scoring` `EsTiMaTeD` | accept; mode=estimated |
| 45 | `--target-scoring` `measured` | accept; mode=measured |
| 46 | `--target-scoring` `MEASURED` | accept; mode=measured |
| 47 | `--target-scoring` `` | reject |
| 48 | `--target-scoring` `automatic` | reject |
| 49 | `--target-scoring` `estimate` | reject |
| 50 | `--target-scoring` ` measured` | reject |
| 51 | `--target-scoring` `measured ` | reject |
| 52 | `--target-scoring` `auto	` | reject |
| 53 | `flag combination` `bpw=0,size=0,scoring=0` | accept |
| 54 | `flag combination` `bpw=0,size=0,scoring=1` | reject |
| 55 | `flag combination` `bpw=0,size=1,scoring=0` | accept |
| 56 | `flag combination` `bpw=0,size=1,scoring=1` | accept |
| 57 | `flag combination` `bpw=1,size=0,scoring=0` | accept |
| 58 | `flag combination` `bpw=1,size=0,scoring=1` | accept |
| 59 | `flag combination` `bpw=1,size=1,scoring=0` | reject |
| 60 | `flag combination` `bpw=1,size=1,scoring=1` | reject |

## Hand-selected b13726 edge cases

These 290 cases are compared byte-for-byte with the reference `to_float` output by `test/quant-edge-reference.py`.

| # | Type | Header-derived edge pattern | Result |
|---:|---|---|---|
| 1 | `f16` | positive zero | exact reference match |
| 2 | `f16` | negative zero | exact reference match |
| 3 | `f16` | minimum subnormal | exact reference match |
| 4 | `f16` | maximum subnormal | exact reference match |
| 5 | `f16` | minimum normal | exact reference match |
| 6 | `f16` | +1 | exact reference match |
| 7 | `f16` | -1 | exact reference match |
| 8 | `f16` | maximum finite | exact reference match |
| 9 | `f16` | +infinity | exact reference match |
| 10 | `f16` | -infinity | exact reference match |
| 11 | `bf16` | positive zero | exact reference match |
| 12 | `bf16` | negative zero | exact reference match |
| 13 | `bf16` | minimum subnormal | exact reference match |
| 14 | `bf16` | maximum subnormal | exact reference match |
| 15 | `bf16` | minimum normal | exact reference match |
| 16 | `bf16` | +1 | exact reference match |
| 17 | `bf16` | -2 | exact reference match |
| 18 | `bf16` | maximum finite | exact reference match |
| 19 | `bf16` | +infinity | exact reference match |
| 20 | `bf16` | -infinity | exact reference match |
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
| 91 | `mxfp4` | zero | exact reference match |
| 92 | `mxfp4` | all-ones | exact reference match |
| 93 | `mxfp4` | alternating-55 | exact reference match |
| 94 | `mxfp4` | alternating-aa | exact reference match |
| 95 | `mxfp4` | low-nibble | exact reference match |
| 96 | `mxfp4` | high-nibble | exact reference match |
| 97 | `mxfp4` | ascending | exact reference match |
| 98 | `mxfp4` | descending | exact reference match |
| 99 | `mxfp4` | first-bit | exact reference match |
| 100 | `mxfp4` | last-bit | exact reference match |
| 101 | `nvfp4` | zero | exact reference match |
| 102 | `nvfp4` | all-ones | exact reference match |
| 103 | `nvfp4` | alternating-55 | exact reference match |
| 104 | `nvfp4` | alternating-aa | exact reference match |
| 105 | `nvfp4` | low-nibble | exact reference match |
| 106 | `nvfp4` | high-nibble | exact reference match |
| 107 | `nvfp4` | ascending | exact reference match |
| 108 | `nvfp4` | descending | exact reference match |
| 109 | `nvfp4` | first-bit | exact reference match |
| 110 | `nvfp4` | last-bit | exact reference match |
| 111 | `f8_e4m3` | positive zero | exact reference match |
| 112 | `f8_e4m3` | minimum subnormal | exact reference match |
| 113 | `f8_e4m3` | subnormal mantissa 2 | exact reference match |
| 114 | `f8_e4m3` | maximum finite | exact reference match |
| 115 | `f8_e4m3` | negative zero | exact reference match |
| 116 | `f8_e4m3` | negative maximum finite | exact reference match |
| 117 | `f8_e4m3` | NaN encoding 0x7f | exact reference match |
| 118 | `f8_e4m3` | NaN encoding 0xff | exact reference match |
| 119 | `f8_e4m3` | +1 | exact reference match |
| 120 | `f8_e4m3` | -1 | exact reference match |
| 121 | `tq1_0` | zero | exact reference match |
| 122 | `tq1_0` | all-ones | exact reference match |
| 123 | `tq1_0` | alternating-55 | exact reference match |
| 124 | `tq1_0` | alternating-aa | exact reference match |
| 125 | `tq1_0` | low-nibble | exact reference match |
| 126 | `tq1_0` | high-nibble | exact reference match |
| 127 | `tq1_0` | ascending | exact reference match |
| 128 | `tq1_0` | descending | exact reference match |
| 129 | `tq1_0` | first-bit | exact reference match |
| 130 | `tq1_0` | last-bit | exact reference match |
| 131 | `tq2_0` | zero | exact reference match |
| 132 | `tq2_0` | all-ones | exact reference match |
| 133 | `tq2_0` | alternating-55 | exact reference match |
| 134 | `tq2_0` | alternating-aa | exact reference match |
| 135 | `tq2_0` | low-nibble | exact reference match |
| 136 | `tq2_0` | high-nibble | exact reference match |
| 137 | `tq2_0` | ascending | exact reference match |
| 138 | `tq2_0` | descending | exact reference match |
| 139 | `tq2_0` | first-bit | exact reference match |
| 140 | `tq2_0` | last-bit | exact reference match |
| 141 | `ptq1_0` | zero | exact reference match |
| 142 | `ptq1_0` | all-ones | exact reference match |
| 143 | `ptq1_0` | alternating-55 | exact reference match |
| 144 | `ptq1_0` | alternating-aa | exact reference match |
| 145 | `ptq1_0` | low-nibble | exact reference match |
| 146 | `ptq1_0` | high-nibble | exact reference match |
| 147 | `ptq1_0` | ascending | exact reference match |
| 148 | `ptq1_0` | descending | exact reference match |
| 149 | `ptq1_0` | first-bit | exact reference match |
| 150 | `ptq1_0` | last-bit | exact reference match |
| 151 | `iq4_nl` | zero | exact reference match |
| 152 | `iq4_nl` | all-ones | exact reference match |
| 153 | `iq4_nl` | alternating-55 | exact reference match |
| 154 | `iq4_nl` | alternating-aa | exact reference match |
| 155 | `iq4_nl` | low-nibble | exact reference match |
| 156 | `iq4_nl` | high-nibble | exact reference match |
| 157 | `iq4_nl` | ascending | exact reference match |
| 158 | `iq4_nl` | descending | exact reference match |
| 159 | `iq4_nl` | first-bit | exact reference match |
| 160 | `iq4_nl` | last-bit | exact reference match |
| 161 | `iq1_s` | zero | exact reference match |
| 162 | `iq1_s` | all-ones | exact reference match |
| 163 | `iq1_s` | alternating-55 | exact reference match |
| 164 | `iq1_s` | alternating-aa | exact reference match |
| 165 | `iq1_s` | low-nibble | exact reference match |
| 166 | `iq1_s` | high-nibble | exact reference match |
| 167 | `iq1_s` | ascending | exact reference match |
| 168 | `iq1_s` | descending | exact reference match |
| 169 | `iq1_s` | first-bit | exact reference match |
| 170 | `iq1_s` | last-bit | exact reference match |
| 171 | `iq2_xxs` | zero | exact reference match |
| 172 | `iq2_xxs` | all-ones | exact reference match |
| 173 | `iq2_xxs` | alternating-55 | exact reference match |
| 174 | `iq2_xxs` | alternating-aa | exact reference match |
| 175 | `iq2_xxs` | low-nibble | exact reference match |
| 176 | `iq2_xxs` | high-nibble | exact reference match |
| 177 | `iq2_xxs` | ascending | exact reference match |
| 178 | `iq2_xxs` | descending | exact reference match |
| 179 | `iq2_xxs` | first-bit | exact reference match |
| 180 | `iq2_xxs` | last-bit | exact reference match |
| 181 | `iq2_xs` | zero | exact reference match |
| 182 | `iq2_xs` | all-ones | exact reference match |
| 183 | `iq2_xs` | alternating-55 | exact reference match |
| 184 | `iq2_xs` | alternating-aa | exact reference match |
| 185 | `iq2_xs` | low-nibble | exact reference match |
| 186 | `iq2_xs` | high-nibble | exact reference match |
| 187 | `iq2_xs` | ascending | exact reference match |
| 188 | `iq2_xs` | descending | exact reference match |
| 189 | `iq2_xs` | first-bit | exact reference match |
| 190 | `iq2_xs` | last-bit | exact reference match |
| 191 | `iq3_xxs` | zero | exact reference match |
| 192 | `iq3_xxs` | all-ones | exact reference match |
| 193 | `iq3_xxs` | alternating-55 | exact reference match |
| 194 | `iq3_xxs` | alternating-aa | exact reference match |
| 195 | `iq3_xxs` | low-nibble | exact reference match |
| 196 | `iq3_xxs` | high-nibble | exact reference match |
| 197 | `iq3_xxs` | ascending | exact reference match |
| 198 | `iq3_xxs` | descending | exact reference match |
| 199 | `iq3_xxs` | first-bit | exact reference match |
| 200 | `iq3_xxs` | last-bit | exact reference match |
| 201 | `iq3_s` | zero | exact reference match |
| 202 | `iq3_s` | all-ones | exact reference match |
| 203 | `iq3_s` | alternating-55 | exact reference match |
| 204 | `iq3_s` | alternating-aa | exact reference match |
| 205 | `iq3_s` | low-nibble | exact reference match |
| 206 | `iq3_s` | high-nibble | exact reference match |
| 207 | `iq3_s` | ascending | exact reference match |
| 208 | `iq3_s` | descending | exact reference match |
| 209 | `iq3_s` | first-bit | exact reference match |
| 210 | `iq3_s` | last-bit | exact reference match |
| 211 | `iq2_s` | zero | exact reference match |
| 212 | `iq2_s` | all-ones | exact reference match |
| 213 | `iq2_s` | alternating-55 | exact reference match |
| 214 | `iq2_s` | alternating-aa | exact reference match |
| 215 | `iq2_s` | low-nibble | exact reference match |
| 216 | `iq2_s` | high-nibble | exact reference match |
| 217 | `iq2_s` | ascending | exact reference match |
| 218 | `iq2_s` | descending | exact reference match |
| 219 | `iq2_s` | first-bit | exact reference match |
| 220 | `iq2_s` | last-bit | exact reference match |
| 221 | `iq1_m` | zero | exact reference match |
| 222 | `iq1_m` | all-ones | exact reference match |
| 223 | `iq1_m` | alternating-55 | exact reference match |
| 224 | `iq1_m` | alternating-aa | exact reference match |
| 225 | `iq1_m` | low-nibble | exact reference match |
| 226 | `iq1_m` | high-nibble | exact reference match |
| 227 | `iq1_m` | ascending | exact reference match |
| 228 | `iq1_m` | descending | exact reference match |
| 229 | `iq1_m` | first-bit | exact reference match |
| 230 | `iq1_m` | last-bit | exact reference match |
| 231 | `q2_K` | zero | exact reference match |
| 232 | `q2_K` | all-ones | exact reference match |
| 233 | `q2_K` | alternating-55 | exact reference match |
| 234 | `q2_K` | alternating-aa | exact reference match |
| 235 | `q2_K` | low-nibble | exact reference match |
| 236 | `q2_K` | high-nibble | exact reference match |
| 237 | `q2_K` | ascending | exact reference match |
| 238 | `q2_K` | descending | exact reference match |
| 239 | `q2_K` | first-bit | exact reference match |
| 240 | `q2_K` | last-bit | exact reference match |
| 241 | `q6_K` | zero | exact reference match |
| 242 | `q6_K` | all-ones | exact reference match |
| 243 | `q6_K` | alternating-55 | exact reference match |
| 244 | `q6_K` | alternating-aa | exact reference match |
| 245 | `q6_K` | low-nibble | exact reference match |
| 246 | `q6_K` | high-nibble | exact reference match |
| 247 | `q6_K` | ascending | exact reference match |
| 248 | `q6_K` | descending | exact reference match |
| 249 | `q6_K` | first-bit | exact reference match |
| 250 | `q6_K` | last-bit | exact reference match |
| 251 | `q3_K` | zero | exact reference match |
| 252 | `q3_K` | all-ones | exact reference match |
| 253 | `q3_K` | alternating-55 | exact reference match |
| 254 | `q3_K` | alternating-aa | exact reference match |
| 255 | `q3_K` | low-nibble | exact reference match |
| 256 | `q3_K` | high-nibble | exact reference match |
| 257 | `q3_K` | ascending | exact reference match |
| 258 | `q3_K` | descending | exact reference match |
| 259 | `q3_K` | first-bit | exact reference match |
| 260 | `q3_K` | last-bit | exact reference match |
| 261 | `iq4_xs` | zero | exact reference match |
| 262 | `iq4_xs` | all-ones | exact reference match |
| 263 | `iq4_xs` | alternating-55 | exact reference match |
| 264 | `iq4_xs` | alternating-aa | exact reference match |
| 265 | `iq4_xs` | low-nibble | exact reference match |
| 266 | `iq4_xs` | high-nibble | exact reference match |
| 267 | `iq4_xs` | ascending | exact reference match |
| 268 | `iq4_xs` | descending | exact reference match |
| 269 | `iq4_xs` | first-bit | exact reference match |
| 270 | `iq4_xs` | last-bit | exact reference match |
| 271 | `q4_K` | zero | exact reference match |
| 272 | `q4_K` | all-ones | exact reference match |
| 273 | `q4_K` | alternating-55 | exact reference match |
| 274 | `q4_K` | alternating-aa | exact reference match |
| 275 | `q4_K` | low-nibble | exact reference match |
| 276 | `q4_K` | high-nibble | exact reference match |
| 277 | `q4_K` | ascending | exact reference match |
| 278 | `q4_K` | descending | exact reference match |
| 279 | `q4_K` | first-bit | exact reference match |
| 280 | `q4_K` | last-bit | exact reference match |
| 281 | `q5_K` | zero | exact reference match |
| 282 | `q5_K` | all-ones | exact reference match |
| 283 | `q5_K` | alternating-55 | exact reference match |
| 284 | `q5_K` | alternating-aa | exact reference match |
| 285 | `q5_K` | low-nibble | exact reference match |
| 286 | `q5_K` | high-nibble | exact reference match |
| 287 | `q5_K` | ascending | exact reference match |
| 288 | `q5_K` | descending | exact reference match |
| 289 | `q5_K` | first-bit | exact reference match |
| 290 | `q5_K` | last-bit | exact reference match |
# Quantize option helper status

`tools/quantize.el` currently ports the input parsing helpers for GGML type
names, target-exclude name/ordinal values, the 40 `llama-quantize` ftype names
and their IDs/base GGML types, tensor type assignments, their whitespace-
separated file format, first-match tensor overrides, and target scoring labels.
The b13726 source is `src/tools/quantize/quantize.cpp`:
`parse_ggml_type` accepts case-insensitive type names; `parse_tensor_type`
splits at the first `=`, lowercases the tensor name, and delegates the type
name parser; `parse_tensor_type_file` reads whitespace-separated assignments;
`parse_target_exclude` additionally accepts decimal enum values and suppresses
duplicates; `parse_target_scoring` accepts `auto`, `estimated`, and `measured`
case-insensitively. Override matching preserves tensor-name case and returns
the first case-sensitive regex match, as `tensor_type_override_for` does. The
current differential test checks all 37 type names and enum values reported by
the b13726 adapter on both Emacs and NeLisp. This covers parsing plus direct
tensor-type and ordered tensor-list mix helpers. A model-level target planner
now accepts a GGUF directory and parsed or on-disk imatrix, uses the
b13726-derived candidate pool, normalizes and filters tensor weights and
activations, applies usable probe scales, and returns named selections for
conversion. GGUF metadata and payload I/O, per-row conversion, tensor-list
resolution, and imatrix file loading are implemented. The b13726 argument
parser is ported as a pure-Lisp request adapter, including ftype/output
resolution, all 20 options, KV overrides, repeated side-data flags, and target
interactions. Its dispatcher runs GGUF conversion in-process. `--dry-run`
resolves tensor choices and reports aggregate tensor payload bytes without
writing a file. Dispatch results now include a two-line build report matching
the pinned b13726 executable, plus measured elapsed milliseconds and a
`main:`-formatted timing report.
Checkpoint load, partial-cache resume, and interruption save are implemented
and covered under Hooks wanted. The CLI thread count controls row workers;
exact OpenMP timing parity remains open because runtime wall-clock values and
worker scheduling vary by host.

| Check | Result |
| --- | --- |
| b13726 type names, all 144 target-exclude ordinals, list order/dedup/error cases, first regex override, and 40 ftype names/IDs, Emacs | pass |
| b13726 type names, all 144 target-exclude ordinals, list order/dedup/error cases, first regex override, and 40 ftype names/IDs, NeLisp | pass |
| b13726 `test-quantize-target` baseline | pass, 32 test groups / 228 assertions |
| Tensor-type-file parsing acceptance, 16 valid/malformed and whitespace cases (including form-feed and vertical-tab separators) | pass on Emacs and NeLisp against b13726 `llama-quantize` |
| `--target-bpw`, `--target-size`, and `--target-scoring` parsing, option interactions, and `get_ftype` selection, 1,404 edge/random inputs | pass on Emacs and NeLisp against b13726 |
| Ordered tensor-list mix context and type selection | exact b13726 results for 1,876 tensors across five seeds on Emacs and NeLisp |
| GGUF metadata and tensor-directory reader | exact b13726 results for v2/v3, empty tables, all 37 GGML types, and a 220-tensor table on Emacs and NeLisp |
| GGUF tensor payload range reads and output copying | exact reference metadata and tensor bytes for v2/v3, all 37 GGML types, and 220 tensors on Emacs and NeLisp |
| GGUF output type/payload and metadata replacement | Q4_0 bytes match b13726; u32/f32/f64/string-array metadata round-trips through `gguf_init_from_file` on both runtimes |
| Per-row GGUF tensor conversion with and without an importance matrix | two-row Q4_0 output matches b13726 `ggml_quantize_chunk` using one 32-value row-width weight vector reused for both rows; a 3D three-expert tensor matches with distinct expert vectors on Emacs and NeLisp |
| File-level GGUF type selection and weighted conversion from modern imatrix files | Q4_0 tensor choices, weighted bytes, and file type match b13726 on Emacs and NeLisp |
| Quantization imatrix provenance metadata | file basename, selected dataset basename, entry count, and chunk count round-trip through b13726 `gguf_init_from_file` on both runtimes |
| Legacy and modern imatrix file dispatch and normalized tensor weights | normalized values match the b13726-derived fixtures on Emacs and NeLisp |
| DKL probe include/exclude filtering and target-scoring dispatch | exact b13726 source behavior for 400 generated cases on Emacs and NeLisp |
| Target BPW/size byte budget and pin reachability boundary | exact reference results for 806 cases on Emacs and NeLisp |
| Target Lagrangian candidate relaxation | exact choices and byte/cost sums for 804 cases on Emacs and NeLisp |
| Target candidate auction and budget repair | exact choices and byte/cost sums for 504 generated cases on Emacs and NeLisp |
| Dense FFN-down median outlier predicate | exact b13726 role gating and outlier indices for 505 cases on Emacs and NeLisp |
| Dense FFN-down replacement type and family-rank tie-break | exact GGML type selection for 519 cases on Emacs and NeLisp |
| `--target-exclude` empty selection-pool guard | exact remaining type order and all-excluded error for 523 cases on Emacs and NeLisp |
| Pre-scored target-size candidate planning | exact Pareto choices, auction results, pin reachability, and total-byte accounting for 500 generated cases on Emacs and NeLisp |
| Target tensor quality-priority boosts | exact global-BPW gating, probe bypass, dense FFN-down error taper, tied embedding taper, output and attention-value boosts for 508 cases on Emacs and NeLisp |
| Target tensor CNIF base quality score | exact float32 score bits for 1,005 cases across 25 seeds, normal and angle-sensitive coefficient sets on Emacs and NeLisp |
| Target CNIF multiplier normalization | exact `std::exp(float)` / glibc `expf` multipliers for 1,000 generated cases across 25 seeds on Emacs and NeLisp; the seed 987654321 / case 195 / WCE item `t7` midpoint case now matches exactly |
| Target DKL probe-to-candidate scaling | exact match, exclusion, unprobed, duplicate, and invalid-score handling for 308 cases on Emacs and NeLisp |
| Target MSE and weighted cosine scoring | exact MSE totals for 1,017 cases (25 random seeds, 99/100/199/200-row trim boundaries, and eight random large-row slices) and exact WCE totals for generated value-weighted cases on Emacs and NeLisp |
| Sampled target candidate scoring | exact b13726 quantize/dequantize candidate errors, BPW, and byte totals for 250 generated multi-slice tensors / 276,800 shared raw-f32 values on Emacs and NeLisp |
| Target model row sampling | exact `sample_count`, DJB2 per-slice seeds, MT19937, libstdc++ uniform offsets, and selected rows for 1,000 shapes across 25 seeds on Emacs and NeLisp |
| GGUF target candidate scoring and planning path | exact sampled indices against the C++ reference for six tensor shapes; decoded rows, per-slice side-data broadcast, compatibility/IQ gating, ordered directory-wide scoring, GGUF metadata/non-quantized byte accounting, pinned tensor bytes, budget selection, and named file-conversion handoff pass on Emacs and NeLisp |
| Target candidate compatibility and IQ gating | exact block-size fallback, deduplication, ignore-list application, and no-values IQ exclusion for 1,500 generated candidate sets across 25 seeds on Emacs and NeLisp |
| Model-level GGUF target planner | the llama.cpp b13726 candidate pool, legacy-imatrix weights, measured DKL scaling, and inverse pruned-layer name mapping feed named converter selections within the requested byte budget on Emacs and NeLisp |
| `remap_imatrix` layer-name mapping | exact b13726 results and error cases for 1,259 names/maps across 25 seeds; model planner rekeys weight/probe lookup from a mapped model layer back to its original imatrix layer on both runtimes |
| llama-quantize command-line request parsing | all 20 option spellings checked against `quantize.cpp`; 73 hand cases cover path/ftype resolution, target defaults and conflicts, overrides, KV data, state file, side data, switches, thread and buffer parsing on Emacs and NeLisp |
| `--prune-layers` mapping and GGUF dispatch | exact source-extracted `remap_layer` behavior for 160 hand/random tensor-name lists on Emacs and NeLisp; output names and updated architecture block count round-trip through GGUF dispatch |
| Target condition-number score squash | exact float32 `log`/`tanh` scaling for 1,258 raw-f32 inputs across 25 seeds, including subnormal, boundary, and infinite inputs on Emacs and NeLisp |
| Target float32 math helpers | `sqrtf` and glibc 2.41 `logf` bit matches for 3,010 shared raw-f32 values on Emacs and NeLisp |
| Randomized SVD condition estimator | exact raw-f32 b13726 differential results for 210 shapes across 25 seeds on Emacs and NeLisp, covering Gram and both HMT branches. The sweep convergence check now runs after all column rotations, matching the reference control flow; the previous one-ULP mismatch at case 60, shape `19x30` (transpose HMT), is cleared. |
| Expert FFN-down sibling cap and follow-up auction | exact selected candidate indices for 504 cases on Emacs and NeLisp |
| Target candidate Pareto and convex-hull pruning | exact candidate lists for 505 cases on Emacs and NeLisp |
| Named target-plan selections in GGUF output conversion | planner-selected candidate records preserve tensor names and feed the converter directly; selections are checked for name, quantizability, and block compatibility, and fixture output bytes match Q4_0 on Emacs and NeLisp |
| GGUF metadata and composite model ID for target-state hashing | exact byte equality with b13726 `gguf_get_meta_data` for 24 generated models and an exact composite-ID check covering normalized values, activations, statistics, schema, layer map and DKL probes on Emacs and NeLisp |
| Target checkpoint candidate-cache restoration | exact cache-hit filtering, missing-name skip, duplicate-name handling, and locked-tensor fallback for 96 cases on Emacs and NeLisp |
| Target checkpoint file save/load wrapper | byte-identical BPW-V2/DKL-V1 save files plus loaded, missing, model-ID mismatch and scoring-mode mismatch outcomes on Emacs and NeLisp |
| GGUF target checkpoint resume and interruption hook | b13726 composite ID selects explicit and model-derived state paths; a partial cache is resumed, and an interrupt callback saves completed and cached tensor candidates before unwinding on Emacs and NeLisp |
| Target checkpoint default filename | exact b13726 basename, slash, ASCII-space, architecture-fallback, explicit-path and 64-bit hex rules for 64 hand cases on Emacs and NeLisp |
| Composite target checkpoint model ID | exact b13726 hashes for 288 shared fixtures across 24 seeds, including metadata, optional maps and stats schema, reordered layer mappings, and numeric GGML-type-sorted dKL probes on Emacs and NeLisp |
| Target-state DJB2 byte primitive | exact b13726 results for 136 raw-byte fixtures with empty, binary, boundary-size and seeded inputs on Emacs and NeLisp |
| BPW-V2 and DKL-V1 checkpoint binary codec | generated state layout compares byte-for-byte with a C writer using b13726 `ggml_type` IDs; both formats decode tensor names, choices, element counts and candidates on Emacs and NeLisp |
| Full quantize CLI planning and probe metadata | model-level planner and file converter are connected; normal GGUF conversion, dry-run payload planning, row-slab replacement output, split model input/output, and checkpoint cache/resume pass on both runtimes. The reduced eight-seed candidate-score reference passes 80 cases and 76,032 shared float32 values on both runtimes; the original 25-seed extension exceeded 15 minutes on NeLisp and was reduced while retaining ten varied shapes per seed. All quant differential tests were run individually and passed; row-worker counts are applied. The pinned b13726 build report and timing report shape are returned by dispatch; exact OpenMP timing parity remains open. b13726 does not write probe rows into output metadata; DKL probes are input-only scoring data. |
| Q4_0, Q4_1, Q5_0, and Q5_1 imatrix encoding, shared raw f32 rows, six seeds / 24 cases each | exact bytes on Emacs and NeLisp |
| 13 no-weight quantizers with imatrix supplied, 78 varied cases | exact bytes on Emacs and NeLisp |
| IQ4_NL and IQ4_XS imatrix encoding, six seeds / four shapes / 48 cases | exact bytes on Emacs and NeLisp |
| IQ3_S and IQ3_XXS imatrix encoding, six seeds / four shapes / 24 cases each | exact bytes on Emacs and NeLisp |
| Q3_K imatrix encoding, six seeds / 30 varied cases | exact bytes on Emacs and NeLisp |
| Q2_K, Q4_K, Q5_K imatrix encoding, six seeds / 30 varied cases per type | exact bytes on Emacs and NeLisp |
| Q6_K imatrix encoding, six seeds / 30 varied cases | exact bytes on Emacs and NeLisp |
| GGML tensor compatibility fallback, 37 types × 16 widths | exact type IDs on Emacs and NeLisp |
| Pin, override, pure, target-sizing, sentinel, ftype-option, tied-token, and fallback precedence | 16 Lisp cases and b13726 `type_flags` pass |
| Automatic-mix `use_more_bits` layer predicate | exact boolean results for 32,896 pairs on Emacs and NeLisp |
| Tensor category precedence, expert predicate, and attention-v grouping | exact results for 1,034 names on Emacs and NeLisp |
| GLM5_NEXT, MUSE_SPARK, and RAON1_MINI architecture rules plus resolver callback | exact direct results for 11,880 reference cases and exact resolver dispatch for quantized candidates on Emacs and NeLisp |
| Expert-model layer parsing and decision-head handling | exact results for 816 inputs on Emacs and NeLisp |
| Ftype-to-mix callback dispatcher | all wired family matrices matched b13726 through resolver `:ftype`/`:mix-context` options on Emacs and NeLisp |
| MXFP4_MOE expert tensor selection through resolver | matched the 592-case b13726 matrix for eligible quantized defaults on Emacs and NeLisp |
| Unused K/V tensor name and layer cutoff | exact results for 3,672 names and cutoffs on Emacs and NeLisp |
| IQ1/IQ2 low-bit category mix and resolver callback | exact results for 18,492 cases per path on Emacs and NeLisp |
| RAON1 Mini quantization floor and resolver callback | exact direct results for 19,317 cases and resolver results for eligible quantized candidates on Emacs and NeLisp |
| Attention-output ftype mix | exact results for 8,216 cases on Emacs and NeLisp |
| Attention-output ftype mix through resolver | exact resolver results for quantized candidates across the same 8,216 b13726 cases on Emacs and NeLisp |
| Output/tied-embedding ftype selection, 28 quantized defaults × 40 registered ftypes × Falcon flag × five widths | exact direct-output and resolver results for 11,200 combinations; ordinary-token resolver passes 10,720 shape-valid combinations on Emacs and NeLisp |
| GLM5_NEXT, MUSE_SPARK, and RAON1_MINI architecture adjustments | exact results for 11,880 cases on Emacs and NeLisp |
| Tensor quantization eligibility | exact results for 5,576 cases on Emacs and NeLisp |
| Q4_K_M attention-v and FFN-down adjustments plus resolver callback | exact results for 35,788 cases per path on Emacs and NeLisp |
| Ordered tensor-list resolver context assembly | exact b13726 Q4_K_M results for 1,876 tensors across five seeds, dense/expert/Falcon/eight-expert sequences on Emacs and NeLisp |
| Q5_K_M attention-v and FFN-down adjustments plus resolver callback | exact results for 14,104 cases per path on Emacs and NeLisp |
| Q4_K_S attention-v and FFN-down adjustments plus resolver callback | exact results for 32,096 cases per path on Emacs and NeLisp |
| Q3_K_M category adjustments and resolver callback | exact results for 12,823 cases per path on Emacs and NeLisp |
| Q3_K_L category adjustments and resolver callback | exact results for 1,056 cases per path on Emacs and NeLisp |
| Q2_K/Q2_K_S tensor adjustments and automatic ftype dispatch from resolver options | exact results for 6,121 cases per path on Emacs and NeLisp |
| Q4_0/Q5_0 initial FFN-down imatrix safeguard and resolver callback | exact results for 8,080 cases per path on Emacs and NeLisp |
| IQ3_XS category adjustments, expert cases, and resolver callback | exact results for 5,055 cases per path on Emacs and NeLisp |
| IQ3_XXS category adjustments, imatrix cases, and resolver callback | exact results for 3,988 cases per path on Emacs and NeLisp |
| IQ3_S/IQ3_M category and model adjustments plus resolver callback | exact results for 2,948 cases per path on Emacs and NeLisp; callback context carries ftype because GGML has no IQ3_M tensor type |
| IQ4_NL/IQ4_XS category adjustments, model conditions, and resolver callback | exact results for 5,556 cases per path on Emacs and NeLisp |
| Legacy and modern imatrix entry merge and vector statistics | exact reference results on Emacs and NeLisp for legacy/modern, constant, invalid-count, and invalid-shape cases |
| Modern GGUF imatrix tensors, core metadata, and probe arrays/scalars | exact `common_imatrix_load` values on Emacs and NeLisp; probe, no-probe, and partial-array rejection fixtures |
| `--target-exclude` type-name parser, 100,000 repeated parses | current run: Emacs 1.236 s; NeLisp 20.474 s, excluding runtime startup |

## Hooks wanted

The remaining executable-parity cases are bounded by these specific source
behaviors:

- `--state-file`: b13726 `src/src/llama-quant.cpp` creates/validates a
  model-ID-named `.bpw_state`, loads scored tensor choices, and saves them on
  interruption (`checkpoint_file`, `load_state`, `save_state`, and
  `throw_if_aborted`). Lisp matches the explicit path preflight (five path
  cases pass on both runtimes) and now has `nl-llm-quantize-encode-state` /
  `nl-llm-quantize-decode-state` for the raw BPW-V2 and DKL-V1 layouts, with
  file save/load wrappers that write through a `.tmp` path and classify mode,
  identity, missing, and malformed cache states. A C fixture copied from
  b13726's field writes matches both encodings byte for byte and decodes on
  both runtimes. `nl-llm-quantize-model-id` also matches
  the full b13726 metadata/imatrix/schema/layer-map/probe hash for 288 shared
  fixtures on both runtimes. `nl-llm-quantize-state-file-name` also matches
  b13726's derived filename rule for 64 hand cases, and
  `nl-llm-quantize-gguf-model-metadata-bytes` matches `gguf_get_meta_data` for
  24 generated models, and `nl-llm-quantize-gguf-state-model-id` matches the
  b13726 composite hash for model metadata plus all side-data inputs, on both
  runtimes. The model planner resolves and loads an explicit or derived
  checkpoint path, merges partial cache records with newly scored tensors,
  and feeds the completed candidate set into planning;
  `nl-llm-quantize-target-cached-scores`
  also restores cached score records with the source cache-hit filtering and
  locked-tensor fallback rules for 96 cases on both runtimes. End-to-end
  fixtures match b13726's composite identity, resume a partial candidate cache,
  and trigger checkpoint save after the next tensor's scoring on both runtimes.
  Interrupt checks happen between tensor scores; a single in-flight tensor
  score is not preempted.
- `--keep-split`: the Lisp reader merges the shard tensor directories without
  copying payloads, and the writer partitions converted tensors back by input
  shard with b13726 split metadata. Output paths use `llama_split_path`,
  verified against the b13726 library for 60 prefix/index/count combinations.
  The integration test creates two shards, reads from either shard path, and
  checks two-shard output metadata and tensor partitioning on Emacs and NeLisp.
- `--max-buffer-size`: b13726 `llama-quant.cpp` uses this value to choose row
  slabs from source/destination bytes per row. The Lisp path streams changed
  tensor rows directly into the temporary GGUF, retaining a b13726-sized slab
  of source, decode, and destination rows. The `bytes_per_row` and
  `nrows_slab` formulas match `llama-quant.cpp`; a fixture forces both
  one-row and two-row slab sizes and compares output bytes to the C-generated
  quantizer reference on Emacs and NeLisp. Both modes produce byte-identical
  output in the `quant-gguf-directory` integration test.
- `nthread`: the parser preserves the requested count and the GGUF converter
  splits ordered tensor row ranges among Lisp workers using `make-thread` and
  `thread-join`, with sequential fallback when only one worker is selected or
  thread primitives are unavailable. The integration fixture compares the
  reference `q4_0` bytes for one and two workers in memory and for one-row and
  two-row streamed slabs. The CLI integration also passes an explicit thread
  count of two through the dispatcher on both Emacs and NeLisp. Worker counts
  affect scheduling only; output order remains tensor row order. The Lisp
  scheduler does not reproduce OpenMP scheduling or its host-specific
  throughput.
- Timing/build report: `nl-llm-quantize-build-info` formats the captured
  b13726 build fields and is compared to `llama-cli --version`; dispatch
  results include that text, measured elapsed milliseconds, and the same
  `main:` timing line layout. The pinned reference fields are version
  `1.2.0-dev`, build 1, commit `5ddea81`, compiler `GNU 14.2.0`, target
  `Linux x86_64`. Reproducing another build's fields is impossible under the
  pure-Lisp/no-external-runtime rule because those values are injected by its
  compile configuration. Exact OpenMP scheduling and numeric timing parity
  are also impossible to prove from source: wall-clock measurements vary by
  host and run. The CLI integration checks the report fields and line labels,
  not a fixed duration.
- Target DKL probes are input-only in b13726. `llama-quant.cpp` consumes
  `dkl_probes` while scoring and has no output metadata writes for probe rows;
  the source check in `test/quantize-cli-reference.py` guards that finding.

- The approved Lisp sources expose pure-Lisp readers for imatrix GGUF files
  and for a model's GGUF metadata/tensor directory. The latter returns tensor
  names, shapes, source types, relative payload offsets, and encoded byte
  sizes without reading payloads. A bounded range reader can fetch portions of
  each tensor directly from the file, and the GGUF writer can preserve or
  update metadata, copy unchanged payloads, and replace selected tensor types
  and payloads. A file-level path now combines selection, row conversion, and
  optional imatrix weights. Target scoring now has a GGUF tensor entry point
  that samples rows, applies compatibility and IQ gating, and scores the
  candidates with per-slice values and activation side data. Wiring this API
  into the pure-Lisp dispatcher is implemented. It invokes the GGUF converter
  in-process and supports dry-run payload planning; it does not spawn or
  replace the executable.
- DKL probe rows now have a pure-Lisp filter and target-scoring preparation
  helper. The model-level planner applies usable probe scales to sampled
  candidate scores before budget planning. CLI file and side-data dispatch,
  layer pruning, block-count metadata updates, and quantized-source requantize
  gating, checkpoint cache resume, and checkpoint save at tensor boundaries
  are implemented. Target probe metadata updates are input-only in b13726:
  `llama-quant.cpp` reads the supplied
  `dkl_probes` pointer for scoring but writes no probe metadata keys to the
  output GGUF. The converter now applies the requested count to Lisp row
  workers; exact OpenMP timing parity remains open for the host-dependent
  reasons above.
  Target error scoring has reference-tested
  unweighted, values-only, and activation-aware normalized MSE, plus weighted
  cosine scoring, with the 1% trimming threshold verified at 99, 100, 199, and
  200 rows. Sampled rows can now be quantized, dequantized, and scored for each
  candidate type, including the source's activation-value winsorization and
  inner-product multiplier. Deterministic row sampling and model-level
  candidate orchestration are also ported. Complete executable parity remains
  open for arbitrary-build metadata and exact OpenMP timing parity; the
  pinned report format and fields are implemented and tested.

## Hand-picked type option cases

These 60 hand-picked cases are taken from b13726 `ggml.h` and the
`QUANT_OPTIONS` table in `tools/quantize/quantize.cpp`. “Reference” is the
name/ID exposed by the b13726 adapter or `llama-quantize --help`; the Lisp
column is the exact parser result. `test/quantize-options-reference.py`
compares these parser domains plus all remaining ftype options and every
target-exclude ordinal.

| # | Input | Reference | Lisp |
| ---: | --- | --- | --- |
| 1 | `f32` | `f32` / 0 | equal |
| 2 | `f16` | `f16` / 1 | equal |
| 3 | `q4_0` | `q4_0` / 2 | equal |
| 4 | `q4_1` | `q4_1` / 3 | equal |
| 5 | `q5_0` | `q5_0` / 6 | equal |
| 6 | `q5_1` | `q5_1` / 7 | equal |
| 7 | `q8_0` | `q8_0` / 8 | equal |
| 8 | `q8_1` | `q8_1` / 9 | equal |
| 9 | `q2_K` | `q2_K` / 10 | equal |
| 10 | `q3_K` | `q3_K` / 11 | equal |
| 11 | `q4_K` | `q4_K` / 12 | equal |
| 12 | `q5_K` | `q5_K` / 13 | equal |
| 13 | `q6_K` | `q6_K` / 14 | equal |
| 14 | `q8_K` | `q8_K` / 15 | equal |
| 15 | `iq2_xxs` | `iq2_xxs` / 16 | equal |
| 16 | `iq2_xs` | `iq2_xs` / 17 | equal |
| 17 | `iq3_xxs` | `iq3_xxs` / 18 | equal |
| 18 | `iq1_s` | `iq1_s` / 19 | equal |
| 19 | `iq4_nl` | `iq4_nl` / 20 | equal |
| 20 | `iq3_s` | `iq3_s` / 21 | equal |
| 21 | `iq2_s` | `iq2_s` / 22 | equal |
| 22 | `iq4_xs` | `iq4_xs` / 23 | equal |
| 23 | `i8` | `i8` / 24 | equal |
| 24 | `i16` | `i16` / 25 | equal |
| 25 | `i32` | `i32` / 26 | equal |
| 26 | `i64` | `i64` / 27 | equal |
| 27 | `f64` | `f64` / 28 | equal |
| 28 | `iq1_m` | `iq1_m` / 29 | equal |
| 29 | `bf16` | `bf16` / 30 | equal |
| 30 | `tq1_0` | `tq1_0` / 34 | equal |
| 31 | `tq2_0` | `tq2_0` / 35 | equal |
| 32 | `mxfp4` | `mxfp4` / 39 | equal |
| 33 | `nvfp4` | `nvfp4` / 40 | equal |
| 34 | `q1_0` | `q1_0` / 41 | equal |
| 35 | `q2_0` | `q2_0` / 42 | equal |
| 36 | `f8_e4m3` | `f8_e4m3` / 43 | equal |
| 37 | `ptq1_0` | `ptq1_0` / 143 | equal |
| 38 | `Q1_0` | `Q1_0` / 40 | equal |
| 39 | `Q2_0` | `Q2_0` / 41 | equal |
| 40 | `Q4_0` | `Q4_0` / 2 | equal |
| 41 | `Q4_1` | `Q4_1` / 3 | equal |
| 42 | `MXFP4_MOE` | `MXFP4_MOE` / 38 | equal |
| 43 | `Q5_0` | `Q5_0` / 8 | equal |
| 44 | `Q5_1` | `Q5_1` / 9 | equal |
| 45 | `IQ2_XXS` | `IQ2_XXS` / 19 | equal |
| 46 | `IQ2_XS` | `IQ2_XS` / 20 | equal |
| 47 | `IQ2_S` | `IQ2_S` / 28 | equal |
| 48 | `IQ2_M` | `IQ2_M` / 29 | equal |
| 49 | `IQ1_S` | `IQ1_S` / 24 | equal |
| 50 | `IQ1_M` | `IQ1_M` / 31 | equal |
| 51 | `TQ1_0` | `TQ1_0` / 36 | equal |
| 52 | `TQ2_0` | `TQ2_0` / 37 | equal |
| 53 | `PTQ1_0` | `PTQ1_0` / 143 | equal |
| 54 | `Q2_K` | `Q2_K` / 10 | equal |
| 55 | `Q2_K_S` | `Q2_K_S` / 21 | equal |
| 56 | `IQ3_XXS` | `IQ3_XXS` / 23 | equal |
| 57 | `IQ3_S` | `IQ3_S` / 26 | equal |
| 58 | `IQ3_M` | `IQ3_M` / 27 | equal |
| 59 | `Q3_K` | `Q3_K` / 12 | equal |
| 60 | `IQ3_XS` | `IQ3_XS` / 22 | equal |

### IQ2_XXS encoder status

The weighted IQ2_XXS encoder is present and its shared-raw-f32 comparison
passes 24 cases on both runtimes. The b13726 reference adapter uses type ID 16
and 66 bytes per 256-value block. An instrumented scratch copy of
`ggml-quants.c` produced the same bytes as the unmodified reference. On seed
7851, shape 2, the first divergence was a zero-fit group: C's `make_qp_quants`
returned scale 0 and skipped packing that group's sign and grid words. Lisp
had packed sign bits despite its zero scale. The Lisp path now matches that
skip. The trace also exposed equal-error candidates at grid indices 197 and
112; the search now follows b13726's first two distance bands in
distance-then-index order.

The b13726 compile command for `ggml-quants.c` in `build/compile_commands.json`
has `-O3` and `-fopenmp`, with no `-march=native` or `-mfma`. For the captured
IQ2_XXS and IQ2_XS rows, a scratch object built with that command and another
built with `-ffp-contract=off` both matched stock `libggml-base`. This is
evidence for the captured rows, not a guarantee about every host build; tests
continue to use the shipped b13726 library as their reference.

### IQ2_S encoder status

The IQ2_S weighted and unweighted encoder passes 48 shared-raw-f32 comparisons
across six seeds and four row shapes on Emacs and NeLisp. To isolate the
seed-7851 mismatch, an instrumented scratch copy of b13726 `ggml-quants.c`
was first checked against the stock library and produced identical encoded
bytes. Its float-bit trace and the Lisp trace matched input `xval`, weights,
`waux`, and trial scales. The first difference was the neighbor list for
packed pattern `1`: C retained all nine entries in the nearest distance band,
while Lisp stopped after index 0. The loop now includes every candidate tied
at the first distance, matching the C `nwant=1` table construction. The test
also covers weighted and unweighted rows with varied shape and value families.

### IQ1_M encoder status

The IQ1_M weighted and unweighted encoder passes 64 shared-raw-f32 comparisons
across eight seeds and four row shapes on both runtimes. The instrumented
b13726 scratch source was compared against stock `libggml-base` for the seed-11
row and produced identical bytes. For block 1, group 9, input and weight bits
matched in C and Lisp. C's pattern 5730 neighbor list had 57 entries in the
first three distance bands; Lisp returned 31 because its scan stopped as soon
as it reached the third band. The neighbor scan now includes every entry in
that band. C and Lisp then selected grid 491 for subgroup 1, and the full
reference matrix passed. IQ1_S uses the same scan; its 32 weighted comparisons
still pass after the change.

### IQ2_XS encoder status

The weighted IQ2_XS encoder is present and its shared-raw-f32 comparison
passes 24 cases on both runtimes. The b13726 reference adapter uses type ID 17
and 74 bytes per 256-value block. The seed 7851 mismatch came from scoring the
candidate inside the 8-lane subgroup loop: Lisp evaluated the partial
16-value group after subgroup 0, then evaluated it again after subgroup 1.
b13726 completes both subgroups before scoring. The loop boundary now matches
that order. The neighbor selector also returns its chosen grid index after
the complete candidate search.

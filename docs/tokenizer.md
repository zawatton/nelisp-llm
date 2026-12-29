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
by `llama-tokenize` and exact ID vectors are compared. It does not yet
reproduce all b13726 behavior. In particular, the complete ordered BPE
pre-tokenizer callback set, full WPM normalization compatibility, UGM
precompiled normalization and Viterbi scoring, PLaMo2/3 suffix-score
algorithm, and all `tokenizer.ggml.*` special-token defaults outside the
tested llama and BERT defaults need more reference coverage. RWKV longest
byte matching, escaped byte
spellings, and unknown-byte fallback match nine synthetic b13726 cases. The
reference's synthetic RWKV vocab returns unknown IDs for multibyte input even
when that vocab contains the corresponding escaped byte token, so those inputs
are not counted as passing coverage. A mismatch is a failure; tests do not
relax their comparisons.

## Open parity work

The synthetic RWKV fixture establishes ASCII, control-byte, whitespace, and
unknown-token behavior. Its UTF-8 `aé` case is a named failing reference probe:
the reference emits `[2 0 0]` while this implementation emits `[8]` for a vocab
that contains an escaped `a\xC3\xA9` piece. The snowman and emoji reference
probes also produce bytewise unknown IDs. This requires a model-backed RWKV
fixture before resolving which path reflects shipped-vocab behavior.

The shipped GGUF matrix does not contain every b13726 vocabulary family or
every BPE pre-tokenizer. Those are still open cases, especially pre-types with
dedicated callbacks beyond GPT-2, default, Falcon, Qwen2/Qwen3.5, and
llama3-no-contractions. The 63-row edge table below is the GPT-2 reference
table; it does not claim coverage of every pre-type.

The SPM score-queue path is implemented and is exercised against 1,063 inputs
from `llama-tokenize` using `ggml-vocab-llama-spm.gguf`; all ID vectors match.
Eight reference-generated special-token cases also verify default BOS and SEP
handling and the SPM EOG default.

The model matrix runs 694 inputs from all 15 available vocab `.inp`/`.out`
pairs. The fixture generator re-runs each input through b13726
`llama-tokenize` and verifies those IDs against the paired `.out` before
writing expected vectors. Four additional vocabularies without bundled suites
(Aquila, Baichuan, GPT-NeoX, and Nomic BERT MoE) run the same 63 edge inputs
through a separate reference-generated fixture. Two generated PLaMo2/PLaMo3
vocab-only GGUFs add 134 further b13726 cases, and a synthetic RWKV GGUF adds
nine cases. All 1,089 model cases match exactly. The Qwen2 and Qwen3.5 split
callbacks, the llama3 no-contractions
callback, Falcon and default BPE chunk rules, UGM score segmentation, and
PLaMo2/PLaMo3 score segmentation are implemented.

On the latest tokenizer test run, encoding 100 KB of repeated ASCII text with
the GPT-2 vocabulary took 5.92 seconds in GNU Emacs 31.1 and 6.77 seconds in
NeLisp. These are single-run measurements and exceed the target of a few
seconds; performance remains open. Vocabularies beyond the 19 shipped GGUF files and
pretokenizer types without a corresponding reference vocab fixture still need
additional parity probes.

## Test commands

`make test-tokenizer` runs the Emacs parity probe.  The fixture generators
`test/llm-tokenizer-fixtures.py`, `test/llm-tokenizer-wpm-fixtures.py`,
`test/llm-tokenizer-model-fixtures.py`, and
`test/llm-tokenizer-extra-model-fixtures.py`, and
`test/llm-tokenizer-plamo-fixtures.py` call the b13726 `llama-tokenize`
executable; the GPT-2 generator prints the random seed.  `make test-tokenizer-nelisp` runs the same fixtures in NeLisp.  Reference
tools and vocab-only GGUFs are expected under `/tmp/llama-ref` in the cloud
setup.  All checked-in tokenizer fixtures total 279,128 bytes, below the
300 KB task limit.

## NeLisp notes

The `cl-lib` structure, Unicode normalization call, and byte-vector operations
compile and run under both GNU Emacs 31.1 and NeLisp.  The NeLisp target remains
required for every new tokenizer path.

## Hooks wanted

None requested.  The tokenizer uses the metadata getter boundary so the GGUF
reader can connect without changing an existing Lisp file.

## Reference edge-case table

The first 63 hand-selected edge cases from the fixture generator are listed
below. Reference IDs were captured from b13726 `llama-tokenize`; Lisp IDs
were produced by GNU Emacs 31.1.

| Case | Input code points | Reference IDs | Lisp IDs | Match |
|---|---|---|---|---|
| edge-00 | `` | `[]` | `[]` | yes |
| edge-01 | `U+0061` | `[64]` | `[64]` | yes |
| edge-02 | `U+0041` | `[32]` | `[32]` | yes |
| edge-03 | `U+0030` | `[15]` | `[15]` | yes |
| edge-04 | `U+0020` | `[220]` | `[220]` | yes |
| edge-05 | `U+0020 U+0020` | `[220 220]` | `[220 220]` | yes |
| edge-06 | `U+0009` | `[197]` | `[197]` | yes |
| edge-07 | `U+000A` | `[198]` | `[198]` | yes |
| edge-08 | `U+000D U+000A` | `[201 198]` | `[201 198]` | yes |
| edge-09 | `U+0061 U+0020 U+0062` | `[64 275]` | `[64 275]` | yes |
| edge-10 | `U+0061 U+0020 U+0020 U+0062` | `[64 220 275]` | `[64 220 275]` | yes |
| edge-11 | `U+0068 U+0065 U+006C U+006C U+006F U+002C U+0020 U+0077 U+006F U+0072 U+006C U+0064 U+0021` | `[31373 11 995 0]` | `[31373 11 995 0]` | yes |
| edge-12 | `U+0063 U+0061 U+006E U+0027 U+0074` | `[5171 470]` | `[5171 470]` | yes |
| edge-13 | `U+0077 U+0065 U+0027 U+006C U+006C` | `[732 1183]` | `[732 1183]` | yes |
| edge-14 | `U+0027 U+0074 U+0069 U+0073` | `[470 271]` | `[470 271]` | yes |
| edge-15 | `U+0027 U+0072 U+0065` | `[821]` | `[821]` | yes |
| edge-16 | `U+0027 U+0076 U+0065` | `[1053]` | `[1053]` | yes |
| edge-17 | `U+0027 U+006C U+006C` | `[1183]` | `[1183]` | yes |
| edge-18 | `U+0027 U+0064` | `[1549]` | `[1549]` | yes |
| edge-19 | `U+0049 U+0027 U+006D` | `[40 1101]` | `[40 1101]` | yes |
| edge-20 | `U+0049 U+0027 U+0064` | `[40 1549]` | `[40 1549]` | yes |
| edge-21 | `U+0077 U+0065 U+0027 U+0072 U+0065` | `[732 821]` | `[732 821]` | yes |
| edge-22 | `U+0074 U+0068 U+0065 U+0079 U+0027 U+0076 U+0065` | `[9930 1053]` | `[9930 1053]` | yes |
| edge-23 | `U+0031 U+0032 U+0033 U+0034 U+0035 U+0036 U+0037 U+0038 U+0039 U+0030` | `[10163 2231 30924 3829]` | `[10163 2231 30924 3829]` | yes |
| edge-24 | `U+0031 U+002C U+0032 U+0033 U+0034 U+002E U+0035 U+0030` | `[16 11 24409 13 1120]` | `[16 11 24409 13 1120]` | yes |
| edge-25 | `U+002D U+0034 U+0032 U+002F U+002B U+0037` | `[12 3682 28404 22]` | `[12 3682 28404 22]` | yes |
| edge-26 | `U+0030 U+0078 U+0044 U+0045 U+0041 U+0044 U+0042 U+0045 U+0045 U+0046` | `[15 87 7206 2885 33 6500 37]` | `[15 87 7206 2885 33 6500 37]` | yes |
| edge-27 | `U+0033 U+002E U+0031 U+0034 U+0031 U+0035 U+0039 U+0032 U+0036 U+0035 U+0033 U+0035` | `[18 13 1415 19707 22980 2327]` | `[18 13 1415 19707 22980 2327]` | yes |
| edge-28 | `U+0061 U+005F U+0062 U+005F U+0063` | `[64 62 65 62 66]` | `[64 62 65 62 66]` | yes |
| edge-29 | `U+0061 U+002D U+0062 U+002D U+0063` | `[64 12 65 12 66]` | `[64 12 65 12 66]` | yes |
| edge-30 | `U+0061 U+002F U+0062 U+002F U+0063` | `[64 14 65 14 66]` | `[64 14 65 14 66]` | yes |
| edge-31 | `U+0061 U+005C U+0062 U+005C U+0063` | `[64 59 65 59 66]` | `[64 59 65 59 66]` | yes |
| edge-32 | `U+0028 U+0029 U+005B U+005D U+007B U+007D` | `[3419 21737 90 92]` | `[3419 21737 90 92]` | yes |
| edge-33 | `U+003C U+003E U+0021 U+003D U+0020 U+003D U+003D` | `[27 29 0 28 6624]` | `[27 29 0 28 6624]` | yes |
| edge-34 | `U+003A U+003A U+0020 U+003D U+003E U+0020 U+002D U+003E` | `[3712 5218 4613]` | `[3712 5218 4613]` | yes |
| edge-35 | `U+002E U+002E U+002E U+0020 U+2026 U+2026` | `[986 3926 1399]` | `[986 3926 1399]` | yes |
| edge-36 | `U+0021 U+003F U+00BF U+00A1` | `[22857 126 123 126 94]` | `[22857 126 123 126 94]` | yes |
| edge-37 | `U+0023 U+0024 U+0025 U+0026 U+002A U+002B` | `[29953 4 5 9 10]` | `[29953 4 5 9 10]` | yes |
| edge-38 | `U+00E9` | `[2634]` | `[2634]` | yes |
| edge-39 | `U+0065 U+0301` | `[68 136 223]` | `[68 136 223]` | yes |
| edge-40 | `U+03A9 U+03BC U+03AD U+03B3 U+03B1` | `[138 102 34703 138 255 42063 17394]` | `[138 102 34703 138 255 42063 17394]` | yes |
| edge-41 | `U+4E2D U+6587 U+6D4B U+8BD5` | `[40792 23877 229 38184 233 46237 243]` | `[40792 23877 229 38184 233 46237 243]` | yes |
| edge-42 | `U+65E5 U+672C U+8A9E` | `[33768 98 17312 105 45739 252]` | `[33768 98 17312 105 45739 252]` | yes |
| edge-43 | `U+D55C U+AE00` | `[47991 250 166 116 222]` | `[47991 250 166 116 222]` | yes |
| edge-44 | `U+0627 U+0644 U+0639 U+064E U+0631 U+064E U+0628 U+0650 U+064A U+064E U+0651 U+0629` | `[23525 44690 24333 26897 24333 39848 44208 22654 24333 149 239 45632]` | `[23525 44690 24333 26897 24333 39848 44208 22654 24333 149 239 45632]` | yes |
| edge-45 | `U+0939 U+093F U+0928 U+094D U+0926 U+0940` | `[11976 117 11976 123 11976 101 24231 235 11976 99 24231 222]` | `[11976 117 11976 123 11976 101 24231 235 11976 99 24231 222]` | yes |
| edge-46 | `U+0E20 U+0E32 U+0E29 U+0E32 U+0E44 U+0E17 U+0E22` | `[19567 254 19567 110 19567 102 19567 110 31479 226 19567 245 19567 95]` | `[19567 254 19567 110 19567 102 19567 110 31479 226 19567 245 19567 95]` | yes |
| edge-47 | `U+05E2 U+05D1 U+05E8 U+05D9 U+05EA` | `[147 95 49603 37778 33951 103]` | `[147 95 49603 37778 33951 103]` | yes |
| edge-48 | `U+0928 U+092E U+0938 U+094D U+0924 U+0947 U+0020 U+1F44B` | `[11976 101 11976 106 11976 116 24231 235 11976 97 24231 229 50169 233]` | `[11976 101 11976 106 11976 116 24231 235 11976 97 24231 229 50169 233]` | yes |
| edge-49 | `U+1F642 U+1F643 U+1F642` | `[8582 25081 8582 247 225 8582 25081]` | `[8582 25081 8582 247 225 8582 25081]` | yes |
| edge-50 | `U+1F468 U+200D U+1F469 U+200D U+1F467 U+200D U+1F466` | `[41840 101 447 235 41840 102 447 235 41840 100 447 235 41840 99]` | `[41840 101 447 235 41840 102 447 235 41840 100 447 235 41840 99]` | yes |
| edge-51 | `U+1F1FA U+1F1F3` | `[8582 229 118 8582 229 111]` | `[8582 229 118 8582 229 111]` | yes |
| edge-52 | `U+1D11E` | `[47728 226 252]` | `[47728 226 252]` | yes |
| edge-53 | `U+200B` | `[9525]` | `[9525]` | yes |
| edge-54 | `U+00A0` | `[1849]` | `[1849]` | yes |
| edge-55 | `U+2028` | `[447 101]` | `[447 101]` | yes |
| edge-56 | `U+2029` | `[447 102]` | `[447 102]` | yes |
| edge-57 | `U+2060` | `[46256 254]` | `[46256 254]` | yes |
| edge-58 | `U+006C U+0069 U+006E U+0065 U+0020 U+006F U+006E U+0065 U+000A U+006C U+0069 U+006E U+0065 U+0020 U+0074 U+0077 U+006F U+000A` | `[1370 530 198 1370 734 198]` | `[1370 530 198 1370 734 198]` | yes |
| edge-59 | `U+0020 U+0074 U+0072 U+0061 U+0069 U+006C U+0069 U+006E U+0067` | `[25462]` | `[25462]` | yes |
| edge-60 | `U+006C U+0065 U+0061 U+0064 U+0069 U+006E U+0067 U+0020` | `[12294 220]` | `[12294 220]` | yes |
| edge-61 | `U+0000` | `[188]` | `[188]` | yes |
| edge-62 | `U+0001 U+007F` | `[189 221]` | `[189 221]` | yes |

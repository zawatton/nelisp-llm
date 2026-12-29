# Hugging Face conversion

This page tracks the current b13726 conversion port. The implementation is
plain Emacs Lisp and uses the GGUF and safetensors code already present in this
repository. The model registration inventory is generated separately in
[`convert-models.md`](convert-models.md).

## Implemented reference helpers

`lisp/nl-llm-convert-base.el` currently ports and tests these base operations:

* model architecture detection, including nested text and vision configs;
* ordered hparam lookup and local `config.json` / Mistral `params.json`
  fallback loading;
* local model part discovery, safetensors shard indexing, stable tensor order,
  and a callback stream that loads one tensor's bytes at a time;
* `TextModel.__init__` hparam normalization: `text_config` merge, layer-count
  alias selection, and RoPE parameter mirroring;
* `TextModel.filter_tensors` and `ModelBase.filter_tensors` name rewriting and
  multimodal tensor exclusions;
* `TextModel.set_gguf_parameters` common metadata writer calls, including
  architecture hparams, RoPE scaling, expert settings, and no-RoPE patterns;
* b13726 text and mmproj architecture-to-conversion-module registration maps;
* `ModelBase.add_prefix_to_filename` with pathlib stem and suffix behavior;
* `TextModel.does_token_look_special` over string and UTF-8 byte inputs;
* `SpecialVocab._set_special_token`, including Python bool-as-int and range
  behavior, `SpecialVocab._try_load_from_config_json` root / `text_config`
  fallback, recursive tokenizer normalizer / pre-tokenizer metadata parsing,
  `merges.txt` header / whitespace / malformed-row handling, and tokenizer JSON
  BPE merges in both legacy and pair-list forms, plus tokenizer-config added
  token lookup, BOS/EOS fallback, add flags, cleanup metadata, and chat templates
  loaded from config, JSON, Jinja, or additional template files, plus ByteLevel,
  RobertaProcessing, and TemplateProcessing post-processor metadata;
* the source-generated 110-entry `TextModel.get_vocab_base_pre` hash table;
* b13726 tensor name mapping data and architecture/block lookup;
* automatic output file type selection and tensor output type selection,
  including Q8_0 row-shape fallback;
* `split_str_to_n_bytes`, including b13726's decimal K/M/G suffixes,
  Unicode decimal digits, and validation behavior. The 71 hand cases are
  compared in [`convert-split-hand-cases.md`](convert-split-hand-cases.md).

The test generators in `test/convert-*-generate.py` extract or call the pinned
reference implementation. `make test-convert` runs the Emacs Lisp comparisons.
`make test-convert-nelisp` runs the same cases with NeLisp. Current generated
sets include 3,936 automatic file type cases, 596 `prepare_tensors` dtype
cases, 1,095 split-size cases (71 hand cases plus 1,024 seeded inputs), 1,738
tensor-name lookups across 255 maps, 1,052 `TextModel` hparam cases (28 hand
cases plus 1,024 seeded inputs), 4,192 tensor-filter cases (96 hand cases
plus 4,096 seeded inputs), and 1,049 common GGUF parameter cases (25 hand
cases plus 1,024 seeded inputs), and 2,520 architecture-module lookup cases
(all 472 registrations plus 2,048 seeded names), and 1,087 output filename
prefix cases (63 hand cases plus 1,024 seeded paths). Other sets include 34
architecture cases, 1,348
hparam lookup cases, 400 hparam loading cases, 448 shard name cases, and 396
safetensors index, order, dtype, shape, and byte-stream cases, 1,148 special
token ID cases, 1,043 normalizer / pre-tokenizer cases, and 1,038 config token
loading cases, 1,033 `merges.txt` parser cases, and 1,044 tokenizer JSON merge
cases, 1,033 tokenizer-config metadata cases, and 1,033 chat-template precedence
cases, 1,034 post-processor cases, 1,128 special-token shape cases, 1,139 pre-tokenizer hash cases, the exact b13726 GPT-2 check-text encoding,
and 152 hand and seeded GPT-2 BPE encoding cases.

## Not implemented yet

The current code does not implement the complete conversion pipeline. In
particular, it does not yet provide `ModelBase` / `TextModel` / `MmprojModel`
initialization and tensor streaming end to end, HF tokenizer integration (including SentencePiece), full chat template and
added-token handling, model-specific conversion
classes, the `tools/gguf.el convert-hf` command, or byte-identical end-to-end
model fixtures. The local index path also does not yet load PyTorch `.bin`
weight shards. These are scope gaps, not unsupported-model determinations.

The per-registration state and required proof test are listed in
[`convert-models.md`](convert-models.md). No model registration is marked done
until its conversion path has a reference-generated parity test.

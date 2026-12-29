#!/usr/bin/env python3
"""Generate tiny random HF family configs and pinned-converter GGUFs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import sentencepiece as spm
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (LlamaConfig, MistralConfig, Qwen2Config,
                          Qwen3Config, GemmaConfig, AutoModelForCausalLM)

ROOT = Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
CLASSES = {
    "llama": LlamaConfig, "mistral": MistralConfig, "qwen2": Qwen2Config,
    "qwen3": Qwen3Config, "gemma": GemmaConfig,
}

with tempfile.TemporaryDirectory(prefix="gguf-hf-") as temporary:
    corpus = Path(temporary) / "corpus.txt"
    corpus.write_text("hello world hello model metadata tokenizer\n")
    model = Path(temporary) / "tokenizer.model"
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(model.with_suffix("")),
                                   vocab_size=32, model_type="bpe", hard_vocab_limit=False,
                                   bos_id=1, eos_id=2, unk_id=0, pad_id=-1, minloglevel=2)
    for family, cls in CLASSES.items():
        directory = ROOT / family
        directory.mkdir(exist_ok=True)
        config = cls(vocab_size=34 if family == "gemma" else 32, hidden_size=16, intermediate_size=32,
                     num_hidden_layers=1, num_attention_heads=2,
                     num_key_value_heads=2, max_position_embeddings=64)
        config.architectures = [cls.__name__.removesuffix("Config") + "ForCausalLM"]
        AutoModelForCausalLM.from_config(config).save_pretrained(directory, safe_serialization=True)
        (directory / "tokenizer.model").write_bytes(model.read_bytes())
        tokenizer_config = {"bos_token": "<s>", "eos_token": "</s>"}
        if family == "gemma":
            tokenizer_config["added_tokens_decoder"] = {
                "4": {"content": "▁user_added", "special": False},
                "5": {"content": "<|extra_token|>", "special": True},
                "32": {"content": "▁tail_added", "special": False},
            }
            (directory / "added_tokens.json").write_text(json.dumps({"<extra_user>": 33}))
        (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
        (directory / "special_tokens_map.json").write_text(json.dumps({
            "bos_token": "<s>", "eos_token": "</s>"}))
        expected = ROOT / (family + ".reference.gguf")
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                        str(directory), "--vocab-only", "--model-name", "Test",
                        "--outfile", str(expected)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

llama_derived_rope = ROOT / "llama-derived-rope-dim"
llama_derived_rope.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (llama_derived_rope / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
llama_derived_config = json.loads((ROOT / "llama" / "config.json").read_text())
llama_derived_config.pop("head_dim", None)
(llama_derived_rope / "config.json").write_text(json.dumps(llama_derived_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(llama_derived_rope), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-derived-rope-dim.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen2_pooling = ROOT / "qwen2-pooling"
qwen2_pooling.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (qwen2_pooling / filename).write_bytes((ROOT / "qwen2" / filename).read_bytes())
qwen2_pooling_config = json.loads((ROOT / "qwen2" / "config.json").read_text())
qwen2_pooling_config.update({"classifier_pooling": "cls", "classifier_activation": "gelu"})
(qwen2_pooling / "config.json").write_text(json.dumps(qwen2_pooling_config))
(qwen2_pooling / "modules.json").write_text(json.dumps([
    {"idx": 0, "name": "0", "path": "0_Transformer", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    {"idx": 2, "name": "2", "path": "2_Pooling", "type": "sentence_transformers.models.Pooling"}]))
(qwen2_pooling / "1_Pooling").mkdir(exist_ok=True)
(qwen2_pooling / "1_Pooling" / "config.json").write_text(json.dumps({
    "pooling_mode_mean_tokens": 1, "pooling_mode_cls_token": True,
    "pooling_mode_max_tokens": False, "pooling_mode_lasttoken": False}))
(qwen2_pooling / "2_Pooling").mkdir(exist_ok=True)
(qwen2_pooling / "2_Pooling" / "config.json").write_text(json.dumps({"pooling_mode": "cls"}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen2_pooling), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen2-pooling.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_embedding = ROOT / "qwen3-embedding-config"
qwen3_embedding.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (qwen3_embedding / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
(qwen3_embedding / "embedding_config.json").write_text(json.dumps({"pooling": "last_token"}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_embedding), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-embedding-config.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_embedding_null = ROOT / "qwen3-embedding-null"
qwen3_embedding_null.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (qwen3_embedding_null / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
(qwen3_embedding_null / "embedding_config.json").write_text(json.dumps({"pooling": None}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_embedding_null), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-embedding-null.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_embedding_empty = ROOT / "qwen3-embedding-empty-array"
qwen3_embedding_empty.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (qwen3_embedding_empty / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
(qwen3_embedding_empty / "embedding_config.json").write_text(json.dumps({"pooling": []}))
result = subprocess.run(
    [sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
     str(qwen3_embedding_empty), "--vocab-only", "--model-name", "Test",
     "--outfile", str(ROOT / "qwen3-embedding-empty-array.gguf")],
    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
(ROOT / "qwen3-embedding-empty-array.reference.json").write_text(json.dumps({
    "accepted": result.returncode == 0,
    "error": result.stderr.splitlines()[-1] if result.stderr else ""}))

qwen3_pooling_mode = ROOT / "qwen3-pooling-mode"
qwen3_pooling_mode.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (qwen3_pooling_mode / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
qwen3_pooling_config = json.loads((ROOT / "qwen3" / "config.json").read_text())
qwen3_pooling_config.update({"classifier_pooling": "mean", "classifier_activation": "silu"})
(qwen3_pooling_mode / "config.json").write_text(json.dumps(qwen3_pooling_config))
(qwen3_pooling_mode / "modules.json").write_text(json.dumps([
    {"idx": 0, "name": "pool", "path": "pool", "type": "sentence_transformers.models.Pooling"}]))
(qwen3_pooling_mode / "pool").mkdir(exist_ok=True)
(qwen3_pooling_mode / "pool" / "config.json").write_text(json.dumps({"pooling_mode": "lasttoken"}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_pooling_mode), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-pooling-mode.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_classifier_null = ROOT / "qwen3-classifier-null"
qwen3_classifier_null.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (qwen3_classifier_null / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
qwen3_classifier_config = json.loads((ROOT / "qwen3" / "config.json").read_text())
qwen3_classifier_config.update({"classifier_pooling": None, "classifier_activation": None})
(qwen3_classifier_null / "config.json").write_text(json.dumps(qwen3_classifier_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_classifier_null), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-classifier-null.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen2_pooling_missing = ROOT / "qwen2-pooling-missing-path"
qwen2_pooling_missing.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (qwen2_pooling_missing / filename).write_bytes((ROOT / "qwen2" / filename).read_bytes())
(qwen2_pooling_missing / "modules.json").write_text(json.dumps([
    {"idx": 0, "name": "pool", "type": "sentence_transformers.models.Pooling"}]))
missing_path_reference = subprocess.run(
    [sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
     str(qwen2_pooling_missing), "--vocab-only", "--model-name", "Test",
     "--outfile", str(ROOT / "qwen2-pooling-missing-path.reference.gguf")],
    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
(ROOT / "qwen2-pooling-missing-path.reference.json").write_text(json.dumps({
    "accepted": missing_path_reference.returncode == 0,
    "error": missing_path_reference.stderr.splitlines()[-1]
    if missing_path_reference.stderr else ""}))

qwen2_pooling_null = ROOT / "qwen2-pooling-null-path"
qwen2_pooling_null.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (qwen2_pooling_null / filename).write_bytes((ROOT / "qwen2" / filename).read_bytes())
(qwen2_pooling_null / "modules.json").write_text(json.dumps([
    {"idx": 0, "name": "pool-null", "path": None,
     "type": "sentence_transformers.models.Pooling"},
    {"idx": 1, "name": "pool-later", "path": "later-pool",
     "type": "sentence_transformers.models.Pooling"}]))
(qwen2_pooling_null / "later-pool").mkdir(exist_ok=True)
(qwen2_pooling_null / "later-pool" / "config.json").write_text(json.dumps({"pooling_mode": "cls"}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen2_pooling_null), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen2-pooling-null-path.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for kind, path in (("false", False), ("zero", 0), ("empty-string", ""),
                   ("empty-array", []), ("empty-object", {})):
    case_name = f"qwen2-pooling-path-{kind}"
    case_dir = ROOT / case_name
    case_dir.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        (case_dir / filename).write_bytes((ROOT / "qwen2" / filename).read_bytes())
    (case_dir / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "pool", "path": path,
         "type": "sentence_transformers.models.Pooling"}]))
    result = subprocess.run(
        [sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py", str(case_dir),
        "--vocab-only", "--model-name", "Test",
        "--outfile", str(ROOT / f"{case_name}.gguf")],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
    (ROOT / f"{case_name}.reference.json").write_text(json.dumps({
        "accepted": result.returncode == 0,
        "error": result.stderr.splitlines()[-1] if result.stderr else ""}))

for variant, rope_type, nested in (("llama-yarn", "yarn", False),
                                  ("llama-yarn-nested", "yarn", True),
                                  ("llama-linear", "linear", False),
                                  ("llama-longrope", "longrope", False)):
    yarn = ROOT / variant
    yarn.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        (yarn / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    yarn_config = json.loads((ROOT / "llama" / "config.json").read_text())
    rope_parameters = {"rope_type": rope_type}
    if rope_type == "yarn":
        rope_parameters.update({
            "factor": 2.5, "original_max_position_embeddings": 32,
            "truncate": False, "extrapolation_factor": 0.25,
            "attention_factor": 1.1, "beta_fast": 32.0, "beta_slow": 1.0,
        })
    elif rope_type == "linear":
        rope_parameters["factor"] = 3.0
    if nested:
        yarn_config["rope_parameters"] = {"full_attention": rope_parameters}
    else:
        yarn_config["rope_scaling"] = rope_parameters
    (yarn / "config.json").write_text(json.dumps(yarn_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(yarn), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"{variant}.reference.gguf")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

rope_aliases = ROOT / "llama-rope-aliases"
rope_aliases.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (rope_aliases / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
rope_alias_config = json.loads((ROOT / "llama" / "config.json").read_text())
rope_alias_config.update({"global_rope_theta": 12345.0, "rope_global_theta": 23456.0,
                          "rope_theta_global": 34567.0, "local_rope_theta": 45678.0,
                          "rope_local_theta": 56789.0, "rope_theta_local": 67890.0,
                          "swa_rope_theta": 78901.0, "rope_local_base_freq": 89012.0})
(rope_aliases / "config.json").write_text(json.dumps(rope_alias_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(rope_aliases), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-rope-aliases.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

norms = ROOT / "llama-norms"
norms.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (norms / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
norms_config = json.loads((ROOT / "llama" / "config.json").read_text())
norms_config["layer_norm_eps"] = 0.00005
(norms / "config.json").write_text(json.dumps(norms_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(norms), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-norms.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

special_flags = ROOT / "llama-special-flags"
special_flags.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "special_tokens_map.json"):
    (special_flags / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
flags_config = json.loads((ROOT / "llama" / "config.json").read_text())
(special_flags / "config.json").write_text(json.dumps(flags_config))
tokenizer_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
tokenizer_config.update({"add_bos_token": False, "add_eos_token": True,
                         "clean_up_tokenization_spaces": False, "add_sep_token": True})
(special_flags / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(special_flags), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-special-flags.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

special_flags_nonbool = ROOT / "llama-special-flags-nonbool"
special_flags_nonbool.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
    (special_flags_nonbool / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
nonbool_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
nonbool_config.update({"add_bos_token": [], "add_eos_token": {},
                       "clean_up_tokenization_spaces": [], "add_sep_token": 0})
(special_flags_nonbool / "tokenizer_config.json").write_text(json.dumps(nonbool_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(special_flags_nonbool), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-special-flags-nonbool.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for label, value in (("true", True), ("false", False)):
    prefix_space = ROOT / f"llama-prefix-space-{label}"
    prefix_space.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
        (prefix_space / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    prefix_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
    prefix_config["add_prefix_space"] = value
    (prefix_space / "tokenizer_config.json").write_text(json.dumps(prefix_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(prefix_space), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"llama-prefix-space-{label}.reference.gguf")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for label, value in (("null", None), ("zero", 0), ("empty-array", [])):
    prefix_space = ROOT / f"llama-prefix-space-{label}"
    prefix_space.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
        (prefix_space / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    prefix_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
    prefix_config["add_prefix_space"] = value
    (prefix_space / "tokenizer_config.json").write_text(json.dumps(prefix_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(prefix_space), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"llama-prefix-space-{label}.reference.gguf")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

special_ids = ROOT / "llama-special-ids"
special_ids.mkdir(exist_ok=True)
ids_config = json.loads((ROOT / "llama" / "config.json").read_text())
ids_config["vocab_size"] = 35
ids_config.update({"unk_token_id": 0, "sep_token_id": 32,
                   "pad_token_id": 33, "mask_token_id": 34})
(special_ids / "config.json").write_text(json.dumps(ids_config))
(special_ids / "tokenizer.model").write_bytes((ROOT / "llama" / "tokenizer.model").read_bytes())
ids_tokenizer_config = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
                        "sep_token": "<sep>", "pad_token": "<pad>", "mask_token": "<mask>"}
(special_ids / "tokenizer_config.json").write_text(json.dumps(ids_tokenizer_config))
(special_ids / "special_tokens_map.json").write_text(json.dumps(ids_tokenizer_config))
(special_ids / "added_tokens.json").write_text(json.dumps({"<sep>": 32, "<pad>": 33, "<mask>": 34}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(special_ids), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-special-ids.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

added_collision = ROOT / "llama-added-token-collision"
added_collision.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
    (added_collision / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
(added_collision / "added_tokens.json").write_text(
    json.dumps({f"<added-{index:02d}>": 4 for index in range(30)}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(added_collision), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-added-token-collision.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for label, special in (("true", True), ("false", False), ("null", None),
                       ("zero", 0), ("one", 1), ("empty-string", ""),
                       ("empty-array", []), ("empty-object", {}),
                       ("array", [False]), ("object", {"x": 0})):
    added_special = ROOT / f"llama-added-special-{label}"
    added_special.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json",
                     "special_tokens_map.json", "config.json"):
        (added_special / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    added_config = json.loads((added_special / "tokenizer_config.json").read_text())
    added_config["added_tokens_decoder"] = {
        "4": {"content": "▁custom", "special": special, "normalized": True}}
    (added_special / "tokenizer_config.json").write_text(json.dumps(added_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(added_special), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"llama-added-special-{label}.reference.gguf")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for label, content, normalized in (("spaces", "  padded", False),
                                   ("spaces-normalized", "  padded", True),
                                   ("underscores", "▁two▁spaces", False),
                                   ("fullwidth", "ＡＢＣ", False)):
    added_token = ROOT / f"llama-added-normalized-{label}"
    added_token.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json",
                     "special_tokens_map.json", "config.json"):
        (added_token / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    added_config = json.loads((added_token / "tokenizer_config.json").read_text())
    added_config["added_tokens_decoder"] = {
        "4": {"content": content, "special": False, "normalized": normalized}}
    (added_token / "tokenizer_config.json").write_text(json.dumps(added_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(added_token), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"llama-added-normalized-{label}.reference.gguf")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

chat = ROOT / "llama-template-list"
chat.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
    (chat / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
chat_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
chat_config["chat_template"] = [
    {"name": "default", "template": "Default {{ messages }}"},
    {"name": "tool-use", "template": "Tool {{ messages }}"},
]
(chat / "tokenizer_config.json").write_text(json.dumps(chat_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(chat), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-template-list.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

plain_template = ROOT / "llama-template-string"
plain_template.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
    (plain_template / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
plain_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
plain_config["chat_template"] = "Plain {{ messages }}"
(plain_template / "tokenizer_config.json").write_text(json.dumps(plain_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(plain_template), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-template-string.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for family, source_name, template_value in (
        ("llama-jinja", "chat_template.jinja", "Jinja {{ messages }}"),
        ("llama-json-template", "chat_template.json", None)):
    case = ROOT / family
    case.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "special_tokens_map.json", "config.json"):
        (case / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    case_config = json.loads((ROOT / "llama" / "tokenizer_config.json").read_text())
    (case / "tokenizer_config.json").write_text(json.dumps(case_config))
    if template_value is not None:
        (case / source_name).write_text(template_value)
        extra = case / "additional_chat_templates"
        extra.mkdir(exist_ok=True)
        (extra / "tools.jinja").write_text("Tools {{ messages }}")
    else:
        (case / source_name).write_text(json.dumps({"chat_template": [
            {"name": "default", "template": "JSON {{ messages }}"},
            {"name": "analysis", "template": "Think {{ messages }}"}]}))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(case), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / (family + ".reference.gguf"))], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma2 = ROOT / "gemma2"
gemma2.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma2 / filename).write_bytes((ROOT / "gemma" / filename).read_bytes())
gemma2_config = json.loads((ROOT / "gemma" / "config.json").read_text())
gemma2_config.update({"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"],
                      "head_dim": 8, "sliding_window": 16,
                      "attn_logit_softcapping": 50.0,
                      "final_logit_softcapping": 30.0})
(gemma2 / "config.json").write_text(json.dumps(gemma2_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma2), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma2.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3 = ROOT / "gemma3"
gemma3.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3 / filename).write_bytes((ROOT / "gemma" / filename).read_bytes())
gemma3_text = json.loads((ROOT / "gemma" / "config.json").read_text())
gemma3_text.update({"model_type": "gemma3", "architectures": ["Gemma3ForCausalLM"], "head_dim": 8,
                    "rope_parameters": {"rope_theta": 1000000.0,
                                        "sliding_attention": {"rope_theta": 10000.0}},
                    "sliding_window": 16, "sliding_window_pattern": 6,
                    "final_logit_softcapping": 30.0})
gemma3_config = {"model_type": "gemma3", "architectures": ["Gemma3ForCausalLM"],
                 "text_config": gemma3_text}
(gemma3 / "config.json").write_text(json.dumps(gemma3_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3n = ROOT / "gemma3n"
gemma3n.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3n / filename).write_bytes((gemma3 / filename).read_bytes())
gemma3n_text = json.loads(json.dumps(gemma3_text))
gemma3n_text.update({
    "model_type": "gemma3n", "architectures": ["Gemma3nForCausalLM"],
    "num_hidden_layers": 2, "altup_active_idx": 0, "altup_num_inputs": 4,
    "hidden_size_per_layer_input": 8, "num_kv_shared_layers": 0,
    "activation_sparsity_pattern": [0.5, 0.25],
    "layer_types": ["full_attention", "sliding_attention"],
})
(gemma3n / "config.json").write_text(json.dumps({
    "model_type": "gemma3n", "architectures": ["Gemma3nForCausalLM"],
    "text_config": gemma3n_text}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3n), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3n.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for case_name, intermediate_size, shared_layers in (
        ("gemma3n-unknown-wide-scalar", 24, 1),
        ("gemma3n-unknown-wide-vector", [16, 32], 1)):
    case = ROOT / case_name
    case.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        (case / filename).write_bytes((gemma3n / filename).read_bytes())
    case_text = json.loads(json.dumps(gemma3n_text))
    case_text.update({
        "intermediate_size": intermediate_size,
        "num_kv_shared_layers": shared_layers,
        # The reference AutoConfig drops this unrecognized config key.
        "use_double_wide_mlp": True,
        "activation_sparsity_pattern": [0.25, 0.75],
    })
    (case / "config.json").write_text(json.dumps({
        "model_type": "gemma3n", "architectures": ["Gemma3nForCausalLM"],
        "text_config": case_text}))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(case), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / (case_name + ".reference.gguf"))], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3n_defaults = ROOT / "gemma3n-config-defaults"
gemma3n_defaults.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3n_defaults / filename).write_bytes((gemma3n / filename).read_bytes())
gemma3n_defaults_text = json.loads(json.dumps(gemma3n_text))
for key in ("num_hidden_layers", "altup_active_idx", "altup_num_inputs",
            "hidden_size_per_layer_input", "num_kv_shared_layers", "layer_types"):
    gemma3n_defaults_text.pop(key)
gemma3n_defaults_text["activation_sparsity_pattern"] = [0.5] * 35
(gemma3n_defaults / "config.json").write_text(json.dumps({
    "model_type": "gemma3n", "architectures": ["Gemma3nForCausalLM"],
    "text_config": gemma3n_defaults_text}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3n_defaults), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3n-config-defaults.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3n_fallback = ROOT / "gemma3n-invalid-pattern-fallback"
gemma3n_fallback.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3n_fallback / filename).write_bytes((gemma3n / filename).read_bytes())
gemma3n_fallback_text = json.loads(json.dumps(gemma3n_text))
gemma3n_fallback_text.update({
    "intermediate_size": 24,
    "activation_sparsity_pattern": [0.5],
})
(gemma3n_fallback / "config.json").write_text(json.dumps({
    "model_type": "gemma3n", "architectures": ["Gemma3nForCausalLM"],
    "text_config": gemma3n_fallback_text}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3n_fallback), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3n-invalid-pattern-fallback.reference.gguf")],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3_defaults = ROOT / "gemma3-defaults"
gemma3_defaults.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3_defaults / filename).write_bytes((ROOT / "gemma" / filename).read_bytes())
gemma3_default_text = json.loads(json.dumps(gemma3_text))
for field in ("max_position_embeddings", "num_attention_heads", "head_dim",
              "num_key_value_heads", "rms_norm_eps", "rope_parameters", "rope_theta"):
    gemma3_default_text.pop(field, None)
(gemma3_defaults / "config.json").write_text(json.dumps({
    "model_type": "gemma3", "architectures": ["Gemma3ForCausalLM"],
    "text_config": gemma3_default_text}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3_defaults), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3-defaults.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gemma3_rope_default = ROOT / "gemma3-rope-default"
gemma3_rope_default.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (gemma3_rope_default / filename).write_bytes((ROOT / "gemma" / filename).read_bytes())
gemma3_rope_text = json.loads(json.dumps(gemma3_text))
gemma3_rope_text["rope_parameters"] = {
    "full_attention": {}, "sliding_attention": {"rope_theta": 12345.0}}
(gemma3_rope_default / "config.json").write_text(json.dumps({
    "model_type": "gemma3", "architectures": ["Gemma3ForCausalLM"],
    "text_config": gemma3_rope_text}))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(gemma3_rope_default), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "gemma3-rope-default.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

llama_experts = ROOT / "llama-experts"
llama_experts.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (llama_experts / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
llama_experts_config = json.loads((ROOT / "llama" / "config.json").read_text())
llama_experts_config.update({"num_experts": 4, "num_experts_per_tok": 2,
                              "moe_intermediate_size": 48,
                              "shared_expert_intermediate_size": 16,
                              "n_group": 2, "topk_group": 1,
                              "score_function": "sigmoid"})
(llama_experts / "config.json").write_text(json.dumps(llama_experts_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(llama_experts), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-experts.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for family, field, score_func in (("llama-experts-softmax", "router_score_func", "softmax"),
                                 ("llama-experts-sqrtsoftplus", "score_func", "sqrtsoftplus")):
    case = ROOT / family
    case.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        (case / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    case_config = json.loads((ROOT / "llama" / "config.json").read_text())
    case_config.update({"num_experts": 4, "num_experts_per_tok": 2, field: score_func})
    (case / "config.json").write_text(json.dumps(case_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(case), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / (family + ".reference.gguf"))], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

llama_no_rope = ROOT / "llama-no-rope"
llama_no_rope.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (llama_no_rope / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
llama_no_rope_config = json.loads((ROOT / "llama" / "config.json").read_text())
llama_no_rope_config["no_rope_layers"] = [0]
(llama_no_rope / "config.json").write_text(json.dumps(llama_no_rope_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(llama_no_rope), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-no-rope.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for family, no_rope in (("llama-no-rope-index", [1]),
                       ("llama-no-rope-index-float", [1.0]),
                       ("llama-no-rope-mask", [0, 1, 0])):
    case = ROOT / family
    case.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        (case / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
    case_config = json.loads((ROOT / "llama" / "config.json").read_text())
    case_config.update({"num_hidden_layers": 3, "no_rope_layers": no_rope})
    (case / "config.json").write_text(json.dumps(case_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(case), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / (family + ".reference.gguf"))], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

no_rope_mixed = ROOT / "llama-no-rope-mixed"
no_rope_mixed.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (no_rope_mixed / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
no_rope_mixed_config = json.loads((ROOT / "llama" / "config.json").read_text())
no_rope_mixed_config.update({"num_hidden_layers": 4, "no_rope_layers": [0, "active", [], {}]})
(no_rope_mixed / "config.json").write_text(json.dumps(no_rope_mixed_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(no_rope_mixed), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-no-rope-mixed.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

llama_bidirectional = ROOT / "llama-bidirectional"
llama_bidirectional.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (llama_bidirectional / filename).write_bytes((ROOT / "llama" / filename).read_bytes())
llama_bidirectional_config = json.loads((ROOT / "llama" / "config.json").read_text())
llama_bidirectional_config["is_causal"] = False
(llama_bidirectional / "config.json").write_text(json.dumps(llama_bidirectional_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(llama_bidirectional), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "llama-bidirectional.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_mrope = ROOT / "qwen3-mrope"
qwen3_mrope.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (qwen3_mrope / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
qwen3_mrope_config = json.loads((ROOT / "qwen3" / "config.json").read_text())
qwen3_mrope_config["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000.0,
                                         "mrope_section": [2, 3]}
(qwen3_mrope / "config.json").write_text(json.dumps(qwen3_mrope_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_mrope), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-mrope.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

qwen3_mrope_empty = ROOT / "qwen3-mrope-empty"
qwen3_mrope_empty.mkdir(exist_ok=True)
for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    (qwen3_mrope_empty / filename).write_bytes((ROOT / "qwen3" / filename).read_bytes())
qwen3_mrope_empty_config = json.loads((ROOT / "qwen3" / "config.json").read_text())
qwen3_mrope_empty_config["rope_parameters"] = {"mrope_section": []}
(qwen3_mrope_empty / "config.json").write_text(json.dumps(qwen3_mrope_empty_config))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                str(qwen3_mrope_empty), "--vocab-only", "--model-name", "Test",
                "--outfile", str(ROOT / "qwen3-mrope-empty.reference.gguf")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for variant, pattern in (("gemma3-window-missing-pattern", None),
                         ("gemma3-window-pattern-one", 1)):
    case = ROOT / variant
    case.mkdir(exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        (case / filename).write_bytes((ROOT / "gemma3" / filename).read_bytes())
    case_config = json.loads((ROOT / "gemma3" / "config.json").read_text())
    case_config["sliding_window"] = 1024
    if pattern is None:
        case_config.pop("sliding_window_pattern", None)
    else:
        case_config["sliding_window_pattern"] = pattern
    (case / "config.json").write_text(json.dumps(case_config))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py",
                    str(case), "--vocab-only", "--model-name", "Test",
                    "--outfile", str(ROOT / f"{variant}.reference.gguf")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

bpe = ROOT / "qwen2-bpe-unknown"
bpe.mkdir(exist_ok=True)
(bpe / "config.json").write_text((ROOT / "qwen2" / "config.json").read_text())
tokenizer = Tokenizer(models.BPE(
    vocab={"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4, " ": 5, "x": 6},
    merges=[], unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.save(str(bpe / "tokenizer.json"))
(bpe / "tokenizer_config.json").write_text(json.dumps({
    "tokenizer_class": "Qwen2TokenizerFast", "bos_token": "<s>",
    "eos_token": "</s>", "unk_token": "<unk>",
}))
bpe_reference = ROOT / "qwen2-bpe-unknown.reference.json"
result = subprocess.run(
    [sys.executable, "/tmp/llama-ref/src/convert_hf_to_gguf.py", str(bpe),
     "--vocab-only", "--outfile", str(ROOT / "qwen2-bpe-unknown.gguf")],
    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
bpe_reference.write_text(json.dumps({
    "accepted": result.returncode == 0,
    "error": result.stderr.splitlines()[-1] if result.stderr else "",
}))
print("generated sixty-two reference metadata cases and eight reference verdicts")

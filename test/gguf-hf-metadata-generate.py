#!/usr/bin/env python3
"""Generate tiny random HF family configs and pinned-converter GGUFs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import sentencepiece as spm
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
print("generated five reference cases")

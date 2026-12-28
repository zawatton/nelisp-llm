#!/usr/bin/env python3
"""Write a deterministic, tiny GGUF model for llama-server protocol tests."""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf-python-path", required=True)
    parser.add_argument("--output", default="test/fixtures/server-tiny.gguf")
    args = parser.parse_args()
    sys.path.insert(0, args.gguf_python_path)
    from gguf import GGUFWriter, TokenType

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    n_embd, n_vocab, n_ff = 16, 8, 32
    tokens = list("abcdefgh")
    writer = GGUFWriter(str(output), "llama")
    writer.add_name("tiny-server-test")
    writer.add_context_length(128)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(1)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    writer.add_rope_dimension_count(4)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1.0e-5)
    writer.add_vocab_size(n_vocab)
    writer.add_tokenizer_model("test")
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * n_vocab)
    writer.add_token_types([TokenType.NORMAL] * n_vocab)
    writer.add_tensor("token_embd.weight", np.zeros((n_vocab, n_embd), dtype=np.float32))
    writer.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
    writer.add_tensor("output.weight", np.zeros((n_vocab, n_embd), dtype=np.float32))
    tensors = (("attn_norm", (n_embd,)), ("attn_q", (n_embd, n_embd)),
               ("attn_k", (n_embd, n_embd)), ("attn_v", (n_embd, n_embd)),
               ("attn_output", (n_embd, n_embd)), ("ffn_norm", (n_embd,)),
               ("ffn_gate", (n_ff, n_embd)), ("ffn_up", (n_ff, n_embd)),
               ("ffn_down", (n_embd, n_ff)))
    for name, shape in tensors:
        values = np.ones(shape, dtype=np.float32) if "norm" in name else np.zeros(shape, dtype=np.float32)
        writer.add_tensor(f"blk.0.{name}.weight", values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()

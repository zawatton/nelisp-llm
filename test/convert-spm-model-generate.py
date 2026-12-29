#!/usr/bin/env python3
"""Create SentencePiece ModelProto cases from b13726's SPM GGUF data."""
import ast
import copy
import json
from enum import IntEnum
import random
import struct
import sys
from pathlib import Path

from gguf import GGUFReader, GGUFWriter, SpecialVocab

SOURCE = Path("/tmp/llama-ref/src/models/ggml-vocab-llama-spm.gguf")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
reader = GGUFReader(str(SOURCE))
pieces = reader.get_field("tokenizer.ggml.tokens").contents()
scores = reader.get_field("tokenizer.ggml.scores").contents()
types = reader.get_field("tokenizer.ggml.token_type").contents()
BASE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(BASE.read_text(encoding="utf-8"))
text_model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
enum = next(n for n in tree.body if isinstance(n, ast.ClassDef)
            and n.name == "SentencePieceTokenTypes")
create_method = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
                     and n.name == "_create_vocab_sentencepiece")
special_method = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
                      and n.name == "does_token_look_special")
create_method = copy.deepcopy(create_method)
create_method.body = [stmt for stmt in create_method.body
                      if not (isinstance(stmt, ast.ImportFrom)
                              and stmt.module == "sentencepiece")]

class SentencePieceProcessor:
    data = None
    def LoadFromFile(self, path):
        return True
    def vocab_size(self):
        return len(self.data[0])
    def IdToPiece(self, ident):
        return self.data[0][ident]
    def GetScore(self, ident):
        return self.data[1][ident]
    def IsUnknown(self, ident):
        return self.data[2][ident] == 2
    def IsControl(self, ident):
        return self.data[2][ident] == 3
    def IsUnused(self, ident):
        return self.data[2][ident] == 5
    def IsByte(self, ident):
        return self.data[2][ident] == 6

module = ast.fix_missing_locations(ast.Module(body=[
    enum,
    ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[],
                 body=[special_method, create_method], decorator_list=[]),
], type_ignores=[]))
ref_globals = {
    "json": json, "Path": Path, "IntEnum": IntEnum,
    "SentencePieceProcessor": SentencePieceProcessor,
    "logger": type("Logger", (), {key: staticmethod(lambda *args: None)
                                  for key in ("debug", "info", "warning")})(),
}
exec(compile(module, str(BASE), "exec"), ref_globals)
ReferenceTextModel = ref_globals["ReferenceTextModel"]

def source_create(directory, hparams, model_data):
    SentencePieceProcessor.data = model_data
    model = ReferenceTextModel()
    model.dir_model = directory
    model.hparams = hparams
    def find_hparam(keys, optional=False):
        for key in keys:
            if key in hparams:
                return hparams[key]
        if optional:
            return None
        raise KeyError(keys)
    model.find_hparam = find_hparam
    tokens_out, scores_out, types_out = model._create_vocab_sentencepiece()
    return ([token.decode("utf-8") for token in tokens_out],
            [float(score) for score in scores_out],
            [int(kind) for kind in types_out])

def varint(value):
    result = bytearray()
    while value > 0x7f:
        result.append((value & 0x7f) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)

def field_bytes(number, value):
    return varint((number << 3) | 2) + varint(len(value)) + value

def model_proto(ids):
    data = bytearray()
    for ident in ids:
        text = str(pieces[ident]).encode("utf-8")
        piece = bytearray(field_bytes(1, text))
        piece += varint((2 << 3) | 5) + struct.pack("<f", float(scores[ident]))
        kind = int(types[ident])
        if kind != 1:
            piece += varint(3 << 3) + varint(kind)
        data += field_bytes(1, bytes(piece))
    return bytes(data)

reference_cases = []
for seed in range(32):
    rng = random.Random(seed)
    shape = seed % 8
    if shape == 0:
        ids = list(range(128))
    elif shape == 1:
        ids = sorted(rng.sample(range(len(pieces)), 96))
    elif shape == 2:
        ids = sorted({0, 1, 3, 259, *rng.sample(range(300, len(pieces)), 80)})
    elif shape == 3:
        ids = list(range(64)) + sorted(rng.sample(range(1000, len(pieces)), 64))
    elif shape == 4:
        ids = sorted(rng.sample(range(len(pieces)), 192))
    elif shape == 5:
        ids = list(range(256))
    elif shape == 6:
        ids = sorted(rng.sample(range(len(pieces)), 32))
    else:
        ids = list(range(16)) + sorted(rng.sample(range(5000, len(pieces)), 112))
    ids = sorted(set(ids))
    directory = OUT / f"seed-{seed}"
    directory.mkdir(exist_ok=True)
    path = directory / "tokenizer.model"
    path.write_bytes(model_proto(ids))
    token_list = [str(pieces[i]) for i in ids]
    score_list = [float(scores[i]) for i in ids]
    type_list = [int(types[i]) for i in ids]
    added_json = {
        f"user▁added-{seed}": 0,
        f"too-large-{seed}": len(ids) + 20,
        f"negative-{seed}": -1,
    }
    config_decoder = {
        "0": {"content": f"<|role-{seed}|>", "special": seed % 2 == 0},
        str(max(0, len(ids) - 1)): {"content": f"user▁space-{seed}", "special": False},
        str(len(ids) + 4): {"content": f"ignored-{seed}", "special": True},
        "-1": {"content": f"tail▁override-{seed}", "special": False},
    }
    (directory / "added_tokens.json").write_text(json.dumps(added_json), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": config_decoder}, ensure_ascii=False),
        encoding="utf-8")
    model_data = (token_list, score_list, type_list)
    hparam_sizes = [len(ids), max(1, len(ids) - 3), len(ids) + 5, 0]
    for requested_size in hparam_sizes:
        tokens_out, scores_out, types_out = source_create(
            directory, {"vocab_size": requested_size}, model_data)
        reference_cases.append({
            "model": str(directory), "vocab_size": requested_size,
            "tokens": tokens_out, "scores": scores_out, "types": types_out,
        })
Path(sys.argv[1] + ".json").write_text(json.dumps(reference_cases, ensure_ascii=False),
                                         encoding="utf-8")
print(f"generated {len(reference_cases)} SentencePiece ModelProto and sidecar cases from b13726 source")

writer_dir = OUT / "writer-case"
writer_dir.mkdir(exist_ok=True)
writer_ids = list(range(64))
writer_model = writer_dir / "tokenizer.model"
writer_model.write_bytes(model_proto(writer_ids))
writer_data = (
    [str(pieces[i]) for i in writer_ids],
    [float(scores[i]) for i in writer_ids],
    [int(types[i]) for i in writer_ids],
)
writer_tokens, writer_scores, writer_types = source_create(
    writer_dir, {"vocab_size": len(writer_ids)}, writer_data)
expected_gguf = OUT / "sentencepiece-reference.gguf"
writer = GGUFWriter(expected_gguf, "llama")
writer.add_tokenizer_model("llama")
writer.add_tokenizer_pre("default")
writer.add_token_list([token.encode("utf-8") for token in writer_tokens])
writer.add_token_scores(writer_scores)
writer.add_token_types(writer_types)
SpecialVocab(writer_dir, n_vocab=len(writer_tokens)).add_to_gguf(writer)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
Path(sys.argv[1] + ".writer.json").write_text(
    json.dumps({"model_dir": str(writer_dir), "reference": str(expected_gguf),
                "vocab_size": len(writer_tokens)}), encoding="utf-8")
print(f"generated b13726 SentencePiece GGUF writer comparison: {expected_gguf}")

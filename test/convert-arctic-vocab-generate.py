#!/usr/bin/env python3
"""Execute the exact b13726 Arctic added_tokens_decoder loop."""
import ast
import json
import random
import sys
from enum import IntEnum
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/arctic.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ArcticModel")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "set_vocab")
loop = next(n for n in ast.walk(method) if isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and len(n.target.elts) == 2
            and all(isinstance(x, ast.Name) for x in n.target.elts)
            and [x.id for x in n.target.elts] == ["token_id", "token_json"])
loop = ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[]))
code = compile(loop, str(SOURCE), "exec")

class SentencePieceTokenTypes(IntEnum):
    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6

class Logger:
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None

hand = [
    (4, {"unk_token": "<unk>"}, {"0": {"content": "<unk>", "special": True},
     "1": {"content": "<|end|>", "special": True}, "2": {"content": "word"}}),
    (3, {"unk_token": "<unk>"}, {"-1": {"content": "<|neg|>", "special": True}}),
    (4, {"unk_token": "?"}, {"4": {"content": "ignored", "special": True}}),
    (4, {"unk_token": "<unk>"}, {"2": {"content": "ordinary", "special": False}}),
    (2, {"unk_token": "<unk>"}, {"-2": {"content": "first", "special": []},
     "1": {"content": "last", "special": 1}}),
    (4, {}, {"1": {"content": "special", "special": True}}),
    (4, {"unk_token": "<unk>"}, {"1": {"special": True}}),
]
cases = [(f"hand-{i}", size, cfg, decoder) for i, (size, cfg, decoder) in enumerate(hand)]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(18):
        size = rng.choice([1, 2, 4, 8, 32])
        cfg = {"unk_token": rng.choice(["<unk>", "?", "x", ""])}
        decoder = {}
        indexes = rng.sample(range(-size, size * 2 + 1), rng.randrange(0, min(size + 2, 8)))
        for index in indexes:
            decoder[str(index)] = {
                "content": rng.choice(["<unk>", "<|special|>", "text", "▁piece", "x"]),
                **({"special": rng.choice([True, False, 0, 1, "", "yes", None, [], [1]])}
                   if rng.random() < 0.8 else {}),
            }
        cases.append((f"seed-{seed}-{trial}", size, cfg, decoder))

results = []
for name, vocab_size, config, decoder in cases:
    tokens = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
    scores = [-10000.0] * vocab_size
    types = [SentencePieceTokenTypes.UNUSED] * vocab_size
    before = (tokens[:], scores[:], types[:])
    local = {
        "tokenizer_config_json": config,
        "added_tokens_decoder": decoder,
        "vocab_size": vocab_size,
        "tokens": tokens,
        "scores": scores,
        "toktypes": types,
        "SentencePieceTokenTypes": SentencePieceTokenTypes,
        "logger": Logger(),
    }
    try:
        exec(code, {}, local)
    except KeyError as error:
        results.append({"name": name, "vocab_size": vocab_size, "config": config,
                        "decoder": decoder, "error": "KeyError: " + str(error)})
        continue
    updates = []
    for index in range(vocab_size):
        if (tokens[index] != before[0][index] or scores[index] != before[1][index]
                or types[index] != before[2][index]):
            updates.append({"id": index, "content": tokens[index].decode("utf-8"),
                            "type": int(types[index]), "score": scores[index]})
    results.append({"name": name, "vocab_size": vocab_size, "config": config,
                    "decoder": decoder, "updates": updates})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Arctic added-token overlay cases from b13726 source")

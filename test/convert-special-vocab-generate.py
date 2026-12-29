#!/usr/bin/env python3
"""Extract and run b13726 SpecialVocab._set_special_token."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/gguf-py/gguf/vocab.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
special_vocab = next(node for node in tree.body
                     if isinstance(node, ast.ClassDef) and node.name == "SpecialVocab")
method = next(node for node in special_vocab.body
              if isinstance(node, ast.FunctionDef) and node.name == "_set_special_token")
method.decorator_list = []
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
if method.args.vararg:
    method.args.vararg.annotation = None
if method.args.kwarg:
    method.args.kwarg.annotation = None

class Logger:
    def warning(self, *_args, **_kwargs):
        pass

namespace = {"logger": Logger()}
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(n_vocab, calls):
    probe = Probe()
    probe.n_vocab = n_vocab
    probe.special_token_ids = {}
    for token_type, token_id in calls:
        probe._set_special_token(token_type, token_id)
    return probe.special_token_ids

hand_ids = [None, False, True, -3, -1, 0, 1, 2, 7, 8, 100, 101,
            1.0, 1.5, "0", "1", [], {}, [1], {"id": 2}]
hand = []
for limit in (None, 0, 1, 2, 8, 100):
    for index, token_id in enumerate(hand_ids):
        hand.append((limit, [("bos", token_id)]))
hand += [
    (4, [("bos", 1), ("bos", 3), ("eos", 3)]),
    (4, [("unknown", 3), ("pad", 4), ("cls", 2)]),
    (None, [("bos", 0), ("bos", -1)]),
    (3, [("bos", 5), ("bos", 1), ("bos", 2)]),
]
cases = [("hand", n_vocab, calls) for n_vocab, calls in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        limit = rng.choice([None, 0, 1, 4, 16, 128])
        calls = []
        for _ in range(rng.randrange(1, 9)):
            token_type = rng.choice(["bos", "eos", "unk", "sep", "pad", "cls", "mask", "other"])
            token_id = rng.choice([None, False, True, rng.randrange(-3, 140),
                                   rng.random(), "12", [], {}, [2]])
            calls.append((token_type, token_id))
        cases.append((f"seed-{seed}", limit, calls))

out = []
for source, n_vocab, calls in cases:
    try:
        expected = {"ok": True, "ids": run(n_vocab, calls)}
    except Exception as error:
        # A failure stops subsequent calls, matching the constructor's behavior.
        probe = Probe()
        probe.n_vocab = n_vocab
        probe.special_token_ids = {}
        try:
            for token_type, token_id in calls:
                probe._set_special_token(token_type, token_id)
        except Exception:
            pass
        expected = {"ok": False, "error": str(error), "ids": probe.special_token_ids}
    out.append({"source": source, "n_vocab": n_vocab, "calls": calls, "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} SpecialVocab token-id cases from b13726")

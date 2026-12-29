#!/usr/bin/env python3
"""Generate tokenizer normalizer/pre-tokenizer cases from b13726 methods."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/gguf-py/gguf/vocab.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpecialVocab")
methods = [next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
           for name in ("_parse_normalizer", "_parse_pre_tokenizer")]
for method in methods:
    method.decorator_list = []
    method.returns = None
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None

probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=methods, decorator_list=[])
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def expected(normalizer, pretokenizer):
    obj = Probe()
    obj.normalizer_nfc = obj.normalizer_lowercase = obj.normalizer_strip_accents = None
    obj.metaspace_prepend_scheme = None
    if normalizer is not None:
        obj._parse_normalizer(normalizer)
    if pretokenizer is not None:
        obj._parse_pre_tokenizer(pretokenizer)
    return {"nfc": obj.normalizer_nfc, "lowercase": obj.normalizer_lowercase,
            "strip_accents": obj.normalizer_strip_accents,
            "scheme": obj.metaspace_prepend_scheme}

hand = [
    (None, None), ({"type": "Lowercase"}, None), ({"type": "NFC"}, None),
    ({"type": "StripAccents"}, None),
    ({"type": "BertNormalizer"}, None),
    ({"type": "BertNormalizer", "lowercase": False, "strip_accents": True}, None),
    ({"type": "BertNormalizer", "lowercase": None, "strip_accents": False}, None),
    ({"type": "Sequence", "normalizers": []}, None),
    ({"type": "Sequence", "normalizers": [{"type": "Lowercase"}, {"type": "NFC"}]}, None),
    ({"type": "Sequence", "normalizers": [{"type": "BertNormalizer", "lowercase": False},
                                             {"type": "StripAccents"}]}, None),
    ({"type": "unknown"}, None),
    (None, {"type": "Metaspace"}), (None, {"type": "Metaspace", "prepend_scheme": "always"}),
    (None, {"type": "Metaspace", "prepend_scheme": None}),
    (None, {"type": "Sequence", "pretokenizers": []}),
    (None, {"type": "Sequence", "pretokenizers": [{"type": "Metaspace", "prepend_scheme": "never"}]}),
    (None, {"type": "Sequence", "pretokenizers": [{"type": "Metaspace", "prepend_scheme": "first"},
                                                      {"type": "Metaspace", "prepend_scheme": "never"}]}),
    (None, {"type": "unknown"}),
    ({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "BertNormalizer", "lowercase": False}]},
     {"type": "Sequence", "pretokenizers": [{"type": "Metaspace", "prepend_scheme": "always"}]}),
]
cases = [("hand", n, p) for n, p in hand]
types = ["Lowercase", "NFC", "StripAccents", "BertNormalizer", "Sequence", "unknown", None]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        norms = [{"type": rng.choice(types), "lowercase": rng.choice([True, False, None]),
                  "strip_accents": rng.choice([True, False, None])}
                 for _ in range(rng.randrange(0, 5))]
        pres = [{"type": rng.choice(["Metaspace", "Sequence", "unknown", None]),
                 "prepend_scheme": rng.choice(["always", "never", "first", None])}
                for _ in range(rng.randrange(0, 5))]
        normalizer = rng.choice([None, {"type": rng.choice(types)},
                                 {"type": "Sequence", "normalizers": norms}])
        pretokenizer = rng.choice([None, {"type": "Metaspace", "prepend_scheme": rng.choice(["always", "never", None])},
                                   {"type": "Sequence", "pretokenizers": pres}])
        cases.append((f"seed-{seed}", normalizer, pretokenizer))

output = [{"source": source, "normalizer": norm, "pretokenizer": pre,
           "expected": expected(norm, pre)} for source, norm, pre in cases]
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")

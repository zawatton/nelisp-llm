#!/usr/bin/env python3
"""Execute b13726 EmbeddingGemma._get_dense_prefix on generated paths.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
embedding = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == 'EmbeddingGemma')
method = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
              and n.name == '_get_dense_prefix')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='EmbeddingGemma', bases=[], keywords=[],
                    body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

cases = []
paths = ['2_Dense', '3_Dense', '', 'dense', '2_dense', '2_Dense_extra',
         'embedding/2_Dense', None, 2, False, [], ['2_Dense']]
for path in paths:
    cases.append({'path': path, 'expected': scope['EmbeddingGemma']._get_dense_prefix(path)})
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        path = rng.choice(paths + [f'{rng.randrange(5)}_Dense',
                                   f'layer-{seed}-{index}',
                                   rng.choice(['2_Dense', '2_dense', 'dense_2'])])
        cases.append({'path': path,
                      'expected': scope['EmbeddingGemma']._get_dense_prefix(path)})

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} EmbeddingGemma dense-prefix cases from b13726 source')

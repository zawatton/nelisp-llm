#!/usr/bin/env python3
"""Execute b13726 JaisModel.__init__ on hand and randomized hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jais.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jais = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JaisModel')
method = next(n for n in jais.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
parent = ast.ClassDef(name='TextModel', bases=[], keywords=[],
                      body=[ast.parse('def __init__(self, *args, **kwargs): pass').body[0]],
                      decorator_list=[])
child = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, child], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(hparams):
    model = object.__new__(scope['JaisModel'])
    model.hparams = hparams
    try:
        model.__init__(hparams)
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'embeddings_scale': model.embeddings_scale,
            'width_scale': model.width_scale,
            'max_alibi_bias': model.max_alibi_bias}

cases = []
def add(label, hparams):
    cases.append({'label': label, 'hparams': hparams, 'expected': execute(hparams)})

base = {'activation_function': 'swiglu', 'position_embedding_type': 'alibi'}
add('embeddings-scale', dict(base, embeddings_scale=1.25, width_scale=2.5))
add('mup-embedding-and-width', dict(base, mup_embeddings_scale=3.0,
                                   mup_output_alpha=2.0, mup_width_scale=4.0))
add('mup-embedding-precedes-regular', dict(base, mup_embeddings_scale=0,
                                            embeddings_scale=5, width_scale=6))
add('mup-alpha-product', dict(base, embeddings_scale=5, mup_output_alpha=0.5,
                              mup_width_scale=8, width_scale=6))
add('missing-embedding-scale', dict(base, width_scale=2))
add('missing-width-scale', dict(base, embeddings_scale=1))
add('missing-mup-width-scale', dict(base, mup_embeddings_scale=1,
                                    mup_output_alpha=2))
add('bad-activation', dict(base, activation_function='gelu', embeddings_scale=1,
                            width_scale=2))
add('bad-position-type', dict(base, position_embedding_type='rope',
                              embeddings_scale=1, width_scale=2))
add('missing-activation', {'position_embedding_type': 'alibi',
                           'embeddings_scale': 1, 'width_scale': 2})
add('missing-position-type', {'activation_function': 'swiglu',
                              'embeddings_scale': 1, 'width_scale': 2})

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        hp = dict(base)
        branch = rng.randrange(4)
        if branch == 0:
            hp['embeddings_scale'] = rng.choice([0, 1, -1, 0.5, 2.0])
            hp['width_scale'] = rng.choice([0, 1, -2, 0.25, 3.0])
        elif branch == 1:
            hp['mup_embeddings_scale'] = rng.choice([0, 1, -1, 0.5, 2.0])
            hp['embeddings_scale'] = 9
            hp['width_scale'] = rng.choice([0, 1, -2, 0.25, 3.0])
        elif branch == 2:
            hp['embeddings_scale'] = 7
            hp['mup_output_alpha'] = rng.choice([0, 1, -1, 0.5, 2.0])
            hp['mup_width_scale'] = rng.choice([0, 1, -2, 0.25, 3.0])
            hp['width_scale'] = 8
        else:
            hp['mup_embeddings_scale'] = rng.choice([0, 1, -1, 0.5, 2.0])
            hp['mup_output_alpha'] = rng.choice([0, 1, -1, 0.5, 2.0])
            if rng.randrange(2): hp['mup_width_scale'] = rng.choice([0, 1, 2, 4])
        add(f'random-{seed}-{index}', hp)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais init cases from b13726 source')

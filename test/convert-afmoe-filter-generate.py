#!/usr/bin/env python3
"""Execute AfmoeModel.filter_tensors through its b13726 MRO."""
import ast
import json
import random
import sys
from pathlib import Path

root = Path('/tmp/llama-ref/src/conversion')
def method(path, class_name, method_name):
    tree = ast.parse((root / path).read_text(encoding='utf-8'), filename=str(root / path))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    node.returns = None
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]: arg.annotation = None
    if node.args.vararg: node.args.vararg.annotation = None
    if node.args.kwarg: node.args.kwarg.annotation = None
    return node
base = method('base.py', 'ModelBase', 'filter_tensors')
llama = method('llama.py', 'LlamaModel', 'filter_tensors')
afmoe = method('afmoe.py', 'AfmoeModel', 'filter_tensors')
module = ast.Module(body=[
    ast.ClassDef(name='RefBase', bases=[], keywords=[], body=[base], decorator_list=[]),
    ast.ClassDef(name='RefLlama', bases=[ast.Name('RefBase', ast.Load())], keywords=[], body=[llama], decorator_list=[]),
    ast.ClassDef(name='ReferenceAfmoe', bases=[ast.Name('RefLlama', ast.Load())], keywords=[], body=[afmoe], decorator_list=[]),
], type_ignores=[])
scope = {}
exec(compile(ast.fix_missing_locations(module), str(root / 'afmoe.py'), 'exec'), scope)

cases = []
def add(name, tensor_name):
    filtered = scope['ReferenceAfmoe'].filter_tensors((tensor_name, object()))
    cases.append({'name': name, 'tensor_name': tensor_name, 'expected': filtered[0] if filtered else None})
for name, tensor in [
    ('ordinary', 'model.layers.0.self_attn.q_proj.weight'),
    ('expert-bias-suffix', 'model.layers.0.mlp.experts.0.expert_bias'),
    ('expert-bias-middle', 'model.layers.0.expert_bias.extra.expert_bias'),
    ('text-model-prefix', 'text_model.model.layers.0.self_attn.q_proj.weight'),
    ('language-model-prefix', 'language_model.model.layers.0.weight'),
    ('both-prefixes', 'text_model.language_model.model.layers.0.weight'),
    ('score-correction', 'model.layers.0.mlp.e_score_correction_bias'),
    ('score-inside-name', 'x.e_score_correction_bias.y'),
    ('combined', 'text_model.language_model.layers.0.mlp.expert_bias'),
    ('case-sensitive', 'Text_model.model.layers.0.weight'),
]: add(name, tensor)
rng = random.Random(716394)
parts = ['text_model.', 'language_model.', 'model.layers.0.', 'mlp.', 'experts.7.', 'expert_bias', 'e_score_correction_bias', 'weight', 'suffix']
for seed in range(512):
    name = ''.join(rng.choice(parts) for _ in range(rng.randrange(1, 8)))
    add(f'seed-{seed}', name)
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Afmoe filter cases from b13726 MRO')

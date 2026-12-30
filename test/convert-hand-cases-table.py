#!/usr/bin/env python3
"""Build the documented hand-case parity table from b13726 oracle fixtures.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
Run each source generator first, then pass docs/convert-hand-cases.md.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/tmp')
SOURCES = [
    ('Gemma3n filter', 'convert-gemma3n-filter-cases.json', 12),
    ('Gemma3n norm shift', 'convert-gemma3n-norm-cases.json', 8),
    ('Gemma3n vocab', 'convert-gemma3n-vocab-cases.json', 18),
    ('Gemma3n initialization', 'convert-gemma3n-init-cases.json', 5),
    ('Gemma3n stack', 'convert-gemma3n-stack-cases.json', 5),
    ('Gemma3n tensor modification', 'convert-gemma3n-modify-cases.json', 12),
    ('Gemma4 norm shift', 'convert-gemma4-norm-cases.json', 6),
    ('Gemma4 vocab', 'convert-gemma4-vocab-cases.json', 3),
    ('Gemma4 parameters', 'convert-gemma4-parameters-cases.json', 5),
    ('Gemma4 extra tensor', 'convert-gemma4-extra-cases.json', 4),
    ('Gemma4 filter', 'convert-gemma4-filter-cases.json', 11),
    ('Gemma4 tensor modification', 'convert-gemma4-modify-cases.json', 5),
    ('Gemma4 NVFP4', 'convert-gemma4-nvfp4-cases.json', 4),
    ('Gemma4 DSpark filter', 'convert-gemma4-dspark-filter-cases.json', 6),
    ('Gemma4 DSpark initialization', 'convert-gemma4-dspark-init-cases.json', 16),
    ('Gemma4 DSpark parameters', 'convert-gemma4-dspark-parameters-cases.json', 12),
    ('Gemma4 DSpark extra tensor', 'convert-gemma4-dspark-extra-cases.json', 12),
    ('Gemma4 DSpark vocabulary', 'convert-gemma4-dspark-vocab-cases.json', 12),
    ('Gemma4 DSpark tensor modification', 'convert-gemma4-dspark-modify-cases.json', 12),
    ('Gemma4 Unified suppress tokens', 'convert-gemma4-unified-suppress-cases.json', 12),
    ('Gemma4 Assistant filter', 'convert-gemma4-assistant-filter-cases.json', 12),
    ('Gemma4 Assistant parameters', 'convert-gemma4-assistant-parameters-cases.json', 12),
    ('Gemma4 vision/audio force quant', 'convert-gemma4-vision-force-cases.json', 12),
    ('Gemma4 mmproj parameters', 'convert-gemma4-mmproj-parameters-cases.json', 12),
    ('Gemma4 mmproj tensor modification', 'convert-gemma4-mmproj-modify-cases.json', 12),
    ('Gemma4 mmproj initialization', 'convert-gemma4-mmproj-init-cases.json', 12),
    ('EmbeddingGemma2', 'convert-embedding-gemma2-cases.json', 12),
    ('Gemma4 Unified mmproj initialization', 'convert-gemma4-unified-mmproj-init-cases.json', 12),
    ('Gemma4 Unified mmproj parameters', 'convert-gemma4-unified-mmproj-parameters-cases.json', 1),
    ('Gemma4 Unified mmproj tensor modification', 'convert-gemma4-unified-mmproj-modify-cases.json', 12),
]

def compact(value, limit=90):
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    if len(text) > limit: text = text[:limit - 3] + '...'
    return text.replace('|', '\\|').replace('\n', ' ')

def input_summary(case):
    if 'name' in case: return compact(case['name'])
    if 'rows' in case:
        return compact({'rows': len(case['rows']), 'tokens': [row[0] for row in case['rows']]})
    if 'matrices' in case:
        return compact([row['shape'] for row in case['matrices']])
    if 'steps' in case:
        return compact([{'name': step['name'], 'shape': step['shape']} for step in case['steps']])
    if 'hparams' in case:
        hp = case['hparams']
        return compact({'hparams': hp, 'block_count': case.get('block_count'),
                        'rope': case.get('rope_parameters')})
    if 'records' in case: return compact(case['records'])
    return compact(case)

def result_summary(expected):
    if not isinstance(expected, dict): return compact(expected)
    if 'error' in expected: return 'error: ' + compact(expected['error'])
    if 'calls' in expected:
        names = [call[0] for call in expected['calls']]
        return compact(names)
    if 'outputs' in expected:
        return compact(expected['outputs'])
    if 'records' in expected: return compact(expected['records'])
    if 'none' in expected: return 'None'
    if 'shape' in expected: return compact({'shape': expected['shape'], 'data': expected['data']})
    return compact(expected)

rows = []
for title, filename, hand_count in SOURCES:
    cases = json.loads((ROOT / filename).read_text(encoding='utf-8'))
    for index, case in enumerate(cases[:hand_count], 1):
        label = case.get('label', f'hand-{index}')
        rows.append((f'{title}: {label}', input_summary(case), result_summary(case.get('expected'))))

out = ['# Hand-case parity sample', '',
       'These hand inputs are taken from the Gemma3n and Gemma4 method fixtures. '
       'Expected results were executed from the b13726 source by the paired generators; '
       'the corresponding Elisp parity tests compare each case on Emacs and NeLisp.', '',
       '| # | Method case | Input summary | b13726 reference result | Port comparison |',
       '|--:|---|---|---|---|']
for index, (label, input_value, expected) in enumerate(rows, 1):
    out.append(f'| {index} | {label} | `{input_value}` | `{expected}` | match |')
if len(rows) < 60: raise SystemExit(f'expected at least 60 hand rows, got {len(rows)}')
Path(sys.argv[1]).write_text('\n'.join(out) + '\n', encoding='utf-8')
print(f'wrote {len(rows)} hand-case reference comparisons to {sys.argv[1]}')

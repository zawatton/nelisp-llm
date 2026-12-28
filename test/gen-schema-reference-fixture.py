#!/usr/bin/env python3
"""Capture JSON Schema output from llama.cpp b13726 into an Elisp fixture."""
import argparse
import base64
import json
import subprocess
from pathlib import Path

CASES = [
    ('minimum-zero', '{"type":"integer","minimum":0}'),
    ('minimum-one', '{"type":"integer","minimum":1}'),
    ('minimum-three', '{"type":"integer","minimum":3}'),
    ('minimum-nine', '{"type":"integer","minimum":9}'),
    ('minimum-ten', '{"type":"integer","minimum":10}'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--fixture', default='test/fixtures/schema-reference-fixture.el')
    args = parser.parse_args()
    payload = ''.join(base64.b64encode(schema.encode()).decode() + '\n'
                      for _, schema in CASES)
    process = subprocess.run([args.reference], input=payload, text=True,
                             capture_output=True, check=True)
    rows = process.stdout.splitlines()
    if len(rows) != len(CASES):
        raise RuntimeError('reference returned the wrong number of rows')
    path = Path(args.fixture)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as output:
        output.write(';;; schema-reference-fixture.el --- generated reference data -*- lexical-binding: t; -*-\n')
        output.write('(setq nl-llm-schema-reference-fixture\n  \'(\n')
        for (name, schema), line in zip(CASES, rows):
            if line == 'ERR':
                output.write(f'    ({json.dumps(name)} {json.dumps(schema)} nil)\n')
            else:
                status, encoded = line.split('\t', 1)
                grammar = base64.b64decode(encoded).decode()
                output.write(f'    ({json.dumps(name)} {json.dumps(schema)} {json.dumps(grammar, ensure_ascii=False)})\n')
        output.write('    ))\n')
    print(f'schema reference cases: {len(CASES)}; fixture bytes: {path.stat().st_size}')


if __name__ == '__main__':
    main()

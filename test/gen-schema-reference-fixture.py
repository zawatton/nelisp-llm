#!/usr/bin/env python3
"""Capture JSON Schema output from llama.cpp b13726 into an Elisp fixture."""
import argparse
import base64
import json
import re
import subprocess
from pathlib import Path

CASES = [
    ('minimum-zero', '{"type":"integer","minimum":0}'),
    ('minimum-one', '{"type":"integer","minimum":1}'),
    ('minimum-three', '{"type":"integer","minimum":3}'),
    ('minimum-nine', '{"type":"integer","minimum":9}'),
    ('minimum-ten', '{"type":"integer","minimum":10}'),
    ('minimum-25', '{"type":"integer","minimum":25}'),
    ('maximum-30', '{"type":"integer","maximum":30}'),
    ('minimum-negative-5', '{"type":"integer","minimum":-5}'),
    ('minimum-negative-123', '{"type":"integer","minimum":-123}'),
    ('maximum-negative-5', '{"type":"integer","maximum":-5}'),
    ('maximum-1', '{"type":"integer","maximum":1}'),
    ('maximum-100', '{"type":"integer","maximum":100}'),
    ('range-0-23', '{"type":"integer","minimum":0,"maximum":23}'),
    ('range-15-300', '{"type":"integer","minimum":15,"maximum":300}'),
    ('range-5-30', '{"type":"integer","minimum":5,"maximum":30}'),
    ('range-neg123-42', '{"type":"integer","minimum":-123,"maximum":42}'),
    ('range-neg10-10', '{"type":"integer","minimum":-10,"maximum":10}'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--fixture', default='test/fixtures/schema-reference-fixture.el')
    parser.add_argument('--test-source')
    args = parser.parse_args()
    cases = CASES
    if args.test_source:
        source = Path(args.test_source).read_text(encoding='utf-8')
        pattern = (r'test\(\{\s*(SUCCESS|FAILURE),\s*"([^"]+)",\s*'
                   r'R"""\((.*?)\)""",\s*R"""\((.*?)\)"""\s*\}\);')
        cases = [(name, schema) for _, name, schema, _ in
                 re.findall(pattern, source, re.S)]
    escaped_close = '^' + '[^' + ('\\' * 3) + ']' + '\\' + '"]+$'
    cases = list(cases) + [
        ('escaped-close-in-class', json.dumps(
            {'type': 'string', 'pattern': escaped_close}, ensure_ascii=False))]
    payload = ''.join(base64.b64encode(schema.encode()).decode() + '\n'
                      for _, schema in cases)
    process = subprocess.run([args.reference], input=payload, text=True,
                             capture_output=True, check=True)
    rows = process.stdout.splitlines()
    if len(rows) != len(cases):
        raise RuntimeError('reference returned the wrong number of rows')
    path = Path(args.fixture)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as output:
        output.write(';;; schema-reference-fixture.el --- generated reference data -*- lexical-binding: t; -*-\n')
        output.write('(setq nl-llm-schema-reference-fixture\n  \'(\n')
        for (name, schema), line in zip(cases, rows):
            if line == 'ERR':
                output.write(f'    ({json.dumps(name)} {json.dumps(schema)} nil nil)\n')
            else:
                status, encoded = line.split('\t', 1)
                grammar = base64.b64decode(encoded).decode()
                output.write(f'    ({json.dumps(name)} {json.dumps(schema)} t {json.dumps(grammar, ensure_ascii=False)})\n')
        output.write('    ))\n')
    print(f'schema reference cases: {len(cases)}; fixture bytes: {path.stat().st_size}')


if __name__ == '__main__':
    main()

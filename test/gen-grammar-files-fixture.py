#!/usr/bin/env python3
"""Capture parse status for every b13726 grammar file from the reference."""
import argparse
import base64
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--source-dir', required=True)
    parser.add_argument('--fixture', default='test/fixtures/grammar-files-reference-fixture.el')
    args = parser.parse_args()
    files = sorted(Path(args.source_dir).glob('*.gbnf'))
    payload = ''.join(base64.b64encode(path.read_bytes()).decode() + '\t\n'
                      for path in files)
    result = subprocess.run([args.reference], input=payload, text=True,
                            capture_output=True, check=True)
    statuses = result.stdout.splitlines()
    if len(statuses) != len(files):
        raise RuntimeError('reference returned the wrong number of grammar rows')
    target = Path(args.fixture)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as output:
        output.write(';;; grammar-files-reference-fixture.el --- b13726 parse data -*- lexical-binding: t; -*-\n')
        output.write('(setq nl-llm-grammar-files-reference-fixture\n  \'(\n')
        for path, status in zip(files, statuses):
            parsed = status.split('\t', 1)[0] == '1'
            text = path.read_text(encoding='utf-8')
            output.write(f'    ({json.dumps(path.name)} {json.dumps(text, ensure_ascii=False)} {"t" if parsed else "nil"})\n')
        output.write('    ))\n')
    print(f'reference grammar files: {len(files)}; fixture bytes: {target.stat().st_size}')


if __name__ == '__main__':
    main()

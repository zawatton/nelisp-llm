#!/usr/bin/env python3
"""Capture UTF-8 partial-mask behavior from the pinned b13726 library helper."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--fixture', default='test/fixtures/grammar-mask-reference-fixture.el')
    args = parser.parse_args()
    result = subprocess.run([args.reference], check=True, capture_output=True, text=True)
    rows = [line.split('\t') for line in result.stdout.splitlines()]
    output = [
        ';;; grammar-mask-reference-fixture.el --- generated b13726 mask cases -*- lexical-binding: t; -*-',
        '(setq nl-llm-grammar-mask-reference-fixture',
        "  '(",
    ]
    output.extend(f'    ("{name}" {allowed})' for name, allowed in rows)
    output.append('    ))')
    Path(args.fixture).write_text('\n'.join(output) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

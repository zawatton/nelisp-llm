#!/usr/bin/env python3
"""Compare GSM8K answer preprocessing with the b13726 loader statements."""
import argparse
import ast
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/tmp/llama-ref/examples/llama-eval/llama-eval.py')
SEEDS = (619921, 728783, 837811, 946907, 1051031, 1160999, 1270079, 1380401, 1490033, 1600033)


def reference_function():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gsm8kDataset')
    loader = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '_load_dataset')
    loop = next(n for n in loader.body if isinstance(n, ast.For))
    body = []
    started = False
    for statement in loop.body:
        text = ast.dump(statement)
        if not started and "answer" in text and "gold" in text:
            started = True
        if started:
            body.append(statement)
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == 'question' and isinstance(target.slice, ast.Constant)
                    and target.slice.value == 'gold' for target in statement.targets):
                break
    if not body or not started: raise RuntimeError('could not extract GSM8K preprocessing block')
    fn = ast.FunctionDef(name='preprocess', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='question')],
                      kwonlyargs=[], kw_defaults=[], defaults=[]), body=body + [
                      ast.Return(value=ast.Subscript(value=ast.Name(id='question', ctx=ast.Load()),
                                      slice=ast.Constant(value='gold'), ctx=ast.Load()))],
                      decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {'normalize_number': lambda value: None, 're': __import__('re')}
    # Use the actual source function rather than a hand-written number oracle.
    normalizer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'normalize_number')
    normalizer.returns = None
    for arg in normalizer.args.args: arg.annotation = None
    namespace = {'re': __import__('re')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[normalizer], type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    exec(compile(module, str(SOURCE), 'exec'), namespace)
    return namespace['preprocess']


def make_values(seed, count):
    rng = random.Random(seed)
    values = ['', '####', 'work #### 42', 'work #### 42 and 43', 'a####b####0007',
              'no answer', '#### ١٢٣xyz  ', '####\u00a0９\u3000', 'x####-12',
              'x####+12', 'x#### 12.5 ', 'x####\u2003', 'x####\x1c56\x1f',
              'x####²8', '####' + '9' * 4300, '####' + '9' * 4301]
    alphabets = ['0123456789', '０１２３４５６７８９', '٠١٢٣٤٥٦٧٨٩', 'abc ####xyz',
                 ' \t\n\r\v\f\x1c\x1f\x85\xa0\u1680\u2000\u200a\u2028\u2029\u202f\u205f\u3000',
                 '+-.abc²Ⅷ🙂']
    for _ in range(max(0, count - len(values))):
        shape = rng.randrange(7)
        if shape == 0:
            values.append('reasoning ' + rng.choice(('####', '####', '')) +
                          ''.join(rng.choice(rng.choice(alphabets)) for _ in range(rng.randrange(50))))
        elif shape == 1:
            values.append('####'.join(''.join(rng.choice(rng.choice(alphabets))
                                                for _ in range(rng.randrange(25)))
                                      for _ in range(rng.randrange(1, 6))))
        elif shape == 2:
            values.append('####' + rng.choice(alphabets) + rng.choice(('12tail', ' ٤٢ ', '999', '')))
        elif shape == 3:
            values.append(''.join(rng.choice(rng.choice(alphabets)) for _ in range(rng.randrange(100))))
        elif shape == 4:
            values.append('answer #### ' + ''.join(rng.choice('0123456789')
                                                    for _ in range(rng.randrange(1, 100))))
        elif shape == 5:
            values.append(rng.choice(values[:16]))
        else:
            values.append('####' + rng.choice(('\u00a0', '\u2003', '\x1c', '\u3000')) +
                          rng.choice(('5', '42', 'xyz', '１２', '٤٤')) +
                          rng.choice((' ', '\u202f', '\x1f', '\n')))
    return values


def run_lisp(runner, values):
    encoded = '(' + ' '.join(json.dumps(v, ensure_ascii=False) for v in values) + ')'
    form = r'''(dolist (value 'VALUES)
  (let ((result (condition-case err
                    (vector "ok" (nl-llm-cli-eval-gsm8k-gold value))
                  (error (vector "error" (error-message-string err))))))
    (princ (concat "D|" (json-encode result) "\n"))))'''.replace('VALUES', encoded)
    script = '(load-file ' + json.dumps(str(ROOT / 'lisp/nl-llm-cli.el')) + ')\n' + form
    with tempfile.NamedTemporaryFile('w', suffix='.el', encoding='utf-8') as f:
        f.write(script); f.flush()
        cmd = ([runner, '--load', f.name] if Path(runner).name == 'nelisp' else
               [runner, '-Q', '--batch', '-L', str(ROOT / 'lisp'), '-l', f.name])
        result = subprocess.run(cmd, text=True, encoding='utf-8', errors='replace', capture_output=True)
    if result.returncode: raise RuntimeError(result.stderr[-1200:])
    decoded = []
    for line in result.stdout.split('\n'):
        if line.startswith('D|'):
            try: decoded.append(json.loads(line[2:]))
            except json.JSONDecodeError as exc: raise RuntimeError(f'bad output line ({exc}): {line[:240]!r}')
    return decoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runner', required=True)
    parser.add_argument('--cases', type=int, default=1000)
    parser.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    args = parser.parse_args()
    preprocess = reference_function()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(',')):
        values = make_values(seed, args.cases)
        expected = []
        for value in values:
            try: expected.append(['ok', preprocess({'answer': value})])
            except Exception as exc: expected.append(['error', str(exc)])
        actual = run_lisp(args.runner, values)
        failures = [(i, want, got) for i, (want, got) in enumerate(zip(expected, actual)) if want != got]
        if len(expected) != len(actual): failures.append((-1, ['count', len(expected)], ['count', len(actual)]))
        total += len(values); mismatches += len(failures)
        print(f'eval_gsm8k_gold_cases={len(values)} seed={seed} mismatches={len(failures)}')
        for i, want, got in failures[:3]: print(f'  case={i} expected={want!r} actual={got!r}')
    print(f'eval_gsm8k_gold_total={total} mismatches={mismatches}')
    if mismatches: raise SystemExit(1)

if __name__ == '__main__': main()

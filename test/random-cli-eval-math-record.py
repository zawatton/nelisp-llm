#!/usr/bin/env python3
"""Compare local math record adapters against llama-eval b13726 methods."""
import argparse
import ast
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/tmp/llama-ref/examples/llama-eval/llama-eval.py')
SEEDS = (513991, 622337, 719933, 818807, 927401, 1030021, 1180991, 1299709, 1410077, 1520029)
KINDS = ('aime', 'aime2025', 'aime2026', 'gsm8k')


def reference():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    registry = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'TEMPLATE_REGISTRY' for t in n.targets))
    templates = ast.literal_eval(registry)
    classes = {'aime': 'AimeDataset', 'aime2025': 'Aime2025Dataset',
               'aime2026': 'Aime2026Dataset', 'gsm8k': 'Gsm8kDataset'}
    namespace = {'TEMPLATE_REGISTRY': templates, 're': __import__('re')}
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    normalize_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'normalize_number')
    normalize_node.returns = None
    for arg in normalize_node.args.args: arg.annotation = None
    exec(compile(ast.Module(body=[normalize_node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    normalize = namespace['normalize_number']
    namespace['normalize_number'] = normalize
    result = {}
    for kind, clsname in classes.items():
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == clsname)
        methods = [m for m in node.body if isinstance(m, ast.FunctionDef)
                   and m.name in ('get_question_text', 'get_answer', 'get_prompt')]
        for method in methods:
            method.returns = None
            for arg in method.args.args: arg.annotation = None
        cls = ast.ClassDef(name='Adapter', bases=[], keywords=[], body=methods, decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        exec(compile(module, str(SOURCE), 'exec'), namespace)
        result[kind] = namespace['Adapter']()
    return result


def make_rows(seed, count):
    rng = random.Random(seed)
    atoms = ['', '0', '0005', '23abc', '-7', '+9', '12.5', '١٢٣ end', 'full-width１２',
             'No number', 'line1\nline2', 'boxed {}', '\\boxed{4}', '🙂', ' 8', None,
             0, 1, -3, 42, True]
    answer_atoms = atoms + [False]
    rows = []
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        text = rng.choice(atoms)
        answer = rng.choice(answer_atoms)
        row = {'dataset_type': kind}
        # Exercise exact key precedence, alternate question columns, and key presence.
        if kind in ('aime', 'gsm8k'):
            choice = rng.randrange(4)
            if choice in (0, 2): row['problem'] = text
            if choice in (1, 2, 3): row['question'] = rng.choice(atoms)
        elif kind == 'aime2025':
            row['question'] = text
            if rng.randrange(2): row['problem'] = rng.choice(atoms)
        else:
            row['problem'] = text
            if rng.randrange(2): row['question'] = rng.choice(atoms)
        row['answer'] = answer
        if kind == 'gsm8k' and rng.randrange(2): row['gold'] = rng.choice(atoms)
        rows.append((kind, row))
    return rows


def elisp_value(value):
    if value is None: return 'nil'
    if value is True: return 't'
    if value is False: return ':false'
    if isinstance(value, str): return json.dumps(value, ensure_ascii=False)
    return repr(value)


def elisp_record(row):
    return '(' + ' '.join(':' + key + ' ' + elisp_value(value) for key, value in row.items()) + ')'


def run_lisp(runner, records):
    data = '(' + ' '.join('(' + json.dumps(kind) + ' ' + elisp_record(row) + ')'
                          for kind, row in records) + ')'
    form = r'''(dolist (entry 'DATA)
  (let* ((kind (car entry)) (record (cadr entry))
         (result (nl-llm-cli-eval-math-record-fields kind record)))
    (princ (concat "D|" (json-encode (vconcat result)) "\n"))))
(let ((dataset (nl-llm-cli-eval-math-dataset "aime" ["alpha" "beta" "gamma"])))
  (dolist (index '(-4 -3 -1 0 2 3 1))
    (let ((result (condition-case err
                      (vector index "ok" (funcall (plist-get dataset :get-question) index))
                    (error (vector index "error" (error-message-string err))))))
      (princ (concat "I|" (json-encode result) "\n")))))'''.replace('DATA', data)
    script = '(load-file ' + json.dumps(str(ROOT / 'lisp/nl-llm-cli.el')) + ')\n' + form
    with tempfile.NamedTemporaryFile('w', suffix='.el', encoding='utf-8') as f:
        f.write(script); f.flush()
        command = ([runner, '--load', f.name] if Path(runner).name == 'nelisp' else
                   [runner, '-Q', '--batch', '-L', str(ROOT / 'lisp'), '-l', f.name])
        proc = subprocess.run(command, text=True, encoding='utf-8', errors='replace', capture_output=True)
    if proc.returncode: raise RuntimeError(proc.stderr[-1200:])
    lines = proc.stdout.splitlines()
    index_actual = [json.loads(line[2:]) for line in lines if line.startswith('I|')]
    index_expected = [[-4, 'error', 'list index out of range'], [-3, 'ok', 'alpha'],
                      [-1, 'ok', 'gamma'], [0, 'ok', 'alpha'], [2, 'ok', 'gamma'],
                      [3, 'error', 'list index out of range'], [1, 'ok', 'beta']]
    if index_actual != index_expected:
        raise RuntimeError(f'math dataset indexing mismatch: {index_expected!r} != {index_actual!r}')
    return [json.loads(line[2:]) for line in lines if line.startswith('D|')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runner', required=True)
    parser.add_argument('--cases', type=int, default=1000)
    parser.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    args = parser.parse_args()
    adapters = reference()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(',')):
        records = make_rows(seed, args.cases)
        expected = []
        for kind, row in records:
            obj = adapters[kind]
            expected.append([obj.get_question_text(row), obj.get_answer(row), obj.get_prompt(row)])
        actual = run_lisp(args.runner, records)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual): failures.append((-1, len(expected), len(actual)))
        total += len(records); mismatches += len(failures)
        print(f'eval_math_record_cases={len(records)} seed={seed} mismatches={len(failures)}')
        for i, want, got in failures[:3]: print(f'  case={i} expected={want!r} actual={got!r}')
    print(f'eval_math_record_total={total} mismatches={mismatches}')
    if mismatches: raise SystemExit(1)

if __name__ == '__main__': main()

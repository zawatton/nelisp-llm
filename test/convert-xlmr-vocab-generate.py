#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel.set_vocab delegation."""
import ast
import copy
import json
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_vocab"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
reference_class = ast.ClassDef(name="ReferenceXLMRobertaModel", bases=[], keywords=[],
                               body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference_class], type_ignores=[])),
              str(SOURCE), "exec"), scope)
cases = [{"name": "xlmroberta-tokenizer"}]
for case in cases:
    calls = []
    model = scope["ReferenceXLMRobertaModel"]()
    model._xlmroberta_set_vocab = lambda: calls.append("xlmroberta-set-vocab")
    model.set_vocab()
    case["expected_operations"] = calls
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa vocabulary-dispatch cases from b13726")

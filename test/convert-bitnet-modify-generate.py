#!/usr/bin/env python3
"""Execute b13726 BitnetModel.modify_tensors branch decisions."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bitnet.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BitnetModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="modify_tensors",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                       ast.arg(arg="name"), ast.arg(arg="bid")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Return(value=ast.List(elts=[ast.Tuple(elts=[
                        ast.Name(id="data_torch", ctx=ast.Load()), ast.Name(id="name", ctx=ast.Load()),
                        ast.Name(id="bid", ctx=ast.Load())], ctx=ast.Load())], ctx=ast.Load()))],
                    decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBitnetModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

types = [gguf.MODEL_TENSOR.ATTN_Q, gguf.MODEL_TENSOR.ATTN_K, gguf.MODEL_TENSOR.ATTN_V,
         gguf.MODEL_TENSOR.ATTN_OUT, gguf.MODEL_TENSOR.FFN_UP, gguf.MODEL_TENSOR.FFN_DOWN,
         gguf.MODEL_TENSOR.FFN_GATE]
supported = set(gguf.MODEL_TENSORS[gguf.MODEL_ARCH.BITNET])
cases = []

def tensor_name(key, bid, suffix=".weight"):
    template = gguf.TENSOR_NAMES[key]
    return (template.format(bid=bid) if "{bid}" in template else template) + suffix

for key in types:
    for bid in (0, 3):
        cases.append({"name": f"valid-{key.name}-{bid}", "mapped_name": tensor_name(key, bid), "bid": bid})
    cases.append({"name": f"wrong-suffix-{key.name}", "mapped_name": tensor_name(key, 0, ".bias"), "bid": 0})
    cases.append({"name": f"missing-bid-{key.name}", "mapped_name": tensor_name(key, 0), "bid": None})
cases.extend([
    {"name": "unrelated-weight", "mapped_name": "blk.0.attn_norm.weight", "bid": 0},
    {"name": "global-output", "mapped_name": "output.weight", "bid": None},
])
for seed in range(64):
    rng = random.Random(seed)
    key = rng.choice(types)
    bid = rng.choice([None, 0, 1, 7])
    suffix = rng.choice([".weight", ".bias", ".scale"])
    cases.append({"name": f"seed-{seed}", "mapped_name": tensor_name(key, rng.randrange(0, 8), suffix),
                  "bid": bid})

for case in cases:
    mapped_name, bid = case["mapped_name"], case["bid"]
    quant_calls = []

    def match(name, key, layer, suffix=".weight"):
        if key not in supported:
            return False
        template = gguf.TENSOR_NAMES[key]
        if "{bid}" in template:
            if layer is None:
                return False
            template = template.format(bid=layer)
        elif layer is not None:
            return False
        return name == template + suffix

    instance = scope["ReferenceBitnetModel"]()
    instance.map_tensor_name = lambda _name: mapped_name
    instance.match_model_tensor_name = match
    instance.weight_quant = lambda data: (quant_calls.append("weight_quant") or ["quantized", data])
    data = [0.25, -0.5]
    outputs = list(instance.modify_tensors(data, "source.tensor", bid))
    case["expected_quantize"] = bool(quant_calls)
    case["expected_outputs"] = outputs

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BitNet modify_tensors cases from b13726")

#!/usr/bin/env python3
"""Run the quantization-state portion of b13726 ModelBase.prepare_tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
source_text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(source_text, filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
prepare = next(node for node in klass.body if isinstance(node, ast.FunctionDef)
               and node.name == "prepare_tensors")
start = next(i for i, line in enumerate(source_text.splitlines(), 1)
             if "# detect NVFP4 quantization" in line)
end = next(i for i, line in enumerate(source_text.splitlines(), 1)
           if "# NVFP4 weights are repacked" in line)
body = [copy.deepcopy(node) for node in prepare.body
        if start <= node.lineno < end]
for node in body:
    ast.increment_lineno(node, -start + 1)
return_state = ast.Return(value=ast.List(elts=[
    ast.Attribute(ast.Name("self", ast.Load()), "hparams", ast.Load()),
    ast.Attribute(ast.Name("self", ast.Load()), "_nvfp4_global_algo", ast.Load()),
    ast.Name("quant_method", ast.Load()),
    ast.Name("quant_format", ast.Load()), ast.Name("quant_groups", ast.Load()),
    ast.Name("quant_layers", ast.Load()), ast.Name("nvfp4_compressed_tensors", ast.Load()),
    ast.Name("quant_algo", ast.Load()), ast.Attribute(ast.Name("self", ast.Load()), "_is_nvfp4", ast.Load()),
    ast.Attribute(ast.Name("self", ast.Load()), "_is_mxfp4", ast.Load()),
    ast.Attribute(ast.Name("self", ast.Load()), "_nvfp4_layer_algo", ast.Load())], ctx=ast.Load()))
function = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=body + [return_state], decorator_list=[])
klass_node = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[function], decorator_list=[])
scope = {"json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[klass_node], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "empty", "hparams": {}, "source": {}},
    {"name": "modelopt-global", "hparams": {"quantization_config": {"quant_algo": "NVFP4"}}, "source": {}},
    {"name": "compressed-tensors-group", "hparams": {"quantization_config": {
        "quant_method": "compressed-tensors", "format": "mixed-precision",
        "config_groups": {"g": {"format": "nvfp4-pack-quantized"}}}}, "source": {}},
    {"name": "layer-parent-and-filtered-null", "hparams": {"quantization_config": {
        "quantized_layers": {"model.layers.0.mlp.experts.0": {"quant_algo": "W4A16_NVFP4"}}}},
     "source": {"model.layers.0.mlp.experts.0.up_proj.weight": "model.layers.0.mlp.experts.0.up_proj.weight",
                "model.layers.0.mlp.experts.0.down_proj.bias": None}},
    {"name": "hf-config-fallback", "hparams": {}, "source": {}, "config": {
        "producer": {"name": "TensorRT-LLM"}, "quantization": {"quant_algo": "NVFP4"}}},
    {"name": "unmatched-layer-error", "hparams": {"quantization_config": {
        "quantized_layers": {"missing.layer": {"quant_algo": "NVFP4"}}}}, "source": {}},
]
rng = random.Random(817301)
algos = [None, "NVFP4", "W4A16_NVFP4", "INT8", "MXFP8"]
methods = [None, "compressed-tensors", "modelopt", "mxfp4"]
formats = [None, "mixed-precision", "nvfp4-pack-quantized", "int8"]
for seed in range(512):
    layers = {}
    source = {}
    for index in range(rng.randrange(5)):
        module = f"model.layers.{index}.mlp.experts.{rng.randrange(3)}"
        layers[module] = {"quant_algo": rng.choice(algos)}
        for proj in rng.sample(["up_proj", "down_proj", "gate_proj"], rng.randrange(1, 4)):
            name = f"{module}.{proj}.weight"
            source[name] = rng.choice([name, name.replace(".weight", ".bias"), None])
    cfg = {"quant_algo": rng.choice(algos), "quant_method": rng.choice(methods),
           "format": rng.choice(formats), "quantized_layers": layers}
    case = {"name": f"seed-{seed}", "hparams": {"quantization_config": cfg}, "source": source}
    if rng.randrange(4) == 0:
        case["config"] = {"producer": {"name": "ModelOpt"}, "quantization": {
            "quant_algo": rng.choice(algos), "quant_method": rng.choice(methods),
            "format": rng.choice(formats), "quantized_layers": layers}}
    cases.append(case)

for case in cases:
    if "config" in case:
        case["config_json"] = json.dumps(case["config"], separators=(",", ":"))
    instance = scope["Reference"]()
    instance.hparams = copy.deepcopy(case["hparams"])
    instance._source_tensor_names = case["source"]
    instance._is_nvfp4_compressed_tensors = lambda method, fmt, groups: (
        method == "compressed-tensors" and (fmt == "nvfp4-pack-quantized" or
        any(isinstance(value, dict) and value.get("format") == "nvfp4-pack-quantized"
            for value in groups.values())))
    instance._prepare_kv_cache_scales = lambda: None
    with __import__("tempfile").TemporaryDirectory() as tmp:
        instance.dir_model = Path(tmp)
        if "config" in case:
            (Path(tmp) / "hf_quant_config.json").write_text(json.dumps(case["config"]), encoding="utf-8")
        try:
            case["expected"] = instance.run()
        except Exception as error:
            case["expected_error"] = f"{type(error).__name__}: {error}"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase quantization-state cases from b13726")

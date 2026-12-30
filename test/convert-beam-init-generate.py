#!/usr/bin/env python3
"""Execute BeamModel.__init__ validation after ModelBase initialization."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BeamModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "__init__"))
method.returns = None
method.decorator_list = []
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.body = [node for node in method.body if not (
    isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    and isinstance(node.value.func, ast.Attribute)
    and node.value.func.attr == "__init__"
    and isinstance(node.value.func.value, ast.Call)
    and isinstance(node.value.func.value.func, ast.Name)
    and node.value.func.value.func.id == "super")]
beam = ast.ClassDef(name="ReferenceBeamModel", bases=[], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[beam], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_init = scope["ReferenceBeamModel"].__init__

def config(layer_types, mlp_types, **extra):
    value = {"num_hidden_layers": len(layer_types), "layer_types": layer_types,
             "mlp_layer_types": mlp_types}
    value.update(extra)
    return value

hand = [
    ("valid-flat", config(["sliding_attention", "full_attention"], ["dense", "sparse"]),
     {"rope_theta": 10000.0, "type": "default"}),
    ("valid-nested", config(["full_attention", "sliding_attention"], ["sparse", "sparse"],
                            rope_parameters={"sliding_attention": {"rope_type": "default",
                                                                      "factor": 2.0},
                                             "full_attention": None}),
     {"sliding_attention": {"rope_type": "default", "factor": 2.0},
      "full_attention": None}),
    ("bad-full-rope", config(["sliding_attention"], ["sparse"],
                             rope_parameters={"full_attention": {"rope_type": "yarn"}}),
     {"full_attention": {"rope_type": "yarn"}}),
    ("bad-rope-type", config(["sliding_attention"], ["sparse"],
                             rope_parameters={"sliding_attention": {"rope_type": "linear"}}),
     {"sliding_attention": {"rope_type": "linear"}}),
    ("bad-length", config(["sliding_attention"], ["sparse", "dense"]), {}),
    ("bad-layer-name", config(["global_attention"], ["sparse"]), {}),
    ("no-sliding", config(["full_attention"], ["sparse"]), {}),
    ("dense-after-sparse", config(["sliding_attention", "full_attention", "sliding_attention"],
                                  ["dense", "sparse", "dense"]), {}),
    ("attention-bias", config(["sliding_attention"], ["sparse"], attention_bias=True), {}),
]
cases = []
for name, hparams, base_rope in hand:
    cases.append({"name": name, "hparams": hparams, "base_rope_parameters": base_rope})

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        count = rng.randrange(0, 11)
        shape = rng.randrange(8)
        layers = [rng.choice(["sliding_attention", "full_attention"])
                  for _ in range(count)]
        if shape == 2 and count:
            layers[rng.randrange(count)] = "global_attention"
        if shape == 3:
            layers = ["full_attention"] * count
        mlp = [rng.choice(["dense", "sparse"]) for _ in range(count)]
        if shape == 1 and count > 1:
            mlp = ["sparse"] * (count - 1) + ["dense"]
        elif shape == 4:
            mlp = ["dense"] * count
        hparams = config(layers, mlp)
        if shape == 5:
            hparams["attention_bias"] = True
        if shape == 6:
            hparams["rope_parameters"] = {
                "sliding_attention": {"rope_type": rng.choice(["default", "linear", "yarn"]),
                                      "factor": rng.choice([1.0, 2.0, 4.0])},
                "full_attention": None}
        elif shape == 7:
            hparams["rope_parameters"] = {"full_attention": {"rope_type": "default"}}
        else:
            hparams["rope_theta"] = rng.choice([10000.0, 500000.0, 1000000.0])
        base_rope = hparams.get("rope_parameters", {})
        if "rope_parameters" not in hparams:
            base_rope = {"rope_theta": hparams["rope_theta"],
                         "sliding_attention": {"rope_theta": hparams["rope_theta"]}}
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams,
                      "base_rope_parameters": base_rope})

for case in cases:
    model = scope["ReferenceBeamModel"].__new__(scope["ReferenceBeamModel"])
    model.hparams = case["hparams"]
    model.rope_parameters = case["base_rope_parameters"]
    try:
        reference_init(model)
        case["expected_error"] = None
        case["expected_dense_leading_count"] = model._n_dense_lead
        case["expected_rope_parameters"] = model.rope_parameters
        case["expected_expert_state"] = bool(model._experts)
    except Exception as error:
        case["expected_error"] = str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Beam initializer cases from b13726 source")

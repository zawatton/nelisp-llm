#!/usr/bin/env python3
"""Execute the complete b13726 BeamModel.modify_tensors method on varied streams."""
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
                            and node.name == "modify_tensors"))
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[
    ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data"),
                                                  ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data", ctx=ast.Load())],
            ctx=ast.Load())))], decorator_list=[])
], decorator_list=[])
beam = ast.ClassDef(name="ReferenceBeamModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, beam], type_ignores=[]))

class Tensor:
    def __init__(self, value, shape):
        self.value = value
        self.shape = tuple(shape)

class Torch:
    @staticmethod
    def stack(items, dim=0):
        assert dim == 0
        if not items:
            raise RuntimeError("stack expects a non-empty TensorList")
        return Tensor([item.value for item in items], (len(items), *items[0].shape))

scope = {"torch": Torch}
exec(compile(module, str(SOURCE), "exec"), scope)
source_method = scope["ReferenceBeamModel"].modify_tensors

PREFIX = "model.layers.{block}."
def event_name(shape_name, block, expert=None, projection=None):
    prefix = PREFIX.format(block=block)
    if shape_name == "expert":
        return f"{prefix}mlp.experts.{expert}.{projection}.weight"
    return {
        "gate_bias": f"{prefix}self_attn.gate_proj.bias",
        "gate_weight": f"{prefix}self_attn.gate_proj.weight",
        "score_bias": f"{prefix}mlp.gate.e_score_correction.bias",
        "q_norm": f"{prefix}self_attn.q_norm.weight",
        "k_norm": f"{prefix}self_attn.k_norm.weight",
        "ordinary": f"{prefix}self_attn.q_proj.weight",
        "strange_expert": f"{prefix}mlp.experts.{expert}.router.weight",
    }[shape_name]

def make_event(rng, shape_name, block, hp, expert=None, projection=None):
    if shape_name == "gate_bias":
        shape = [hp["num_attention_heads"]] if rng.random() < 0.6 else [3]
    elif shape_name == "gate_weight":
        expected = [hp["num_attention_heads"] * hp["head_dim"], hp["hidden_size"]]
        shape = expected if rng.random() < 0.6 else [expected[0], expected[1] + 1]
    elif shape_name == "score_bias":
        shape = [hp["num_experts"]] if rng.random() < 0.6 else [hp["num_experts"] + 1]
    elif shape_name in ("q_norm", "k_norm"):
        shape = [hp["head_dim"]] if rng.random() < 0.6 else [hp["head_dim"] + 1]
    else:
        shape = [rng.randrange(1, 5), rng.randrange(1, 6)]
    if shape_name == "strange_expert":
        name = event_name(shape_name, block, expert=expert)
    else:
        name = event_name(shape_name, block, expert=expert, projection=projection)
    return {"name": name, "shape": shape, "block_id": block,
            "value": rng.randrange(-100000, 100001)}

cases = []
hand_shapes = [
    ("ordinary", [2, 3], 0),
    ("gate_bias", [4], 0), ("gate_bias", [3], 0),
    ("gate_weight", [32, 32], 0), ("gate_weight", [31, 32], 0),
    ("score_bias", [3], 0), ("score_bias", [4], 0),
    ("q_norm", [8], 0), ("q_norm", [9], 0),
    ("k_norm", [8], 0),
]
for i, (shape_name, shape, block) in enumerate(hand_shapes):
    hp = {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 32,
          "num_experts": 3}
    cases.append({"name": f"hand-{i}", "hparams": hp, "dense_leading_count": 0,
                  "events": [{"name": event_name(shape_name, block), "shape": shape,
                              "block_id": block, "value": i}]})
cases.extend([
    {"name": "expert-shuffle", "hparams": {"num_attention_heads": 4, "head_dim": 8,
     "hidden_size": 32, "num_experts": 3}, "dense_leading_count": 0,
     "events": [{"name": event_name("expert", 1, i, "up_proj"), "shape": [2, 4],
                 "block_id": 1, "value": i} for i in (2, 0, 1)]},
    {"name": "expert-duplicate", "hparams": {"num_attention_heads": 4, "head_dim": 8,
     "hidden_size": 32, "num_experts": 3}, "dense_leading_count": 0,
     "events": [{"name": event_name("expert", 1, 0, "gate_proj"), "shape": [1],
                 "block_id": 1, "value": i} for i in (1, 2)]},
    {"name": "dense-expert", "hparams": {"num_attention_heads": 4, "head_dim": 8,
     "hidden_size": 32, "num_experts": 3}, "dense_leading_count": 1,
     "events": [{"name": event_name("expert", 0, 0, "down_proj"), "shape": [1],
                 "block_id": 0, "value": 0}]},
    {"name": "expert-without-block", "hparams": {"num_attention_heads": 4, "head_dim": 8,
     "hidden_size": 32, "num_experts": 3}, "dense_leading_count": 0,
     "events": [{"name": event_name("expert", 0, 0, "up_proj"), "shape": [1],
                 "block_id": None, "value": 0}]},
    {"name": "zero-experts", "hparams": {"num_attention_heads": 4, "head_dim": 8,
     "hidden_size": 32, "num_experts": 0}, "dense_leading_count": 0,
     "events": [{"name": event_name("expert", 0, 0, "up_proj"), "shape": [1],
                 "block_id": 0, "value": 0}]},
])

shape_names = ["ordinary", "gate_bias", "gate_weight", "score_bias", "q_norm",
               "k_norm", "expert", "strange_expert"]
projections = ["gate_proj", "up_proj", "down_proj", "weird_proj"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hp = {"num_attention_heads": rng.choice([1, 2, 4, 8]),
              "head_dim": rng.choice([2, 4, 8, 16]),
              "hidden_size": rng.choice([4, 8, 16, 32]),
              "num_experts": rng.choice([1, 2, 3, 4])}
        dense = rng.randrange(0, 4)
        events = []
        for _ in range(rng.randrange(1, 8)):
            kind = rng.choice(shape_names)
            block = rng.randrange(0, 5)
            xid = rng.randrange(0, hp["num_experts"] + 1)
            events.append(make_event(rng, kind, block, hp, xid, rng.choice(projections)))
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hp,
                      "dense_leading_count": dense, "events": events})

for case in cases:
    model = scope["ReferenceBeamModel"]()
    model.hparams = case["hparams"]
    model._n_dense_lead = case["dense_leading_count"]
    model._experts = {}
    outputs = []
    expected_error = None
    try:
        for event in case["events"]:
            bid = event["block_id"]
            data = Tensor(event["value"], event["shape"])
            for name, result in (source_method(model, data, event["name"], bid) or ()):
                outputs.append({"name": name, "data": result.value})
    except Exception as error:
        expected_error = str(error)
    case["expected_outputs"] = outputs
    case["expected_error"] = expected_error

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Beam modify_tensors streams from b13726 source")

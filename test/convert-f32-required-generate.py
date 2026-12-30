#!/usr/bin/env python3
"""Execute b13726 ModelBase._tensor_requires_f32 over architecture/name shapes."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

import gguf

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("match_model_tensor_name", "_tensor_requires_f32")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

f32_types = ["FFN_GATE_INP", "FFN_GATE_INP_SHEXP", "POS_EMBD", "TOKEN_TYPES",
             "SSM_CONV1D", "SHORTCONV_CONV", "TIME_MIX_FIRST", "TIME_MIX_W1",
             "TIME_MIX_W2", "TIME_MIX_DECAY_W1", "TIME_MIX_DECAY_W2",
             "TIME_MIX_LERP_FUSED", "POSNET_NORM1", "POSNET_NORM2", "V_ENC_EMBD_POS",
             "A_ENC_EMBD_POS", "ALTUP_CORRECT_COEF", "ALTUP_PREDICT_COEF",
             "SSM_CONV1D_Q", "SSM_CONV1D_K", "SSM_CONV1D_V", "INDEXER_PROJ"]
cases = []
for architecture in gguf.MODEL_ARCH.__members__:
    arch = gguf.MODEL_ARCH[architecture]
    for tensor_name in f32_types:
        key = gguf.MODEL_TENSOR[tensor_name]
        if key not in gguf.MODEL_TENSORS[arch]:
            continue
        template = gguf.TENSOR_NAMES[key]
        bid = 0 if "{bid}" in template else None
        name = template.format(bid=bid) + ".weight"
        cases.append({"name": f"canonical-{architecture}-{tensor_name}",
                      "architecture": architecture, "new_name": name, "bid": bid, "n_dims": 2})
    for new_name, bid, n_dims in [("blk.0.attn_q.weight", 0, 2),
                                  ("blk.0.attn_norm.weight", 0, 2),
                                  ("blk.0.attn_q.lora_a", 0, 2),
                                  ("blk.0.attn_q.lora_b", 0, 3),
                                  ("blk.0.attn_q.adapter.weight", 0, 2),
                                  ("token_embd.weight", None, 2),
                                  ("not-a-weight", None, 2),
                                  ("blk.0.attn_q.weight", 0, 1)]:
        cases.append({"name": f"shape-{architecture}-{new_name}-{n_dims}",
                      "architecture": architecture, "new_name": new_name,
                      "bid": bid, "n_dims": n_dims})
rng = random.Random(507720)
architectures = list(gguf.MODEL_ARCH.__members__)
for seed in range(512):
    architecture = rng.choice(architectures)
    bid = rng.choice([None, 0, 1, 3])
    name = rng.choice(["blk.0.attn_q.weight", "blk.1.ffn_up.weight", "token_embd.weight",
                       "blk.0.attn_norm.weight", "blk.2.ssm_conv1d.weight",
                       f"random.{seed}.weight", f"random.{seed}.adapter"])
    cases.append({"name": f"seed-{seed}", "architecture": architecture,
                  "new_name": name, "bid": bid, "n_dims": rng.randrange(5)})

for case in cases:
    instance = scope["Reference"]()
    instance.model_arch = gguf.MODEL_ARCH[case["architecture"]]
    case["expected"] = instance._tensor_requires_f32(
        case["new_name"], case["bid"], case["n_dims"])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase F32-required cases from b13726")

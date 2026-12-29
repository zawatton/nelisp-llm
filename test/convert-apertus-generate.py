#!/usr/bin/env python3
"""Execute the exact b13726 Apertus xIELU tensor routing method."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/apertus.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ApertusModel")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
              and n.name == "modify_tensors")
method.decorator_list = []
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)
source_method = scope["modify_tensors"]

suffixes = ["alpha_n", "alpha_p", "beta", "eps"]
hand = [
    (1, [("alpha_n", 0, 0.25)]),
    (2, [("beta", 1, 1.5), ("beta", 0, -2.0)]),
    (3, [("eps", 2, 0.01), ("eps", 0, 0.02), ("eps", 1, 0.03)]),
    (3, [("alpha_n", 0, 1), ("alpha_n", 0, 2), ("alpha_n", 2, 3)]),
    (2, [("alpha_n", 1, 4), ("beta", 0, 5), ("alpha_n", 0, 6),
         ("beta", 1, 7), ("eps", 0, 8)]),
    (4, [("alpha_p", i, (i - 2) / 8) for i in [3, 1, 0, 2]]),
]
cases = [(f"hand-{i}", n, events) for i, (n, events) in enumerate(hand)]

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(16):
        n_layers = rng.randrange(1, 9)
        events = []
        # Vary whether this stream is complete, sparse, duplicate-heavy, or
        # interleaves several parameter families.
        mode = rng.randrange(4)
        kinds = rng.sample(suffixes, rng.randrange(1, 5))
        if mode == 0:
            for kind in kinds:
                for layer in range(n_layers):
                    events.append((kind, layer, rng.uniform(-3.0, 3.0)))
        elif mode == 1:
            for _ in range(rng.randrange(0, n_layers * 3 + 1)):
                events.append((rng.choice(kinds), rng.randrange(n_layers),
                               rng.uniform(-3.0, 3.0)))
        elif mode == 2:
            for kind in kinds:
                events.append((kind, 0, rng.uniform(-3.0, 3.0)))
                events.extend((kind, layer, rng.uniform(-3.0, 3.0))
                              for layer in range(1, n_layers))
                events.append((kind, 0, rng.uniform(-3.0, 3.0)))
        else:
            events = [(rng.choice(suffixes), rng.randrange(n_layers),
                       rng.choice([-1.0, 0.0, 0.5, 2.0]))
                      for _ in range(rng.randrange(1, n_layers * 5 + 1))]
        rng.shuffle(events)
        cases.append((f"seed-{seed}-{trial}", n_layers, events))

results = []
class Scalar:
    def __init__(self, value):
        self.value = value
    def to(self, _device):
        return self
    def float(self):
        self.value = float(self.value)
        return self
    def item(self):
        return self.value

class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

for name, n_layers, events in cases:
    calls = []
    model = type("Model", (), {})()
    model.hparams = {"num_hidden_layers": n_layers}
    model.gguf_writer = Writer()
    model._alpha_n = {}
    model._alpha_p = {}
    model._beta = {}
    model._eps = {}
    for kind, block_id, value in events:
        list(source_method(model, Scalar(value), f"model.layers.{block_id}.act_fn.{kind}", block_id))
    results.append({"name": name, "layer_count": n_layers,
                    "events": [[f"model.layers.{bid}.act_fn.{kind}", value, bid]
                               for kind, bid, value in events],
                    "operations": calls})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Apertus xIELU stream cases from b13726 source")

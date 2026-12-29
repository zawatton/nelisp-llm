#!/usr/bin/env python3
"""Extract ModelBase.add_prefix_to_filename from b13726 and generate cases."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ModelBase")
method = next(node for node in base.body
              if isinstance(node, ast.FunctionDef) and node.name == "add_prefix_to_filename")
method.decorator_list = []
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
namespace = {"Path": Path}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
reference = namespace["add_prefix_to_filename"]

hand = ["model.gguf", "model", ".hidden", ".hidden.gguf", "foo.", "foo..",
        "..foo", "...", "a.tar.gz", "dir/model.gguf", "./model.gguf",
        "models//nested/model.bin", "a.b/c.d", "/absolute/model.gguf",
        "../model.safetensors", "model.with.many.parts", "é模型.gguf",
        "folder.with.dot/model", "folder.with.dot/model.part.gguf"]
hand += [f"m{i}.gguf" for i in range(44)]
cases = [("hand", path, "prefix-") for path in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        dirs = ["".join(rng.choice("abc._-") for _ in range(rng.randrange(1, 8)))
                for _ in range(rng.randrange(0, 4))]
        name = "".join(rng.choice("abcXYZ012._-") for _ in range(rng.randrange(1, 16)))
        path = "/".join([*dirs, name])
        if not Path(path).name:
            path += "file"
        prefix = rng.choice(["", "x", "model-", "ple-", "_", "🜁"])
        cases.append((f"seed-{seed}", path, prefix))

out = []
for source, path, prefix in cases:
    try:
        expected = str(reference(None, Path(path), prefix))
    except Exception as error:
        raise RuntimeError(f"reference failed for {path!r} from {source}") from error
    out.append({"source": source, "path": path, "prefix": prefix, "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} filename prefix cases from b13726")

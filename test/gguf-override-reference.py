#!/usr/bin/env python3
"""Record --override-kv acceptance from llama.cpp b13726."""
import json
import subprocess

cases = [
    "x=int:7", "x=int:-7tail", "x=int:  +12z", "x=int:no", "x=float:2.5",
    "x=float:1.25tail", "x=float:no", "x=float:inf", "x=float:nan",
    "x=bool:true", "x=bool:false", "x=bool:True", "x=str:", "x=str:hello",
    "=int:4", "x=int:1=tail", "x=INT:1", "x=wat:1", "x=bool:1", "x=int",
    "x="
]
# Keep specs as data so each behavior is observed from the executable.
cases = [x for x in cases if x]
cases += ["x=int:" + "1" * 128, "x=str:" + "s" * 127, "x=str:" + "s" * 128]
cases += ['"x=str:a,b"', 'x=str:a,"y=int:8"', 'x=str:a"b']
rows = []
for spec in cases:
    result = subprocess.run([
        "/tmp/llama-ref/build/bin/llama-quantize", "--override-kv", spec
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rows.append({"spec": spec, "accepted": "string_parse_kv_override:" not in result.stdout})
with open("test/fixtures/gguf-override-reference.json", "w") as out:
    json.dump(rows, out, indent=2)
    out.write("\n")
print(f"recorded {len(rows)} b13726 override parser cases")

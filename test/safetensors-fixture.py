#!/usr/bin/env python3
"""Write tiny safetensors shards and a Hugging Face index."""
import json
import struct
from pathlib import Path

root = Path("/tmp/gguf-safetensors")
root.mkdir(exist_ok=True)

def write(path, header, data):
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

write(root / "model-00001-of-00002.safetensors",
      {"first.weight": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
       "__metadata__": {"format": "pt"}}, bytes([0, 1, 127, 255]))
write(root / "model-00002-of-00002.safetensors",
      {"second.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
      bytes.fromhex("003800bc"))
(root / "model.safetensors.index.json").write_text(json.dumps({
    "metadata": {"total_size": 8},
    "weight_map": {"first.weight": "model-00001-of-00002.safetensors",
                   "second.weight": "model-00002-of-00002.safetensors"}}, indent=2))
print("wrote two tiny safetensors shards and index")

#!/usr/bin/env python3
"""Generate safetensors validation cases and record safetensors.safe_open results."""
import json
import struct
import sys
from pathlib import Path

from safetensors import safe_open


root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
results = []


def add(name, dtype, shape, start, end, payload):
    """Write a raw tensor descriptor and capture the installed reader verdict."""
    path = root / f"{name}.safetensors"
    header = json.dumps({"x": {"dtype": dtype, "shape": shape,
                               "data_offsets": [start, end]}},
                        separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    try:
        with safe_open(path, framework="np") as model:
            list(model.keys())
        accepted = True
    except Exception:
        accepted = False
    results.append({"name": name, "accepted": accepted})


def add_metadata(name, metadata):
    """Test safetensors metadata shape with the reference parser."""
    path = root / f"{name}.safetensors"
    header = json.dumps({"__metadata__": metadata,
                         "x": {"dtype": "U8", "shape": [1],
                               "data_offsets": [0, 1]}},
                        separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"0")
    try:
        with safe_open(path, framework="np") as model:
            list(model.keys())
        accepted = True
    except Exception:
        accepted = False
    results.append({"name": name, "accepted": accepted})


for group, width in ((("BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0",
                       "F8_E4M3FNUZ", "F8_E5M2FNUZ"), 1),
                     (("I16", "U16", "F16", "BF16"), 2),
                     (("I32", "U32", "F32"), 4),
                     (("I64", "U64", "F64", "C64"), 8)):
    for dtype in group:
        size = width * 2
        add("dtype-" + dtype.lower(), dtype, [2], 0, size, bytes(size))
for dtype, count, size in (("F4", 2, 1), ("F6_E2M3", 4, 3), ("F6_E3M2", 4, 3)):
    add("subbyte-" + dtype.lower(), dtype, [count], 0, size, bytes(size))
for name, dtype, shape, start, end, payload in (
        ("subbyte-partial-f4", "F4", [1], 0, 1, b"0"),
        ("subbyte-partial-f6", "F6_E2M3", [3], 0, 3, b"000"),
        ("shape-short", "F32", [1], 0, 3, b"123"),
        ("shape-long", "F32", [1], 0, 5, b"12345"),
        ("unknown-dtype", "NOPE", [1], 0, 4, b"1234"),
        ("negative-dimension", "F32", [-1], 0, 4, b"1234"),
        ("float-dimension", "F32", [1.0], 0, 4, b"1234"),
        ("gap", "U8", [1], 1, 2, b"12"),
        ("trailing-data", "U8", [1], 0, 1, b"12"),
        ("empty-tensor", "U8", [0], 0, 0, b"")):
    add(name, dtype, shape, start, end, payload)
path = root / "empty-before-value.safetensors"
header = json.dumps({"z": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
                     "x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}},
                    separators=(",", ":")).encode("utf-8")
path.write_bytes(struct.pack("<Q", len(header)) + header + b"1")
try:
    with safe_open(path, framework="np") as model:
        list(model.keys())
    accepted = True
except Exception:
    accepted = False
results.append({"name": "empty-before-value", "accepted": accepted})
path = root / "overlap.safetensors"
header = json.dumps({"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
                     "b": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}},
                    separators=(",", ":")).encode("utf-8")
path.write_bytes(struct.pack("<Q", len(header)) + header + b"12")
try:
    with safe_open(path, framework="np") as model:
        list(model.keys())
    accepted = True
except Exception:
    accepted = False
results.append({"name": "overlap", "accepted": accepted})
for name, metadata in (("metadata-valid", {"format": "pt"}),
                       ("metadata-null", None), ("metadata-array", ["pt"]),
                       ("metadata-string", "pt"), ("metadata-number", {"format": 1})):
    add_metadata(name, metadata)
(root / "reference.json").write_text(json.dumps({"cases": results}, indent=2))
print(f"generated {len(results)} safetensors cases from safetensors.safe_open")

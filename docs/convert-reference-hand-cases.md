# Hand reference cases: conversion options and safetensors headers

The split-size table in [convert-split-hand-cases.md](convert-split-hand-cases.md)
contains 71 hand cases for the reference `--split-max-size` option. The table
below lists 60 hand-selected safetensors index/header test cases (the fixed
reference cases plus the first seeded cases). Expected values come from the
b13726 `ModelBase.index_local_tensors` generator; each row was compared by
`convert-index-test.el` on Emacs and NeLisp before this page is generated.

| # | Case | Header tensors (name, dtype, shape) | b13726 / Lisp comparison |
| ---: | --- | --- | --- |
| 1 | `empty` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 2 | `single-flat` | `w` F64 [2, 2] | pass (same tensor order/data: 1 tensor(s)) |
| 3 | `single-mistral` | `b` I64 [2]; `w` F64 [2, 2] | pass (same tensor order/data: 2 tensor(s)) |
| 4 | `two-flat-parts` | `a` F64 [2]; `b` I64 [2] | pass (same tensor order/data: 2 tensor(s)) |
| 5 | `index-valid` | `a` F64 [2]; `b` I64 [2] | pass (same tensor order/data: 2 tensor(s)) |
| 6 | `index-reorders-and-deduplicates-shards` | `a` F64 [2]; `b` I64 [2] | pass (same tensor order/data: 2 tensor(s)) |
| 7 | `index-extra-tensor` | error path | pass (same error: `Mismatch between weight map and model parts for tensor names:
Missing tensors: []
Extra tensors: ['extra']`) |
| 8 | `index-missing-tensor` | error path | pass (same error: `Missing or incomplete model files: ['model-1.safetensors']
Missing tensors: ['missing']`) |
| 9 | `index-wrong-map-type` | error path | pass (same error: `Can't load 'weight_map' from 'model.safetensors.index.json'`) |
| 10 | `duplicate-across-parts` | error path | pass (same error: `Duplicate tensor ''dup'' found in ''model-2.safetensors''`) |
| 11 | `mistral-ignores-index` | `a` F64 [2] | pass (same tensor order/data: 1 tensor(s)) |
| 12 | `index-empty-map` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 13 | `seed-0-case-0` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 14 | `seed-0-case-1` | error path | pass (same error: `Duplicate tensor ''tensor-0-1-4'' found in ''weights-00001.safetensors''`) |
| 15 | `seed-0-case-2` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 16 | `seed-0-case-3` | `tensor-0-3-0` BF16 [1]; `tensor-0-3-2` F32 [1, 2]; `tensor-0-3-5` I64 []; … 1 more | pass (same tensor order/data: 4 tensor(s)) |
| 17 | `seed-0-case-4` | error path | pass (same error: `Duplicate tensor ''tensor-0-4-1'' found in ''weights-00001.safetensors''`) |
| 18 | `seed-0-case-5` | error path | pass (same error: `Duplicate tensor ''tensor-0-5-5'' found in ''model-00001.safetensors''`) |
| 19 | `seed-0-case-6` | `tensor-0-6-0` BOOL [2, 2]; `tensor-0-6-1` F8_E4M3 [1, 2, 1]; `tensor-0-6-3` BF16 [1]; … 1 more | pass (same tensor order/data: 4 tensor(s)) |
| 20 | `seed-0-case-7` | `tensor-0-7-0` I8 [1, 2, 1]; `tensor-0-7-1` BOOL []; `tensor-0-7-4` BF16 [1, 2] | pass (same tensor order/data: 3 tensor(s)) |
| 21 | `seed-0-case-8` | `tensor-0-8-0` U8 [] | pass (same tensor order/data: 1 tensor(s)) |
| 22 | `seed-0-case-9` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 23 | `seed-0-case-10` | `tensor-0-10-0` I8 [2] | pass (same tensor order/data: 1 tensor(s)) |
| 24 | `seed-0-case-11` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 25 | `seed-1-case-0` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 26 | `seed-1-case-1` | error path | pass (same error: `Duplicate tensor ''tensor-1-1-0'' found in ''consolidated-00002.safetensors''`) |
| 27 | `seed-1-case-2` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 28 | `seed-1-case-3` | `tensor-1-3-0` BOOL [2] | pass (same tensor order/data: 1 tensor(s)) |
| 29 | `seed-1-case-4` | error path | pass (same error: `Duplicate tensor ''tensor-1-4-0'' found in ''model-00003.safetensors''`) |
| 30 | `seed-1-case-5` | error path | pass (same error: `Duplicate tensor ''tensor-1-5-3'' found in ''weights-00001.safetensors''`) |
| 31 | `seed-1-case-6` | error path | pass (same error: `Duplicate tensor ''tensor-1-6-1'' found in ''consolidated-00001.safetensors''`) |
| 32 | `seed-1-case-7` | `tensor-1-7-0` F64 [1, 2, 1]; `tensor-1-7-2` U8 [2]; `tensor-1-7-3` I8 [1, 2]; … 1 more | pass (same tensor order/data: 4 tensor(s)) |
| 33 | `seed-1-case-8` | `tensor-1-8-0` I32 []; `tensor-1-8-1` F64 [1] | pass (same tensor order/data: 2 tensor(s)) |
| 34 | `seed-1-case-9` | `tensor-1-9-0` F32 [1]; `tensor-1-9-1` I32 [2]; `tensor-1-9-2` F64 [1, 2] | pass (same tensor order/data: 3 tensor(s)) |
| 35 | `seed-1-case-10` | error path | pass (same error: `Duplicate tensor ''tensor-1-10-4'' found in ''weights-00001.safetensors''`) |
| 36 | `seed-1-case-11` | `tensor-1-11-3` F16 [1] | pass (same tensor order/data: 1 tensor(s)) |
| 37 | `seed-2-case-0` | `tensor-2-0-0` BOOL [] | pass (same tensor order/data: 1 tensor(s)) |
| 38 | `seed-2-case-1` | `tensor-2-1-4` BF16 [1, 2, 1] | pass (same tensor order/data: 1 tensor(s)) |
| 39 | `seed-2-case-2` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 40 | `seed-2-case-3` | error path | pass (same error: `Duplicate tensor ''tensor-2-3-2'' found in ''consolidated-00001.safetensors''`) |
| 41 | `seed-2-case-4` | error path | pass (same error: `Duplicate tensor ''tensor-2-4-6'' found in ''consolidated-00001.safetensors''`) |
| 42 | `seed-2-case-5` | error path | pass (same error: `Duplicate tensor ''tensor-2-5-2'' found in ''weights-00001.safetensors''`) |
| 43 | `seed-2-case-6` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 44 | `seed-2-case-7` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 45 | `seed-2-case-8` | `tensor-2-8-1` I16 [2] | pass (same tensor order/data: 1 tensor(s)) |
| 46 | `seed-2-case-9` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 47 | `seed-2-case-10` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 48 | `seed-2-case-11` | `tensor-2-11-1` I32 [1, 2, 1]; `tensor-2-11-4` F8_E4M3 [1, 2] | pass (same tensor order/data: 2 tensor(s)) |
| 49 | `seed-3-case-0` | `tensor-3-0-1` U8 [2] | pass (same tensor order/data: 1 tensor(s)) |
| 50 | `seed-3-case-1` | error path | pass (same error: `Duplicate tensor ''tensor-3-1-1'' found in ''weights-00001.safetensors''`) |
| 51 | `seed-3-case-2` | `tensor-3-2-0` I32 [2]; `tensor-3-2-1` F64 [1, 2]; `tensor-3-2-2` I64 [2, 2] | pass (same tensor order/data: 3 tensor(s)) |
| 52 | `seed-3-case-3` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 53 | `seed-3-case-4` | error path | pass (same error: `Duplicate tensor ''tensor-3-4-6'' found in ''weights-00001.safetensors''`) |
| 54 | `seed-3-case-5` | empty header | pass (same tensor order/data: 0 tensor(s)) |
| 55 | `seed-3-case-6` | error path | pass (same error: `Duplicate tensor ''tensor-3-6-0'' found in ''consolidated-00001.safetensors''`) |
| 56 | `seed-3-case-7` | error path | pass (same error: `Duplicate tensor ''tensor-3-7-0'' found in ''consolidated-00001.safetensors''`) |
| 57 | `seed-3-case-8` | error path | pass (same error: `Duplicate tensor ''tensor-3-8-1'' found in ''consolidated-00001.safetensors''`) |
| 58 | `seed-3-case-9` | `tensor-3-9-0` I8 [1, 2] | pass (same tensor order/data: 1 tensor(s)) |
| 59 | `seed-3-case-10` | `tensor-3-10-0` F8_E4M3 [2, 2] | pass (same tensor order/data: 1 tensor(s)) |
| 60 | `seed-3-case-11` | `tensor-3-11-0` F8_E4M3 [1, 2, 1] | pass (same tensor order/data: 1 tensor(s)) |

#!/usr/bin/env python3
"""Run raw-f32 encoder comparisons across many seeds and block counts."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
script = root / "test/quant-encode-reference.py"
types = ("q4_0 q4_1 q5_0 q5_1 q1_0 q2_0 f8_e4m3 mxfp4 nvfp4 tq2_0 tq1_0 "
         "ptq1_0 iq3_xxs iq3_s iq4_nl iq4_xs q8_K q2_K q8_0 q8_1 q3_K q4_K q5_K q6_K").split()
seeds = (1, 7, 33, 4099, 2581)
failed = 0
passed = 0
for seed in seeds:
    blocks = 1 + seed % 11
    for kind in types:
        env = os.environ.copy()
        env.update(QUANT_ENCODER_SEED=str(seed), QUANT_ENCODER_BLOCKS=str(blocks),
                   QUANT_ENCODER_FILTER=kind)
        run = subprocess.run([sys.executable, str(script)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True)
        if run.returncode:
            lines = run.stdout.splitlines()
            detail = next((line for line in reversed(lines)
                           if "seed=" in line and ("byte=" in line or "Error:" in line)),
                          f"exit={run.returncode}")
            print(f"FAIL seed={seed} blocks={blocks} type={kind}: {detail}")
            failed += 1
        else:
            passed += 1
print(f"ENCODER RANDOM SUMMARY seeds={len(seeds)} types={len(types)} pass={passed} fail={failed}")
sys.exit(bool(failed))

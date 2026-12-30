#!/usr/bin/env python3
"""Compare tensor quality scoring with the b13726 float32 formula."""
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
static float corr_error(float x) {
  if (!std::isfinite(x)) return 0.0f;
  return 1.0f-std::abs(std::clamp(x,-1.0f,1.0f));
}
static float score(float energy,float h,float l2,float cos,float pcc,bool wce) {
  constexpr float eps=1e-12f;
  float hn=std::isfinite(h)?std::clamp(h,0.0f,100.0f):100.0f;
  float concentration=1.0f-hn/100.0f;
  float en=std::isfinite(energy)?std::max(0.0f,energy):0.0f;
  float dist=std::isfinite(l2)?std::max(0.0f,l2):0.0f;
  float rel=dist/(std::sqrt(en)+eps);
  float density=rel/(1.0f+rel);
  float fragility=0.5f*(corr_error(cos)+corr_error(pcc));
  return wce?0.75f*concentration+0.15f*density+0.10f*fragility
            :0.40f*concentration+0.35f*density+0.25f*fragility;
}
int main(){int n;std::cin>>n;while(n--){float e,h,l,c,p;int w;std::cin>>e>>h>>l>>c>>p>>w;float s=score(e,h,l,c,p,w);uint32_t u;std::memcpy(&u,&s,4);std::cout<<u<<'\n';}}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = [
    ((0.0, 0.0, 0.0, 1.0, 1.0), False),
    ((1.0, 50.0, 0.0, 0.0, 0.0), False),
    ((1.0, 50.0, 0.0, 0.0, 0.0), True),
    ((4.0, 100.0, 2.0, -1.0, 1.0), False),
    ((4.0, -50.0, -2.0, 2.0, -2.0), True),
]
for seed in (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4,
             5, 7, 17, 33, 64, 100, 4099, 2581, 918273, 314159,
             271828, 1234567, 8675309, 424242, 20250308):
    rng = random.Random(seed)
    for _ in range(40):
        cases.append(((f32(rng.uniform(-10.0, 1000.0)),
                       f32(rng.uniform(-150.0, 150.0)),
                       f32(rng.uniform(-20.0, 100.0)),
                       f32(rng.uniform(-2.0, 2.0)),
                       f32(rng.uniform(-2.0, 2.0))), bool(rng.randrange(2))))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-quality-") as temp:
    temp = Path(temp)
    cpp = temp / "quality.cpp"
    exe = temp / "quality"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-ffp-contract=off", str(cpp), "-o", str(exe)], check=True)
    payload = [str(len(cases))]
    for stats, wce in cases:
        payload.append(" ".join([*(repr(value) for value in stats), str(int(wce))]))
    expected = [int(item) for item in subprocess.run(
        [str(exe)], input="\n".join(payload)+"\n", text=True,
        stdout=subprocess.PIPE, check=True).stdout.splitlines()]
    forms = []
    for index, ((stats, wce), bits) in enumerate(zip(cases, expected)):
        target = struct.unpack("<f", struct.pack("<I", bits))[0]
        stat_form = " ".join(
            f":{key} (nl-llm-quantize--round-f32 {value!r})"
            for key, value in zip(("sum-sq", "h-norm", "l2-dist", "cossim", "pearson"), stats))
        forms.append(
            f"(let ((actual (nl-llm-quantize-target-quality-score "
            f"(list {stat_form}) {'t' if wce else 'nil'}))) "
            f"(unless (= actual {target!r}) "
            f"(error \"quality score case {index}: got=%S want={target!r}\" actual)))")
    runtime = [os.environ.get("EMACS", "emacs"), "-Q", "--batch",
               "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
               "-l", str(ROOT / "tools/quantize.el")]
    nelisp = [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
              "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
              "-l", str(ROOT / "tools/quantize.el")]
    for label, command in (("Emacs", runtime), ("NeLisp", nelisp)):
        for start in range(0, len(forms), 20):
            script = temp / f"quality-{label}-{start}.el"
            script.write_text(";;; -*- lexical-binding: t; -*-\n" +
                              "\n".join(forms[start:start + 20]) +
                              f'\n(princ "QUALITY SCORE PASS chunk={start//20 + 1}\\n")\n')
            subprocess.run(command + ["-l", str(script)], check=True)

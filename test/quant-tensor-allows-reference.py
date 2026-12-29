#!/usr/bin/env python3
"""Compare tensor_allows_quantization against the extracted b13726 function."""
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
source = (LLAMA / "src/src/llama-quant.cpp").read_text()

def extract_function(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for pos in range(brace, len(text)):
        depth += (text[pos] == "{") - (text[pos] == "}")
        if depth == 0:
            return text[start:pos + 1]
    raise RuntimeError("unterminated tensor_allows_quantization")

function = extract_function(source, "static bool tensor_allows_quantization(")
function = function.replace(
    "static bool tensor_allows_quantization(const llama_model_quantize_params * params, llm_arch arch, const ggml_tensor * tensor)",
    "static bool tensor_allows_quantization(bool only_copy, int arch, int n_dims, bool quantize_output_tensor, const std::string & name, const std::string & pos_name, const std::string & token_types_name)")
function = function.replace("params->only_copy", "only_copy")
function = function.replace("ggml_n_dims(tensor)", "n_dims")
function = function.replace("params->quantize_output_tensor", "quantize_output_tensor")
function = function.replace("    const std::string name = ggml_get_name(tensor);\n", "")
function = re.sub(r'LLM_TN\(arch\)\(LLM_TENSOR_POS_EMBD,\s*"weight"\)', "pos_name", function)
function = re.sub(r'LLM_TN\(arch\)\(LLM_TENSOR_TOKEN_TYPES,\s*"weight"\)', "token_types_name", function)
if "params->" in function or "ggml_n_dims(tensor)" in function or "LLM_TN(" in function:
    raise SystemExit("could not adapt exact b13726 eligibility function")
arch_names = ("other", "hy_v4_flash", "xing4_0", "raon1_mini", "vllm_decision2",
              "limite", "glm_loop", "inkling2", "inkling2_loop", "quark", "zaya1",
              "metis16", "kimi_k31", "glm5_next")
common = ("weight", "foo.weight", "attn_q.weight", "output.weight", "position_embd.weight",
          "pos_embed.weight", "token_types.weight", "module.position_embd.weight", "foo.bias")
excluded = (
    "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "engram_gate.weight",
    "altup", "laurel", "per_layer_model_proj", "ssm_conv1d", "shortconv.conv.weight",
    "attn_rel_b.weight", ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_",
    ".rel_pos", ".patch_embd", ".patch_merger", "a.rvq.codebook", "mm.a.code_embd",
    "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight",
    "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight",
    "time_mix_a1.weight", "time_mix_a2.weight", "time_mix_g1.weight", "time_mix_g2.weight",
    "time_mix_decay_w1.weight", "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight",
    "conv2d_spatial.weight", "conv_dw", "indexer.k_proj.weight", "indexer.q_proj.weight",
    "a.conv1d.", "a.gen.wav.quant.",
)
arch_specific = (
    "engram_kv_b.weight", "engram_hc_scale.weight", "indexer_compressor_ape.weight",
    "attn_gate.weight", "attn_ve_gate.weight", "mudd_", "loop_gate_x.weight",
    "_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight", ".loop_",
    "attn_value_res_x.weight", "ffn_router_x.weight", "cca_conv_grp.weight",
    "depth_mem_x.weight", "cont_x.weight", "stream_embd.weight", "attn_pass_lora.weight",
    "ffn_exp_embd.weight", "hc_x.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight",
    "indexer.proj.weight", "indexer_compressor_gate.weight", "ssm_f_a.weight",
    "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight", "ssm_beta.weight",
    "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight", "decision.x.weight",
)
cases = []
for arch in range(len(arch_names)):
    for name in common:
        for dims in (1, 2, 4):
            for only_copy in (0, 1):
                for quantize_output in (0, 1):
                    cases.append((arch, name, dims, only_copy, quantize_output,
                                  "pos_embed.weight", "token_types.weight"))
    for part in excluded + arch_specific:
        name = "layer." + part + ".weight"
        cases.append((arch, name, 2, 0, 0, "pos_embed.special", "token_types.special"))
    cases.extend((arch, name, 2, 0, 0, pos, token)
                 for name, pos, token in (("pos_embed.weight", "pos_embed.weight", "token_types.weight"),
                                          ("token_types.weight", "pos_embed.weight", "token_types.weight")))
rng = random.Random(301943)
for _ in range(3000):
    arch = rng.randrange(len(arch_names))
    base = rng.choice(common + excluded + arch_specific)
    if rng.randrange(3) == 0:
        name = base + ".weight"
    elif rng.randrange(2):
        name = "blk.3." + base
    else:
        name = "blk.3." + base + ".weight"
    cases.append((arch, name, rng.randrange(0, 5), rng.randrange(2), rng.randrange(2),
                  "pos_embed.weight", "token_types.weight"))
with tempfile.TemporaryDirectory(prefix="nl-quant-eligibility-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    helper = temp / "reference"
    cpp.write_text(
        '#include <iostream>\n#include <string>\n'
        "enum llm_arch { LLM_ARCH_OTHER=0, LLM_ARCH_HY_V4_FLASH=1, LLM_ARCH_XING4_0=2, LLM_ARCH_RAON1_MINI=3, LLM_ARCH_VLLM_DECISION2=4, LLM_ARCH_LIMITE=5, LLM_ARCH_GLM_LOOP=6, LLM_ARCH_INKLING2=7, LLM_ARCH_INKLING2_LOOP=8, LLM_ARCH_QUARK=9, LLM_ARCH_ZAYA1=10, LLM_ARCH_METIS16=11, LLM_ARCH_KIMI_K31=12, LLM_ARCH_GLM5_NEXT=13 };\n"
        "enum { LLM_TENSOR_POS_EMBD=0, LLM_TENSOR_TOKEN_TYPES=1 };\n"
        + function + "\n"
        "int main() { int arch,dims,copy,out; std::string name,pos,token; while (std::cin >> arch >> dims >> copy >> out >> name >> pos >> token) std::cout << tensor_allows_quantization(copy,arch,dims,out,name,pos,token) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(helper)], check=True)
    request = "".join(f"{arch} {dims} {copy} {out} {name} {pos} {token}\n"
                     for arch, name, dims, copy, out, pos, token in cases)
    expected = subprocess.run([str(helper)], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("b13726 returned the wrong number of tensor eligibility results")
    forms = []
    for case, out in zip(cases, expected):
        arch, name, dims, copy, output, pos, token = case
        forms.append(
            f"(unless (eq (nl-llm-quantize-tensor-allows-quantization {json.dumps(name)} {dims} '{arch_names[arch]} {'t' if copy else 'nil'} {'t' if output else 'nil'} {json.dumps(pos)} {json.dumps(token)}) {'t' if int(out) else 'nil'}) "
            f"(error \"eligibility arch=%s dims=%d copy=%S output=%S name=%s expected={out}\" '{arch_names[arch]} {dims} {'t' if copy else 'nil'} {'t' if output else 'nil'} {json.dumps(name)}))")
    scripts = []
    for offset in range(0, len(forms), 500):
        script = temp / f"test-{offset // 500}.el"
        script.write_text("\n".join([";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"] + forms[offset:offset + 500]) + "\n")
        scripts.append(script)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + [arg for script in scripts for arg in ("-l", str(script))], check=True)
    print(f"tensor eligibility PASS cases={len(cases)} per runtime")

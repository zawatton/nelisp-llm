#!/usr/bin/env python3
"""Byte-compare complete GGUF quantizations with the pinned b13726 CLI."""
import ctypes
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
BIN = LLAMA / "build/bin"
QUANT = BIN / "llama-quantize"
SEED = int(os.environ.get("QUANT_WHOLE_SEED", "923441"))
rng = random.Random(SEED)

FTYPES = ("Q1_0", "Q2_0", "Q4_0", "Q4_1", "MXFP4_MOE", "Q5_0", "Q5_1",
          "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ1_S", "IQ1_M", "TQ1_0",
          "TQ2_0", "PTQ1_0", "Q2_K", "Q2_K_S", "IQ3_XXS", "IQ3_S", "IQ3_M",
          "Q3_K", "IQ3_XS", "Q3_K_S", "Q3_K_M", "Q3_K_L", "IQ4_NL", "IQ4_XS",
          "Q4_K", "Q4_K_S", "Q4_K_M", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K",
          "Q8_0", "F16", "BF16", "F32", "COPY")


def u32(x): return struct.pack("<I", x)
def u64(x): return struct.pack("<Q", x)
def ggstr(s):
    data = s.encode("utf-8")
    return u64(len(data)) + data

def kv(name, kind, payload): return ggstr(name) + u32(kind) + payload

def make_model(path, source_type, with_output=True, architecture="llama", moe=False):
    # Intentionally shuffled: llama's custom weights_map comparator defines output order.
    dims = [("blk.1.ffn_down.weight", [256, 2]),
            ("token_embd.weight", [256, 2]),
            ("blk.0.ffn_down.weight", [256, 2]),
            ("output_norm.weight", [256])]
    if with_output:
        dims.insert(1, ("output.weight", [48, 256]))
    if moe:
        # Keep a small but valid two-expert FFN while retaining all three
        # expert tensor roles used by the MXFP4_MOE dispatcher.
        dims.extend([("blk.0.ffn_gate_exps.weight", [256, 32, 2]),
                     ("blk.0.ffn_up_exps.weight", [256, 32, 2]),
                     ("blk.0.ffn_down_exps.weight", [32, 256, 2])])
    # GGUF values use little-endian f32, IEEE f16, or the bfloat16 high word.
    type_id = {"F32": 0, "F16": 1, "BF16": 30}[source_type]
    metadata = [kv("general.architecture", 8, ggstr(architecture)),
                kv("general.name", 8, ggstr(f"quant-diff-{SEED}")),
                kv(f"{architecture}.block_count", 4, u32(2)),
                kv(f"{architecture}.context_length", 4, u32(128)),
                kv(f"{architecture}.embedding_length", 4, u32(256)),
                kv(f"{architecture}.feed_forward_length", 4, u32(32 if moe else 256)),
                kv(f"{architecture}.attention.head_count", 4, u32(4)),
                kv(f"{architecture}.attention.head_count_kv", 4, u32(4)),
                kv(f"{architecture}.rope.dimension_count", 4, u32(64)),
                kv(f"{architecture}.attention.layer_norm_rms_epsilon", 6,
                   struct.pack("<f", 1.0e-5))]
    if moe:
        metadata += [kv(f"{architecture}.expert_count", 4, u32(2)),
                     kv(f"{architecture}.expert_used_count", 4, u32(1))]
    entries, payload_blobs, offset = [], [], 0
    for name, shape in dims:
        count = 1
        for d in shape: count *= d
        floats = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1.5, 1.5)))[0]
                  for _ in range(count)]
        if source_type == "F32": data = struct.pack("<" + "f" * count, *floats)
        elif source_type == "F16": data = struct.pack("<" + "e" * count, *floats)
        else:
            data = b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                            for v in floats)
        entries.append(ggstr(name) + u32(len(shape)) + b"".join(u64(d) for d in shape)
                       + u32(type_id) + u64(offset))
        payload_blobs.append((offset, data))
        offset = (offset + len(data) + 31) // 32 * 32
    header = (b"GGUF" + u32(3) + u64(len(dims)) + u64(len(metadata))
              + b"".join(metadata) + b"".join(entries))
    data_start = (len(header) + 31) // 32 * 32
    payload = bytearray(offset)
    for at, data in payload_blobs: payload[at:at + len(data)] = data
    path.write_bytes(header + bytes(data_start - len(header)) + payload)
    return dims


def make_imatrix(path, dims):
    metadata = [kv("general.alignment", 4, u32(32)),
                kv("imatrix.chunk_count", 4, u32(1)),
                kv("imatrix.chunk_size", 4, u32(64)),
                kv("imatrix.datasets", 9, u32(8) + u64(1) + ggstr("whole-file-test"))]
    tables, payload, offset = [], bytearray(), 0
    for name, shape in dims:
        if len(shape) < 2: continue
        width = shape[0]
        experts = 1
        for dim in shape[2:]: experts *= dim
        weights = [struct.unpack("<f", struct.pack("<f", .25 + i / width))[0]
                   for i in range(width * experts)]
        for suffix, values in ((".in_sum2", weights), (".counts", [1.0])):
            key = name + suffix
            data = struct.pack("<" + "f" * len(values), *values)
            offset = (offset + 31) // 32 * 32
            tables.append(ggstr(key) + u32(1) + u64(len(values)) + u32(0) + u64(offset))
            if len(payload) < offset: payload += bytes(offset - len(payload))
            payload += data
            offset += len(data)
    header = b"GGUF" + u32(3) + u64(len(tables)) + u64(len(metadata)) + b"".join(metadata) + b"".join(tables)
    start = (len(header) + 31) // 32 * 32
    end = (len(payload) + 31) // 32 * 32
    payload += bytes(end - len(payload))
    path.write_bytes(header + bytes(start - len(header)) + payload)


def split_path(path):
    lib = ctypes.CDLL(str(BIN / "libllama.so"))
    function = lib.llama_split_path
    function.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                         ctypes.c_int32, ctypes.c_int32]
    function.restype = ctypes.c_int32
    prefix = str(path)[:-5] if str(path).endswith(".gguf") else str(path)
    buffer = ctypes.create_string_buffer(1024)
    if function(buffer, len(buffer), prefix.encode(), 0, 1) <= 0:
        raise RuntimeError("llama_split_path rejected a one-file output")
    return Path(buffer.value.decode())


def run_reference(args):
    completed = subprocess.run([str(QUANT), *args], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    return completed.returncode == 0, completed.stderr


def main():
    if not QUANT.is_file(): raise SystemExit(f"missing pinned reference: {QUANT}")
    runtime_filter = os.environ.get("QUANT_WHOLE_RUNTIME", "both")
    selected = os.environ.get("QUANT_WHOLE_FILTER")
    selected_types = set(selected.split(",")) if selected else None
    ftypes = tuple(x for x in FTYPES if not selected_types or x in selected_types)
    cases = []
    with tempfile.TemporaryDirectory(prefix="nl-quant-whole-") as td:
        root = Path(td)
        forms = [";;; -*- lexical-binding: t; -*-", "(load "+json.dumps(str(ROOT / "tools/quantize.el"))+" nil t)"]
        case_id = 0
        full_matrix = os.environ.get("QUANT_WHOLE_SMOKE") != "1"
        model_shapes = ([(source, with_output, has_imatrix)
                         for source in ("F32", "F16", "BF16")
                         for with_output in (True, False)
                         for has_imatrix in (False, True)]
                        if full_matrix else [("F32", True, False),
                                             ("F32", True, True)])
        for ftype in ftypes:
            for source_type, with_output, has_imatrix in model_shapes:
                    model = root / f"in-{case_id}.gguf"
                    dims = make_model(model, source_type, with_output)
                    imatrix = root / f"imatrix-{case_id}.gguf"
                    make_imatrix(imatrix, dims)
                    expected = root / f"ref-{case_id}.gguf"
                    actual = root / f"ours-{case_id}.gguf"
                    common = ["--imatrix", str(imatrix)] if has_imatrix else []
                    ref_args = [*common, str(model), str(expected), ftype, "2"]
                    lisp_args = [*common, str(model), str(actual), ftype, "2"]
                    reference_ok, reference_error = run_reference(ref_args)
                    if reference_ok:
                        forms.append("(nl-llm-quantize-dispatch-command (list "
                                     + " ".join(json.dumps(a) for a in lisp_args) + "))")
                        cases.append((ftype, source_type, with_output, has_imatrix,
                                      expected, actual, None))
                    elif (has_imatrix
                          or "requires an imatrix" not in reference_error.lower()):
                        raise RuntimeError("llama-quantize failed: "
                                           + "\n".join(reference_error.splitlines()))
                    else:
                        # Some IQ formats are defined only with calibration
                        # weights.  Compare the Lisp command's rejection to
                        # the reference rejection instead of expecting a file.
                        marker = root / f"lisp-error-{case_id}"
                        forms.append(
                            "(unless (condition-case nil "
                            "(progn (nl-llm-quantize-dispatch-command (list "
                            + " ".join(json.dumps(a) for a in lisp_args)
                            + ")) nil) (error t)) "
                            f"(error \"Lisp accepted {ftype} without imatrix\")) "
                            f"(with-temp-file {json.dumps(str(marker))} (insert \"error\"))")
                        cases.append((ftype, source_type, with_output, has_imatrix,
                                      None, None, marker))
                    case_id += 1
        # Cover the command switches as real full-file runs, including the
        # source-order override and high-level metadata path.
        options = [
            ("--pure", "Q4_K_M"), ("--leave-output-tensor", "Q4_0"),
            ("--output-tensor-type", "F16", "Q4_0"),
            ("--output-tensor-type", "BF16", "Q4_0"),
            ("--token-embedding-type", "F16", "Q4_0"),
            ("--tensor-type", "blk.0.ffn_down.weight=Q5_K", "Q4_0"),
            ("--override-kv", "general.name=str:whole-file-override", "Q4_0"),
            ("--keep-split", "Q4_0"), ("--prune-layers", "1", "F16"),
        ]
        for j, option in enumerate(options):
            model = root / f"option-in-{j}.gguf"
            make_model(model, "F32", True)
            output = root / f"option-ref-{j}.gguf"
            actual = root / f"option-ours-{j}.gguf"
            flag_args = [*option[:-1], str(model), str(output), option[-1], "2"]
            lisp_args = [*option[:-1], str(model), str(actual), option[-1], "2"]
            reference_ok, reference_error = run_reference(flag_args)
            if not reference_ok:
                raise RuntimeError("llama-quantize option case failed: "
                                   + "\n".join(reference_error.splitlines()))
            forms.append(f"(nl-llm-quantize-dispatch-command (list "
                         + " ".join(json.dumps(a) for a in lisp_args) + "))")
            if "--keep-split" in option:
                output = split_path(output)
                actual = split_path(actual)
            cases.append(("options:" + " ".join(option), "F32", True, False,
                          output, actual, None))
        for j, architecture in enumerate(("qwen3", "gemma2")):
            model = root / f"architecture-in-{j}.gguf"
            make_model(model, "F32", True, architecture=architecture)
            expected = root / f"architecture-ref-{j}.gguf"
            actual = root / f"architecture-ours-{j}.gguf"
            reference_ok, reference_error = run_reference(
                [str(model), str(expected), "Q4_0", "2"])
            if not reference_ok:
                raise RuntimeError("llama-quantize architecture case failed: "
                                   + "\n".join(reference_error.splitlines()))
            forms.append("(nl-llm-quantize-dispatch-command (list "
                         + " ".join(json.dumps(a) for a in
                                    [str(model), str(actual), "Q4_0", "2"]) + "))")
            cases.append(("architecture:" + architecture, "F32", True, False,
                          expected, actual, None))
        moe_model = root / "moe-in.gguf"
        # The b13726 GGUF loader represents the Mistral/Mixtral family as llama.
        moe_dims = make_model(moe_model, "F32", True, architecture="llama", moe=True)
        moe_imatrix = root / "moe-imatrix.gguf"
        make_imatrix(moe_imatrix, moe_dims)
        moe_expected = root / "moe-ref.gguf"
        moe_actual = root / "moe-ours.gguf"
        reference_ok, reference_error = run_reference(
            ["--imatrix", str(moe_imatrix), str(moe_model),
             str(moe_expected), "MXFP4_MOE", "2"])
        if not reference_ok:
            raise RuntimeError("llama-quantize MoE case failed: "
                               + "\n".join(reference_error.splitlines()))
        forms.append("(nl-llm-quantize-dispatch-command (list "
                     + " ".join(json.dumps(a) for a in
                                ["--imatrix", str(moe_imatrix), str(moe_model),
                                 str(moe_actual), "MXFP4_MOE", "2"]) + "))")
        cases.append(("MXFP4_MOE MoE", "F32", True, True,
                      moe_expected, moe_actual, None))
        # Execute one in-process Lisp batch for each runtime and byte-compare
        # each entire output file, including metadata, tensor directory, padding,
        # offsets, and all payload bytes.
        script = root / "whole.el"
        script.write_text("\n".join(forms) + "\n")
        runtimes = [("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
                    ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch"])]
        for label, command in runtimes:
            if runtime_filter not in ("both", label.lower()): continue
            subprocess.run(command + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                      "-l", str(script)], check=True,
                           stdout=subprocess.DEVNULL)
            for ftype, source_type, has_output, has_imatrix, expected, actual, marker in cases:
                if marker:
                    if not marker.is_file() or marker.read_text() != "error":
                        raise SystemExit(f"{label} did not reject {ftype} without imatrix")
                    continue
                if not actual.is_file(): raise SystemExit(f"{label} did not write {actual}")
                result = subprocess.run(["cmp", "-s", str(expected), str(actual)])
                if result.returncode:
                    first = subprocess.run(["cmp", "-l", str(expected), str(actual)],
                                           text=True, stdout=subprocess.PIPE).stdout.splitlines()[:8]
                    raise SystemExit(f"{label} whole-file mismatch {ftype} source={source_type} output={has_output} imatrix={has_imatrix}: {first}")
            byte_files = sum(1 for _ftype, _source, _output, _imatrix,
                             _expected, _actual, marker in cases if marker is None)
            error_cases = len(cases) - byte_files
            print(f"{label} whole-file differential PASS byte_files={byte_files} "
                  f"required-imatrix-rejections={error_cases} seed={SEED}")

if __name__ == "__main__": main()

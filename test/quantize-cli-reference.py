#!/usr/bin/env python3
"""Exercise the Lisp quantize argv adapter against b13726's CLI source."""
import json
import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = LLAMA / "src/tools/quantize/quantize.cpp"
source = SOURCE.read_text()
reference_options = set(re.findall(r'strcmp\(argv\[arg_idx\], "(--[^"]+)"\)', source))
implemented_options = {
    "--leave-output-tensor", "--output-tensor-type", "--token-embedding-type",
    "--tensor-type", "--tensor-type-file", "--target-bpw", "--target-size",
    "--target-exclude", "--target-scoring", "--state-file", "--prune-layers",
    "--override-kv", "--dry-run", "--allow-requantize", "--pure", "--imatrix",
    "--include-weights", "--exclude-weights", "--keep-split", "--max-buffer-size",
}
assert reference_options == implemented_options, (reference_options - implemented_options,
                                                   implemented_options - reference_options)
quant_source = (LLAMA / "src/src/llama-quant.cpp").read_text()
if re.search(r"gguf_set_(?:val|kv).*probe|imatrix\.probe", quant_source):
    raise SystemExit("unexpected target-probe metadata writer in b13726 llama-quant.cpp")

def q(value):
    return json.dumps(value)

cases = []
def check(args, predicate, label, expects_error=False):
    cases.append((args, predicate, label, expects_error))

check(["model.gguf", "Q4_0"], '(equal (plist-get r :output) "ggml-model-Q4_0.gguf")', "direct ftype auto output")
check(["dir/model.gguf", "q4_k_m"], '(equal (plist-get r :output) "dir/ggml-model-Q4_K_M.gguf")', "direct ftype with directory")
check([r"C:\models\m.gguf", "Q4_0"], r'(equal (plist-get r :output) "C:\\models\\ggml-model-Q4_0.gguf")', "backslash path output")
check(["--keep-split", "dir/model.gguf", "Q4_0"], '(equal (plist-get r :output) "dir/ggml-model-Q4_0")', "direct ftype keep split")
check(["model.gguf", "out.gguf", "Q5_K_M"], '(equal (plist-get (plist-get r :ftype) :name) "Q5_K_M")', "explicit output and mix")
check(["--target-bpw", "4.2", "model.gguf", "out.gguf"], '(equal (plist-get (plist-get r :ftype) :name) "IQ4_XS")', "target bpw default type")
check(["--target-size", "10MiB", "model.gguf", "out.gguf"], '(equal (plist-get (plist-get r :ftype) :name) "F16")', "target size default type")
check(["--target-bpw", "4.2", "model.gguf", "out.gguf", "Q8_0", "8"], '(and (equal (plist-get (plist-get r :ftype) :name) "IQ4_XS") (= (plist-get (plist-get r :options) :threads) 8))', "target replaces explicit type and preserves threads")
check(["--target-scoring", "MEASURED", "--target-size", "1g", "model.gguf", "out.gguf"], '(equal (plist-get (plist-get r :options) :target-scoring) "measured")', "target scoring case-fold")
check(["--leave-output-tensor", "--output-tensor-type", "Q4_0", "--token-embedding-type", "F16", "model.gguf", "out.gguf", "Q4_K_M"], '(and (null (plist-get (plist-get r :options) :quantize-output)) (eq (plist-get (plist-get r :options) :output-tensor-type) \'q4_0) (eq (plist-get (plist-get r :options) :token-embedding-type) \'f16))', "tensor type flags")
check(["--tensor-type", "ATTN_Q=Q4_0", "--tensor-type", "ffn_down=Q5_K", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get r :overrides) \'(("attn_q" . q4_0) ("ffn_down" . q5_K)))', "ordered repeated tensor overrides")
check(["--prune-layers", "9,2,9,0", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get (plist-get r :options) :prune-layers) \'(0 2 9))', "prune sorted unique")
check(["--state-file", "model-state.bin", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get (plist-get r :options) :state-file) "model-state.bin")', "state path consumes value")
check(["--state-file", "--dry-run", "model.gguf", "out.gguf", "Q4_K_M"], '(and (equal (plist-get (plist-get r :options) :state-file) "") (plist-get (plist-get r :options) :dry-run))', "state path is optional")
check(["--override-kv", "a=int:1tail", "--override-kv", "b=bool:false", "--imatrix", "a.gguf", "--imatrix", "b.gguf", "model.gguf", "out.gguf", "Q4_K_M"], '(and (equal (plist-get (plist-get r :options) :kv-overrides) \'((:key "a" :type int :value 1) (:key "b" :type bool :value nil))) (equal (plist-get r :imatrix) "b.gguf"))', "typed KV overrides and last imatrix wins")
check(["--include-weights", "a", "--include-weights", "b", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get (plist-get r :options) :included-weights) \'("a" "b"))', "repeated include weights")
check(["--exclude-weights", "a", "--exclude-weights", "b", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get (plist-get r :options) :excluded-weights) \'("a" "b"))', "repeated exclude weights")
check(["--dry-run", "--allow-requantize", "--pure", "--keep-split", "--max-buffer-size", "17junk", "model.gguf", "out.gguf", "Q4_K_M"], '(and (plist-get (plist-get r :options) :dry-run) (plist-get (plist-get r :options) :allow-requantize) (plist-get (plist-get r :options) :pure) (plist-get (plist-get r :options) :keep-split) (= (plist-get (plist-get r :options) :max-buffer-size) (* 17 1048576)))', "switches and atoi max buffer")
check(["--target-exclude", "Q4_0,3,3", "model.gguf", "out.gguf", "Q4_K_M"], '(equal (plist-get (plist-get r :options) :target-exclude) \'(q4_0 q4_1))', "target exclusions")
check(["--target-bpw", "4.2", "--target-size", "3M", "model.gguf", "out.gguf"], "nil", "bpw size conflict", True)
check(["--target-scoring", "auto", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "scoring without target", True)
check(["--include-weights", "x", "--exclude-weights", "y", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "include exclude conflict", True)
check(["--prune-layers", "1,-2", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "negative prune id", True)
check(["--max-buffer-size", "0", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "zero buffer size", True)
check(["--not-a-quantize-option", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "unknown option", True)
check(["--imatrix", "model.gguf"], "nil", "missing output positional", True)
check(["model.gguf", "out.gguf"], "nil", "missing ftype", True)
check(["model.gguf", "out.gguf", "Q4_K_M", "oops"], "nil", "invalid thread count", True)
check(["--output-tensor-type", "bad", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "invalid output tensor type", True)
check(["--target-bpw", "nan", "model.gguf", "out.gguf"], "nil", "invalid target bpw", True)
check(["--target-size", "1PB", "model.gguf", "out.gguf"], "nil", "invalid target size unit", True)
check(["--override-kv", "a=wat:1", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "invalid KV type", True)
check(["--override-kv", "a=bool:True", "model.gguf", "out.gguf", "Q4_K_M"], "nil", "invalid KV boolean", True)
check(["--override-kv", "=" + "str:" + "x" * 128, "model.gguf", "out.gguf", "Q4_K_M"], "nil", "oversize KV string", True)

# Expand varied numeric/thread/input-name argument shapes to exercise CLI path.
for i, ftype in enumerate(("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_S", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "F16", "BF16", "F32", "COPY")):
    check([f"models/m{i}.gguf", ftype], f'(equal (plist-get (plist-get r :ftype) :name) "{ftype}")', f"direct {ftype}")
for i, suffix in enumerate(("b", "K", "KiB", "m", "MiB", "g", "GiB", "t", "TiB", "1.5MiB")):
    check(["--target-size", str(100 + i) + suffix, "in.gguf", "out.gguf"], '(equal (plist-get (plist-get r :ftype) :name) "F16")', f"target size unit {suffix}")
for i, thread in enumerate(("1", "2", "-3", "8tail", " 4", "0")):
    check(["in.gguf", f"out{i}.gguf", "Q4_K_M", thread], "(or (null (plist-get (plist-get r :options) :threads)) (integerp (plist-get (plist-get r :options) :threads)))", f"thread atoi prefix {thread}")

forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
for index, (args, predicate, label, expects_error) in enumerate(cases):
    call = f"(nl-llm-quantize-parse-command-line '({ ' '.join(q(arg) for arg in args) }))"
    if expects_error:
        form = f'(unless (condition-case nil (progn {call} nil) (error t)) (error "CLI case {index} accepted: {label}"))'
    else:
        form = f'(let ((r {call})) (unless {predicate} (error "CLI case {index} failed: {label}: %S" r)))'
    forms.append(form)

split_lib = ctypes.CDLL(str(LLAMA / "build/bin/libllama.so"))
split_path = split_lib.llama_split_path
split_path.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                       ctypes.c_int32, ctypes.c_int32]
split_path.restype = ctypes.c_int32
split_case_count = 0
for prefix in ("model", "dir/model", "/tmp/model-q4_0", "café/model.gguf", "x" * 180):
    for split_count in (1, 2, 3, 17, 100):
        for split_no in sorted({0, split_count // 2, split_count - 1}):
            buffer = ctypes.create_string_buffer(1024)
            written = split_path(buffer, len(buffer), prefix.encode(), split_no,
                                 split_count)
            if written <= 0:
                raise SystemExit("llama_split_path rejected test case")
            expected = buffer.value.decode()
            split_case_count += 1
            forms.append(
                f'(unless (equal (nl-llm-quantize--split-path {q(prefix)} '
                f'{split_no} {split_count}) {q(expected)}) '
                f'(error "llama_split_path case {split_case_count} mismatch"))')
for output in ("out.gguf", "out", "dir/out.gguf", "model-Q4_K_M", "x" * 180 + ".gguf"):
    prefix = output[:-5] if ".gguf" in output else output
    buffer = ctypes.create_string_buffer(1024)
    split_path(buffer, len(buffer), prefix.encode(), 0, 1)
    expected = buffer.value.decode()
    forms.append(
        f'(unless (equal (nl-llm-quantize--split-output-path {q(output)}) '
        f'{q(expected)}) (error "keep-split path mismatch for {output}"))')

forms.append(f'(princ "quantize CLI argv PASS hand-cases={len(cases)} source-options={len(reference_options)} split-path-cases={split_case_count}\\n")')
with tempfile.TemporaryDirectory(prefix="nl-quant-cli-") as directory:
    script = Path(directory) / "cli.el"
    script.write_text("\n".join(forms) + "\n")
    state_script = Path(directory) / "state-path.el"
    state_empty = Path(directory) / "state-empty"
    state_data = Path(directory) / "state-data"
    state_directory = Path(directory) / "state-directory"
    missing_parent = Path(directory) / "missing" / "state"
    state_empty.write_bytes(b"")
    state_data.write_bytes(b"checkpoint")
    state_directory.mkdir()
    state_script.write_text("\n".join((
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize-options)",
        f'(let ((path {q(str(Path(directory) / "state-created"))})) '
        ' (unless (and (equal (nl-llm-quantize-validate-state-file path) path) '
        '              (not (file-exists-p path))) '
        '   (error "absent state path preflight mismatch")))',
        f'(unless (equal (nl-llm-quantize-validate-state-file {q(str(state_empty))}) {q(str(state_empty))}) '
        '  (error "empty state file preflight mismatch"))',
        f'(unless (equal (nl-llm-quantize-validate-state-file {q(str(state_data))}) {q(str(state_data))}) '
        '  (error "existing state file preflight mismatch"))',
        f'(dolist (path (list {q(str(state_directory))} {q(str(missing_parent))})) '
        '  (unless (condition-case nil (progn (nl-llm-quantize-validate-state-file path) nil) '
        '            (file-error t) (error t)) '
        '    (error "invalid state path accepted: %s" path)))',
        '(princ "state-file path preflight PASS cases=5\\n")',
    )) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch"]),
    ):
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l",
                                  str(state_script)], check=True)

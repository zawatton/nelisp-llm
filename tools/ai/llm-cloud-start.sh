#!/usr/bin/env bash
# Reproducible CPU reference environment for nelisp-llm cloud tasks.
set -Eeuo pipefail

DIR=${1:-/tmp/llm}
DIR=$(mkdir -p "$DIR" && cd "$DIR" && pwd -P)
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"

fail() { printf 'llm-cloud-start: FAILED: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s ==\n' "$*"; }
run_logged() {
  local label=$1; shift
  local log="$LOG_DIR/$label.log"
  if ! python3 - "$log" "$@" <<'PY'
import ctypes
import os
import signal
import subprocess
import sys

log_path, *command = sys.argv[1:]
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER)")
with open(log_path, "wb") as log:
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    result = child.wait()
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break
sys.exit(result)
PY
  then
    tail -c 1800 "$log" >&2 || true
    fail "$label (full log: $log)"
  fi
}
clone_branch() {
  local url=$1 branch=$2 dst=$3
  if [ -e "$dst" ]; then
    [ -d "$dst/.git" ] || fail "$dst exists but is not a Git checkout"
    git -C "$dst" remote set-url origin "$url"
    run_logged "fetch-$(basename "$dst")" git -C "$dst" fetch --depth=1 origin "$branch"
    run_logged "checkout-$(basename "$dst")" git -C "$dst" checkout --detach FETCH_HEAD
  else
    run_logged "clone-$(basename "$dst")" git clone --depth=1 --branch "$branch" "$url" "$dst"
  fi
}

step 'Clone sibling repositories'
clone_branch https://github.com/zawatton/nelisp-llm.git feat/lora "$DIR/nelisp-llm"
clone_branch https://github.com/zawatton/nelisp-gpu.git main "$DIR/nelisp-gpu"
clone_branch https://github.com/zawatton/nelisp-photon.git master "$DIR/nelisp-photon"

ENV_FILE="$DIR/env.sh"
printf -v qdir '%q' "$DIR"
cat >"$ENV_FILE" <<EOF
# Source this file in a new shell after llm-cloud-start.sh.
if [ -r /tmp/nelisp-cloud/env ]; then . /tmp/nelisp-cloud/env; fi
export PATH=$qdir/tooldeps/cmake/data/bin:$qdir/tooldeps/bin:$qdir/nelisp/target:$qdir/nelisp-gpu/bin:$qdir/nelisp-photon/bin:\$PATH
export EMACS=\${EMACS:-emacs}
export TMPDIR=/tmp
ulimit -v 8388608 || { echo 'llm-cloud env: FAILED to set virtual-memory limit' >&2; return 1; }
EOF

step 'Reference llama.cpp CPU build'
if ! command -v cmake >/dev/null 2>&1; then
  command -v python3 >/dev/null 2>&1 || fail 'CMake is missing and python3 is unavailable for a user-local install'
  mkdir -p "$DIR/tooldeps"
  run_logged cmake-install python3 -m pip install --no-deps --target "$DIR/tooldeps" cmake
  PATH="$DIR/tooldeps/cmake/data/bin:$DIR/tooldeps/bin:$PATH"
  export PATH
fi
command -v cmake >/dev/null 2>&1 || fail 'CMake is unavailable after the user-local install'
LLAMA_DIR=/tmp/llama-ref
LLAMA_SRC="$LLAMA_DIR/src"
LLAMA_BUILD="$LLAMA_DIR/build"
LLAMA_BIN="$LLAMA_DIR/bin"
mkdir -p "$LLAMA_DIR"
if [ -e "$LLAMA_SRC" ]; then
  [ -d "$LLAMA_SRC/.git" ] || fail "$LLAMA_SRC exists but is not a Git checkout"
  git -C "$LLAMA_SRC" remote set-url origin https://github.com/ggml-org/llama.cpp.git
  run_logged llama-fetch git -C "$LLAMA_SRC" fetch --depth=1 origin tag b13726
  run_logged llama-checkout git -C "$LLAMA_SRC" checkout --detach b13726
else
  run_logged llama-clone git clone --depth=1 --branch b13726 https://github.com/ggml-org/llama.cpp.git "$LLAMA_SRC"
fi
[ -f "$LLAMA_SRC/LICENSE" ] && grep -qi 'MIT License' "$LLAMA_SRC/LICENSE" || fail 'llama.cpp b13726 MIT license check failed'
printf 'reference source: ggml-org/llama.cpp tag b13726 (MIT)\n'
mkdir -p "$LLAMA_BUILD" "$LLAMA_BIN"
run_logged llama-configure cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$LLAMA_BIN"
targets=(llama-cli llama-server llama-tokenize llama-quantize llama-bench llama-gguf test-grammar test-chat)
helpfile="$LOG_DIR/llama-targets.log"
cmake --build "$LLAMA_BUILD" --target help >"$helpfile" 2>&1 || fail 'querying CMake build targets'
selected=()
for target in "${targets[@]}"; do
  if grep -Eq "(^|[[:space:]])${target}([[:space:]]|$)" "$helpfile"; then selected+=("$target"); else printf 'llama.cpp target unavailable: %s\n' "$target"; fi
done
[ "${#selected[@]}" -gt 0 ] || fail 'no requested llama.cpp targets are available'
start=$(date +%s)
run_logged llama-build cmake --build "$LLAMA_BUILD" --target "${selected[@]}" --parallel 4
build_seconds=$(( $(date +%s) - start ))
for target in "${selected[@]}"; do
  built="$LLAMA_BUILD/bin/$target"
  [ -x "$built" ] || [ -x "$built.exe" ] || fail "built target missing from $LLAMA_BUILD/bin: $target"
  [ -x "$built" ] || built="$built.exe"
  cp "$built" "$LLAMA_BIN/$target"
done
cp -P "$LLAMA_BUILD"/bin/lib*.so* "$LLAMA_BIN/" 2>/dev/null || true
printf 'llama.cpp b13726 CPU build: %s seconds; targets: %s\n' "$build_seconds" "${selected[*]}"

step 'Small permissive GGUF availability'
MODEL_DIR="$DIR/models"
mkdir -p "$MODEL_DIR"
MODEL="$MODEL_DIR/smollm2-135m-instruct-q4_k_m.gguf"
MODEL_URL=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-GGUF/resolve/main/smollm2-135m-instruct-q4_k_m.gguf
if curl -IL --connect-timeout 8 --max-time 20 -fsS https://huggingface.co/ >/dev/null 2>&1; then
  if [ ! -s "$MODEL" ]; then
    tmp="$MODEL.part"
    rm -f "$tmp"
    if curl -fL --connect-timeout 10 --max-time 300 --retry 2 "$MODEL_URL" -o "$tmp" >"$LOG_DIR/model-download.log" 2>&1; then
      size=$(wc -c <"$tmp")
      if [ "$size" -lt 200000000 ]; then mv "$tmp" "$MODEL"; else rm -f "$tmp"; fail 'downloaded GGUF exceeded 200 MB'; fi
    else
      tail -c 1000 "$LOG_DIR/model-download.log" >&2 || true
      fail 'Hugging Face is reachable but the named GGUF download failed'
    fi
  fi
  printf 'model: %s (Apache-2.0; %s bytes)\n' "$MODEL" "$(wc -c <"$MODEL")"
else
  printf 'huggingface.co unavailable; no inference model downloaded. Latest llama.cpp GitHub release GGUF assets: '
  if curl -fsSL --connect-timeout 8 --max-time 20 https://api.github.com/repos/ggml-org/llama.cpp/releases/latest -o "$LOG_DIR/release-latest.json" 2>/dev/null; then
    assets=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(a["name"] for a in d.get("assets",[]) if a["name"].lower().endswith(".gguf")) or "none")' "$LOG_DIR/release-latest.json")
    printf '%s\n' "$assets"
  else
    printf 'not queryable\n'
  fi
  printf 'Tokenizer-only GGUFs in the b13726 source models/ directory:\n'
  find "$LLAMA_SRC/models" -maxdepth 1 -type f -iname '*vocab*.gguf' -printf '%f\n' 2>/dev/null | head -10 || true
fi

step 'Software Vulkan and SPIR-V tools'
if command -v vulkaninfo >/dev/null 2>&1 && vulkaninfo --summary >"$LOG_DIR/vulkan-summary.log" 2>&1 && grep -Eqi 'llvmpipe|lavapipe' "$LOG_DIR/vulkan-summary.log"; then
  printf 'Mesa lavapipe: available\n'
else
  printf 'Mesa lavapipe: unavailable\n'
fi
if command -v spirv-val >/dev/null 2>&1; then printf 'spirv-val: available (%s)\n' "$(command -v spirv-val)"; else printf 'spirv-val: unavailable\n'; fi
printf 'Environment file: %s\n' "$ENV_FILE"
printf 'llm-cloud-start: ready\n'

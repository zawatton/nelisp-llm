#!/usr/bin/env bash
set -euo pipefail
ref=${LLAMA_REF:-/tmp/llama-ref}
tmp=${TMPDIR:-/tmp}/llm-sampler-reference.$$
trap 'rm -f "$tmp"' EXIT
g++ -std=c++17 -O2 -I"$ref/src/include" -I"$ref/src/ggml/include" -I"$ref/src/common" test/sampler-reference.cpp \
  "$ref/build/bin/libllama.so" "$ref/build/bin/libllama-common.so" \
  -Wl,-rpath,"$ref/build/bin" -o "$tmp"
fixture=test/fixtures/sampler-reference.tsv
: > "$fixture"
export LLAMA_VOCAB_GGUF="$ref/src/models/ggml-vocab-llama-spm.gguf"
make_logits() {
  local seed=$1 count=$2 shape=$3 i value values=""
  for ((i = 0; i < count; i++)); do
    case "$shape" in
      0) value=$(( (seed * 1103515245 + i * 1664525 + 12345) % 2001 - 1000 )) ;;
      1) value=$(( (seed + i) % 5 - 2 )) ;;
      2) value=$(( count - i - 1 )) ;;
      3) value=$(( i % 2 == 0 ? (seed % 19) : -(seed % 19) )) ;;
      *) value=0 ;;
    esac
    values="${values:+$values,}$value"
  done
  LOGITS=$values
}
while IFS='|' read -r mode logits; do
  [ -n "$mode" ] || continue
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done <<'CASES'
greedy|1,2,3
greedy|3,2,1
greedy|0,-1,-2,7
greedy|-9,-8,-7,-6
default:17|0,1,2,3,4,5
mirostat-mask|0,1,2,3,4,5
dry-basic|0,10,0,0,9
dry-single-breaker|0,10,0,0,9
dry-multi-breaker|0,10,0,0,9
reasoning-basic|0,0,0,0,0,0,0,0,0,0
reasoning-count|0,0,0,0,0,0,0,0,0,0
reasoning-end|0,0,0,0,0,0,0,0,0,0
infill-eog|2:22172
infill-prefix|29909:6344
top-k:1|1,2,3
top-k:2|1,5,4,0
top-k:3|1,5,4,0
top-k:20|1,5,4,0
support-top-p:0.7:1|4,3,2,1,0
support-top-p:0.9:2|4,3,2,1,0
support-top-p:0.1:3|4,3,2,1,0
support-min-p:0.5:1|4,3,2,1,0
support-min-p:0.5:3|4,3,2,1,0
support-min-p:0.9:1|0,-1,-2,-3
support-typical:0.7:1|4,3,2,1,0
support-typical:0.9:2|4,3,2,1,0
support-typical:0.1:3|4,3,2,1,0
support-temp:0|2,2,1,0
support-temp:0|1,2,3,4
support-sigma:0|10,9,8,0,-1
support-sigma:0.5|2,2,2,2
support-sigma:1|10,9,8,0,-1
support-sigma:2|10,9,8,0,-1
support-xtc:1:0.08:1:17|8,7,6,0,-1
support-xtc:1:0.3:1:17|8,7,6,0,-1
support-xtc:0.5:0.08:1:17|8,7,6,0,-1
support-xtc:1:0.08:4:0|8,7,6,0,-1
support-top-p:0.2:1|4,3,2,1,0
support-top-p:0.4:2|-1,-2,-3,-4,-5
support-top-p:0.6:1|0,-1,-2,-3,-4
support-top-p:0.8:3|0,0,0,0,0
support-top-p:0.95:1|10,9,8,0,-1
support-top-p:1:1|4,3,2,1,0
support-min-p:0.01:1|0,0,0,0,0
support-min-p:0.1:1|10,9,8,0,-1
support-min-p:0.3:2|4,3,2,1,0
support-min-p:0.5:1|-1,-2,-3,-4,-5
support-min-p:0.8:3|0,-1,-2,-3,-4
support-typical:0.2:1|0,0,0,0,0
support-typical:0.4:2|10,9,8,0,-1
support-typical:0.6:1|4,3,2,1,0
support-typical:0.8:3|-1,-2,-3,-4,-5
support-typical:0.95:1|0,-1,-2,-3,-4
support-sigma:0.1|0,0,0,0,0
support-sigma:0.25|10,9,8,0,-1
support-sigma:0.75|4,3,2,1,0
support-sigma:1.5|-1,-2,-3,-4,-5
support-sigma:3|0,-1,-2,-3,-4
support-temp:0|0,0,0,0,0
support-temp:0.2|10,9,8,0,-1
support-temp:0.5|4,3,2,1,0
support-temp:1|-1,-2,-3,-4,-5
support-temp:2|0,-1,-2,-3,-4
top-k:1|1,2,3,4,5
top-k:2|1,2,3,4,5
top-k:3|1,2,3,4,5
top-k:4|1,2,3,4,5
top-k:8|1,2,3,4,5
top-k:1|0,0,0,0,0
top-k:2|0,0,0,0,0
top-k:3|0,0,0,0,0
top-k:2|-1,-1,-1,-1,-1
top-k:5|-1,-2,-3,-4,-5
top-k:0|5,4,3,2,1
top-k:99|5,4,3,2,1
CASES
for mode in penalty-off penalty-active penalty-frequency penalty-presence; do
  case "$mode" in
    penalty-frequency|penalty-presence) logits="1,0" ;;
    *) logits="10,9" ;;
  esac
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done
logits="10,9"
expected=$("$tmp" logit-bias "$logits")
printf '%s|%s|%s\n' "logit-bias" "$logits" "$expected" >> "$fixture"
logits="10,9"
expected=$("$tmp" logit-bias-duplicates "$logits")
printf '%s|%s|%s\n' "logit-bias-duplicates" "$logits" "$expected" >> "$fixture"
for seed in $(seq 0 999); do
  a=$(( (seed * 1103515245 + 12345) % 2001 - 1000 ))
  b=$(( (seed * 1664525 + 1013904223) % 2001 - 1000 ))
  c=$(( (seed * 22695477 + 1) % 2001 - 1000 ))
  d=$(( (seed * 214013 + 2531011) % 2001 - 1000 ))
  e=$(( (seed * 134775813 + 1) % 2001 - 1000 ))
  logits="$a,$b,$c,$d,$e,0,0"
  mode="dist:$seed"
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done
for seed in $(seq 0 999); do
  values=""
  for token in 0 1 2 3 4 5 6; do
    value=$(( (seed * 1103515245 + token * 1664525 + token * token * 22695477 + 12345) % 2001 - 1000 ))
    while case ",$values," in *",$value,"*) true;; *) false;; esac; do
      value=$((value + 1))
    done
    values="${values:+$values,}$value"
  done
  logits="$values"
  mode="chain:$seed"
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done
for seed in $(seq 0 1199); do
  variant=$(( seed % 12 ))
  count=$(( 1 + (seed / 12) % 32 ))
  shape=$(( (seed / 7) % 5 ))
  make_logits "$seed" "$count" "$shape"
  mode="fuzz-chain:$variant:$seed"
  expected=$("$tmp" "$mode" "$LOGITS")
  printf '%s|%s|%s\n' "$mode" "$LOGITS" "$expected" >> "$fixture"
done
for seed in $(seq 0 19); do
  count=$((129 + seed * 5))
  shape=$((seed % 5))
  k=$((129 + seed * 2))
  make_logits "$seed" "$count" "$shape"
  mode="top-k:$k"
  expected=$("$tmp" "$mode" "$LOGITS")
  printf '%s|%s|%s\n' "$mode" "$LOGITS" "$expected" >> "$fixture"
done
for seed in $(seq 0 9); do
  count=$((97 + seed * 3))
  shape=$(((seed + 2) % 5))
  k=$((129 + seed * 3))
  make_logits "$seed" "$count" "$shape"
  mode="top-k:$k"
  expected=$("$tmp" "$mode" "$LOGITS")
  printf '%s|%s|%s\n' "$mode" "$LOGITS" "$expected" >> "$fixture"
done
while IFS='|' read -r seed logits; do
  mode="fuzz-chain:$((seed % 12)):$seed"
  expected=$("$tmp" "$mode" "$logits")
  printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
done < <(python3 - <<'PY'
import random
for seed in range(3500, 3540):
    rng = random.Random(seed)
    shape = (seed - 3500) % 6
    count = rng.randint(1, 256)
    if shape == 0:
        values = [rng.uniform(-15, 15) for _ in range(count)]
    elif shape == 1:
        values = [rng.choice([-20, -5, -1, 0, 0.01, 0.02, 1, 5, 20]) for _ in range(count)]
    elif shape == 2:
        step = rng.choice([0.1, 0.15625, 0.5, 1.0])
        values = [(count - i) * step for i in range(count)]
    elif shape == 3:
        magnitude = rng.uniform(0.1, 300)
        values = [magnitude if i % 2 == 0 else -magnitude for i in range(count)]
    elif shape == 4:
        base = rng.uniform(-0.01, 0.01)
        values = [base + rng.randint(-3, 3) * 0.0001 for _ in range(count)]
    else:
        values = [0.0] * count
    print(f"{seed}|{','.join(format(value, '.9g') for value in values)}")
PY
)
for seed in $(seq 0 99); do
  a=$(( (seed * 1103515245 + 12345) % 2001 - 1000 ))
  b=$(( (seed * 1664525 + 1013904223) % 2001 - 1000 ))
  c=$(( (seed * 22695477 + 1) % 2001 - 1000 ))
  d=$(( (seed * 214013 + 2531011) % 2001 - 1000 ))
  logits="$a,$b,$c,$d,0,0"
  for config in '0.8:0.2:1.0' '0.5:0.7:0.5'; do
    mode="dyn:$config:$seed"
    expected=$("$tmp" "$mode" "$logits")
    printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
  done
done
for seed in $(seq 0 99); do
  a=$(( (seed * 1103515245 + 12345) % 2001 - 1000 ))
  b=$(( (seed * 1664525 + 1013904223) % 2001 - 1000 ))
  c=$(( (seed * 22695477 + 1) % 2001 - 1000 ))
  d=$(( (seed * 214013 + 2531011) % 2001 - 1000 ))
  logits="$a,$b,$c,$d,0,-2"
  for version in 1 2; do
    mode="mirostat:$version:5:0.1:$seed:100:8"
    expected=$("$tmp" "$mode" "$logits")
    printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
  done
done
for seed in $(seq 0 99); do
  a=$(( (seed * 1103515245 + 12345) % 2001 - 1000 ))
  b=$(( (seed * 1664525 + 1013904223) % 2001 - 1000 ))
  c=$(( (seed * 22695477 + 1) % 2001 - 1000 ))
  d=$(( (seed * 214013 + 2531011) % 2001 - 1000 ))
  logits="$a,$b,$c,$d,0,0"
  for config in '0.3:0.9' '0.7:0.5'; do
    mode="adaptive:$config:$seed:8"
    expected=$("$tmp" "$mode" "$logits")
    printf '%s|%s|%s\n' "$mode" "$logits" "$expected" >> "$fixture"
  done
done

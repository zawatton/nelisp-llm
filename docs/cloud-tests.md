# Cloud setup and CPU test results

Base environment: GNU Emacs 31.1; 5 online CPU cores; 17.6 GiB RAM; 32 GiB disk with about 29 GiB free before builds.

The final setup script was run from clean state twice. Both runs passed: 228 s and 237 s for llama.cpp. It pinned `ggml-org/llama.cpp` tag `b13726` (MIT), used at most four build jobs, and built `llama-cli`, `llama-server`, `llama-tokenize`, `llama-quantize`, `llama-bench`, `llama-gguf`, and `test-chat` into the requested bin directory. Tag `b13726` has no `test-grammar` CMake target. The copied `llama-cli` and `llama-tokenize` executables both ran `--version` successfully.

Hugging Face was unreachable. The latest llama.cpp GitHub release had no `.gguf` assets. The pinned source includes tokenizer-only files `ggml-vocab-gemma-4.gguf`, `ggml-vocab-mpt.gguf`, `ggml-vocab-command-r.gguf`, `ggml-vocab-qwen35.gguf`, `ggml-vocab-bert-bge.gguf`, `ggml-vocab-deepseek-coder.gguf`, `ggml-vocab-nomic-bert-moe.gguf`, `ggml-vocab-phi-3.gguf`, `ggml-vocab-llama-bpe.gguf`, and `ggml-vocab-aquila.gguf`; no inference model was available. Mesa lavapipe and `spirv-val` were unavailable.

`make lisp-elc` passed in 3 s. The Makefile CPU test files produced 72 passes, 2 failures, and 39 skips. The failures are `inference-runtime-test.el` and `copy-teacher-forcing-test.el`; both hit the existing mixed compiled/source inference-target guard after byte compilation. Skips are GPU tests, tests requiring donor tokenizer/weight data, the integrated Vulkan check, and the test requiring the unselected `nelisp-agent` sibling.

After the final clean setup runs, the process count settled at 33 with no active build or test children. Eleven Git zombie entries from earlier unwrapped Git commands remain because this container's PID 1 does not reap them; the final setup script's child reaper did not add any on its second clean run.

## Makefile CPU test files

| Test file | Result | Seconds | Note |
|---|---:|---:|---|
| `qwen-tokenizer-test.el` | SKIP | 0.00 | requires donor tokenizer table and fixtures |
| `head-dim-test.el` | PASS | 0.12 |  |
| `rope-style-test.el` | PASS | 0.06 |  |
| `weights-header-test.el` | SKIP | 0.00 | requires downloaded donor weight table |
| `weights-load-test.el` | SKIP | 0.00 | requires downloaded donor weight table and fixture |
| `weights-lora-test.el` | PASS | 0.06 |  |
| `weights-backward-test.el` | PASS | 0.06 |  |
| `weights-block-backward-test.el` | PASS | 0.21 |  |
| `weights-train-test.el` | PASS | 0.87 |  |
| `distill-test.el` | PASS | 0.06 |  |
| `teacher-cache-test.el` | PASS | 0.03 |  |
| `teacher-logprobs-test.el` | PASS | 0.03 |  |
| `distill-soft-test.el` | PASS | 0.06 |  |
| `soft-loss-test.el` | PASS | 0.06 |  |
| `token-table-test.el` | SKIP | 0.00 | requires downloaded donor tokenizer JSON |
| `student-soft-test.el` | PASS | 6.99 |  |
| `arch-test.el` | PASS | 0.03 |  |
| `attn-test.el` | PASS | 0.03 |  |
| `moe-test.el` | PASS | 0.06 |  |
| `block-test.el` | PASS | 0.03 |  |
| `autograd-test.el` | PASS | 0.42 |  |
| `lora-test.el` | PASS | 0.31 |  |
| `sample-test.el` | PASS | 0.03 |  |
| `decode-test.el` | PASS | 0.11 |  |
| `decode-capacity-test.el` | PASS | 0.06 |  |
| `inference-runtime-test.el` | FAIL(255) | 0.03 |  |
| `agent-inference-runtime-test.el` | PASS | 0.03 |  |
| `agent-recur-runtime-test.el` | PASS | 0.47 |  |
| `stream-test.el` | PASS | 0.37 |  |
| `spec-test.el` | PASS | 0.67 |  |
| `dropout-test.el` | PASS | 0.03 |  |
| `ckpt-test.el` | PASS | 0.03 |  |
| `lora-ckpt-test.el` | PASS | 0.06 |  |
| `coconut-test.el` | PASS | 54.80 |  |
| `recur-test.el` | PASS | 17.82 |  |
| `gpu-test.el` | SKIP | 0.00 | GPU target |
| `gpu-train-test.el` | SKIP | 0.00 | GPU target |
| `gpu-ag-test.el` | SKIP | 0.00 | GPU target |
| `gpu-lora-test.el` | SKIP | 0.00 | GPU target |
| `gpu-block-test.el` | SKIP | 0.00 | GPU target |
| `gpu-moe-test.el` | SKIP | 0.00 | GPU target |
| `gpu-stack-test.el` | SKIP | 0.00 | GPU target |
| `gpu-window-test.el` | SKIP | 0.00 | GPU target |
| `gpu-gather-test.el` | SKIP | 0.00 | GPU target |
| `gpu-adam-test.el` | SKIP | 0.00 | GPU target |
| `gpu-tie-test.el` | SKIP | 0.00 | GPU target |
| `gpu-sched-test.el` | SKIP | 0.00 | GPU target |
| `gpu-clip-test.el` | SKIP | 0.00 | GPU target |
| `gpu-decode-test.el` | SKIP | 0.00 | GPU target |
| `gpu-resume-test.el` | SKIP | 0.00 | GPU target |
| `gpu-batch-test.el` | SKIP | 0.00 | GPU target |
| `gpu-stream-test.el` | SKIP | 0.00 | GPU target |
| `gpu-bitnet-test.el` | SKIP | 0.00 | GPU target |
| `gpu-bitpack-test.el` | SKIP | 0.00 | GPU target |
| `gpu-dp4a-test.el` | SKIP | 0.00 | GPU target |
| `gpu-bitnet-dp4a-model-test.el` | SKIP | 0.00 | GPU target |
| `gpu-bitnet-wte-test.el` | SKIP | 0.00 | GPU target |
| `gpu-paged-spike-test.el` | SKIP | 0.00 | GPU target |
| `gpu-paged-test.el` | SKIP | 0.00 | GPU target |
| `gpu-paged-v-test.el` | SKIP | 0.00 | GPU target |
| `gpu-paged-cow-test.el` | SKIP | 0.00 | GPU target |
| `gpu-tree-attn-test.el` | SKIP | 0.00 | GPU target |
| `gpu-tree-verify-test.el` | SKIP | 0.00 | GPU target |
| `gpu-spec-chain-test.el` | SKIP | 0.00 | GPU target |
| `integrated-test.el` | SKIP | 0.00 | includes a Vulkan kernel check |
| `agent-test.el` | PASS | 0.03 |  |
| `agent-provider-test.el` | PASS | 0.03 |  |
| `agent-native-provider-test.el` | PASS | 0.03 |  |
| `agent-artifact-test.el` | PASS | 0.11 |  |
| `agent-recur-artifact-test.el` | SKIP | 0.00 | requires the unselected nelisp-agent sibling |
| `agent-action-grammar-test.el` | PASS | 0.06 |  |
| `agent-action-artifact-test.el` | PASS | 0.11 |  |
| `agent-training-checkpoint-test.el` | PASS | 0.06 |  |
| `agent-completion-plan-test.el` | PASS | 0.06 |  |
| `agent-completion-checkpoint-test.el` | PASS | 0.11 |  |
| `agent-completion-resume-test.el` | PASS | 0.11 |  |
| `agent-evolve-test.el` | PASS | 0.11 |  |
| `agent-evolve-gpu-test.el` | SKIP | 0.00 | GPU target |
| `agent-openai-provider-test.el` | PASS | 0.06 |  |
| `agent-openai-http-test.el` | PASS | 0.06 |  |
| `agent-sandbox-test.el` | PASS | 2.07 |  |
| `agent-model-test.el` | PASS | 1.67 |  |
| `agent-tokenizer-test.el` | PASS | 0.03 |  |
| `agent-unicode-model-test.el` | PASS | 0.06 |  |
| `agent-unicode-pipeline-test.el` | PASS | 0.42 |  |
| `agent-improve-test.el` | PASS | 35.28 |  |
| `agent-masked-loss-test.el` | PASS | 0.07 |  |
| `agent-supervised-test.el` | PASS | 0.57 |  |
| `agent-recur-supervised-test.el` | PASS | 0.52 |  |
| `agent-supervised-evolve-test.el` | PASS | 0.11 |  |
| `agent-masked-gpu-test.el` | SKIP | 0.00 | GPU target |
| `agent-compact-gpu-seed-test.el` | SKIP | 0.00 | GPU target |
| `agent-compact-ondevice-test.el` | PASS | 0.47 |  |
| `agent-forward-parity-test.el` | PASS | 0.57 |  |
| `agent-gradient-parity-test.el` | PASS | 0.52 |  |
| `literal-copy-test.el` | PASS | 0.11 |  |
| `copy-curriculum-test.el` | PASS | 0.16 |  |
| `copy-diversity-test.el` | PASS | 0.32 |  |
| `copy-teacher-forcing-test.el` | FAIL(1) | 0.32 |  |
| `copy-architecture-test.el` | PASS | 0.37 |  |
| `copy-optimization-test.el` | PASS | 0.57 |  |
| `copy-initialization-test.el` | PASS | 0.11 |  |
| `agent-initialization-test.el` | PASS | 0.16 |  |
| `agent-epoch-shuffle-test.el` | PASS | 0.11 |  |
| `agent-loss-masks-test.el` | PASS | 0.11 |  |
| `evolve-test.el` | PASS | 0.06 |  |
| `evolve-promotion-gate-test.el` | PASS | 0.06 |  |
| `evolve-queue-test.el` | PASS | 0.06 |  |
| `evolve-async-test.el` | PASS | 0.06 |  |
| `agent-code-test.el` | PASS | 103.66 |  |
| `agent-tasks-test.el` | PASS | 79.00 |  |
| `agent-gpu-test.el` | SKIP | 0.00 | GPU target |
| `agent-ondevice-test.el` | PASS | 0.62 |  |

## Additional CPU targets

| Make target | Result | Seconds | Note |
|---|---:|---:|---|
| `test-ternary` | PASS | 0.06 | |
| `test-deltanet` | PASS | 0.03 | |
| `test-bonsai-backward` | PASS | 0.72 | Generated its synthetic fixture. |
| `test-nelisp-fast` | PASS | 2.00 | Rerun with explicit `-L` paths for the sibling Lisp trees. |
| `test-nelisp` | PASS | 4.00 | Full target, same explicit `-L` paths. |
| `test-agent-long-forward-parity` | SKIP | 0.43 | Test self-skipped because no Vulkan device is present. |
| `test-weights-forward` | SKIP | 0.00 | Requires downloaded donor weights. |
| `test-donor-forward` | SKIP | 0.00 | Requires downloaded donor weights. |
| `test-weights-gpu` | SKIP | 0.00 | GPU target. |
| `test-deltanet-gpu` | SKIP | 0.00 | GPU target. |
| `test-ternary-gpu` | SKIP | 0.00 | GPU target. |

The Makefile's NeLisp targets omit dependency load paths in their default commands; both were run with the selected Photon and GPU Lisp directories added through `NELISP`.

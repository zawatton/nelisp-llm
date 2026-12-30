# nelisp-llm -- experiment repo for small LMs on the nelisp-photon substrate.
EMACS ?= emacs
PHOTON ?= ../nelisp-photon/lisp
NELISP ?= $(if $(wildcard ../nelisp/target/nelisp),../nelisp/target/nelisp,/workspace/nelisp/target/nelisp)


# Byte-compilation.  Nothing here was ever compiled, so every one of these
# files ran interpreted -- including the float32 codec that every activation
# crosses on its way to and from the device.  Compiling it is worth 2.4x on
# that codec alone and 1.6x on a whole transformer block.  The rule is
# per-file so `make' recompiles only what changed, because a .elc that is
# older than its .el is still preferred by `load' and only warns.
GPULISP ?= ../nelisp-gpu/lisp
LLM_ELC := $(patsubst %.el,%.elc,$(wildcard lisp/*.el))

lisp/%.elc: lisp/%.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -L $(GPULISP) \
	  --eval '(setq byte-compile-warnings (quote (not docstrings)))' \
	  -f batch-byte-compile $<

lisp/nl-llm-convert-base.elc: lisp/nl-llm-convert-model-data.el

lisp/nl-llm-vocab.elc: lisp/nl-llm-unicode-data.el

lisp/nl-llm-convert-vocab.elc: lisp/nl-llm-convert-pretokenizer-data.el lisp/nl-llm-vocab.elc

# The siblings first: a call into interpreted photon or nelisp-gpu costs the
# same whether or not this tree is compiled.
compile-all:
	$(MAKE) -C $(dir $(PHOTON)) compile
	$(MAKE) -C $(dir $(GPULISP)) compile
	$(MAKE) lisp-elc

lisp-elc: $(LLM_ELC)

.PHONY: test compile compile-all lisp-elc qwen-token-table distill-soft test-teacher-cache test-teacher-logprobs test-token-table test-student-soft test-distill-soft clean train train-modern train-modern-full gpu-test gpu-train-test gpu-ag-test gpu-block-test gpu-moe-test gpu-stack-test gpu-window-test gpu-gather-test gpu-adam-test gpu-tie-test gpu-sched-test agent-evolve-gpu-test bench-gpu bench-gpu-train bench-ondevice train-stacked-gpu train-corpus-gpu generate-gpu train-full-gpu checkpoint-gpu train-big-gpu stream-decode spec-decode bitnet-model bench-dp4a spec-chain integrated-decode bench-longctx agent-demo agent-model-demo agent-improve-demo agent-code-demo agent-sandbox-demo agent-tasks-demo agent-gpu-finetune-demo agent-ondevice-demo

# Depends on `lisp-elc' because `load' prefers a .elc to its .el even when the
# .el is newer and only warns about it.  A test run after an edit but before a
# recompile silently exercises the previous build -- which invalidated a
# mutation check here until the missing dependency was the suspect.
test: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/qwen-tokenizer-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/head-dim-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/rope-style-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-header-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-load-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-lora-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-backward-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-block-backward-test.el

	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-train-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/distill-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/teacher-cache-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/teacher-logprobs-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/distill-soft-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/soft-loss-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/token-table-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/student-soft-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/arch-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/attn-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/moe-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/block-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/autograd-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/lora-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/sample-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/decode-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/decode-capacity-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/inference-runtime-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-inference-runtime-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-recur-runtime-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/stream-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/spec-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/dropout-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/ckpt-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/lora-ckpt-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/coconut-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/recur-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-train-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-ag-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-lora-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-block-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-moe-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-stack-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-window-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-gather-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-adam-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-tie-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-sched-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-clip-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-decode-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-resume-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-batch-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-stream-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-bitnet-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-bitpack-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-dp4a-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-bitnet-dp4a-model-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-bitnet-wte-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-paged-spike-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-paged-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-paged-v-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-paged-cow-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-tree-attn-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-tree-verify-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-spec-chain-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/integrated-test.el
	$(EMACS) -Q --batch -L lisp -l test/agent-test.el
	$(EMACS) -Q --batch -L lisp -l test/agent-provider-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-native-provider-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-artifact-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -L ../nelisp-agent/lisp -l test/agent-recur-artifact-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-action-grammar-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-action-artifact-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-training-checkpoint-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-plan-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-checkpoint-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-resume-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-evolve-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-evolve-gpu-test.el
	$(EMACS) -Q --batch -L lisp -l test/agent-openai-provider-test.el
	$(EMACS) -Q --batch -L lisp -l test/agent-openai-http-test.el
	$(EMACS) -Q --batch -L lisp -l test/agent-sandbox-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-model-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-tokenizer-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-unicode-model-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-unicode-pipeline-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-improve-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-masked-loss-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-supervised-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-recur-supervised-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-supervised-evolve-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-masked-gpu-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-compact-gpu-seed-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-compact-ondevice-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-forward-parity-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-gradient-parity-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/literal-copy-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-curriculum-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-diversity-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-teacher-forcing-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-architecture-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-optimization-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/copy-initialization-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-initialization-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-epoch-shuffle-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-loss-masks-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/evolve-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/evolve-promotion-gate-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/evolve-queue-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/evolve-async-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-code-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-tasks-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-gpu-test.el
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-ondevice-test.el

.PHONY: test-agent-unicode test-agent-supervised test-agent-recur-supervised test-agent-recur-artifact test-agent-recur-runtime test-agent-actions test-agent-compact test-agent-forward-parity test-agent-gradient-parity test-literal-copy test-agent-completion-checkpoint test-agent-completion-resume test-agent-completion-resume-gpu test-evolve-promotion-gate

test-agent-recur-artifact:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -L ../nelisp-agent/lisp -l test/agent-recur-persistence-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -L ../nelisp-agent/lisp -l test/agent-recur-artifact-test.el

test-agent-recur-runtime:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-recur-runtime-test.el

test-evolve-promotion-gate:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/evolve-promotion-gate-test.el

test-agent-completion-checkpoint:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-plan-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-checkpoint-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-training-checkpoint-test.el

# Pure plan/checkpoint coverage for plan-bound completion resume.  The GPU
# target below is deliberately separate from both this target and `test`.
test-agent-completion-resume: test-agent-completion-checkpoint
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-resume-test.el

test-agent-completion-resume-gpu:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-completion-resume-gpu-test.el

.PHONY: test-copy-initialization
.PHONY: test-agent-supervised-evolve
test-agent-supervised-evolve:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-supervised-evolve-test.el

test-copy-initialization:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-initialization-test.el

.PHONY: test-agent-initialization
test-agent-initialization:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-initialization-test.el

.PHONY: test-agent-epoch-shuffle
test-agent-epoch-shuffle:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-epoch-shuffle-test.el

.PHONY: test-agent-loss-masks test-agent-loss-masks-gpu
test-agent-loss-masks:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-loss-masks-test.el

test-agent-loss-masks-gpu:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-loss-masks-gpu-test.el

test-agent-gradient-parity:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-gradient-parity-test.el

test-literal-copy:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/literal-copy-test.el

.PHONY: test-copy-curriculum
test-copy-curriculum:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-curriculum-test.el

.PHONY: test-copy-diversity test-copy-teacher-forcing test-copy-architecture test-copy-optimization
test-copy-diversity:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-diversity-test.el

test-copy-teacher-forcing:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-teacher-forcing-test.el

test-copy-architecture:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-architecture-test.el

test-copy-optimization:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/copy-optimization-test.el

test-agent-forward-parity:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-forward-parity-test.el

# Manual long-context numerical diagnostic; not part of the quick default run.
.PHONY: test-agent-long-forward-parity
test-agent-long-forward-parity:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-long-forward-parity-test.el

test-agent-compact:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-compact-gpu-seed-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-compact-ondevice-test.el

test-agent-actions:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-action-grammar-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-action-artifact-test.el

test-agent-supervised:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-masked-loss-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-supervised-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-masked-gpu-test.el

test-agent-recur-supervised:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-recur-supervised-test.el

test-agent-unicode:
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-tokenizer-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-unicode-model-test.el
	$(EMACS) -Q --batch --eval '(setq load-prefer-newer t)' -L lisp -L $(PHOTON) -l test/agent-unicode-pipeline-test.el
	$(NELISP) --load test/agent-tokenizer-test.el
	$(NELISP) --load test/agent-unicode-model-test.el

compile:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) \
	  --eval '(setq byte-compile-error-on-warn t)' \
	  -f batch-byte-compile lisp/nl-llm-arch.el

train:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-open.el

train-modern:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-modern.el

train-modern-full:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-modern-full.el

gpu-test:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-test.el

gpu-train-test:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/gpu-train-test.el

agent-evolve-gpu-test:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/agent-evolve-gpu-test.el

bench-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bench-gpu.el

bench-gpu-train:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bench-gpu-train.el

bench-ondevice:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bench-ondevice.el

train-stacked-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-stacked-gpu.el

train-corpus-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-corpus-gpu.el

generate-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/generate-gpu.el

train-full-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-full-gpu.el

checkpoint-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/checkpoint-gpu.el

train-big-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/train-big-gpu.el

stream-decode:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/stream-decode.el

spec-decode:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/spec-decode.el

bitnet-model:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bitnet-model.el

bench-dp4a:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bench-dp4a.el

spec-chain:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/spec-chain.el

integrated-decode:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/integrated-decode.el

bench-longctx:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/bench-longctx.el

agent-demo:
	$(EMACS) -Q --batch -L lisp -l examples/agent-demo.el

agent-model-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-model-demo.el

agent-improve-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-improve-demo.el

agent-code-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-code-demo.el

agent-sandbox-demo:
	$(EMACS) -Q --batch -L lisp -l examples/agent-sandbox-demo.el

agent-tasks-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-tasks-demo.el

agent-gpu-finetune-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-gpu-finetune-demo.el

agent-ondevice-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/agent-ondevice-demo.el

recur-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/recur-demo.el

coconut-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/coconut-demo.el

# Suites that finish under the standalone reader (nelisp d145e3c02, one run,
# wall times measured 2026-09-05 with the exp shim and NaN-honest checks):
# arch 1s attn 9s moe 17s block 35s autograd 470s lora 39s sample 32s decode 55s
# stream 875s dropout 4s ckpt 44s lora-ckpt 88s agent 2s; provider, native
# provider, OpenAI provider, and evolve are sub-second.
# Not in this target because they did not finish within 40 minutes under NeLisp
# (every row they did print was a genuine PASS): spec coconut recur agent-model
# agent-improve agent-code agent-tasks.  agent-sandbox is Emacs-only: its
# contract launches an isolated emacs -Q --batch subprocess with a shell timeout.
test-nelisp:
	$(NELISP) --load test/arch-test.el
	$(NELISP) --load test/attn-test.el
	$(NELISP) --load test/moe-test.el
	$(NELISP) --load test/block-test.el
	$(NELISP) --load test/autograd-test.el
	$(NELISP) --load test/lora-test.el
	$(NELISP) --load test/sample-test.el
	$(NELISP) --load test/decode-test.el
	$(NELISP) --load test/decode-capacity-test.el
	$(NELISP) --load test/agent-inference-runtime-test.el
	$(NELISP) --load test/stream-test.el
	$(NELISP) --load test/dropout-test.el
	$(NELISP) --load test/ckpt-test.el
	$(NELISP) --load test/lora-ckpt-test.el
	$(NELISP) --load test/agent-test.el
	$(NELISP) --load test/agent-provider-test.el
	$(NELISP) --load test/agent-native-provider-test.el
	$(NELISP) --load test/agent-openai-provider-test.el
	$(NELISP) --load test/evolve-test.el
	$(NELISP) --load test/evolve-async-test.el

test-nelisp-fast:
	$(NELISP) --load test/arch-test.el
	$(NELISP) --load test/attn-test.el
	$(NELISP) --load test/moe-test.el
	$(NELISP) --load test/block-test.el
	$(NELISP) --load test/sample-test.el
	$(NELISP) --load test/decode-test.el
	$(NELISP) --load test/decode-capacity-test.el
	$(NELISP) --load test/agent-inference-runtime-test.el
	$(NELISP) --load test/dropout-test.el
	$(NELISP) --load test/ckpt-test.el
	$(NELISP) --load test/lora-ckpt-test.el
	$(NELISP) --load test/agent-provider-test.el
	$(NELISP) --load test/agent-native-provider-test.el
	$(NELISP) --load test/agent-openai-provider-test.el
	$(NELISP) --load test/evolve-test.el

.PHONY: coconut-demo recur-demo test-nelisp test-nelisp-fast

clean:
	rm -f lisp/*.elc

# --- Doc 08: weight import (docs/design/08-weight-import.org) -------------
.PHONY: qwen-tokenizer-table test-qwen-tokenizer ollama-provider test-head-dim
.PHONY: qwen-weights-table verify-qwen-weights test-weights-header
.PHONY: qwen-weights-rows test-weights-load test-rope-style
.PHONY: qwen-forward-ref test-weights-forward test-weights-gpu lora-demo deltanet-fixture test-deltanet bonsai-synth test-bonsai-backward test-donor-forward donor-lora-demo ternary-export test-ternary test-ternary-gpu test-deltanet-gpu

# DONOR is a HuggingFace model directory holding config.json + tokenizer.json.
# Everything under build/donor/ is donor-derived and gitignored.
DONOR ?= build/donor/qwen3-0.6b
DONOR_REPO ?= Qwen/Qwen3-0.6B
PYLIBS ?= build/donor/pylibs
DONOR_URL = https://huggingface.co/$(DONOR_REPO)/resolve/main

# Fetch the donor's config and tokenizer, export the binary table, and
# regenerate the parity fixtures from the reference tokenizer.  The reference
# library goes into $(PYLIBS) via pip --target, so no virtualenv is needed and
# no system Python packages are touched.
qwen-tokenizer-table:
	mkdir -p $(DONOR) $(PYLIBS)
	cd $(DONOR) && curl -sfL -O $(DONOR_URL)/config.json
	cd $(DONOR) && curl -sfL -O $(DONOR_URL)/tokenizer_config.json
	cd $(DONOR) && curl -sfL -O $(DONOR_URL)/tokenizer.json
	python3 -m pip install -q --disable-pip-version-check --target $(PYLIBS) tokenizers regex
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-tokenizer-export.py $(DONOR) $(DONOR)
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-tokenizer-fixtures.py $(DONOR)/tokenizer.json test/fixtures/qwen-tokenizer.eld

# Donor token-id parity.  Skips cleanly when the table is absent, so a fresh
# clone is not red; run `make qwen-tokenizer-table' once to enable it.
test-qwen-tokenizer:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/qwen-tokenizer-test.el

# Phase 0: a locally served open-weight teacher, no conversion.
# Needs `ollama serve' running and `ollama pull qwen3:4b' done once.
ollama-provider:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/ollama-provider.el

# Attention with a head width decoupled from dim/heads, as Qwen3 has.
test-head-dim:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/head-dim-test.el

# Fetch the donor weights and convert them to the int8 table.  ~1.5 GiB of
# safetensors in, ~571 MiB of table out; both live under the gitignored
# build/donor/.  Needs `make qwen-tokenizer-table' first for config.json and
# the numpy/tokenizers install.
qwen-weights-table:
	mkdir -p $(DONOR) $(PYLIBS)
	cd $(DONOR) && curl -sfL -O $(DONOR_URL)/model.safetensors
	python3 -m pip install -q --disable-pip-version-check --target $(PYLIBS) numpy
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-weights-export.py $(DONOR) $(DONOR)/weights.bin

# Check the table against the donor: bit-exact packing, per-tensor
# dequantization error, and header/payload agreement.  Calibrated by corrupting
# a payload byte and a scale; both trip it.
verify-qwen-weights:
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-weights-verify.py $(DONOR) $(DONOR)/weights.bin

# The Elisp side: the header is one sexp and must `read' without a parser.
test-weights-header:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-header-test.el

# Sample rows straight out of the table with numpy, as the reference the Elisp
# reader is compared against: lanes as integers, scales, and float64 products.
qwen-weights-rows:
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-weights-rows.py $(DONOR)/weights.bin test/fixtures/qwen-weights-rows.eld

# The Elisp reader: unpacked lanes, per-row scales and dequantized values must
# match the exporter exactly.  Calibrated by flipping a payload byte and a
# fixture scale; both trip it.
test-weights-load:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-load-test.el

# The donor's rotation convention (half-split, not interleaved) and Qwen3's
# QK-norm.  Both are silent when ignored, so both are pinned against the
# suite's own reference.
test-rope-style:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/rope-style-test.el

# The numpy reference forward over the SAME int8 table, as a per-layer fixture.
# TOKENS and LAYERS override the defaults ("hello world", 2 layers).
TOKENS ?=
FWD_LAYERS ?= 2
qwen-forward-ref:
	PYTHONPATH=$(PYLIBS) python3 tools/qwen-forward-ref.py $(DONOR)/weights.bin test/fixtures/qwen-forward-ref.eld --layers $(FWD_LAYERS) $(TOKENS)

# Run the imported model forward in pure Elisp and compare layer by layer.
# ~6.5s per layer per token, the slowest suite here; it is the oracle the GPU
# path gets checked against.  Calibrated by using the wrong rotation convention
# (layer 0 red at rel 2.5e-1) and by perturbing one reference value.
#
# Deliberately NOT in the `test' aggregate: at two layers it is 26s, and a
# fixture covering all 28 would be minutes.  Run it when the import or the
# attention conventions change, which is when it has something to say.
test-weights-forward:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-forward-test.el

# Imported linears through the per-row DP4A kernel: uploaded as bytes, run on
# the GPU, and compared against the same W8A8 arithmetic on the CPU.  Needs a
# Vulkan device and the donor table; skips cleanly without either.  Calibrated
# by doubling one row's scale, which it detects.  About ten seconds.
#
# NL_LLM_GPU_E2E=1 adds the end-to-end check: all 28 layers on the GPU, whose
# greedy token must equal the CPU oracle's 12095.  That one takes ~4 minutes.
test-weights-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-gpu-test.el

# Adapt the real model.  Not a test: about 40 minutes, and its result is a
# measurement rather than a pass or a fail.  LORA_DEMO_STEPS and LORA_DEMO_LR
# override the defaults (36 steps, lr 0.001).
lora-demo:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l tools/lora-demo.el

# The gated delta rule.  No GPU and no model: the fixture comes from
# tools/deltanet-ref.py and the gradients from finite differences.
deltanet-fixture:
	python3 tools/deltanet-ref.py

bonsai-synth:
	python3 tools/bonsai-synth.py build/bonsai-synth.bin

# The hybrid block's gradients, on a model small enough for finite differences.
# The hybrid driver, run on a model whose forward is already checked layer by
# layer.  The donor scores 3.12 nats under tools/qwen-forward-ref.py; if the
# driver does not reproduce that it is the driver that is wrong, which is a
# thing no test against Ternary Bonsai can say while that model's own fidelity
# is open.  Both of the defects found on 2026-09-20 -- the doubly applied norm
# gains and the SiLU attention gate -- fail this in seconds.
DONOR_TOKENS ?= 785 6722 315 9625 374 12095 13 576 6722 315 6323 374 26194 13                 576 6722 315 15344 374 21718 13 576 78924 21938 374 304 12095
test-donor-forward:
	NL_BONSAI_WTS=$(DONOR)/weights.bin NL_BONSAI_CE_MAX=4.0 \
	NL_BONSAI_TOKENS="$(DONOR_TOKENS)" \
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l tools/bonsai-score.el

# A LoRA run end to end on a model that works, so the control prompt means
# something.  The donor knows both answers to begin with -- " Paris" and
# " Rome" are its rank-1 predictions -- and the target here is deliberately
# false, so any fall in the loss is the gradient and not recall.
donor-lora-demo:
	NL_BONSAI_WTS=$(DONOR)/weights.bin NL_BONSAI_CACHE=$(DONOR)/cache \
	NL_BONSAI_TRAIN_LAYERS=4 NL_BONSAI_STEPS=$(or $(STEPS),6) \
	NL_BONSAI_LR=$(or $(LR),0.002) NL_BONSAI_RANK=8 \
	NL_BONSAI_PROMPT="785 6722 315 9625 374" NL_BONSAI_TARGET=26194 \
	NL_BONSAI_CONTROL="785 6722 315 15344 374" NL_BONSAI_CONTROL_TARGET=21718 \
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l tools/bonsai-train.el

# The model's own ternary, kept rather than requantized.  --layers 2 is
# enough to cover every tensor kind and costs a minute; the full table is
# `tools/bonsai-export.py' without it.
ternary-export:
	python3 tools/bonsai-export.py build/bonsai/f16.gguf build/bonsai/wts-t2.bin --layers 2
	python3 tools/ternary-verify.py build/bonsai/wts-t2.bin build/bonsai/f16.gguf build/ternary-fixture.eld

test-ternary:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/ternary-test.el

test-deltanet-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/deltanet-gpu-test.el

test-ternary-gpu:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/ternary-gpu-test.el

test-bonsai-backward: bonsai-synth
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/bonsai-backward-test.el

test-deltanet:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/deltanet-test.el

# --- Doc 08 Phase 3: adaptation ------------------------------------------
.PHONY: test-weights-lora test-weights-backward test-block-backward test-train test-soft-loss
.PHONY: test-token-table
.PHONY: test-student-soft
.PHONY: test-distill distill

# A trainable LoRA over a frozen int8 base.  The transpose is pinned by the
# inner-product identity and every gradient against finite differences, since a
# transposed loop reads like the forward one and a wrong scale still descends.
# No donor table needed; the weight is quantized in the test.
test-weights-lora:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-lora-test.el

# The gates on teacher-generated data.  Teacher is injected, so no model runs.
test-distill:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/distill-test.el

# Build a dataset from the local open-weight teacher.  PROMPTS and OUT override
# the defaults; personal prompts belong in a file outside this repository.
# Needs `ollama serve' and a pulled model.
PROMPTS ?= examples/distill-prompts.txt
OUT ?= build/distilled.eld
SOFT_OUT ?= build/distilled-soft.eld
TOPK ?= 8
test-teacher-cache: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/teacher-cache-test.el

test-teacher-logprobs: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/teacher-logprobs-test.el

test-distill-soft: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/distill-soft-test.el

test-soft-loss: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/soft-loss-test.el

# The donor's byte-level vocabulary as an elisp table.  Derived from
# build/donor/qwen3-0.6b/tokenizer.json, so it is generated rather than
# committed -- but it has to be generatable, or a gitignored 3.4 MB file with
# no rule behind it is just a file someone else does not have.
build/qwen-token-table.eld: tools/qwen-token-table.py
	python3 tools/qwen-token-table.py $@

qwen-token-table: build/qwen-token-table.eld

test-token-table: lisp-elc build/qwen-token-table.eld
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/token-table-test.el

test-student-soft: lisp-elc
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/student-soft-test.el

distill:
	NL_LLM_DISTILL_PROMPTS=$(PROMPTS) NL_LLM_DISTILL_OUT=$(OUT) \
	  $(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/distill-from-teacher.el

# The same run, keeping the teacher's top-K per position instead of only the
# token it sampled.  TOPK defaults to 8.
distill-soft:
	NL_LLM_DISTILL_PROMPTS=$(PROMPTS) NL_LLM_DISTILL_OUT=$(SOFT_OUT) \
	  NL_LLM_DISTILL_TOPK=$(TOPK) \
	  $(EMACS) -Q --batch -L lisp -L $(PHOTON) -l examples/distill-soft-from-teacher.el

# Every vjp between one linear and the next, each against finite differences on
# its own before anything is composed: RMSNorm, the half-split rotation,
# QK-norm, causal GQA, SwiGLU.  Two controls show what the dropped terms cost
# (RMSNorm's mean term, the softmax subtraction).
test-weights-backward:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-backward-test.el

# A gradient through a whole imported block: the taped forward must equal the
# oracle bit for bit, and dL/dA, dL/dB and dL/dx must match finite differences
# with a LoRA on each of the seven roles in turn.  seq is 2, so attention's
# cross-position terms are exercised.
test-block-backward:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-block-backward-test.el

# The training loop: completion-only cross-entropy over an imported model, with
# the stack gradient (head + blocks + loss) checked against finite differences
# and the completion boundary pinned.  A synthetic model, because one real step
# is 5.4 minutes at seq 1 -- see the design doc for the measurement.
test-train:
	$(EMACS) -Q --batch -L lisp -L $(PHOTON) -l test/weights-train-test.el

test/fixtures/gguf-metadata.json: test/gguf-reference.py
	python3 $<

test/fixtures/gguf-metadata.gguf: test/fixtures/gguf-metadata.json
	@test -f $@

test/fixtures/gguf-tensors.gguf: test/fixtures/gguf-metadata.json
	@test -f $@

test/fixtures/gguf-writer-reference.gguf:
	python3 test/gguf-writer-reference.py

test-gguf: lisp/nl-llm-gguf.elc test/fixtures/gguf-metadata.gguf test/fixtures/gguf-tensors.gguf
	$(EMACS) -Q --batch -L lisp -l test/gguf-test.el

test-gguf-nelisp: test/fixtures/gguf-metadata.gguf test/fixtures/gguf-tensors.gguf
	$(NELISP) -L lisp --load test/gguf-test.el

test-gguf-edge: test/fixtures/gguf-metadata.gguf lisp/nl-llm-gguf.elc
	python3 test/gguf-edge-cases.py /tmp/gguf-edge
	GGUF_CASE_DIR=/tmp/gguf-edge GGUF_RUNTIME_NAME=emacs $(EMACS) -Q --batch -L lisp -l test/gguf-edge-test.el
	GGUF_CASE_DIR=/tmp/gguf-edge GGUF_RUNTIME_NAME=nelisp $(NELISP) -L lisp --load test/gguf-edge-test.el
	python3 test/gguf-edge-compare.py /tmp/gguf-edge

test-gguf-random: lisp/nl-llm-gguf.elc
	python3 test/gguf-random-generate.py /tmp/gguf-random
	GGUF_RANDOM_DIR=/tmp/gguf-random $(EMACS) -Q --batch -L lisp -l test/gguf-random-test.el
	GGUF_RANDOM_DIR=/tmp/gguf-random $(NELISP) -L lisp --load test/gguf-random-test.el

lisp/nl-llm-gguf-write.elc: lisp/nl-llm-gguf.elc

test-gguf-write: lisp/nl-llm-gguf-write.elc test/fixtures/gguf-metadata.gguf test/fixtures/gguf-tensors.gguf
	$(EMACS) -Q --batch -L lisp -l test/gguf-write-test.el
	$(NELISP) -L lisp --load test/gguf-write-test.el

tools/gguf.elc: tools/gguf.el lisp/nl-llm-gguf-write.elc
	$(EMACS) -Q --batch -L lisp -L tools \
	  --eval '(setq byte-compile-warnings (quote (not docstrings)))' \
	  -f batch-byte-compile $<

test-gguf-split: tools/gguf.elc test/fixtures/gguf-tensors.gguf
	python3 test/gguf-split-test.py

test-gguf-override: lisp/nl-llm-gguf.elc test/fixtures/gguf-override-reference.json
	$(EMACS) -Q --batch -L lisp -l test/gguf-override-test.el
	$(NELISP) -L lisp --load test/gguf-override-test.el

test/fixtures/gguf-writer-tensor-reference.gguf: test/gguf-writer-reference.py
	python3 test/gguf-writer-reference.py

test/fixtures/gguf-writer-duplicate-reference.gguf: test/gguf-writer-reference.py
	python3 test/gguf-writer-reference.py


test-gguf-new-writer: lisp/nl-llm-gguf-write.elc test/fixtures/gguf-writer-reference.gguf test/fixtures/gguf-writer-tensor-reference.gguf test/fixtures/gguf-writer-duplicate-reference.gguf test/gguf-writer-reference.py
	python3 test/gguf-writer-reference.py
	$(EMACS) -Q --batch -L lisp -l test/gguf-new-writer-test.el
	$(NELISP) -L lisp --load test/gguf-new-writer-test.el

test-gguf-report: tools/gguf.elc test/fixtures/gguf-tensors.gguf
	python3 test/gguf-report-test.py

test-gguf-hash: tools/gguf.elc test/fixtures/gguf-tensors.gguf
	python3 test/gguf-hash-test.py

test-gguf-set-metadata: tools/gguf.elc test/fixtures/gguf-metadata.gguf
	python3 test/gguf-set-metadata-test.py

test-gguf-new-metadata: tools/gguf.elc lisp/nl-llm-gguf-write.elc
	python3 test/gguf-new-metadata-test.py

test-gguf-safetensors: lisp/nl-llm-gguf.elc test/safetensors-validation-generate.py
	python3 test/safetensors-fixture.py
	PYTHONPATH=/tmp/llm/python-deps python3 test/safetensors-validation-generate.py /tmp/gguf-safetensors-cases
	SAFETENSORS_CASE_DIR=/tmp/gguf-safetensors-cases $(EMACS) -Q --batch -L lisp -l test/safetensors-test.el
	SAFETENSORS_CASE_DIR=/tmp/gguf-safetensors-cases $(NELISP) -L lisp --load test/safetensors-test.el

test-gguf-dump: tools/gguf.elc test/fixtures/gguf-metadata.gguf test/fixtures/gguf-tensors.gguf
	python3 test/gguf-dump-test.py

test-gguf-large-array: lisp/nl-llm-gguf.elc
	python3 test/gguf-large-array-test.py

test-gguf-tensor-types: lisp/nl-llm-gguf.elc
	python3 test/gguf-tensor-types-test.py

test-gguf-rank-zero: lisp/nl-llm-gguf.elc
	python3 test/gguf-rank-zero-test.py

test-gguf-hf-metadata: test/gguf-hf-metadata-generate.py lisp/nl-llm-gguf.elc lisp/nl-llm-gguf-write.elc
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-hf-metadata-generate.py /tmp/gguf-hf-cases
	GGUF_HF_CASE_DIR=/tmp/gguf-hf-cases $(EMACS) -Q --batch -L lisp -L tools -l test/gguf-hf-metadata-test.el

test-gguf-hf-metadata-nelisp: test/gguf-hf-metadata-generate.py
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-hf-metadata-generate.py /tmp/gguf-hf-cases
	GGUF_HF_CASE_DIR=/tmp/gguf-hf-cases $(NELISP) -L lisp -L tools --load test/gguf-hf-metadata-test.el

test-convert: lisp/nl-llm-convert-base.elc lisp/nl-llm-convert-vocab.elc lisp/nl-llm-convert-tensor-data.el lisp/nl-llm-convert-model-data.el test/convert-auto-ftype-generate.py test/convert-auto-ftype-test.el test/convert-qtype-generate.py test/convert-qtype-test.el test/convert-split-generate.py test/convert-split-test.el test/convert-text-hparams-generate.py test/convert-text-hparams-test.el test/convert-filter-tensors-generate.py test/convert-filter-tensors-test.el test/convert-gguf-parameters-generate.py test/convert-gguf-parameters-test.el test/convert-model-map-generate.py test/convert-model-map-test.el test/convert-prefix-filename-generate.py test/convert-prefix-filename-test.el test/convert-special-vocab-generate.py test/convert-special-vocab-test.el test/convert-special-vocab-normalizer-generate.py test/convert-special-vocab-normalizer-test.el test/convert-special-vocab-config-generate.py test/convert-special-vocab-config-test.el test/convert-special-vocab-merges-generate.py test/convert-special-vocab-merges-test.el test/convert-tokenizer-merges-generate.py test/convert-tokenizer-merges-test.el test/convert-tokenizer-config-generate.py test/convert-tokenizer-config-test.el test/convert-chat-template-generate.py test/convert-chat-template-test.el test/convert-post-processor-generate.py test/convert-post-processor-test.el test/convert-token-look-special-generate.py test/convert-token-look-special-test.el test/convert-pretokenizer-map-generate.py test/convert-pretokenizer-map-test.el test/convert-pretokenizer-check-generate.py test/convert-pretokenizer-check-test.el test/convert-bpe-encode-generate.py test/convert-bpe-encode-test.el test/convert-vocab-base-generate.py test/convert-vocab-base-test.el test/convert-vocab-model-parity-generate.py test/convert-vocab-model-parity-test.el test/convert-vocab-json-generate.py test/convert-vocab-json-test.el test/convert-spm-model-generate.py test/convert-spm-model-test.el test/convert-arctic-vocab-full-test.el test/convert-spm-writer-test.el test/convert-afmoe-generate.py test/convert-afmoe-test.el test/convert-afmoe-filter-generate.py test/convert-afmoe-filter-test.el test/convert-afmoe-modify-generate.py test/convert-afmoe-modify-test.el test/convert-aion-generate.py test/convert-aion-test.el test/convert-apertus-generate.py test/convert-apertus-test.el test/convert-apertus1p5-generate.py test/convert-apertus1p5-test.el test/convert-apertus1p5-vocab-generate.py test/convert-apertus1p5-vocab-test.el test/convert-arctic-generate.py test/convert-arctic-test.el test/convert-arctic-vocab-generate.py test/convert-arctic-vocab-test.el test/convert-arctic-vocab-full-test.el test/convert-beam-generate.py test/convert-beam-test.el test/convert-beam-filter-generate.py test/convert-beam-filter-test.el test/convert-beam-shape-generate.py test/convert-beam-shape-test.el test/convert-beam-experts-generate.py test/convert-beam-experts-test.el test/convert-beam-prepare-generate.py test/convert-beam-prepare-test.el test/convert-beam-init-generate.py test/convert-beam-init-test.el test/convert-beam-vocab-generate.py test/convert-beam-vocab-test.el test/convert-beam-modify-generate.py test/convert-beam-modify-test.el test/convert-bienenelfe1-init-generate.py test/convert-bienenelfe1-init-test.el test/convert-bienenelfe1-gguf-generate.py test/convert-bienenelfe1-gguf-test.el test/convert-bitnet-generate.py test/convert-bitnet-test.el test/convert-bitnet-modify-generate.py test/convert-bitnet-modify-test.el test/convert-bloom-gguf-generate.py test/convert-bloom-gguf-test.el test/convert-bloom-modify-generate.py test/convert-bloom-modify-test.el test/convert-baichuan-permute-generate.py test/convert-baichuan-permute-test.el test/convert-baichuan-ops-generate.py test/convert-baichuan-ops-test.el test/convert-baichuan-modify-generate.py test/convert-baichuan-modify-test.el test/convert-bailingmoe-gguf-generate.py test/convert-bailingmoe-gguf-test.el test/convert-bailingmoe2-gguf-generate.py test/convert-bailingmoe2-gguf-test.el test/convert-bailingmoe-permute-generate.py test/convert-bailingmoe-permute-test.el test/convert-bailingmoe3-attention-generate.py test/convert-bailingmoe3-attention-test.el test/convert-bailingmoe3-gguf-generate.py test/convert-bailingmoe3-gguf-test.el test/convert-bailingmoe3-filter-generate.py test/convert-bailingmoe3-filter-test.el test/convert-bailingmoe3vl-gguf-generate.py test/convert-bailingmoe3vl-gguf-test.el test/convert-bailingmoe3vl-vision-gguf-generate.py test/convert-bailingmoe3vl-vision-gguf-test.el test/convert-bailingmoe3vl-vision-filter-generate.py test/convert-bailingmoe3vl-vision-filter-test.el test/convert-bailingmoe3-init-generate.py test/convert-bailingmoe3-init-test.el test/convert-bailingmoe3-simple-modify-generate.py test/convert-bailingmoe3-simple-modify-test.el test/convert-bailingmoe3-kv-b-generate.py test/convert-bailingmoe3-kv-b-test.el test/convert-bailingmoe3-experts-generate.py test/convert-bailingmoe3-experts-test.el test/convert-bailingmoe3-prepare-generate.py test/convert-bailingmoe3-prepare-test.el test/convert-bailingmoe3-mtp-generate.py test/convert-bailingmoe3-mtp-test.el test/convert-bailingmoe3-index-generate.py test/convert-bailingmoe3-index-test.el test/convert-bailingmoe3vl-text-filter-generate.py test/convert-bailingmoe3vl-text-filter-test.el test/convert-bailingmoe3-vocab-generate.py test/convert-bailingmoe3-vocab-test.el test/convert-bailingmoe3vl-vision-init-generate.py test/convert-bailingmoe3vl-vision-init-test.el test/convert-bailingmoe3vl-vision-modify-generate.py test/convert-bailingmoe3vl-vision-modify-test.el test/convert-qwen3vl-vision-modify-generate.py test/convert-qwen3vl-vision-modify-test.el test/convert-qwen3vl-vision-init-generate.py test/convert-qwen3vl-vision-init-test.el test/convert-qwen3vl-vision-gguf-generate.py test/convert-qwen3vl-vision-gguf-test.el test/convert-qwen3vl-vision-filter-generate.py test/convert-qwen3vl-vision-filter-test.el test/convert-mmproj-gguf-generate.py test/convert-mmproj-gguf-test.el test/convert-mmproj-config-generate.py test/convert-mmproj-config-test.el test/convert-mmproj-filename-generate.py test/convert-mmproj-filename-test.el test/convert-mmproj-init-generate.py test/convert-mmproj-init-test.el test/convert-mmproj-filter-generate.py test/convert-mmproj-filter-test.el test/convert-fp8-scale-generate.py test/convert-fp8-scale-test.el test/convert-prepare-fp8-generate.py test/convert-prepare-fp8-test.el test/convert-nvfp4-detection-generate.py test/convert-nvfp4-detection-test.el test/convert-prepare-quantization-generate.py test/convert-prepare-quantization-test.el test/convert-scale-trivial-generate.py test/convert-scale-trivial-test.el test/convert-kv-scale-generate.py test/convert-kv-scale-test.el test/convert-scale-write-generate.py test/convert-scale-write-test.el test/convert-scales-write-generate.py test/convert-scales-write-test.el test/convert-ple-filter-generate.py test/convert-ple-filter-test.el test/convert-fp8-map-names-generate.py test/convert-fp8-map-names-test.el test/convert-fp8-scale-transform-generate.py test/convert-fp8-scale-transform-test.el test/convert-prec-a4-generate.py test/convert-prec-a4-test.el test/convert-f32-required-generate.py test/convert-f32-required-test.el test/convert-force-quant-generate.py test/convert-force-quant-test.el test/convert-tensor-name-format-generate.py test/convert-tensor-name-format-test.el test/convert-map-tensor-name-generate.py test/convert-map-tensor-name-test.el test/convert-fp8-layout-generate.py test/convert-fp8-layout-test.el test/convert-fp8-scale-weight-generate.py test/convert-fp8-scale-weight-test.el test/convert-fp8-channel-scale-generate.py test/convert-fp8-channel-scale-test.el test/convert-fp8-layout-action-generate.py test/convert-fp8-layout-action-test.el test/convert-fp8-preserve-generate.py test/convert-fp8-preserve-test.el test/convert-bailingmoe3vl-index-generate.py test/convert-bailingmoe3vl-index-test.el test/convert-pooling-generate.py test/convert-pooling-test.el test/convert-bert-init-generate.py test/convert-bert-init-test.el test/convert-bert-gguf-generate.py test/convert-bert-gguf-test.el test/convert-bert-filter-generate.py test/convert-bert-filter-test.el test/convert-bert-extra-dense-generate.py test/convert-bert-extra-dense-test.el test/convert-bert-modify-generate.py test/convert-bert-modify-test.el test/convert-bert-vocab-generate.py test/convert-bert-vocab-test.el test/convert-bert-xlmr-generate.py test/convert-bert-xlmr-test.el test/convert-bert-seq-filter-generate.py test/convert-bert-seq-filter-test.el test/convert-bert-seq-gguf-generate.py test/convert-bert-seq-gguf-test.el test/convert-distilbert-filter-generate.py test/convert-distilbert-filter-test.el test/convert-distilbert-gguf-generate.py test/convert-distilbert-gguf-test.el test/convert-roberta-vocab-generate.py test/convert-roberta-vocab-test.el test/convert-roberta-modify-generate.py test/convert-roberta-modify-test.el test/convert-roberta-filter-generate.py test/convert-roberta-filter-test.el test/convert-roberta-init-generate.py test/convert-roberta-init-test.el test/convert-nomicbert-filter-generate.py test/convert-nomicbert-filter-test.el test/convert-nomicbert-gguf-generate.py test/convert-nomicbert-gguf-test.el test/convert-nomicbert-tokenizer-generate.py test/convert-nomicbert-tokenizer-test.el test/convert-nomicbert-vocab-generate.py test/convert-nomicbert-vocab-test.el test/convert-nomicbert-modify-generate.py test/convert-nomicbert-modify-test.el test/convert-nomicbert-init-generate.py test/convert-nomicbert-init-test.el test/convert-neobert-gguf-generate.py test/convert-neobert-gguf-test.el test/convert-neobert-filter-generate.py test/convert-neobert-filter-test.el test/convert-eurobert-generate.py test/convert-eurobert-test.el test/convert-xlmr-filter-generate.py test/convert-xlmr-filter-test.el test/convert-xlmr-init-generate.py test/convert-xlmr-init-test.el test/convert-xlmr-vocab-generate.py test/convert-xlmr-vocab-test.el test/convert-xlmr-set-type-generate.py test/convert-xlmr-set-type-test.el test/convert-xlmr-write-generate.py test/convert-xlmr-write-test.el test/convert-xlmr-lora-parameters-generate.py test/convert-xlmr-lora-parameters-test.el test/convert-xlmr-extra-writers-generate.py test/convert-xlmr-extra-writers-test.el test/convert-xlmr-modify-generate.py test/convert-xlmr-modify-test.el test/convert-jina-bert-v2-vocab-generate.py test/convert-jina-bert-v2-vocab-test.el test/convert-modernbert-basic-generate.py test/convert-modernbert-basic-test.el test/convert-modernbert-vocab-base-generate.py test/convert-modernbert-vocab-base-test.el test/convert-modernbert-gguf-generate.py test/convert-modernbert-gguf-test.el test/convert-modernbert-modify-generate.py test/convert-modernbert-modify-test.el test/convert-modernbert-decision-gguf-generate.py test/convert-modernbert-decision-gguf-test.el test/convert-modernbert-decision-filter-generate.py test/convert-modernbert-decision-filter-test.el test/convert-modernbert-decision-modify-generate.py test/convert-modernbert-decision-modify-test.el test/convert-modernbert-decision-hparams-generate.py test/convert-modernbert-decision-hparams-test.el test/convert-modernbert-decision-checkpoint-generate.py test/convert-modernbert-decision-checkpoint-test.el test/convert-modernbert-decision-template-generate.py test/convert-modernbert-decision-template-test.el test/convert-modernbert-decision-vocab-generate.py test/convert-modernbert-decision-vocab-test.el lisp/nl-llm-convert-spm.elc lisp/nl-llm-convert-arctic.elc lisp/nl-llm-gguf.elc lisp/nl-llm-convert-pretokenizer-data.el lisp/nl-llm-vocab.elc lisp/nl-llm-unicode-data.el test/convert-tensor-data-generate.py test/convert-tensor-map-generate.py test/convert-tensor-map-test.el test/convert-architecture-generate.py test/convert-architecture-test.el test/convert-hparam-generate.py test/convert-hparam-test.el test/convert-hparams-generate.py test/convert-hparams-test.el test/convert-parts-generate.py test/convert-parts-test.el test/convert-index-generate.py test/convert-index-test.el test/convert-hand-cases-generate.py test/convert-nvfp4-compressed-names-generate.py test/convert-nvfp4-compressed-names-test.el test/convert-nvfp4-pack-generate.py test/convert-nvfp4-pack-test.el test/convert-nvfp4-repack-generate.py test/convert-nvfp4-repack-test.el test/convert-nvfp4-flush-generate.py test/convert-nvfp4-flush-test.el test/convert-nvfp4-weight-action-generate.py test/convert-nvfp4-weight-action-test.el test/convert-nvfp4-expert-key-generate.py test/convert-nvfp4-expert-key-test.el test/convert-nvfp4-generate-generate.py test/convert-nvfp4-generate-test.el test/convert-required-scales-generate.py test/convert-required-scales-test.el test/convert-fp8-input-scale-name-generate.py test/convert-fp8-input-scale-name-test.el test/convert-fp8-input-scale-shape-generate.py test/convert-fp8-input-scale-shape-test.el test/convert-fp8-merged-expert-name-generate.py test/convert-fp8-merged-expert-name-test.el test/convert-fp8-scale-target-types-generate.py test/convert-fp8-scale-target-types-test.el test/convert-models-generate.py test/convert-model-coverage.json test/convert-fp8-expert-group-generate.py test/convert-fp8-expert-group-test.el test/convert-fp8-packed-expert-scale-generate.py test/convert-fp8-packed-expert-scale-test.el test/convert-fp8-repeat-scale-generate.py test/convert-fp8-repeat-scale-test.el test/convert-fp8-merge-expert-scales-generate.py test/convert-fp8-merge-expert-scales-test.el test/convert-fp8-consumed-generate.py test/convert-fp8-consumed-test.el test/convert-fp8-channel-fallback-generate.py test/convert-fp8-channel-fallback-test.el test/convert-fp8-scale-output-name-generate.py test/convert-fp8-scale-output-name-test.el test/convert-fp8-expert-input-value-generate.py test/convert-fp8-expert-input-value-test.el test/convert-modelbase-init-generate.py test/convert-modelbase-init-test.el test/convert-modelbase-filter-generate.py test/convert-modelbase-filter-test.el test/convert-textmodel-init-generate.py test/convert-textmodel-init-test.el test/convert-model-registry-generate.py test/convert-model-registry-test.el test/convert-hparams-loader-generate.py test/convert-hparams-loader-test.el test/convert-model-subclass-generate.py test/convert-model-subclass-test.el test/convert-hparams-guess-generate.py test/convert-hparams-guess-test.el test/convert-qkv-fusion-generate.py test/convert-qkv-fusion-test.el test/convert-gate-up-fusion-generate.py test/convert-gate-up-fusion-test.el test/convert-hadamard-folded-names-generate.py test/convert-hadamard-folded-names-test.el test/convert-hadamard-metadata-generate.py test/convert-hadamard-metadata-test.el test/convert-base-filter-generate.py test/convert-base-filter-test.el lisp/nl-llm-convert-codeshell.elc test/convert-codeshell-generate.py test/convert-codeshell-test.el lisp/nl-llm-convert-maincoder.elc test/convert-maincoder-generate.py test/convert-maincoder-test.el lisp/nl-llm-convert-nanbeige.elc test/convert-nanbeige-generate.py test/convert-nanbeige-test.el lisp/nl-llm-convert-starcoder.elc test/convert-starcoder-generate.py test/convert-starcoder-test.el lisp/nl-llm-convert-orion.elc test/convert-orion-generate.py test/convert-orion-test.el lisp/nl-llm-convert-flint.elc test/convert-flint-generate.py test/convert-flint-test.el lisp/nl-llm-convert-gptneox.elc test/convert-gptneox-generate.py test/convert-gptneox-test.el test/convert-gptneox-modify-generate.py test/convert-gptneox-modify-test.el lisp/nl-llm-convert-granite.elc test/convert-granite-filter-generate.py test/convert-granite-filter-test.el test/convert-granite4-projector-map-generate.py test/convert-granite4-projector-map-test.el test/convert-granite4-gguf-generate.py test/convert-granite4-gguf-test.el test/convert-granite4-modify-generate.py test/convert-granite4-modify-test.el lisp/nl-llm-convert-stablelm.elc test/convert-stablelm-generate.py test/convert-stablelm-test.el lisp/nl-llm-convert-mpt.elc test/convert-mpt-generate.py test/convert-mpt-test.el lisp/nl-llm-convert-falcon.elc test/convert-falcon-generate.py test/convert-falcon-test.el lisp/nl-llm-convert-bloom.elc test/convert-bloom-generate.py test/convert-bloom-test.el lisp/nl-llm-convert-gpt2.elc test/convert-gpt2-generate.py test/convert-gpt2-test.el test/convert-gpt2-modify-generate.py test/convert-gpt2-modify-test.el test/convert-rugpt3xl-generate.py test/convert-rugpt3xl-test.el lisp/nl-llm-convert-t5.elc test/convert-t5-generate.py test/convert-t5-test.el lisp/nl-llm-convert-refact.elc test/convert-refact-generate.py test/convert-refact-test.el lisp/nl-llm-convert-openelm.elc test/convert-openelm-generate.py test/convert-openelm-test.el lisp/nl-llm-convert-arwkv7.elc test/convert-arwkv7-generate.py test/convert-arwkv7-test.el lisp/nl-llm-convert-jais.elc test/convert-jais-generate.py test/convert-jais-test.el test/convert-jais2-generate.py test/convert-jais2-test.el test/convert-jais-filter-generate.py test/convert-jais-filter-test.el test/convert-jais-vocab-generate.py test/convert-jais-vocab-test.el test/convert-jais-init-generate.py test/convert-jais-init-test.el test/convert-jais-prepare-generate.py test/convert-jais-prepare-test.el test/convert-jais-alibi-generate.py test/convert-jais-alibi-test.el test/convert-jais-modify-generate.py test/convert-jais-modify-test.el lisp/nl-llm-convert-jamba.el test/convert-jamba-generate.py test/convert-jamba-test.el test/convert-jamba-vocab-generate.py test/convert-jamba-vocab-test.el test/convert-jamba-prepare-generate.py test/convert-jamba-prepare-test.el test/convert-jamba-modify-generate.py test/convert-jamba-modify-test.el lisp/nl-llm-convert-januspro.el test/convert-januspro-vision-generate.py test/convert-januspro-vision-test.el test/convert-januspro-filter-generate.py test/convert-januspro-filter-test.el test/convert-januspro-init-generate.py test/convert-januspro-init-test.el test/convert-januspro-aligner-generate.py test/convert-januspro-aligner-test.el test/convert-januspro-vision-filter-generate.py test/convert-januspro-vision-filter-test.el test/convert-januspro-modify-generate.py test/convert-januspro-modify-test.el lisp/nl-llm-convert-gemma.elc test/convert-gemma-generate.py test/convert-gemma-test.el test/convert-gemma-filter-generate.py test/convert-gemma-filter-test.el test/convert-gemma-vocab-generate.py test/convert-gemma-vocab-test.el test/convert-gemma-modify-generate.py test/convert-gemma-modify-test.el test/convert-gemma2-generate.py test/convert-gemma2-test.el test/convert-gemma2-vocab-generate.py test/convert-gemma2-vocab-test.el test/convert-gemma3-vocab-generate.py test/convert-gemma3-vocab-test.el test/convert-gemma3-modify-generate.py test/convert-gemma3-modify-test.el test/convert-gemma3-parameters-generate.py test/convert-gemma3-parameters-test.el test/convert-embedding-gemma-generate.py test/convert-embedding-gemma-test.el test/convert-embedding-gemma-prefix-generate.py test/convert-embedding-gemma-prefix-test.el test/convert-embedding-gemma-tensors-generate.py test/convert-embedding-gemma-tensors-test.el test/convert-embedding-gemma-init-generate.py test/convert-embedding-gemma-init-test.el test/convert-gemma3-vision-filter-generate.py test/convert-gemma3-vision-filter-test.el test/convert-gemma3-vision-force-generate.py test/convert-gemma3-vision-force-test.el test/convert-gemma3-vision-gguf-generate.py test/convert-gemma3-vision-gguf-test.el test/convert-gemma3-vision-modify-generate.py test/convert-gemma3-vision-modify-test.el test/convert-gemma3n-filter-generate.py test/convert-gemma3n-filter-test.el test/convert-gemma3n-norm-generate.py test/convert-gemma3n-norm-test.el test/convert-gemma3n-vocab-generate.py test/convert-gemma3n-vocab-test.el test/convert-gemma3n-parameters-generate.py test/convert-gemma3n-parameters-test.el test/convert-gemma3n-stack-generate.py test/convert-gemma3n-stack-test.el test/convert-gemma3n-modify-generate.py test/convert-gemma3n-modify-test.el test/convert-gemma3n-init-generate.py test/convert-gemma3n-init-test.el test/convert-gemma4-norm-generate.py test/convert-gemma4-norm-test.el test/convert-gemma4-vocab-generate.py test/convert-gemma4-vocab-test.el test/convert-gemma4-parameters-generate.py test/convert-gemma4-parameters-test.el test/convert-gemma4-extra-generate.py test/convert-gemma4-extra-test.el test/convert-gemma4-filter-generate.py test/convert-gemma4-filter-test.el test/convert-gemma4-modify-generate.py test/convert-gemma4-modify-test.el test/convert-gemma4-nvfp4-generate.py test/convert-gemma4-nvfp4-test.el test/convert-gemma4-dspark-filter-generate.py test/convert-gemma4-dspark-filter-test.el test/convert-gemma4-dspark-init-generate.py test/convert-gemma4-dspark-init-test.el test/convert-gemma4-dspark-parameters-generate.py test/convert-gemma4-dspark-parameters-test.el test/convert-gemma4-dspark-extra-generate.py test/convert-gemma4-dspark-extra-test.el test/convert-gemma4-dspark-vocab-generate.py test/convert-gemma4-dspark-vocab-test.el test/convert-gemma4-dspark-modify-generate.py test/convert-gemma4-dspark-modify-test.el test/convert-gemma4-unified-suppress-generate.py test/convert-gemma4-unified-suppress-test.el test/convert-gemma4-assistant-filter-generate.py test/convert-gemma4-assistant-filter-test.el test/convert-gemma4-assistant-parameters-generate.py test/convert-gemma4-assistant-parameters-test.el test/convert-gemma4-vision-force-generate.py test/convert-gemma4-vision-force-test.el test/convert-gemma4-mmproj-parameters-generate.py test/convert-gemma4-mmproj-parameters-test.el test/convert-gemma4-mmproj-modify-generate.py test/convert-gemma4-mmproj-modify-test.el test/convert-gemma4-mmproj-init-generate.py test/convert-gemma4-mmproj-init-test.el test/convert-gemma4-unified-mmproj-init-generate.py test/convert-gemma4-unified-mmproj-init-test.el test/convert-gemma4-unified-mmproj-parameters-generate.py test/convert-gemma4-unified-mmproj-parameters-test.el test/convert-gemma4-unified-mmproj-modify-generate.py test/convert-gemma4-unified-mmproj-modify-test.el test/convert-embedding-gemma2-generate.py test/convert-embedding-gemma2-test.el lisp/nl-llm-convert-phi2.elc test/convert-phi2-generate.py test/convert-phi2-test.el lisp/nl-llm-convert-mamba.elc test/convert-mamba-generate.py test/convert-mamba-test.el lisp/nl-llm-convert-plamo.elc test/convert-plamo-generate.py test/convert-plamo-test.el lisp/nl-llm-convert-minicpm3.elc test/convert-minicpm3-generate.py test/convert-minicpm3-test.el lisp/nl-llm-convert-mamba2.elc test/convert-mamba2-generate.py test/convert-mamba2-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-auto-ftype-generate.py /tmp/convert-auto-ftype-cases.json
	CONVERT_AUTO_FTYPE_CASES=/tmp/convert-auto-ftype-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-auto-ftype-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-qtype-generate.py /tmp/convert-qtype-cases.json
	CONVERT_QTYPE_CASES=/tmp/convert-qtype-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qtype-test.el
	python3 test/convert-split-generate.py /tmp/convert-split-cases.json
	CONVERT_SPLIT_CASES=/tmp/convert-split-cases.json CONVERT_SPLIT_TABLE=docs/convert-split-hand-cases.md $(EMACS) -Q --batch -L lisp -l test/convert-split-test.el
	python3 test/convert-text-hparams-generate.py /tmp/convert-text-hparams-cases.json
	CONVERT_TEXT_HPARAM_CASES=/tmp/convert-text-hparams-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-text-hparams-test.el
	python3 test/convert-filter-tensors-generate.py /tmp/convert-filter-tensors-cases.json
	CONVERT_FILTER_TENSORS_CASES=/tmp/convert-filter-tensors-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-filter-tensors-test.el
	python3 test/convert-gguf-parameters-generate.py /tmp/convert-gguf-parameters-cases.json
	CONVERT_GGUF_PARAMETERS_CASES=/tmp/convert-gguf-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gguf-parameters-test.el
	python3 test/convert-model-map-generate.py /tmp/convert-model-map-cases.json
	CONVERT_MODEL_MAP_CASES=/tmp/convert-model-map-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-model-map-test.el
	python3 test/convert-prefix-filename-generate.py /tmp/convert-prefix-filename-cases.json
	CONVERT_PREFIX_FILENAME_CASES=/tmp/convert-prefix-filename-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-prefix-filename-test.el
	python3 test/convert-special-vocab-generate.py /tmp/convert-special-vocab-cases.json
	CONVERT_SPECIAL_VOCAB_CASES=/tmp/convert-special-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-special-vocab-test.el
	python3 test/convert-special-vocab-normalizer-generate.py /tmp/convert-special-vocab-normalizer-cases.json
	CONVERT_SPECIAL_VOCAB_NORMALIZER_CASES=/tmp/convert-special-vocab-normalizer-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-special-vocab-normalizer-test.el
	python3 test/convert-special-vocab-config-generate.py /tmp/convert-special-vocab-config-cases.json
	CONVERT_SPECIAL_VOCAB_CONFIG_CASES=/tmp/convert-special-vocab-config-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-special-vocab-config-test.el
	python3 test/convert-special-vocab-merges-generate.py /tmp/convert-special-vocab-merges-cases.json
	CONVERT_SPECIAL_VOCAB_MERGES_CASES=/tmp/convert-special-vocab-merges-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-special-vocab-merges-test.el
	python3 test/convert-tokenizer-merges-generate.py /tmp/convert-tokenizer-merges-cases.json
	CONVERT_TOKENIZER_MERGES_CASES=/tmp/convert-tokenizer-merges-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-tokenizer-merges-test.el
	python3 test/convert-tokenizer-config-generate.py /tmp/convert-tokenizer-config-cases.json
	CONVERT_TOKENIZER_CONFIG_CASES=/tmp/convert-tokenizer-config-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-tokenizer-config-test.el
	python3 test/convert-chat-template-generate.py /tmp/convert-chat-template-cases.json
	CONVERT_CHAT_TEMPLATE_CASES=/tmp/convert-chat-template-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-chat-template-test.el
	python3 test/convert-post-processor-generate.py /tmp/convert-post-processor-cases.json
	CONVERT_POST_PROCESSOR_CASES=/tmp/convert-post-processor-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-post-processor-test.el
	python3 test/convert-token-look-special-generate.py /tmp/convert-token-look-special-cases.json
	CONVERT_TOKEN_LOOK_SPECIAL_CASES=/tmp/convert-token-look-special-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-token-look-special-test.el
	python3 test/convert-pretokenizer-map-generate.py --check
	python3 test/convert-pretokenizer-map-generate.py /tmp/convert-pretokenizer-cases.json
	CONVERT_PRETOKENIZER_CASES=/tmp/convert-pretokenizer-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-pretokenizer-map-test.el
	python3 test/convert-pretokenizer-check-generate.py /tmp/convert-pretokenizer-check-case.json
	CONVERT_PRETOKENIZER_CHECK_CASE=/tmp/convert-pretokenizer-check-case.json $(EMACS) -Q --batch -L lisp -l test/convert-pretokenizer-check-test.el
	python3 test/convert-bpe-encode-generate.py /tmp/convert-bpe-cases.json
	CONVERT_BPE_CASES=/tmp/convert-bpe-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bpe-encode-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-vocab-base-generate.py /tmp/convert-vocab-base-cases.json
	CONVERT_VOCAB_BASE_CASES=/tmp/convert-vocab-base-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-vocab-base-test.el
	python3 test/convert-vocab-model-parity-generate.py /tmp/convert-vocab-model-cases.json
	CONVERT_VOCAB_MODEL_CASES=/tmp/convert-vocab-model-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-vocab-model-parity-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-vocab-json-generate.py /tmp/convert-vocab-json-case.json
	CONVERT_VOCAB_JSON_CASE=/tmp/convert-vocab-json-case.json $(EMACS) -Q --batch -L lisp -l test/convert-vocab-json-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-spm-model-generate.py /tmp/convert-spm-model-cases
	CONVERT_SPM_MODEL_CASES=/tmp/convert-spm-model-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-spm-model-test.el
	CONVERT_ARCTIC_VOCAB_FULL_CASES=/tmp/convert-spm-model-cases.arctic.json $(EMACS) -Q --batch -L lisp -l test/convert-arctic-vocab-full-test.el
	python3 test/convert-beam-generate.py /tmp/convert-beam-cases.json
	CONVERT_BEAM_CASES=/tmp/convert-beam-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-test.el
	python3 test/convert-beam-filter-generate.py /tmp/convert-beam-filter-cases.json
	CONVERT_BEAM_FILTER_CASES=/tmp/convert-beam-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-filter-test.el
	python3 test/convert-beam-shape-generate.py /tmp/convert-beam-shape-cases.json
	CONVERT_BEAM_SHAPE_CASES=/tmp/convert-beam-shape-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-shape-test.el
	python3 test/convert-beam-experts-generate.py /tmp/convert-beam-experts-cases.json
	CONVERT_BEAM_EXPERTS_CASES=/tmp/convert-beam-experts-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-experts-test.el
	python3 test/convert-beam-prepare-generate.py /tmp/convert-beam-prepare-cases.json
	CONVERT_BEAM_PREPARE_CASES=/tmp/convert-beam-prepare-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-prepare-test.el
	python3 test/convert-beam-init-generate.py /tmp/convert-beam-init-cases.json
	CONVERT_BEAM_INIT_CASES=/tmp/convert-beam-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-init-test.el
	python3 test/convert-beam-vocab-generate.py /tmp/convert-beam-vocab-cases.json
	CONVERT_BEAM_VOCAB_CASES=/tmp/convert-beam-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-vocab-test.el
	python3 test/convert-beam-modify-generate.py /tmp/convert-beam-modify-cases.json
	CONVERT_BEAM_MODIFY_CASES=/tmp/convert-beam-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-beam-modify-test.el
	python3 test/convert-bienenelfe1-init-generate.py /tmp/convert-bienenelfe1-init-cases.json
	CONVERT_BIENENELFE1_INIT_CASES=/tmp/convert-bienenelfe1-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bienenelfe1-init-test.el
	python3 test/convert-bienenelfe1-gguf-generate.py /tmp/convert-bienenelfe1-gguf-cases.json
	CONVERT_BIENENELFE1_GGUF_CASES=/tmp/convert-bienenelfe1-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bienenelfe1-gguf-test.el
	python3 test/convert-bitnet-generate.py /tmp/convert-bitnet-cases.json
	CONVERT_BITNET_CASES=/tmp/convert-bitnet-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bitnet-test.el
	python3 test/convert-bitnet-modify-generate.py /tmp/convert-bitnet-modify-cases.json
	CONVERT_BITNET_MODIFY_CASES=/tmp/convert-bitnet-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bitnet-modify-test.el
	python3 test/convert-bloom-gguf-generate.py /tmp/convert-bloom-gguf-cases.json
	CONVERT_BLOOM_GGUF_CASES=/tmp/convert-bloom-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bloom-gguf-test.el
	python3 test/convert-bloom-modify-generate.py /tmp/convert-bloom-modify-cases.json
	CONVERT_BLOOM_MODIFY_CASES=/tmp/convert-bloom-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bloom-modify-test.el
	python3 test/convert-baichuan-permute-generate.py /tmp/convert-baichuan-permute-cases.json
	CONVERT_BAICHUAN_PERMUTE_CASES=/tmp/convert-baichuan-permute-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-baichuan-permute-test.el
	python3 test/convert-baichuan-ops-generate.py /tmp/convert-baichuan-ops-cases.json
	CONVERT_BAICHUAN_OPS_CASES=/tmp/convert-baichuan-ops-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-baichuan-ops-test.el
	python3 test/convert-baichuan-modify-generate.py /tmp/convert-baichuan-modify-cases.json
	CONVERT_BAICHUAN_MODIFY_CASES=/tmp/convert-baichuan-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-baichuan-modify-test.el
	python3 test/convert-bailingmoe-gguf-generate.py /tmp/convert-bailingmoe-gguf-cases.json
	CONVERT_BAILINGMOE_GGUF_CASES=/tmp/convert-bailingmoe-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe-gguf-test.el
	python3 test/convert-bailingmoe2-gguf-generate.py /tmp/convert-bailingmoe2-gguf-cases.json
	CONVERT_BAILINGMOE2_GGUF_CASES=/tmp/convert-bailingmoe2-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe2-gguf-test.el
	python3 test/convert-bailingmoe-permute-generate.py /tmp/convert-bailingmoe-permute-cases.json
	CONVERT_BAILINGMOE_PERMUTE_CASES=/tmp/convert-bailingmoe-permute-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe-permute-test.el
	python3 test/convert-bailingmoe3-attention-generate.py /tmp/convert-bailingmoe3-attention-cases.json
	CONVERT_BAILINGMOE3_ATTENTION_CASES=/tmp/convert-bailingmoe3-attention-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-attention-test.el
	python3 test/convert-bailingmoe3-gguf-generate.py /tmp/convert-bailingmoe3-gguf-cases.json
	CONVERT_BAILINGMOE3_GGUF_CASES=/tmp/convert-bailingmoe3-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-gguf-test.el
	python3 test/convert-bailingmoe3-filter-generate.py /tmp/convert-bailingmoe3-filter-cases.json
	CONVERT_BAILINGMOE3_FILTER_CASES=/tmp/convert-bailingmoe3-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-filter-test.el
	python3 test/convert-bailingmoe3vl-gguf-generate.py /tmp/convert-bailingmoe3vl-gguf-cases.json
	CONVERT_BAILINGMOE3VL_GGUF_CASES=/tmp/convert-bailingmoe3vl-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-gguf-test.el
	python3 test/convert-bailingmoe3vl-vision-gguf-generate.py /tmp/convert-bailingmoe3vl-vision-gguf-cases.json
	CONVERT_BAILINGMOE3VL_VISION_GGUF_CASES=/tmp/convert-bailingmoe3vl-vision-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-vision-gguf-test.el
	python3 test/convert-bailingmoe3vl-vision-filter-generate.py /tmp/convert-bailingmoe3vl-vision-filter-cases.json
	CONVERT_BAILINGMOE3VL_VISION_FILTER_CASES=/tmp/convert-bailingmoe3vl-vision-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-vision-filter-test.el
	python3 test/convert-bailingmoe3-init-generate.py /tmp/convert-bailingmoe3-init-cases.json
	CONVERT_BAILINGMOE3_INIT_CASES=/tmp/convert-bailingmoe3-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-init-test.el
	python3 test/convert-bailingmoe3-simple-modify-generate.py /tmp/convert-bailingmoe3-simple-modify-cases.json
	CONVERT_BAILINGMOE3_SIMPLE_MODIFY_CASES=/tmp/convert-bailingmoe3-simple-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-simple-modify-test.el
	python3 test/convert-bailingmoe3-kv-b-generate.py /tmp/convert-bailingmoe3-kv-b-cases.json
	CONVERT_BAILINGMOE3_KV_B_CASES=/tmp/convert-bailingmoe3-kv-b-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-kv-b-test.el
	python3 test/convert-bailingmoe3-experts-generate.py /tmp/convert-bailingmoe3-experts-cases.json
	CONVERT_BAILINGMOE3_EXPERTS_CASES=/tmp/convert-bailingmoe3-experts-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-experts-test.el
	python3 test/convert-bailingmoe3-prepare-generate.py /tmp/convert-bailingmoe3-prepare-cases.json
	CONVERT_BAILINGMOE3_PREPARE_CASES=/tmp/convert-bailingmoe3-prepare-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-prepare-test.el
	python3 test/convert-bailingmoe3-mtp-generate.py /tmp/convert-bailingmoe3-mtp-cases.json
	CONVERT_BAILINGMOE3_MTP_CASES=/tmp/convert-bailingmoe3-mtp-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-mtp-test.el
	python3 test/convert-bailingmoe3-index-generate.py /tmp/convert-bailingmoe3-index-cases.json
	CONVERT_BAILINGMOE3_INDEX_CASES=/tmp/convert-bailingmoe3-index-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-index-test.el
	python3 test/convert-bailingmoe3vl-text-filter-generate.py /tmp/convert-bailingmoe3vl-text-filter-cases.json
	CONVERT_BAILINGMOE3VL_TEXT_FILTER_CASES=/tmp/convert-bailingmoe3vl-text-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-text-filter-test.el
	python3 test/convert-bailingmoe3-vocab-generate.py /tmp/convert-bailingmoe3-vocab-cases.json
	CONVERT_BAILINGMOE3_VOCAB_CASES=/tmp/convert-bailingmoe3-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3-vocab-test.el
	python3 test/convert-bailingmoe3vl-vision-init-generate.py /tmp/convert-bailingmoe3vl-vision-init-cases.json
	CONVERT_BAILINGMOE3VL_VISION_INIT_CASES=/tmp/convert-bailingmoe3vl-vision-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-vision-init-test.el
	python3 test/convert-bailingmoe3vl-vision-modify-generate.py /tmp/convert-bailingmoe3vl-vision-modify-cases.json
	CONVERT_BAILINGMOE3VL_VISION_MODIFY_CASES=/tmp/convert-bailingmoe3vl-vision-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-vision-modify-test.el
	python3 test/convert-qwen3vl-vision-modify-generate.py /tmp/convert-qwen3vl-vision-modify-cases.json
	CONVERT_QWEN3VL_VISION_MODIFY_CASES=/tmp/convert-qwen3vl-vision-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qwen3vl-vision-modify-test.el
	python3 test/convert-qwen3vl-vision-init-generate.py /tmp/convert-qwen3vl-vision-init-cases.json
	CONVERT_QWEN3VL_VISION_INIT_CASES=/tmp/convert-qwen3vl-vision-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qwen3vl-vision-init-test.el
	python3 test/convert-qwen3vl-vision-gguf-generate.py /tmp/convert-qwen3vl-vision-gguf-cases.json
	CONVERT_QWEN3VL_VISION_GGUF_CASES=/tmp/convert-qwen3vl-vision-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qwen3vl-vision-gguf-test.el
	python3 test/convert-qwen3vl-vision-filter-generate.py /tmp/convert-qwen3vl-vision-filter-cases.json
	CONVERT_QWEN3VL_VISION_FILTER_CASES=/tmp/convert-qwen3vl-vision-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qwen3vl-vision-filter-test.el
	python3 test/convert-mmproj-gguf-generate.py /tmp/convert-mmproj-gguf-cases.json
	CONVERT_MMPROJ_GGUF_CASES=/tmp/convert-mmproj-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mmproj-gguf-test.el
	python3 test/convert-mmproj-config-generate.py /tmp/convert-mmproj-config-cases.json
	CONVERT_MMPROJ_CONFIG_CASES=/tmp/convert-mmproj-config-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mmproj-config-test.el
	python3 test/convert-mmproj-filename-generate.py /tmp/convert-mmproj-filename-cases.json
	CONVERT_MMPROJ_FILENAME_CASES=/tmp/convert-mmproj-filename-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mmproj-filename-test.el
	python3 test/convert-mmproj-init-generate.py /tmp/convert-mmproj-init-cases.json
	CONVERT_MMPROJ_INIT_CASES=/tmp/convert-mmproj-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mmproj-init-test.el
	python3 test/convert-mmproj-filter-generate.py /tmp/convert-mmproj-filter-cases.json
	CONVERT_MMPROJ_FILTER_CASES=/tmp/convert-mmproj-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mmproj-filter-test.el
	python3 test/convert-fp8-scale-generate.py /tmp/convert-fp8-scale-cases.json
	CONVERT_FP8_SCALE_CASES=/tmp/convert-fp8-scale-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-scale-test.el
	python3 test/convert-prepare-fp8-generate.py /tmp/convert-prepare-fp8-cases.json
	CONVERT_PREPARE_FP8_CASES=/tmp/convert-prepare-fp8-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-prepare-fp8-test.el
	python3 test/convert-nvfp4-pack-generate.py /tmp/convert-nvfp4-pack-cases.json
	CONVERT_NVFP4_PACK_CASES=/tmp/convert-nvfp4-pack-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-pack-test.el
	python3 test/convert-nvfp4-repack-generate.py /tmp/convert-nvfp4-repack-cases.json
	CONVERT_NVFP4_REPACK_CASES=/tmp/convert-nvfp4-repack-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-repack-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nvfp4-flush-generate.py /tmp/convert-nvfp4-flush-cases.json
	CONVERT_NVFP4_FLUSH_CASES=/tmp/convert-nvfp4-flush-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-flush-test.el
	python3 test/convert-nvfp4-weight-action-generate.py /tmp/convert-nvfp4-weight-action-cases.json
	CONVERT_NVFP4_WEIGHT_ACTION_CASES=/tmp/convert-nvfp4-weight-action-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-weight-action-test.el
	python3 test/convert-nvfp4-expert-key-generate.py /tmp/convert-nvfp4-expert-key-cases.json
	CONVERT_NVFP4_EXPERT_KEY_CASES=/tmp/convert-nvfp4-expert-key-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-expert-key-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nvfp4-generate-generate.py /tmp/convert-nvfp4-generate-cases.json
	CONVERT_NVFP4_GENERATE_CASES=/tmp/convert-nvfp4-generate-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-generate-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-required-scales-generate.py /tmp/convert-required-scales-cases.json
	CONVERT_REQUIRED_SCALES_CASES=/tmp/convert-required-scales-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-required-scales-test.el
	python3 test/convert-fp8-input-scale-name-generate.py /tmp/convert-fp8-input-scale-name-cases.json
	CONVERT_FP8_INPUT_SCALE_NAME_CASES=/tmp/convert-fp8-input-scale-name-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-input-scale-name-test.el
	python3 test/convert-fp8-input-scale-shape-generate.py /tmp/convert-fp8-input-scale-shape-cases.json
	CONVERT_FP8_INPUT_SCALE_SHAPE_CASES=/tmp/convert-fp8-input-scale-shape-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-input-scale-shape-test.el
	python3 test/convert-fp8-merged-expert-name-generate.py /tmp/convert-fp8-merged-expert-name-cases.json
	CONVERT_FP8_MERGED_EXPERT_NAME_CASES=/tmp/convert-fp8-merged-expert-name-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-merged-expert-name-test.el
	python3 test/convert-fp8-scale-target-types-generate.py /tmp/convert-fp8-scale-target-types-cases.json
	CONVERT_FP8_SCALE_TARGET_TYPES_CASES=/tmp/convert-fp8-scale-target-types-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-scale-target-types-test.el
	python3 test/convert-fp8-expert-group-generate.py /tmp/convert-fp8-expert-group-cases.json
	CONVERT_FP8_EXPERT_GROUP_CASES=/tmp/convert-fp8-expert-group-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-expert-group-test.el
	python3 test/convert-fp8-packed-expert-scale-generate.py /tmp/convert-fp8-packed-expert-scale-cases.json
	CONVERT_FP8_PACKED_EXPERT_SCALE_CASES=/tmp/convert-fp8-packed-expert-scale-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-packed-expert-scale-test.el
	python3 test/convert-fp8-repeat-scale-generate.py /tmp/convert-fp8-repeat-scale-cases.json
	CONVERT_FP8_REPEAT_SCALE_CASES=/tmp/convert-fp8-repeat-scale-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-repeat-scale-test.el
	python3 test/convert-fp8-merge-expert-scales-generate.py /tmp/convert-fp8-merge-expert-scales-cases.json
	CONVERT_FP8_MERGE_EXPERT_SCALES_CASES=/tmp/convert-fp8-merge-expert-scales-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-merge-expert-scales-test.el
	python3 test/convert-fp8-consumed-generate.py /tmp/convert-fp8-consumed-cases.json
	CONVERT_FP8_CONSUMED_CASES=/tmp/convert-fp8-consumed-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-consumed-test.el
	python3 test/convert-fp8-channel-fallback-generate.py /tmp/convert-fp8-channel-fallback-cases.json
	CONVERT_FP8_CHANNEL_FALLBACK_CASES=/tmp/convert-fp8-channel-fallback-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-channel-fallback-test.el
	python3 test/convert-fp8-scale-output-name-generate.py /tmp/convert-fp8-scale-output-name-cases.json
	CONVERT_FP8_SCALE_OUTPUT_NAME_CASES=/tmp/convert-fp8-scale-output-name-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-scale-output-name-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-expert-input-value-generate.py /tmp/convert-fp8-expert-input-value-cases.json
	CONVERT_FP8_EXPERT_INPUT_VALUE_CASES=/tmp/convert-fp8-expert-input-value-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-expert-input-value-test.el
	python3 test/convert-modelbase-init-generate.py /tmp/convert-modelbase-init-cases.json
	CONVERT_MODELBASE_INIT_CASES=/tmp/convert-modelbase-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modelbase-init-test.el
	python3 test/convert-modelbase-filter-generate.py /tmp/convert-modelbase-filter-cases.json
	CONVERT_MODELBASE_FILTER_CASES=/tmp/convert-modelbase-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modelbase-filter-test.el
	python3 test/convert-textmodel-init-generate.py /tmp/convert-textmodel-init-cases.json
	CONVERT_TEXTMODEL_INIT_CASES=/tmp/convert-textmodel-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-textmodel-init-test.el
	python3 test/convert-model-registry-generate.py /tmp/convert-model-registry-cases.json
	CONVERT_MODEL_REGISTRY_CASES=/tmp/convert-model-registry-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-model-registry-test.el
	python3 test/convert-hparams-loader-generate.py /tmp/convert-hparams-loader-cases.json
	CONVERT_HPARAMS_LOADER_CASES=/tmp/convert-hparams-loader-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-hparams-loader-test.el
	python3 test/convert-model-subclass-generate.py /tmp/convert-model-subclass-cases.json
	CONVERT_MODEL_SUBCLASS_CASES=/tmp/convert-model-subclass-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-model-subclass-test.el
	python3 test/convert-hparams-guess-generate.py /tmp/convert-hparams-guess-cases.json
	CONVERT_HPARAMS_GUESS_CASES=/tmp/convert-hparams-guess-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-hparams-guess-test.el
	python3 test/convert-qkv-fusion-generate.py /tmp/convert-qkv-fusion-cases.json
	CONVERT_QKV_FUSION_CASES=/tmp/convert-qkv-fusion-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-qkv-fusion-test.el
	python3 test/convert-gate-up-fusion-generate.py /tmp/convert-gate-up-fusion-cases.json
	CONVERT_GATE_UP_FUSION_CASES=/tmp/convert-gate-up-fusion-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gate-up-fusion-test.el
	python3 test/convert-hadamard-folded-names-generate.py /tmp/convert-hadamard-folded-names-cases.json
	CONVERT_HADAMARD_FOLDED_NAMES_CASES=/tmp/convert-hadamard-folded-names-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-hadamard-folded-names-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-hadamard-metadata-generate.py /tmp/convert-hadamard-metadata-cases.json
	CONVERT_HADAMARD_METADATA_CASES=/tmp/convert-hadamard-metadata-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-hadamard-metadata-test.el
	python3 test/convert-base-filter-generate.py /tmp/convert-base-filter-cases.json
	CONVERT_BASE_FILTER_CASES=/tmp/convert-base-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-base-filter-test.el
	python3 test/convert-codeshell-generate.py /tmp/convert-codeshell-cases.json
	CONVERT_CODESHELL_CASES=/tmp/convert-codeshell-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-codeshell-test.el
	python3 test/convert-maincoder-generate.py /tmp/convert-maincoder-cases.json
	CONVERT_MAINCODER_CASES=/tmp/convert-maincoder-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-maincoder-test.el
	python3 test/convert-nanbeige-generate.py /tmp/convert-nanbeige-cases.json
	CONVERT_NANBEIGE_CASES=/tmp/convert-nanbeige-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nanbeige-test.el
	python3 test/convert-starcoder-generate.py /tmp/convert-starcoder-cases.json
	CONVERT_STARCODER_CASES=/tmp/convert-starcoder-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-starcoder-test.el
	python3 test/convert-orion-generate.py /tmp/convert-orion-cases.json
	CONVERT_ORION_CASES=/tmp/convert-orion-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-orion-test.el
	python3 test/convert-flint-generate.py /tmp/convert-flint-cases.json
	CONVERT_FLINT_CASES=/tmp/convert-flint-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-flint-test.el
	python3 test/convert-gptneox-generate.py /tmp/convert-gptneox-cases.json
	CONVERT_GPTNEOX_CASES=/tmp/convert-gptneox-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gptneox-test.el
	python3 test/convert-gptneox-modify-generate.py /tmp/convert-gptneox-modify-cases.json
	CONVERT_GPTNEOX_MODIFY_CASES=/tmp/convert-gptneox-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gptneox-modify-test.el
	python3 test/convert-granite-filter-generate.py /tmp/convert-granite-filter-cases.json
	CONVERT_GRANITE_FILTER_CASES=/tmp/convert-granite-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-granite-filter-test.el
	python3 test/convert-granite4-projector-map-generate.py /tmp/convert-granite4-projector-map-cases.json
	CONVERT_GRANITE4_PROJECTOR_MAP_CASES=/tmp/convert-granite4-projector-map-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-granite4-projector-map-test.el
	python3 test/convert-granite4-gguf-generate.py /tmp/convert-granite4-gguf-cases.json
	CONVERT_GRANITE4_GGUF_CASES=/tmp/convert-granite4-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-granite4-gguf-test.el
	python3 test/convert-granite4-modify-generate.py /tmp/convert-granite4-modify-cases.json
	CONVERT_GRANITE4_MODIFY_CASES=/tmp/convert-granite4-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-granite4-modify-test.el
	python3 test/convert-stablelm-generate.py /tmp/convert-stablelm-cases.json
	CONVERT_STABLELM_CASES=/tmp/convert-stablelm-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-stablelm-test.el
	python3 test/convert-mpt-generate.py /tmp/convert-mpt-cases.json
	CONVERT_MPT_CASES=/tmp/convert-mpt-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mpt-test.el
	python3 test/convert-falcon-generate.py /tmp/convert-falcon-cases.json
	CONVERT_FALCON_CASES=/tmp/convert-falcon-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-falcon-test.el
	python3 test/convert-bloom-generate.py /tmp/convert-bloom-cases.json
	CONVERT_BLOOM_CASES=/tmp/convert-bloom-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bloom-test.el
	python3 test/convert-gpt2-generate.py /tmp/convert-gpt2-cases.json
	CONVERT_GPT2_CASES=/tmp/convert-gpt2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gpt2-test.el
	python3 test/convert-gpt2-modify-generate.py /tmp/convert-gpt2-modify-cases.json
	CONVERT_GPT2_MODIFY_CASES=/tmp/convert-gpt2-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gpt2-modify-test.el
	python3 test/convert-rugpt3xl-generate.py /tmp/convert-rugpt3xl-cases.json
	CONVERT_RUGPT3XL_CASES=/tmp/convert-rugpt3xl-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-rugpt3xl-test.el
	python3 test/convert-t5-generate.py /tmp/convert-t5-cases.json
	CONVERT_T5_CASES=/tmp/convert-t5-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-t5-test.el
	python3 test/convert-refact-generate.py /tmp/convert-refact-cases.json
	CONVERT_REFACT_CASES=/tmp/convert-refact-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-refact-test.el
	python3 test/convert-openelm-generate.py /tmp/convert-openelm-cases.json
	CONVERT_OPENELM_CASES=/tmp/convert-openelm-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-openelm-test.el
	python3 test/convert-arwkv7-generate.py /tmp/convert-arwkv7-cases.json
	CONVERT_ARWKV7_CASES=/tmp/convert-arwkv7-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-arwkv7-test.el
	python3 test/convert-jais-generate.py /tmp/convert-jais-cases.json
	CONVERT_JAIS_CASES=/tmp/convert-jais-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-test.el
	python3 test/convert-jais-vocab-generate.py /tmp/convert-jais-vocab-cases.json
	CONVERT_JAIS_VOCAB_CASES=/tmp/convert-jais-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-vocab-test.el
	python3 test/convert-jais-init-generate.py /tmp/convert-jais-init-cases.json
	CONVERT_JAIS_INIT_CASES=/tmp/convert-jais-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-init-test.el
	python3 test/convert-jais-prepare-generate.py /tmp/convert-jais-prepare-cases.json
	CONVERT_JAIS_PREPARE_CASES=/tmp/convert-jais-prepare-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-prepare-test.el
	python3 test/convert-jais-alibi-generate.py /tmp/convert-jais-alibi-cases.json
	CONVERT_JAIS_ALIBI_CASES=/tmp/convert-jais-alibi-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-alibi-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-jais-modify-generate.py /tmp/convert-jais-modify-cases.json
	CONVERT_JAIS_MODIFY_CASES=/tmp/convert-jais-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-modify-test.el
	python3 test/convert-jais-filter-generate.py /tmp/convert-jais-filter-cases.json
	CONVERT_JAIS_FILTER_CASES=/tmp/convert-jais-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais-filter-test.el
	python3 test/convert-jais2-generate.py /tmp/convert-jais2-cases.json
	CONVERT_JAIS2_CASES=/tmp/convert-jais2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jais2-test.el
	python3 test/convert-jamba-generate.py /tmp/convert-jamba-cases.json
	CONVERT_JAMBA_CASES=/tmp/convert-jamba-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jamba-test.el
	python3 test/convert-jamba-vocab-generate.py /tmp/convert-jamba-vocab-cases.json
	CONVERT_JAMBA_VOCAB_CASES=/tmp/convert-jamba-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jamba-vocab-test.el
	python3 test/convert-jamba-prepare-generate.py /tmp/convert-jamba-prepare-cases.json
	CONVERT_JAMBA_PREPARE_CASES=/tmp/convert-jamba-prepare-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jamba-prepare-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-jamba-modify-generate.py /tmp/convert-jamba-modify-cases.json
	CONVERT_JAMBA_MODIFY_CASES=/tmp/convert-jamba-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jamba-modify-test.el
	python3 test/convert-januspro-vision-generate.py /tmp/convert-januspro-vision-cases.json
	CONVERT_JANUSPRO_VISION_CASES=/tmp/convert-januspro-vision-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-vision-test.el
	python3 test/convert-januspro-filter-generate.py /tmp/convert-januspro-filter-cases.json
	CONVERT_JANUSPRO_FILTER_CASES=/tmp/convert-januspro-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-filter-test.el
	python3 test/convert-januspro-init-generate.py /tmp/convert-januspro-init-cases.json
	CONVERT_JANUSPRO_INIT_CASES=/tmp/convert-januspro-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-init-test.el
	python3 test/convert-januspro-aligner-generate.py /tmp/convert-januspro-aligner-cases.json
	CONVERT_JANUSPRO_ALIGNER_CASES=/tmp/convert-januspro-aligner-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-aligner-test.el
	python3 test/convert-januspro-vision-filter-generate.py /tmp/convert-januspro-vision-filter-cases.json
	CONVERT_JANUSPRO_VISION_FILTER_CASES=/tmp/convert-januspro-vision-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-vision-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-januspro-modify-generate.py /tmp/convert-januspro-modify-cases.json
	CONVERT_JANUSPRO_MODIFY_CASES=/tmp/convert-januspro-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-januspro-modify-test.el
	python3 test/convert-gemma-generate.py /tmp/convert-gemma-cases.json
	CONVERT_GEMMA_CASES=/tmp/convert-gemma-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma-test.el
	python3 test/convert-gemma-filter-generate.py /tmp/convert-gemma-filter-cases.json
	CONVERT_GEMMA_FILTER_CASES=/tmp/convert-gemma-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma-filter-test.el
	python3 test/convert-gemma-vocab-generate.py /tmp/convert-gemma-vocab-cases.json
	CONVERT_GEMMA_VOCAB_CASES=/tmp/convert-gemma-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma-modify-generate.py /tmp/convert-gemma-modify-cases.json
	CONVERT_GEMMA_MODIFY_CASES=/tmp/convert-gemma-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma-modify-test.el
	python3 test/convert-gemma2-generate.py /tmp/convert-gemma2-cases.json
	CONVERT_GEMMA2_CASES=/tmp/convert-gemma2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma2-test.el
	python3 test/convert-gemma2-vocab-generate.py /tmp/convert-gemma2-vocab-cases.json
	CONVERT_GEMMA2_VOCAB_CASES=/tmp/convert-gemma2-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma2-vocab-test.el
	python3 test/convert-gemma3-vocab-generate.py /tmp/convert-gemma3-vocab-cases.json
	CONVERT_GEMMA3_VOCAB_CASES=/tmp/convert-gemma3-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-modify-generate.py /tmp/convert-gemma3-modify-cases.json
	CONVERT_GEMMA3_MODIFY_CASES=/tmp/convert-gemma3-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-parameters-generate.py /tmp/convert-gemma3-parameters-cases.json
	CONVERT_GEMMA3_PARAMETERS_CASES=/tmp/convert-gemma3-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-parameters-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-generate.py /tmp/convert-embedding-gemma-cases.json
	CONVERT_EMBEDDING_GEMMA_CASES=/tmp/convert-embedding-gemma-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-embedding-gemma-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-prefix-generate.py /tmp/convert-embedding-gemma-prefix-cases.json
	CONVERT_EMBEDDING_GEMMA_PREFIX_CASES=/tmp/convert-embedding-gemma-prefix-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-embedding-gemma-prefix-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-tensors-generate.py /tmp/convert-embedding-gemma-tensors-cases.json
	CONVERT_EMBEDDING_GEMMA_TENSORS_CASES=/tmp/convert-embedding-gemma-tensors-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-embedding-gemma-tensors-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-init-generate.py /tmp/convert-embedding-gemma-init-cases.json
	CONVERT_EMBEDDING_GEMMA_INIT_CASES=/tmp/convert-embedding-gemma-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-embedding-gemma-init-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-filter-generate.py /tmp/convert-gemma3-vision-filter-cases.json
	CONVERT_GEMMA3_VISION_FILTER_CASES=/tmp/convert-gemma3-vision-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-vision-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-force-generate.py /tmp/convert-gemma3-vision-force-cases.json
	CONVERT_GEMMA3_VISION_FORCE_CASES=/tmp/convert-gemma3-vision-force-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-vision-force-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-gguf-generate.py /tmp/convert-gemma3-vision-gguf-cases.json
	CONVERT_GEMMA3_VISION_GGUF_CASES=/tmp/convert-gemma3-vision-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-vision-gguf-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-modify-generate.py /tmp/convert-gemma3-vision-modify-cases.json
	CONVERT_GEMMA3_VISION_MODIFY_CASES=/tmp/convert-gemma3-vision-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3-vision-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-filter-generate.py /tmp/convert-gemma3n-filter-cases.json
	CONVERT_GEMMA3N_FILTER_CASES=/tmp/convert-gemma3n-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-norm-generate.py /tmp/convert-gemma3n-norm-cases.json
	CONVERT_GEMMA3N_NORM_CASES=/tmp/convert-gemma3n-norm-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-norm-test.el
	python3 test/convert-gemma3n-vocab-generate.py /tmp/convert-gemma3n-vocab-cases.json
	CONVERT_GEMMA3N_VOCAB_CASES=/tmp/convert-gemma3n-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-parameters-generate.py /tmp/convert-gemma3n-parameters-cases.json
	CONVERT_GEMMA3N_PARAMETERS_CASES=/tmp/convert-gemma3n-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-parameters-test.el
	python3 test/convert-gemma3n-stack-generate.py /tmp/convert-gemma3n-stack-cases.json
	CONVERT_GEMMA3N_STACK_CASES=/tmp/convert-gemma3n-stack-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-stack-test.el
	python3 test/convert-gemma3n-modify-generate.py /tmp/convert-gemma3n-modify-cases.json
	CONVERT_GEMMA3N_MODIFY_CASES=/tmp/convert-gemma3n-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-modify-test.el
	python3 test/convert-gemma3n-init-generate.py /tmp/convert-gemma3n-init-cases.json
	CONVERT_GEMMA3N_INIT_CASES=/tmp/convert-gemma3n-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma3n-init-test.el
	python3 test/convert-gemma4-norm-generate.py /tmp/convert-gemma4-norm-cases.json
	CONVERT_GEMMA4_NORM_CASES=/tmp/convert-gemma4-norm-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-norm-test.el
	python3 test/convert-gemma4-vocab-generate.py /tmp/convert-gemma4-vocab-cases.json
	CONVERT_GEMMA4_VOCAB_CASES=/tmp/convert-gemma4-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma4-parameters-generate.py /tmp/convert-gemma4-parameters-cases.json
	CONVERT_GEMMA4_PARAMETERS_CASES=/tmp/convert-gemma4-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-parameters-test.el
	python3 test/convert-gemma4-extra-generate.py /tmp/convert-gemma4-extra-cases.json
	CONVERT_GEMMA4_EXTRA_CASES=/tmp/convert-gemma4-extra-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-extra-test.el
	python3 test/convert-gemma4-filter-generate.py /tmp/convert-gemma4-filter-cases.json
	CONVERT_GEMMA4_FILTER_CASES=/tmp/convert-gemma4-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-filter-test.el
	python3 test/convert-gemma4-modify-generate.py /tmp/convert-gemma4-modify-cases.json
	CONVERT_GEMMA4_MODIFY_CASES=/tmp/convert-gemma4-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-modify-test.el
	python3 test/convert-gemma4-nvfp4-generate.py /tmp/convert-gemma4-nvfp4-cases.json
	python3 test/convert-gemma4-dspark-filter-generate.py /tmp/convert-gemma4-dspark-filter-cases.json
	python3 test/convert-gemma4-dspark-init-generate.py /tmp/convert-gemma4-dspark-init-cases.json
	python3 test/convert-gemma4-dspark-parameters-generate.py /tmp/convert-gemma4-dspark-parameters-cases.json
	python3 test/convert-gemma4-dspark-extra-generate.py /tmp/convert-gemma4-dspark-extra-cases.json
	python3 test/convert-gemma4-dspark-vocab-generate.py /tmp/convert-gemma4-dspark-vocab-cases.json
	python3 test/convert-gemma4-dspark-modify-generate.py /tmp/convert-gemma4-dspark-modify-cases.json
	python3 test/convert-gemma4-unified-suppress-generate.py /tmp/convert-gemma4-unified-suppress-cases.json
	python3 test/convert-gemma4-assistant-filter-generate.py /tmp/convert-gemma4-assistant-filter-cases.json
	python3 test/convert-gemma4-assistant-parameters-generate.py /tmp/convert-gemma4-assistant-parameters-cases.json
	python3 test/convert-gemma4-vision-force-generate.py /tmp/convert-gemma4-vision-force-cases.json
	python3 test/convert-gemma4-mmproj-parameters-generate.py /tmp/convert-gemma4-mmproj-parameters-cases.json
	python3 test/convert-gemma4-mmproj-modify-generate.py /tmp/convert-gemma4-mmproj-modify-cases.json
	python3 test/convert-gemma4-mmproj-init-generate.py /tmp/convert-gemma4-mmproj-init-cases.json
	python3 test/convert-gemma4-unified-mmproj-init-generate.py /tmp/convert-gemma4-unified-mmproj-init-cases.json
	python3 test/convert-gemma4-unified-mmproj-parameters-generate.py /tmp/convert-gemma4-unified-mmproj-parameters-cases.json
	python3 test/convert-gemma4-unified-mmproj-modify-generate.py /tmp/convert-gemma4-unified-mmproj-modify-cases.json
	python3 test/convert-embedding-gemma2-generate.py /tmp/convert-embedding-gemma2-cases.json
	CONVERT_GEMMA4_NVFP4_CASES=/tmp/convert-gemma4-nvfp4-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-nvfp4-test.el
	CONVERT_GEMMA4_DSPARK_FILTER_CASES=/tmp/convert-gemma4-dspark-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-filter-test.el
	CONVERT_GEMMA4_DSPARK_INIT_CASES=/tmp/convert-gemma4-dspark-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-init-test.el
	CONVERT_GEMMA4_DSPARK_PARAMETERS_CASES=/tmp/convert-gemma4-dspark-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-parameters-test.el
	CONVERT_GEMMA4_DSPARK_EXTRA_CASES=/tmp/convert-gemma4-dspark-extra-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-extra-test.el
	CONVERT_GEMMA4_DSPARK_VOCAB_CASES=/tmp/convert-gemma4-dspark-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-vocab-test.el
	CONVERT_GEMMA4_DSPARK_MODIFY_CASES=/tmp/convert-gemma4-dspark-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-dspark-modify-test.el
	CONVERT_GEMMA4_UNIFIED_SUPPRESS_CASES=/tmp/convert-gemma4-unified-suppress-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-unified-suppress-test.el
	CONVERT_GEMMA4_ASSISTANT_FILTER_CASES=/tmp/convert-gemma4-assistant-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-assistant-filter-test.el
	CONVERT_GEMMA4_ASSISTANT_PARAMETERS_CASES=/tmp/convert-gemma4-assistant-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-assistant-parameters-test.el
	CONVERT_GEMMA4_VISION_FORCE_CASES=/tmp/convert-gemma4-vision-force-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-vision-force-test.el
	CONVERT_GEMMA4_MMPROJ_PARAMETERS_CASES=/tmp/convert-gemma4-mmproj-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-mmproj-parameters-test.el
	CONVERT_GEMMA4_MMPROJ_MODIFY_CASES=/tmp/convert-gemma4-mmproj-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-mmproj-modify-test.el
	CONVERT_GEMMA4_MMPROJ_INIT_CASES=/tmp/convert-gemma4-mmproj-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-mmproj-init-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_INIT_CASES=/tmp/convert-gemma4-unified-mmproj-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-unified-mmproj-init-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_PARAMETERS_CASES=/tmp/convert-gemma4-unified-mmproj-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-unified-mmproj-parameters-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_MODIFY_CASES=/tmp/convert-gemma4-unified-mmproj-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-gemma4-unified-mmproj-modify-test.el
	CONVERT_EMBEDDING_GEMMA2_CASES=/tmp/convert-embedding-gemma2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-embedding-gemma2-test.el
	python3 test/convert-phi2-generate.py /tmp/convert-phi2-cases.json
	CONVERT_PHI2_CASES=/tmp/convert-phi2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-phi2-test.el
	python3 test/convert-mamba-generate.py /tmp/convert-mamba-cases.json
	CONVERT_MAMBA_CASES=/tmp/convert-mamba-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mamba-test.el
	python3 test/convert-plamo-generate.py /tmp/convert-plamo-cases.json
	CONVERT_PLAMO_CASES=/tmp/convert-plamo-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-plamo-test.el
	python3 test/convert-minicpm3-generate.py /tmp/convert-minicpm3-cases.json
	CONVERT_MINICPM3_CASES=/tmp/convert-minicpm3-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-minicpm3-test.el
	python3 test/convert-mamba2-generate.py /tmp/convert-mamba2-cases.json
	CONVERT_MAMBA2_CASES=/tmp/convert-mamba2-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-mamba2-test.el
	python3 test/convert-nvfp4-detection-generate.py /tmp/convert-nvfp4-detection-cases.json
	python3 test/convert-nvfp4-compressed-names-generate.py /tmp/convert-nvfp4-compressed-name-cases.json
	CONVERT_NVFP4_COMPRESSED_NAMES_CASES=/tmp/convert-nvfp4-compressed-name-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-compressed-names-test.el
	CONVERT_NVFP4_DETECTION_CASES=/tmp/convert-nvfp4-detection-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nvfp4-detection-test.el
	python3 test/convert-prepare-quantization-generate.py /tmp/convert-prepare-quantization-cases.json
	CONVERT_PREPARE_QUANTIZATION_CASES=/tmp/convert-prepare-quantization-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-prepare-quantization-test.el
	python3 test/convert-scale-trivial-generate.py /tmp/convert-scale-trivial-cases.json
	CONVERT_SCALE_TRIVIAL_CASES=/tmp/convert-scale-trivial-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-scale-trivial-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-kv-scale-generate.py /tmp/convert-kv-scale-cases.json
	CONVERT_KV_SCALE_CASES=/tmp/convert-kv-scale-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-kv-scale-test.el
	python3 test/convert-scale-write-generate.py /tmp/convert-scale-write-cases.json
	CONVERT_SCALE_WRITE_CASES=/tmp/convert-scale-write-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-scale-write-test.el
	python3 test/convert-scales-write-generate.py /tmp/convert-scales-write-cases.json
	CONVERT_SCALES_WRITE_CASES=/tmp/convert-scales-write-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-scales-write-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-ple-filter-generate.py /tmp/convert-ple-filter-cases.json
	CONVERT_PLE_FILTER_CASES=/tmp/convert-ple-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-ple-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-map-names-generate.py /tmp/convert-fp8-map-names-cases.json
	CONVERT_FP8_MAP_NAMES_CASES=/tmp/convert-fp8-map-names-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-map-names-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-scale-transform-generate.py /tmp/convert-fp8-scale-transform-cases.json
	CONVERT_FP8_SCALE_TRANSFORM_CASES=/tmp/convert-fp8-scale-transform-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-scale-transform-test.el
	python3 test/convert-prec-a4-generate.py /tmp/convert-prec-a4-cases.json
	CONVERT_PREC_A4_CASES=/tmp/convert-prec-a4-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-prec-a4-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-f32-required-generate.py /tmp/convert-f32-required-cases.json
	CONVERT_F32_REQUIRED_CASES=/tmp/convert-f32-required-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-f32-required-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-force-quant-generate.py /tmp/convert-force-quant-cases.json
	CONVERT_FORCE_QUANT_CASES=/tmp/convert-force-quant-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-force-quant-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-name-format-generate.py /tmp/convert-tensor-name-format-cases.json
	CONVERT_TENSOR_NAME_FORMAT_CASES=/tmp/convert-tensor-name-format-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-tensor-name-format-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-map-tensor-name-generate.py /tmp/convert-map-tensor-name-cases.json
	CONVERT_MAP_TENSOR_NAME_CASES=/tmp/convert-map-tensor-name-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-map-tensor-name-test.el
	python3 test/convert-fp8-layout-generate.py /tmp/convert-fp8-layout-cases.json
	CONVERT_FP8_LAYOUT_CASES=/tmp/convert-fp8-layout-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-layout-test.el
	python3 test/convert-fp8-scale-weight-generate.py /tmp/convert-fp8-scale-weight-cases.json
	CONVERT_FP8_SCALE_WEIGHT_CASES=/tmp/convert-fp8-scale-weight-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-scale-weight-test.el
	python3 test/convert-bailingmoe3vl-index-generate.py /tmp/convert-bailingmoe3vl-index-cases.json
	CONVERT_BAILINGMOE3VL_INDEX_CASES=/tmp/convert-bailingmoe3vl-index-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bailingmoe3vl-index-test.el
	python3 test/convert-pooling-generate.py /tmp/convert-pooling-cases.json
	CONVERT_POOLING_CASES=/tmp/convert-pooling-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-pooling-test.el
	python3 test/convert-bert-init-generate.py /tmp/convert-bert-init-cases.json
	CONVERT_BERT_INIT_CASES=/tmp/convert-bert-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-init-test.el
	python3 test/convert-bert-gguf-generate.py /tmp/convert-bert-gguf-cases.json
	CONVERT_BERT_GGUF_CASES=/tmp/convert-bert-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-gguf-test.el
	python3 test/convert-bert-filter-generate.py /tmp/convert-bert-filter-cases.json
	CONVERT_BERT_FILTER_CASES=/tmp/convert-bert-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-filter-test.el
	python3 test/convert-bert-extra-dense-generate.py /tmp/convert-bert-extra-dense-cases.json
	CONVERT_BERT_EXTRA_DENSE_CASES=/tmp/convert-bert-extra-dense-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-extra-dense-test.el
	python3 test/convert-bert-modify-generate.py /tmp/convert-bert-modify-cases.json
	CONVERT_BERT_MODIFY_CASES=/tmp/convert-bert-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-modify-test.el
	python3 test/convert-bert-vocab-generate.py /tmp/convert-bert-vocab-cases.json
	CONVERT_BERT_VOCAB_CASES=/tmp/convert-bert-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-vocab-test.el
	python3 test/convert-bert-xlmr-generate.py /tmp/convert-bert-xlmr-cases.json
	CONVERT_BERT_XLMR_CASES=/tmp/convert-bert-xlmr-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-xlmr-test.el
	python3 test/convert-bert-seq-filter-generate.py /tmp/convert-bert-seq-filter-cases.json
	CONVERT_BERT_SEQ_FILTER_CASES=/tmp/convert-bert-seq-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-seq-filter-test.el
	python3 test/convert-bert-seq-gguf-generate.py /tmp/convert-bert-seq-gguf-cases.json
	CONVERT_BERT_SEQ_GGUF_CASES=/tmp/convert-bert-seq-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-bert-seq-gguf-test.el
	python3 test/convert-distilbert-filter-generate.py /tmp/convert-distilbert-filter-cases.json
	CONVERT_DISTILBERT_FILTER_CASES=/tmp/convert-distilbert-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-distilbert-filter-test.el
	python3 test/convert-distilbert-gguf-generate.py /tmp/convert-distilbert-gguf-cases.json
	CONVERT_DISTILBERT_GGUF_CASES=/tmp/convert-distilbert-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-distilbert-gguf-test.el
	python3 test/convert-roberta-vocab-generate.py /tmp/convert-roberta-vocab-cases.json
	CONVERT_ROBERTA_VOCAB_CASES=/tmp/convert-roberta-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-roberta-vocab-test.el
	python3 test/convert-roberta-modify-generate.py /tmp/convert-roberta-modify-cases.json
	CONVERT_ROBERTA_MODIFY_CASES=/tmp/convert-roberta-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-roberta-modify-test.el
	python3 test/convert-roberta-filter-generate.py /tmp/convert-roberta-filter-cases.json
	CONVERT_ROBERTA_FILTER_CASES=/tmp/convert-roberta-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-roberta-filter-test.el
	python3 test/convert-roberta-init-generate.py /tmp/convert-roberta-init-cases.json
	CONVERT_ROBERTA_INIT_CASES=/tmp/convert-roberta-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-roberta-init-test.el
	python3 test/convert-nomicbert-filter-generate.py /tmp/convert-nomicbert-filter-cases.json
	CONVERT_NOMICBERT_FILTER_CASES=/tmp/convert-nomicbert-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-filter-test.el
	python3 test/convert-nomicbert-gguf-generate.py /tmp/convert-nomicbert-gguf-cases.json
	CONVERT_NOMICBERT_GGUF_CASES=/tmp/convert-nomicbert-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-gguf-test.el
	python3 test/convert-nomicbert-tokenizer-generate.py /tmp/convert-nomicbert-tokenizer-cases.json
	CONVERT_NOMICBERT_TOKENIZER_CASES=/tmp/convert-nomicbert-tokenizer-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-tokenizer-test.el
	python3 test/convert-nomicbert-vocab-generate.py /tmp/convert-nomicbert-vocab-cases.json
	CONVERT_NOMICBERT_VOCAB_CASES=/tmp/convert-nomicbert-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-vocab-test.el
	python3 test/convert-nomicbert-modify-generate.py /tmp/convert-nomicbert-modify-cases.json
	CONVERT_NOMICBERT_MODIFY_CASES=/tmp/convert-nomicbert-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nomicbert-init-generate.py /tmp/convert-nomicbert-init-cases.json
	CONVERT_NOMICBERT_INIT_CASES=/tmp/convert-nomicbert-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-nomicbert-init-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-neobert-gguf-generate.py /tmp/convert-neobert-gguf-cases.json
	CONVERT_NEOBERT_GGUF_CASES=/tmp/convert-neobert-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-neobert-gguf-test.el
	python3 test/convert-neobert-filter-generate.py /tmp/convert-neobert-filter-cases.json
	CONVERT_NEOBERT_FILTER_CASES=/tmp/convert-neobert-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-neobert-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-eurobert-generate.py /tmp/convert-eurobert-cases.json
	CONVERT_EUROBERT_CASES=/tmp/convert-eurobert-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-eurobert-test.el
	python3 test/convert-xlmr-filter-generate.py /tmp/convert-xlmr-filter-cases.json
	CONVERT_XLMR_FILTER_CASES=/tmp/convert-xlmr-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-filter-test.el
	python3 test/convert-xlmr-init-generate.py /tmp/convert-xlmr-init-cases.json
	CONVERT_XLMR_INIT_CASES=/tmp/convert-xlmr-init-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-init-test.el
	python3 test/convert-xlmr-vocab-generate.py /tmp/convert-xlmr-vocab-cases.json
	CONVERT_XLMR_VOCAB_CASES=/tmp/convert-xlmr-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-vocab-test.el
	python3 test/convert-xlmr-set-type-generate.py /tmp/convert-xlmr-set-type-cases.json
	CONVERT_XLMR_SET_TYPE_CASES=/tmp/convert-xlmr-set-type-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-set-type-test.el
	python3 test/convert-xlmr-write-generate.py /tmp/convert-xlmr-write-cases.json
	CONVERT_XLMR_WRITE_CASES=/tmp/convert-xlmr-write-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-write-test.el
	python3 test/convert-xlmr-lora-parameters-generate.py /tmp/convert-xlmr-lora-parameters-cases.json
	CONVERT_XLMR_LORA_PARAMETERS_CASES=/tmp/convert-xlmr-lora-parameters-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-lora-parameters-test.el
	python3 test/convert-xlmr-extra-writers-generate.py /tmp/convert-xlmr-extra-writers-cases.json
	CONVERT_XLMR_EXTRA_WRITERS_CASES=/tmp/convert-xlmr-extra-writers-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-extra-writers-test.el
	python3 test/convert-xlmr-modify-generate.py /tmp/convert-xlmr-modify-cases.json
	CONVERT_XLMR_MODIFY_CASES=/tmp/convert-xlmr-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-xlmr-modify-test.el
	python3 test/convert-jina-bert-v2-vocab-generate.py /tmp/convert-jina-bert-v2-vocab-cases.json
	CONVERT_JINA_BERT_V2_VOCAB_CASES=/tmp/convert-jina-bert-v2-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-jina-bert-v2-vocab-test.el
	python3 test/convert-modernbert-basic-generate.py /tmp/convert-modernbert-basic-cases.json
	CONVERT_MODERNBERT_BASIC_CASES=/tmp/convert-modernbert-basic-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-basic-test.el
	python3 test/convert-modernbert-vocab-base-generate.py /tmp/convert-modernbert-vocab-base-cases.json
	CONVERT_MODERNBERT_VOCAB_BASE_CASES=/tmp/convert-modernbert-vocab-base-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-vocab-base-test.el
	python3 test/convert-modernbert-gguf-generate.py /tmp/convert-modernbert-gguf-cases.json
	CONVERT_MODERNBERT_GGUF_CASES=/tmp/convert-modernbert-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-gguf-test.el
	python3 test/convert-modernbert-modify-generate.py /tmp/convert-modernbert-modify-cases.json
	CONVERT_MODERNBERT_MODIFY_CASES=/tmp/convert-modernbert-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-modify-test.el
	python3 test/convert-modernbert-decision-gguf-generate.py /tmp/convert-modernbert-decision-gguf-cases.json
	CONVERT_MODERNBERT_DECISION_GGUF_CASES=/tmp/convert-modernbert-decision-gguf-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-gguf-test.el
	python3 test/convert-modernbert-decision-filter-generate.py /tmp/convert-modernbert-decision-filter-cases.json
	CONVERT_MODERNBERT_DECISION_FILTER_CASES=/tmp/convert-modernbert-decision-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-filter-test.el
	python3 test/convert-modernbert-decision-modify-generate.py /tmp/convert-modernbert-decision-modify-cases.json
	CONVERT_MODERNBERT_DECISION_MODIFY_CASES=/tmp/convert-modernbert-decision-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-modify-test.el
	python3 test/convert-modernbert-decision-hparams-generate.py /tmp/convert-modernbert-decision-hparams-cases.json
	CONVERT_MODERNBERT_DECISION_HPARAMS_CASES=/tmp/convert-modernbert-decision-hparams-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-hparams-test.el
	python3 test/convert-modernbert-decision-checkpoint-generate.py /tmp/convert-modernbert-decision-checkpoint-cases.json
	CONVERT_MODERNBERT_DECISION_CHECKPOINT_CASES=/tmp/convert-modernbert-decision-checkpoint-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-checkpoint-test.el
	python3 test/convert-modernbert-decision-template-generate.py /tmp/convert-modernbert-decision-template-cases.json
	CONVERT_MODERNBERT_DECISION_TEMPLATE_CASES=/tmp/convert-modernbert-decision-template-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-template-test.el
	python3 test/convert-modernbert-decision-vocab-generate.py /tmp/convert-modernbert-decision-vocab-cases.json
	CONVERT_MODERNBERT_DECISION_VOCAB_CASES=/tmp/convert-modernbert-decision-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-modernbert-decision-vocab-test.el
	CONVERT_SPM_WRITER_CASE=/tmp/convert-spm-model-cases.writer.json $(EMACS) -Q --batch -L lisp -l test/convert-spm-writer-test.el
	python3 test/convert-afmoe-generate.py /tmp/convert-afmoe-cases.json
	CONVERT_AFMOE_CASES=/tmp/convert-afmoe-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-afmoe-test.el
	python3 test/convert-afmoe-filter-generate.py /tmp/convert-afmoe-filter-cases.json
	CONVERT_AFMOE_FILTER_CASES=/tmp/convert-afmoe-filter-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-afmoe-filter-test.el
	python3 test/convert-afmoe-modify-generate.py /tmp/convert-afmoe-modify-cases.json
	CONVERT_AFMOE_MODIFY_CASES=/tmp/convert-afmoe-modify-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-afmoe-modify-test.el
	python3 test/convert-aion-generate.py /tmp/convert-aion-cases.json
	CONVERT_AION_CASES=/tmp/convert-aion-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-aion-test.el
	python3 test/convert-apertus-generate.py /tmp/convert-apertus-cases.json
	CONVERT_APERTUS_CASES=/tmp/convert-apertus-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-apertus-test.el
	python3 test/convert-apertus1p5-generate.py /tmp/convert-apertus1p5-cases.json
	CONVERT_APERTUS1P5_CASES=/tmp/convert-apertus1p5-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-apertus1p5-test.el
	python3 test/convert-apertus1p5-vocab-generate.py /tmp/convert-apertus1p5-vocab-cases.json
	CONVERT_APERTUS1P5_VOCAB_CASES=/tmp/convert-apertus1p5-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-apertus1p5-vocab-test.el
	python3 test/convert-arctic-generate.py /tmp/convert-arctic-cases.json
	CONVERT_ARCTIC_CASES=/tmp/convert-arctic-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-arctic-test.el
	python3 test/convert-arctic-vocab-generate.py /tmp/convert-arctic-vocab-cases.json
	CONVERT_ARCTIC_VOCAB_CASES=/tmp/convert-arctic-vocab-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-arctic-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-data-generate.py --check
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-map-generate.py /tmp/convert-tensor-map-cases.json
	CONVERT_TENSOR_MAP_CASES=/tmp/convert-tensor-map-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-tensor-map-test.el
	python3 test/convert-architecture-generate.py /tmp/convert-architecture-cases/architecture-cases.json
	CONVERT_ARCH_CASE_DIR=/tmp/convert-architecture-cases $(EMACS) -Q --batch -L lisp -l test/convert-architecture-test.el
	python3 test/convert-hparam-generate.py /tmp/convert-hparam-cases/hparam-cases.json
	CONVERT_HPARAM_CASE_DIR=/tmp/convert-hparam-cases $(EMACS) -Q --batch -L lisp -l test/convert-hparam-test.el
	python3 test/convert-hparams-generate.py /tmp/convert-hparams-cases
	CONVERT_HPARAMS_CASE_DIR=/tmp/convert-hparams-cases $(EMACS) -Q --batch -L lisp -l test/convert-hparams-test.el
	python3 test/convert-parts-generate.py /tmp/convert-parts-cases
	CONVERT_PARTS_CASE_DIR=/tmp/convert-parts-cases $(EMACS) -Q --batch -L lisp -l test/convert-parts-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-index-generate.py /tmp/convert-index-cases
	CONVERT_INDEX_CASE_DIR=/tmp/convert-index-cases $(EMACS) -Q --batch -L lisp -l test/convert-index-test.el
	python3 test/convert-hand-cases-generate.py /tmp/convert-index-cases/index-cases.json docs/convert-reference-hand-cases.md
	python3 test/convert-models-generate.py --check

	python3 test/convert-fp8-channel-scale-generate.py /tmp/convert-fp8-channel-scale-cases.json
	CONVERT_FP8_CHANNEL_SCALE_CASES=/tmp/convert-fp8-channel-scale-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-channel-scale-test.el
	python3 test/convert-fp8-layout-action-generate.py /tmp/convert-fp8-layout-action-cases.json
	CONVERT_FP8_LAYOUT_ACTION_CASES=/tmp/convert-fp8-layout-action-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-layout-action-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-preserve-generate.py /tmp/convert-fp8-preserve-cases.json
	CONVERT_FP8_PRESERVE_CASES=/tmp/convert-fp8-preserve-cases.json $(EMACS) -Q --batch -L lisp -l test/convert-fp8-preserve-test.el

test-convert-nelisp: lisp/nl-llm-convert-base.elc lisp/nl-llm-convert-vocab.elc lisp/nl-llm-convert-tensor-data.el lisp/nl-llm-convert-model-data.el test/convert-auto-ftype-generate.py test/convert-auto-ftype-test.el test/convert-qtype-generate.py test/convert-qtype-test.el test/convert-split-generate.py test/convert-split-test.el test/convert-text-hparams-generate.py test/convert-text-hparams-test.el test/convert-filter-tensors-generate.py test/convert-filter-tensors-test.el test/convert-gguf-parameters-generate.py test/convert-gguf-parameters-test.el test/convert-model-map-generate.py test/convert-model-map-test.el test/convert-prefix-filename-generate.py test/convert-prefix-filename-test.el test/convert-special-vocab-generate.py test/convert-special-vocab-test.el test/convert-special-vocab-normalizer-generate.py test/convert-special-vocab-normalizer-test.el test/convert-special-vocab-config-generate.py test/convert-special-vocab-config-test.el test/convert-special-vocab-merges-generate.py test/convert-special-vocab-merges-test.el test/convert-tokenizer-merges-generate.py test/convert-tokenizer-merges-test.el test/convert-tokenizer-config-generate.py test/convert-tokenizer-config-test.el test/convert-chat-template-generate.py test/convert-chat-template-test.el test/convert-post-processor-generate.py test/convert-post-processor-test.el test/convert-token-look-special-generate.py test/convert-token-look-special-test.el test/convert-pretokenizer-map-generate.py test/convert-pretokenizer-map-test.el test/convert-pretokenizer-check-generate.py test/convert-pretokenizer-check-test.el test/convert-bpe-encode-generate.py test/convert-bpe-encode-test.el test/convert-vocab-base-generate.py test/convert-vocab-base-test.el test/convert-vocab-model-parity-generate.py test/convert-vocab-model-parity-test.el test/convert-vocab-json-generate.py test/convert-vocab-json-test.el test/convert-spm-model-generate.py test/convert-spm-model-test.el test/convert-arctic-vocab-full-test.el test/convert-spm-writer-test.el test/convert-afmoe-generate.py test/convert-afmoe-test.el test/convert-afmoe-filter-generate.py test/convert-afmoe-filter-test.el test/convert-afmoe-modify-generate.py test/convert-afmoe-modify-test.el test/convert-aion-generate.py test/convert-aion-test.el test/convert-apertus-generate.py test/convert-apertus-test.el test/convert-apertus1p5-generate.py test/convert-apertus1p5-test.el test/convert-apertus1p5-vocab-generate.py test/convert-apertus1p5-vocab-test.el test/convert-arctic-generate.py test/convert-arctic-test.el test/convert-arctic-vocab-generate.py test/convert-arctic-vocab-test.el test/convert-arctic-vocab-full-test.el test/convert-beam-generate.py test/convert-beam-test.el test/convert-beam-filter-generate.py test/convert-beam-filter-test.el test/convert-beam-shape-generate.py test/convert-beam-shape-test.el test/convert-beam-experts-generate.py test/convert-beam-experts-test.el test/convert-beam-prepare-generate.py test/convert-beam-prepare-test.el test/convert-beam-init-generate.py test/convert-beam-init-test.el test/convert-beam-vocab-generate.py test/convert-beam-vocab-test.el test/convert-beam-modify-generate.py test/convert-beam-modify-test.el test/convert-bienenelfe1-init-generate.py test/convert-bienenelfe1-init-test.el test/convert-bienenelfe1-gguf-generate.py test/convert-bienenelfe1-gguf-test.el test/convert-bitnet-generate.py test/convert-bitnet-test.el test/convert-bitnet-modify-generate.py test/convert-bitnet-modify-test.el test/convert-bloom-gguf-generate.py test/convert-bloom-gguf-test.el test/convert-bloom-modify-generate.py test/convert-bloom-modify-test.el test/convert-baichuan-permute-generate.py test/convert-baichuan-permute-test.el test/convert-baichuan-ops-generate.py test/convert-baichuan-ops-test.el test/convert-baichuan-modify-generate.py test/convert-baichuan-modify-test.el test/convert-bailingmoe-gguf-generate.py test/convert-bailingmoe-gguf-test.el test/convert-bailingmoe2-gguf-generate.py test/convert-bailingmoe2-gguf-test.el test/convert-bailingmoe-permute-generate.py test/convert-bailingmoe-permute-test.el test/convert-bailingmoe3-attention-generate.py test/convert-bailingmoe3-attention-test.el test/convert-bailingmoe3-gguf-generate.py test/convert-bailingmoe3-gguf-test.el test/convert-bailingmoe3-filter-generate.py test/convert-bailingmoe3-filter-test.el test/convert-bailingmoe3vl-gguf-generate.py test/convert-bailingmoe3vl-gguf-test.el test/convert-bailingmoe3vl-vision-gguf-generate.py test/convert-bailingmoe3vl-vision-gguf-test.el test/convert-bailingmoe3vl-vision-filter-generate.py test/convert-bailingmoe3vl-vision-filter-test.el test/convert-bailingmoe3-init-generate.py test/convert-bailingmoe3-init-test.el test/convert-bailingmoe3-simple-modify-generate.py test/convert-bailingmoe3-simple-modify-test.el test/convert-bailingmoe3-kv-b-generate.py test/convert-bailingmoe3-kv-b-test.el test/convert-bailingmoe3-experts-generate.py test/convert-bailingmoe3-experts-test.el test/convert-bailingmoe3-prepare-generate.py test/convert-bailingmoe3-prepare-test.el test/convert-bailingmoe3-mtp-generate.py test/convert-bailingmoe3-mtp-test.el test/convert-bailingmoe3-index-generate.py test/convert-bailingmoe3-index-test.el test/convert-bailingmoe3vl-text-filter-generate.py test/convert-bailingmoe3vl-text-filter-test.el test/convert-bailingmoe3-vocab-generate.py test/convert-bailingmoe3-vocab-test.el test/convert-bailingmoe3vl-vision-init-generate.py test/convert-bailingmoe3vl-vision-init-test.el test/convert-bailingmoe3vl-vision-modify-generate.py test/convert-bailingmoe3vl-vision-modify-test.el test/convert-qwen3vl-vision-modify-generate.py test/convert-qwen3vl-vision-modify-test.el test/convert-qwen3vl-vision-init-generate.py test/convert-qwen3vl-vision-init-test.el test/convert-qwen3vl-vision-gguf-generate.py test/convert-qwen3vl-vision-gguf-test.el test/convert-qwen3vl-vision-filter-generate.py test/convert-qwen3vl-vision-filter-test.el test/convert-mmproj-gguf-generate.py test/convert-mmproj-gguf-test.el test/convert-mmproj-config-generate.py test/convert-mmproj-config-test.el test/convert-mmproj-filename-generate.py test/convert-mmproj-filename-test.el test/convert-mmproj-init-generate.py test/convert-mmproj-init-test.el test/convert-mmproj-filter-generate.py test/convert-mmproj-filter-test.el test/convert-fp8-scale-generate.py test/convert-fp8-scale-test.el test/convert-prepare-fp8-generate.py test/convert-prepare-fp8-test.el test/convert-nvfp4-detection-generate.py test/convert-nvfp4-detection-test.el test/convert-prepare-quantization-generate.py test/convert-prepare-quantization-test.el test/convert-scale-trivial-generate.py test/convert-scale-trivial-test.el test/convert-kv-scale-generate.py test/convert-kv-scale-test.el test/convert-scale-write-generate.py test/convert-scale-write-test.el test/convert-scales-write-generate.py test/convert-scales-write-test.el test/convert-ple-filter-generate.py test/convert-ple-filter-test.el test/convert-fp8-map-names-generate.py test/convert-fp8-map-names-test.el test/convert-fp8-scale-transform-generate.py test/convert-fp8-scale-transform-test.el test/convert-prec-a4-generate.py test/convert-prec-a4-test.el test/convert-f32-required-generate.py test/convert-f32-required-test.el test/convert-force-quant-generate.py test/convert-force-quant-test.el test/convert-tensor-name-format-generate.py test/convert-tensor-name-format-test.el test/convert-map-tensor-name-generate.py test/convert-map-tensor-name-test.el test/convert-fp8-layout-generate.py test/convert-fp8-layout-test.el test/convert-fp8-scale-weight-generate.py test/convert-fp8-scale-weight-test.el test/convert-fp8-channel-scale-generate.py test/convert-fp8-channel-scale-test.el test/convert-fp8-layout-action-generate.py test/convert-fp8-layout-action-test.el test/convert-fp8-preserve-generate.py test/convert-fp8-preserve-test.el test/convert-bailingmoe3vl-index-generate.py test/convert-bailingmoe3vl-index-test.el test/convert-pooling-generate.py test/convert-pooling-test.el test/convert-bert-init-generate.py test/convert-bert-init-test.el test/convert-bert-gguf-generate.py test/convert-bert-gguf-test.el test/convert-bert-filter-generate.py test/convert-bert-filter-test.el test/convert-bert-extra-dense-generate.py test/convert-bert-extra-dense-test.el test/convert-bert-modify-generate.py test/convert-bert-modify-test.el test/convert-bert-vocab-generate.py test/convert-bert-vocab-test.el test/convert-bert-xlmr-generate.py test/convert-bert-xlmr-test.el test/convert-bert-seq-filter-generate.py test/convert-bert-seq-filter-test.el test/convert-bert-seq-gguf-generate.py test/convert-bert-seq-gguf-test.el test/convert-distilbert-filter-generate.py test/convert-distilbert-filter-test.el test/convert-distilbert-gguf-generate.py test/convert-distilbert-gguf-test.el test/convert-roberta-vocab-generate.py test/convert-roberta-vocab-test.el test/convert-roberta-modify-generate.py test/convert-roberta-modify-test.el test/convert-roberta-filter-generate.py test/convert-roberta-filter-test.el test/convert-roberta-init-generate.py test/convert-roberta-init-test.el test/convert-nomicbert-filter-generate.py test/convert-nomicbert-filter-test.el test/convert-nomicbert-gguf-generate.py test/convert-nomicbert-gguf-test.el test/convert-nomicbert-tokenizer-generate.py test/convert-nomicbert-tokenizer-test.el test/convert-nomicbert-vocab-generate.py test/convert-nomicbert-vocab-test.el test/convert-nomicbert-modify-generate.py test/convert-nomicbert-modify-test.el test/convert-nomicbert-init-generate.py test/convert-nomicbert-init-test.el test/convert-neobert-gguf-generate.py test/convert-neobert-gguf-test.el test/convert-neobert-filter-generate.py test/convert-neobert-filter-test.el test/convert-eurobert-generate.py test/convert-eurobert-test.el test/convert-xlmr-filter-generate.py test/convert-xlmr-filter-test.el test/convert-xlmr-init-generate.py test/convert-xlmr-init-test.el test/convert-xlmr-vocab-generate.py test/convert-xlmr-vocab-test.el test/convert-xlmr-set-type-generate.py test/convert-xlmr-set-type-test.el test/convert-xlmr-write-generate.py test/convert-xlmr-write-test.el test/convert-xlmr-lora-parameters-generate.py test/convert-xlmr-lora-parameters-test.el test/convert-xlmr-extra-writers-generate.py test/convert-xlmr-extra-writers-test.el test/convert-xlmr-modify-generate.py test/convert-xlmr-modify-test.el test/convert-jina-bert-v2-vocab-generate.py test/convert-jina-bert-v2-vocab-test.el test/convert-modernbert-basic-generate.py test/convert-modernbert-basic-test.el test/convert-modernbert-vocab-base-generate.py test/convert-modernbert-vocab-base-test.el test/convert-modernbert-gguf-generate.py test/convert-modernbert-gguf-test.el test/convert-modernbert-modify-generate.py test/convert-modernbert-modify-test.el test/convert-modernbert-decision-gguf-generate.py test/convert-modernbert-decision-gguf-test.el test/convert-modernbert-decision-filter-generate.py test/convert-modernbert-decision-filter-test.el test/convert-modernbert-decision-modify-generate.py test/convert-modernbert-decision-modify-test.el test/convert-modernbert-decision-hparams-generate.py test/convert-modernbert-decision-hparams-test.el test/convert-modernbert-decision-checkpoint-generate.py test/convert-modernbert-decision-checkpoint-test.el test/convert-modernbert-decision-template-generate.py test/convert-modernbert-decision-template-test.el test/convert-modernbert-decision-vocab-generate.py test/convert-modernbert-decision-vocab-test.el lisp/nl-llm-convert-spm.elc lisp/nl-llm-convert-arctic.elc lisp/nl-llm-gguf.elc lisp/nl-llm-convert-pretokenizer-data.el lisp/nl-llm-vocab.elc lisp/nl-llm-unicode-data.el test/convert-tensor-data-generate.py test/convert-tensor-map-generate.py test/convert-tensor-map-test.el test/convert-architecture-generate.py test/convert-architecture-test.el test/convert-hparam-generate.py test/convert-hparam-test.el test/convert-hparams-generate.py test/convert-hparams-test.el test/convert-parts-generate.py test/convert-parts-test.el test/convert-index-generate.py test/convert-index-test.el test/convert-hand-cases-generate.py test/convert-nvfp4-compressed-names-generate.py test/convert-nvfp4-compressed-names-test.el test/convert-nvfp4-pack-generate.py test/convert-nvfp4-pack-test.el test/convert-nvfp4-repack-generate.py test/convert-nvfp4-repack-test.el test/convert-nvfp4-flush-generate.py test/convert-nvfp4-flush-test.el test/convert-nvfp4-weight-action-generate.py test/convert-nvfp4-weight-action-test.el test/convert-nvfp4-expert-key-generate.py test/convert-nvfp4-expert-key-test.el test/convert-nvfp4-generate-generate.py test/convert-nvfp4-generate-test.el test/convert-required-scales-generate.py test/convert-required-scales-test.el test/convert-fp8-input-scale-name-generate.py test/convert-fp8-input-scale-name-test.el test/convert-fp8-input-scale-shape-generate.py test/convert-fp8-input-scale-shape-test.el test/convert-fp8-merged-expert-name-generate.py test/convert-fp8-merged-expert-name-test.el test/convert-fp8-scale-target-types-generate.py test/convert-fp8-scale-target-types-test.el test/convert-models-generate.py test/convert-model-coverage.json test/convert-fp8-expert-group-generate.py test/convert-fp8-expert-group-test.el test/convert-fp8-packed-expert-scale-generate.py test/convert-fp8-packed-expert-scale-test.el test/convert-fp8-repeat-scale-generate.py test/convert-fp8-repeat-scale-test.el test/convert-fp8-merge-expert-scales-generate.py test/convert-fp8-merge-expert-scales-test.el test/convert-fp8-consumed-generate.py test/convert-fp8-consumed-test.el test/convert-fp8-channel-fallback-generate.py test/convert-fp8-channel-fallback-test.el test/convert-fp8-scale-output-name-generate.py test/convert-fp8-scale-output-name-test.el test/convert-fp8-expert-input-value-generate.py test/convert-fp8-expert-input-value-test.el test/convert-modelbase-init-generate.py test/convert-modelbase-init-test.el test/convert-modelbase-filter-generate.py test/convert-modelbase-filter-test.el test/convert-textmodel-init-generate.py test/convert-textmodel-init-test.el test/convert-model-registry-generate.py test/convert-model-registry-test.el test/convert-hparams-loader-generate.py test/convert-hparams-loader-test.el test/convert-model-subclass-generate.py test/convert-model-subclass-test.el test/convert-hparams-guess-generate.py test/convert-hparams-guess-test.el test/convert-qkv-fusion-generate.py test/convert-qkv-fusion-test.el test/convert-gate-up-fusion-generate.py test/convert-gate-up-fusion-test.el test/convert-hadamard-folded-names-generate.py test/convert-hadamard-folded-names-test.el test/convert-hadamard-metadata-generate.py test/convert-hadamard-metadata-test.el test/convert-base-filter-generate.py test/convert-base-filter-test.el lisp/nl-llm-convert-codeshell.elc test/convert-codeshell-generate.py test/convert-codeshell-test.el lisp/nl-llm-convert-maincoder.elc test/convert-maincoder-generate.py test/convert-maincoder-test.el lisp/nl-llm-convert-nanbeige.elc test/convert-nanbeige-generate.py test/convert-nanbeige-test.el lisp/nl-llm-convert-starcoder.elc test/convert-starcoder-generate.py test/convert-starcoder-test.el lisp/nl-llm-convert-orion.elc test/convert-orion-generate.py test/convert-orion-test.el lisp/nl-llm-convert-flint.elc test/convert-flint-generate.py test/convert-flint-test.el lisp/nl-llm-convert-gptneox.elc test/convert-gptneox-generate.py test/convert-gptneox-test.el test/convert-gptneox-modify-generate.py test/convert-gptneox-modify-test.el lisp/nl-llm-convert-granite.elc test/convert-granite-filter-generate.py test/convert-granite-filter-test.el test/convert-granite4-projector-map-generate.py test/convert-granite4-projector-map-test.el test/convert-granite4-gguf-generate.py test/convert-granite4-gguf-test.el test/convert-granite4-modify-generate.py test/convert-granite4-modify-test.el lisp/nl-llm-convert-stablelm.elc test/convert-stablelm-generate.py test/convert-stablelm-test.el lisp/nl-llm-convert-mpt.elc test/convert-mpt-generate.py test/convert-mpt-test.el lisp/nl-llm-convert-falcon.elc test/convert-falcon-generate.py test/convert-falcon-test.el lisp/nl-llm-convert-bloom.elc test/convert-bloom-generate.py test/convert-bloom-test.el lisp/nl-llm-convert-gpt2.elc test/convert-gpt2-generate.py test/convert-gpt2-test.el test/convert-gpt2-modify-generate.py test/convert-gpt2-modify-test.el test/convert-rugpt3xl-generate.py test/convert-rugpt3xl-test.el lisp/nl-llm-convert-t5.elc test/convert-t5-generate.py test/convert-t5-test.el lisp/nl-llm-convert-refact.elc test/convert-refact-generate.py test/convert-refact-test.el lisp/nl-llm-convert-openelm.elc test/convert-openelm-generate.py test/convert-openelm-test.el lisp/nl-llm-convert-arwkv7.elc test/convert-arwkv7-generate.py test/convert-arwkv7-test.el lisp/nl-llm-convert-jais.elc test/convert-jais-generate.py test/convert-jais-test.el test/convert-jais2-generate.py test/convert-jais2-test.el test/convert-jais-filter-generate.py test/convert-jais-filter-test.el test/convert-jais-vocab-generate.py test/convert-jais-vocab-test.el test/convert-jais-init-generate.py test/convert-jais-init-test.el test/convert-jais-prepare-generate.py test/convert-jais-prepare-test.el test/convert-jais-alibi-generate.py test/convert-jais-alibi-test.el test/convert-jais-modify-generate.py test/convert-jais-modify-test.el lisp/nl-llm-convert-jamba.el test/convert-jamba-generate.py test/convert-jamba-test.el test/convert-jamba-vocab-generate.py test/convert-jamba-vocab-test.el test/convert-jamba-prepare-generate.py test/convert-jamba-prepare-test.el test/convert-jamba-modify-generate.py test/convert-jamba-modify-test.el lisp/nl-llm-convert-januspro.el test/convert-januspro-vision-generate.py test/convert-januspro-vision-test.el test/convert-januspro-filter-generate.py test/convert-januspro-filter-test.el test/convert-januspro-init-generate.py test/convert-januspro-init-test.el test/convert-januspro-aligner-generate.py test/convert-januspro-aligner-test.el test/convert-januspro-vision-filter-generate.py test/convert-januspro-vision-filter-test.el test/convert-januspro-modify-generate.py test/convert-januspro-modify-test.el lisp/nl-llm-convert-gemma.elc test/convert-gemma-generate.py test/convert-gemma-test.el test/convert-gemma-filter-generate.py test/convert-gemma-filter-test.el test/convert-gemma-vocab-generate.py test/convert-gemma-vocab-test.el test/convert-gemma-modify-generate.py test/convert-gemma-modify-test.el test/convert-gemma2-generate.py test/convert-gemma2-test.el test/convert-gemma2-vocab-generate.py test/convert-gemma2-vocab-test.el test/convert-gemma3-vocab-generate.py test/convert-gemma3-vocab-test.el test/convert-gemma3-modify-generate.py test/convert-gemma3-modify-test.el test/convert-gemma3-parameters-generate.py test/convert-gemma3-parameters-test.el test/convert-embedding-gemma-generate.py test/convert-embedding-gemma-test.el test/convert-embedding-gemma-prefix-generate.py test/convert-embedding-gemma-prefix-test.el test/convert-embedding-gemma-tensors-generate.py test/convert-embedding-gemma-tensors-test.el test/convert-embedding-gemma-init-generate.py test/convert-embedding-gemma-init-test.el test/convert-gemma3-vision-filter-generate.py test/convert-gemma3-vision-filter-test.el test/convert-gemma3-vision-force-generate.py test/convert-gemma3-vision-force-test.el test/convert-gemma3-vision-gguf-generate.py test/convert-gemma3-vision-gguf-test.el test/convert-gemma3-vision-modify-generate.py test/convert-gemma3-vision-modify-test.el test/convert-gemma3n-filter-generate.py test/convert-gemma3n-filter-test.el test/convert-gemma3n-norm-generate.py test/convert-gemma3n-norm-test.el test/convert-gemma3n-vocab-generate.py test/convert-gemma3n-vocab-test.el test/convert-gemma3n-parameters-generate.py test/convert-gemma3n-parameters-test.el test/convert-gemma3n-stack-generate.py test/convert-gemma3n-stack-test.el test/convert-gemma3n-modify-generate.py test/convert-gemma3n-modify-test.el test/convert-gemma3n-init-generate.py test/convert-gemma3n-init-test.el test/convert-gemma4-norm-generate.py test/convert-gemma4-norm-test.el test/convert-gemma4-vocab-generate.py test/convert-gemma4-vocab-test.el test/convert-gemma4-parameters-generate.py test/convert-gemma4-parameters-test.el test/convert-gemma4-extra-generate.py test/convert-gemma4-extra-test.el test/convert-gemma4-filter-generate.py test/convert-gemma4-filter-test.el test/convert-gemma4-modify-generate.py test/convert-gemma4-modify-test.el test/convert-gemma4-nvfp4-generate.py test/convert-gemma4-nvfp4-test.el test/convert-gemma4-dspark-filter-generate.py test/convert-gemma4-dspark-filter-test.el test/convert-gemma4-dspark-init-generate.py test/convert-gemma4-dspark-init-test.el test/convert-gemma4-dspark-parameters-generate.py test/convert-gemma4-dspark-parameters-test.el test/convert-gemma4-dspark-extra-generate.py test/convert-gemma4-dspark-extra-test.el test/convert-gemma4-dspark-vocab-generate.py test/convert-gemma4-dspark-vocab-test.el test/convert-gemma4-dspark-modify-generate.py test/convert-gemma4-dspark-modify-test.el test/convert-gemma4-unified-suppress-generate.py test/convert-gemma4-unified-suppress-test.el test/convert-gemma4-assistant-filter-generate.py test/convert-gemma4-assistant-filter-test.el test/convert-gemma4-assistant-parameters-generate.py test/convert-gemma4-assistant-parameters-test.el test/convert-gemma4-vision-force-generate.py test/convert-gemma4-vision-force-test.el test/convert-gemma4-mmproj-parameters-generate.py test/convert-gemma4-mmproj-parameters-test.el test/convert-gemma4-mmproj-modify-generate.py test/convert-gemma4-mmproj-modify-test.el test/convert-gemma4-mmproj-init-generate.py test/convert-gemma4-mmproj-init-test.el test/convert-gemma4-unified-mmproj-init-generate.py test/convert-gemma4-unified-mmproj-init-test.el test/convert-gemma4-unified-mmproj-parameters-generate.py test/convert-gemma4-unified-mmproj-parameters-test.el test/convert-gemma4-unified-mmproj-modify-generate.py test/convert-gemma4-unified-mmproj-modify-test.el test/convert-embedding-gemma2-generate.py test/convert-embedding-gemma2-test.el lisp/nl-llm-convert-phi2.elc test/convert-phi2-generate.py test/convert-phi2-test.el lisp/nl-llm-convert-mamba.elc test/convert-mamba-generate.py test/convert-mamba-test.el lisp/nl-llm-convert-plamo.elc test/convert-plamo-generate.py test/convert-plamo-test.el lisp/nl-llm-convert-minicpm3.elc test/convert-minicpm3-generate.py test/convert-minicpm3-test.el lisp/nl-llm-convert-mamba2.elc test/convert-mamba2-generate.py test/convert-mamba2-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-auto-ftype-generate.py /tmp/convert-auto-ftype-cases.json
	CONVERT_AUTO_FTYPE_CASES=/tmp/convert-auto-ftype-cases.json $(NELISP) -L lisp --load test/convert-auto-ftype-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-qtype-generate.py /tmp/convert-qtype-cases.json
	CONVERT_QTYPE_CASES=/tmp/convert-qtype-cases.json $(NELISP) -L lisp --load test/convert-qtype-test.el
	python3 test/convert-split-generate.py /tmp/convert-split-cases.json
	CONVERT_SPLIT_CASES=/tmp/convert-split-cases.json CONVERT_SPLIT_TABLE=docs/convert-split-hand-cases.md $(NELISP) -L lisp --load test/convert-split-test.el
	python3 test/convert-text-hparams-generate.py /tmp/convert-text-hparams-cases.json
	CONVERT_TEXT_HPARAM_CASES=/tmp/convert-text-hparams-cases.json $(NELISP) -L lisp --load test/convert-text-hparams-test.el
	python3 test/convert-filter-tensors-generate.py /tmp/convert-filter-tensors-cases.json
	CONVERT_FILTER_TENSORS_CASES=/tmp/convert-filter-tensors-cases.json $(NELISP) -L lisp --load test/convert-filter-tensors-test.el
	python3 test/convert-gguf-parameters-generate.py /tmp/convert-gguf-parameters-cases.json
	CONVERT_GGUF_PARAMETERS_CASES=/tmp/convert-gguf-parameters-cases.json $(NELISP) -L lisp --load test/convert-gguf-parameters-test.el
	python3 test/convert-model-map-generate.py /tmp/convert-model-map-cases.json
	CONVERT_MODEL_MAP_CASES=/tmp/convert-model-map-cases.json $(NELISP) -L lisp --load test/convert-model-map-test.el
	python3 test/convert-prefix-filename-generate.py /tmp/convert-prefix-filename-cases.json
	CONVERT_PREFIX_FILENAME_CASES=/tmp/convert-prefix-filename-cases.json $(NELISP) -L lisp --load test/convert-prefix-filename-test.el
	python3 test/convert-special-vocab-generate.py /tmp/convert-special-vocab-cases.json
	CONVERT_SPECIAL_VOCAB_CASES=/tmp/convert-special-vocab-cases.json $(NELISP) -L lisp --load test/convert-special-vocab-test.el
	python3 test/convert-special-vocab-normalizer-generate.py /tmp/convert-special-vocab-normalizer-cases.json
	CONVERT_SPECIAL_VOCAB_NORMALIZER_CASES=/tmp/convert-special-vocab-normalizer-cases.json $(NELISP) -L lisp --load test/convert-special-vocab-normalizer-test.el
	python3 test/convert-special-vocab-config-generate.py /tmp/convert-special-vocab-config-cases.json
	CONVERT_SPECIAL_VOCAB_CONFIG_CASES=/tmp/convert-special-vocab-config-cases.json $(NELISP) -L lisp --load test/convert-special-vocab-config-test.el
	python3 test/convert-special-vocab-merges-generate.py /tmp/convert-special-vocab-merges-cases.json
	CONVERT_SPECIAL_VOCAB_MERGES_CASES=/tmp/convert-special-vocab-merges-cases.json $(NELISP) -L lisp --load test/convert-special-vocab-merges-test.el
	python3 test/convert-tokenizer-merges-generate.py /tmp/convert-tokenizer-merges-cases.json
	CONVERT_TOKENIZER_MERGES_CASES=/tmp/convert-tokenizer-merges-cases.json $(NELISP) -L lisp --load test/convert-tokenizer-merges-test.el
	python3 test/convert-tokenizer-config-generate.py /tmp/convert-tokenizer-config-cases.json
	CONVERT_TOKENIZER_CONFIG_CASES=/tmp/convert-tokenizer-config-cases.json $(NELISP) -L lisp --load test/convert-tokenizer-config-test.el
	python3 test/convert-chat-template-generate.py /tmp/convert-chat-template-cases.json
	CONVERT_CHAT_TEMPLATE_CASES=/tmp/convert-chat-template-cases.json $(NELISP) -L lisp --load test/convert-chat-template-test.el
	python3 test/convert-post-processor-generate.py /tmp/convert-post-processor-cases.json
	CONVERT_POST_PROCESSOR_CASES=/tmp/convert-post-processor-cases.json $(NELISP) -L lisp --load test/convert-post-processor-test.el
	python3 test/convert-token-look-special-generate.py /tmp/convert-token-look-special-cases.json
	CONVERT_TOKEN_LOOK_SPECIAL_CASES=/tmp/convert-token-look-special-cases.json $(NELISP) -L lisp --load test/convert-token-look-special-test.el
	python3 test/convert-pretokenizer-map-generate.py --check
	python3 test/convert-pretokenizer-map-generate.py /tmp/convert-pretokenizer-cases.json
	CONVERT_PRETOKENIZER_CASES=/tmp/convert-pretokenizer-cases.json $(NELISP) -L lisp --load test/convert-pretokenizer-map-test.el
	python3 test/convert-pretokenizer-check-generate.py /tmp/convert-pretokenizer-check-case.json
	CONVERT_PRETOKENIZER_CHECK_CASE=/tmp/convert-pretokenizer-check-case.json $(NELISP) -L lisp --load test/convert-pretokenizer-check-test.el
	python3 test/convert-bpe-encode-generate.py /tmp/convert-bpe-cases.json
	CONVERT_BPE_CASES=/tmp/convert-bpe-cases.json $(NELISP) -L lisp --load test/convert-bpe-encode-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-vocab-base-generate.py /tmp/convert-vocab-base-cases.json
	CONVERT_VOCAB_BASE_CASES=/tmp/convert-vocab-base-cases.json $(NELISP) -L lisp --load test/convert-vocab-base-test.el
	python3 test/convert-vocab-model-parity-generate.py /tmp/convert-vocab-model-cases.json
	CONVERT_VOCAB_MODEL_CASES=/tmp/convert-vocab-model-cases.json $(NELISP) -L lisp --load test/convert-vocab-model-parity-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-vocab-json-generate.py /tmp/convert-vocab-json-case.json
	CONVERT_VOCAB_JSON_CASE=/tmp/convert-vocab-json-case.json $(NELISP) -L lisp --load test/convert-vocab-json-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-spm-model-generate.py /tmp/convert-spm-model-cases
	CONVERT_SPM_MODEL_CASES=/tmp/convert-spm-model-cases.json $(NELISP) -L lisp --load test/convert-spm-model-test.el
	CONVERT_ARCTIC_VOCAB_FULL_CASES=/tmp/convert-spm-model-cases.arctic.json $(NELISP) -L lisp --load test/convert-arctic-vocab-full-test.el
	python3 test/convert-beam-generate.py /tmp/convert-beam-cases.json
	CONVERT_BEAM_CASES=/tmp/convert-beam-cases.json $(NELISP) -L lisp --load test/convert-beam-test.el
	python3 test/convert-beam-filter-generate.py /tmp/convert-beam-filter-cases.json
	CONVERT_BEAM_FILTER_CASES=/tmp/convert-beam-filter-cases.json $(NELISP) -L lisp --load test/convert-beam-filter-test.el
	python3 test/convert-beam-shape-generate.py /tmp/convert-beam-shape-cases.json
	CONVERT_BEAM_SHAPE_CASES=/tmp/convert-beam-shape-cases.json $(NELISP) -L lisp --load test/convert-beam-shape-test.el
	python3 test/convert-beam-experts-generate.py /tmp/convert-beam-experts-cases.json
	CONVERT_BEAM_EXPERTS_CASES=/tmp/convert-beam-experts-cases.json $(NELISP) -L lisp --load test/convert-beam-experts-test.el
	python3 test/convert-beam-prepare-generate.py /tmp/convert-beam-prepare-cases.json
	CONVERT_BEAM_PREPARE_CASES=/tmp/convert-beam-prepare-cases.json $(NELISP) -L lisp --load test/convert-beam-prepare-test.el
	python3 test/convert-beam-init-generate.py /tmp/convert-beam-init-cases.json
	CONVERT_BEAM_INIT_CASES=/tmp/convert-beam-init-cases.json $(NELISP) -L lisp --load test/convert-beam-init-test.el
	python3 test/convert-beam-vocab-generate.py /tmp/convert-beam-vocab-cases.json
	CONVERT_BEAM_VOCAB_CASES=/tmp/convert-beam-vocab-cases.json $(NELISP) -L lisp --load test/convert-beam-vocab-test.el
	python3 test/convert-beam-modify-generate.py /tmp/convert-beam-modify-cases.json
	CONVERT_BEAM_MODIFY_CASES=/tmp/convert-beam-modify-cases.json $(NELISP) -L lisp --load test/convert-beam-modify-test.el
	python3 test/convert-bienenelfe1-init-generate.py /tmp/convert-bienenelfe1-init-cases.json
	CONVERT_BIENENELFE1_INIT_CASES=/tmp/convert-bienenelfe1-init-cases.json $(NELISP) -L lisp --load test/convert-bienenelfe1-init-test.el
	python3 test/convert-bienenelfe1-gguf-generate.py /tmp/convert-bienenelfe1-gguf-cases.json
	CONVERT_BIENENELFE1_GGUF_CASES=/tmp/convert-bienenelfe1-gguf-cases.json $(NELISP) -L lisp --load test/convert-bienenelfe1-gguf-test.el
	python3 test/convert-bitnet-generate.py /tmp/convert-bitnet-cases.json
	CONVERT_BITNET_CASES=/tmp/convert-bitnet-cases.json $(NELISP) -L lisp --load test/convert-bitnet-test.el
	python3 test/convert-bitnet-modify-generate.py /tmp/convert-bitnet-modify-cases.json
	CONVERT_BITNET_MODIFY_CASES=/tmp/convert-bitnet-modify-cases.json $(NELISP) -L lisp --load test/convert-bitnet-modify-test.el
	python3 test/convert-bloom-gguf-generate.py /tmp/convert-bloom-gguf-cases.json
	CONVERT_BLOOM_GGUF_CASES=/tmp/convert-bloom-gguf-cases.json $(NELISP) -L lisp --load test/convert-bloom-gguf-test.el
	python3 test/convert-bloom-modify-generate.py /tmp/convert-bloom-modify-cases.json
	CONVERT_BLOOM_MODIFY_CASES=/tmp/convert-bloom-modify-cases.json $(NELISP) -L lisp --load test/convert-bloom-modify-test.el
	python3 test/convert-baichuan-permute-generate.py /tmp/convert-baichuan-permute-cases.json
	CONVERT_BAICHUAN_PERMUTE_CASES=/tmp/convert-baichuan-permute-cases.json $(NELISP) -L lisp --load test/convert-baichuan-permute-test.el
	python3 test/convert-baichuan-ops-generate.py /tmp/convert-baichuan-ops-cases.json
	CONVERT_BAICHUAN_OPS_CASES=/tmp/convert-baichuan-ops-cases.json $(NELISP) -L lisp --load test/convert-baichuan-ops-test.el
	python3 test/convert-baichuan-modify-generate.py /tmp/convert-baichuan-modify-cases.json
	CONVERT_BAICHUAN_MODIFY_CASES=/tmp/convert-baichuan-modify-cases.json $(NELISP) -L lisp --load test/convert-baichuan-modify-test.el
	python3 test/convert-bailingmoe-gguf-generate.py /tmp/convert-bailingmoe-gguf-cases.json
	CONVERT_BAILINGMOE_GGUF_CASES=/tmp/convert-bailingmoe-gguf-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe-gguf-test.el
	python3 test/convert-bailingmoe2-gguf-generate.py /tmp/convert-bailingmoe2-gguf-cases.json
	CONVERT_BAILINGMOE2_GGUF_CASES=/tmp/convert-bailingmoe2-gguf-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe2-gguf-test.el
	python3 test/convert-bailingmoe-permute-generate.py /tmp/convert-bailingmoe-permute-cases.json
	CONVERT_BAILINGMOE_PERMUTE_CASES=/tmp/convert-bailingmoe-permute-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe-permute-test.el
	python3 test/convert-bailingmoe3-attention-generate.py /tmp/convert-bailingmoe3-attention-cases.json
	CONVERT_BAILINGMOE3_ATTENTION_CASES=/tmp/convert-bailingmoe3-attention-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-attention-test.el
	python3 test/convert-bailingmoe3-gguf-generate.py /tmp/convert-bailingmoe3-gguf-cases.json
	CONVERT_BAILINGMOE3_GGUF_CASES=/tmp/convert-bailingmoe3-gguf-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-gguf-test.el
	python3 test/convert-bailingmoe3-filter-generate.py /tmp/convert-bailingmoe3-filter-cases.json
	CONVERT_BAILINGMOE3_FILTER_CASES=/tmp/convert-bailingmoe3-filter-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-filter-test.el
	python3 test/convert-bailingmoe3vl-gguf-generate.py /tmp/convert-bailingmoe3vl-gguf-cases.json
	CONVERT_BAILINGMOE3VL_GGUF_CASES=/tmp/convert-bailingmoe3vl-gguf-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-gguf-test.el
	python3 test/convert-bailingmoe3vl-vision-gguf-generate.py /tmp/convert-bailingmoe3vl-vision-gguf-cases.json
	CONVERT_BAILINGMOE3VL_VISION_GGUF_CASES=/tmp/convert-bailingmoe3vl-vision-gguf-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-vision-gguf-test.el
	python3 test/convert-bailingmoe3vl-vision-filter-generate.py /tmp/convert-bailingmoe3vl-vision-filter-cases.json
	CONVERT_BAILINGMOE3VL_VISION_FILTER_CASES=/tmp/convert-bailingmoe3vl-vision-filter-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-vision-filter-test.el
	python3 test/convert-bailingmoe3-init-generate.py /tmp/convert-bailingmoe3-init-cases.json
	CONVERT_BAILINGMOE3_INIT_CASES=/tmp/convert-bailingmoe3-init-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-init-test.el
	python3 test/convert-bailingmoe3-simple-modify-generate.py /tmp/convert-bailingmoe3-simple-modify-cases.json
	CONVERT_BAILINGMOE3_SIMPLE_MODIFY_CASES=/tmp/convert-bailingmoe3-simple-modify-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-simple-modify-test.el
	python3 test/convert-bailingmoe3-kv-b-generate.py /tmp/convert-bailingmoe3-kv-b-cases.json
	CONVERT_BAILINGMOE3_KV_B_CASES=/tmp/convert-bailingmoe3-kv-b-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-kv-b-test.el
	python3 test/convert-bailingmoe3-experts-generate.py /tmp/convert-bailingmoe3-experts-cases.json
	CONVERT_BAILINGMOE3_EXPERTS_CASES=/tmp/convert-bailingmoe3-experts-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-experts-test.el
	python3 test/convert-bailingmoe3-prepare-generate.py /tmp/convert-bailingmoe3-prepare-cases.json
	CONVERT_BAILINGMOE3_PREPARE_CASES=/tmp/convert-bailingmoe3-prepare-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-prepare-test.el
	python3 test/convert-bailingmoe3-mtp-generate.py /tmp/convert-bailingmoe3-mtp-cases.json
	CONVERT_BAILINGMOE3_MTP_CASES=/tmp/convert-bailingmoe3-mtp-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-mtp-test.el
	python3 test/convert-bailingmoe3-index-generate.py /tmp/convert-bailingmoe3-index-cases.json
	CONVERT_BAILINGMOE3_INDEX_CASES=/tmp/convert-bailingmoe3-index-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-index-test.el
	python3 test/convert-bailingmoe3vl-text-filter-generate.py /tmp/convert-bailingmoe3vl-text-filter-cases.json
	CONVERT_BAILINGMOE3VL_TEXT_FILTER_CASES=/tmp/convert-bailingmoe3vl-text-filter-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-text-filter-test.el
	python3 test/convert-bailingmoe3-vocab-generate.py /tmp/convert-bailingmoe3-vocab-cases.json
	CONVERT_BAILINGMOE3_VOCAB_CASES=/tmp/convert-bailingmoe3-vocab-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3-vocab-test.el
	python3 test/convert-bailingmoe3vl-vision-init-generate.py /tmp/convert-bailingmoe3vl-vision-init-cases.json
	CONVERT_BAILINGMOE3VL_VISION_INIT_CASES=/tmp/convert-bailingmoe3vl-vision-init-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-vision-init-test.el
	python3 test/convert-bailingmoe3vl-vision-modify-generate.py /tmp/convert-bailingmoe3vl-vision-modify-cases.json
	CONVERT_BAILINGMOE3VL_VISION_MODIFY_CASES=/tmp/convert-bailingmoe3vl-vision-modify-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-vision-modify-test.el
	python3 test/convert-qwen3vl-vision-modify-generate.py /tmp/convert-qwen3vl-vision-modify-cases.json
	CONVERT_QWEN3VL_VISION_MODIFY_CASES=/tmp/convert-qwen3vl-vision-modify-cases.json $(NELISP) -L lisp --load test/convert-qwen3vl-vision-modify-test.el
	python3 test/convert-qwen3vl-vision-init-generate.py /tmp/convert-qwen3vl-vision-init-cases.json
	CONVERT_QWEN3VL_VISION_INIT_CASES=/tmp/convert-qwen3vl-vision-init-cases.json $(NELISP) -L lisp --load test/convert-qwen3vl-vision-init-test.el
	python3 test/convert-qwen3vl-vision-gguf-generate.py /tmp/convert-qwen3vl-vision-gguf-cases.json
	CONVERT_QWEN3VL_VISION_GGUF_CASES=/tmp/convert-qwen3vl-vision-gguf-cases.json $(NELISP) -L lisp --load test/convert-qwen3vl-vision-gguf-test.el
	python3 test/convert-qwen3vl-vision-filter-generate.py /tmp/convert-qwen3vl-vision-filter-cases.json
	CONVERT_QWEN3VL_VISION_FILTER_CASES=/tmp/convert-qwen3vl-vision-filter-cases.json $(NELISP) -L lisp --load test/convert-qwen3vl-vision-filter-test.el
	python3 test/convert-mmproj-gguf-generate.py /tmp/convert-mmproj-gguf-cases.json
	CONVERT_MMPROJ_GGUF_CASES=/tmp/convert-mmproj-gguf-cases.json $(NELISP) -L lisp --load test/convert-mmproj-gguf-test.el
	python3 test/convert-mmproj-config-generate.py /tmp/convert-mmproj-config-cases.json
	CONVERT_MMPROJ_CONFIG_CASES=/tmp/convert-mmproj-config-cases.json $(NELISP) -L lisp --load test/convert-mmproj-config-test.el
	python3 test/convert-mmproj-filename-generate.py /tmp/convert-mmproj-filename-cases.json
	CONVERT_MMPROJ_FILENAME_CASES=/tmp/convert-mmproj-filename-cases.json $(NELISP) -L lisp --load test/convert-mmproj-filename-test.el
	python3 test/convert-mmproj-init-generate.py /tmp/convert-mmproj-init-cases.json
	CONVERT_MMPROJ_INIT_CASES=/tmp/convert-mmproj-init-cases.json $(NELISP) -L lisp --load test/convert-mmproj-init-test.el
	python3 test/convert-mmproj-filter-generate.py /tmp/convert-mmproj-filter-cases.json
	CONVERT_MMPROJ_FILTER_CASES=/tmp/convert-mmproj-filter-cases.json $(NELISP) -L lisp --load test/convert-mmproj-filter-test.el
	python3 test/convert-fp8-scale-generate.py /tmp/convert-fp8-scale-cases.json
	CONVERT_FP8_SCALE_CASES=/tmp/convert-fp8-scale-cases.json $(NELISP) -L lisp --load test/convert-fp8-scale-test.el
	python3 test/convert-prepare-fp8-generate.py /tmp/convert-prepare-fp8-cases.json
	CONVERT_PREPARE_FP8_CASES=/tmp/convert-prepare-fp8-cases.json $(NELISP) -L lisp --load test/convert-prepare-fp8-test.el
	python3 test/convert-nvfp4-compressed-names-generate.py /tmp/convert-nvfp4-compressed-name-cases.json
	CONVERT_NVFP4_COMPRESSED_NAMES_CASES=/tmp/convert-nvfp4-compressed-name-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-compressed-names-test.el
	python3 test/convert-nvfp4-pack-generate.py /tmp/convert-nvfp4-pack-cases.json
	CONVERT_NVFP4_PACK_CASES=/tmp/convert-nvfp4-pack-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-pack-test.el
	python3 test/convert-nvfp4-repack-generate.py /tmp/convert-nvfp4-repack-cases.json
	CONVERT_NVFP4_REPACK_CASES=/tmp/convert-nvfp4-repack-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-repack-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nvfp4-flush-generate.py /tmp/convert-nvfp4-flush-cases.json
	CONVERT_NVFP4_FLUSH_CASES=/tmp/convert-nvfp4-flush-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-flush-test.el
	python3 test/convert-nvfp4-weight-action-generate.py /tmp/convert-nvfp4-weight-action-cases.json
	CONVERT_NVFP4_WEIGHT_ACTION_CASES=/tmp/convert-nvfp4-weight-action-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-weight-action-test.el
	python3 test/convert-nvfp4-expert-key-generate.py /tmp/convert-nvfp4-expert-key-cases.json
	CONVERT_NVFP4_EXPERT_KEY_CASES=/tmp/convert-nvfp4-expert-key-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-expert-key-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nvfp4-generate-generate.py /tmp/convert-nvfp4-generate-cases.json
	CONVERT_NVFP4_GENERATE_CASES=/tmp/convert-nvfp4-generate-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-generate-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-required-scales-generate.py /tmp/convert-required-scales-cases.json
	CONVERT_REQUIRED_SCALES_CASES=/tmp/convert-required-scales-cases.json $(NELISP) -L lisp --load test/convert-required-scales-test.el
	python3 test/convert-fp8-input-scale-name-generate.py /tmp/convert-fp8-input-scale-name-cases.json
	CONVERT_FP8_INPUT_SCALE_NAME_CASES=/tmp/convert-fp8-input-scale-name-cases.json $(NELISP) -L lisp --load test/convert-fp8-input-scale-name-test.el
	python3 test/convert-fp8-input-scale-shape-generate.py /tmp/convert-fp8-input-scale-shape-cases.json
	CONVERT_FP8_INPUT_SCALE_SHAPE_CASES=/tmp/convert-fp8-input-scale-shape-cases.json $(NELISP) -L lisp --load test/convert-fp8-input-scale-shape-test.el
	python3 test/convert-fp8-merged-expert-name-generate.py /tmp/convert-fp8-merged-expert-name-cases.json
	CONVERT_FP8_MERGED_EXPERT_NAME_CASES=/tmp/convert-fp8-merged-expert-name-cases.json $(NELISP) -L lisp --load test/convert-fp8-merged-expert-name-test.el
	python3 test/convert-fp8-scale-target-types-generate.py /tmp/convert-fp8-scale-target-types-cases.json
	CONVERT_FP8_SCALE_TARGET_TYPES_CASES=/tmp/convert-fp8-scale-target-types-cases.json $(NELISP) -L lisp --load test/convert-fp8-scale-target-types-test.el
	python3 test/convert-fp8-expert-group-generate.py /tmp/convert-fp8-expert-group-cases.json
	CONVERT_FP8_EXPERT_GROUP_CASES=/tmp/convert-fp8-expert-group-cases.json $(NELISP) -L lisp --load test/convert-fp8-expert-group-test.el
	python3 test/convert-fp8-packed-expert-scale-generate.py /tmp/convert-fp8-packed-expert-scale-cases.json
	CONVERT_FP8_PACKED_EXPERT_SCALE_CASES=/tmp/convert-fp8-packed-expert-scale-cases.json $(NELISP) -L lisp --load test/convert-fp8-packed-expert-scale-test.el
	python3 test/convert-fp8-repeat-scale-generate.py /tmp/convert-fp8-repeat-scale-cases.json
	CONVERT_FP8_REPEAT_SCALE_CASES=/tmp/convert-fp8-repeat-scale-cases.json $(NELISP) -L lisp --load test/convert-fp8-repeat-scale-test.el
	python3 test/convert-fp8-merge-expert-scales-generate.py /tmp/convert-fp8-merge-expert-scales-cases.json
	CONVERT_FP8_MERGE_EXPERT_SCALES_CASES=/tmp/convert-fp8-merge-expert-scales-cases.json $(NELISP) -L lisp --load test/convert-fp8-merge-expert-scales-test.el
	python3 test/convert-fp8-consumed-generate.py /tmp/convert-fp8-consumed-cases.json
	CONVERT_FP8_CONSUMED_CASES=/tmp/convert-fp8-consumed-cases.json $(NELISP) -L lisp --load test/convert-fp8-consumed-test.el
	python3 test/convert-fp8-channel-fallback-generate.py /tmp/convert-fp8-channel-fallback-cases.json
	CONVERT_FP8_CHANNEL_FALLBACK_CASES=/tmp/convert-fp8-channel-fallback-cases.json $(NELISP) -L lisp --load test/convert-fp8-channel-fallback-test.el
	python3 test/convert-fp8-scale-output-name-generate.py /tmp/convert-fp8-scale-output-name-cases.json
	CONVERT_FP8_SCALE_OUTPUT_NAME_CASES=/tmp/convert-fp8-scale-output-name-cases.json $(NELISP) -L lisp --load test/convert-fp8-scale-output-name-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-expert-input-value-generate.py /tmp/convert-fp8-expert-input-value-cases.json
	CONVERT_FP8_EXPERT_INPUT_VALUE_CASES=/tmp/convert-fp8-expert-input-value-cases.json $(NELISP) -L lisp --load test/convert-fp8-expert-input-value-test.el
	python3 test/convert-modelbase-init-generate.py /tmp/convert-modelbase-init-cases.json
	CONVERT_MODELBASE_INIT_CASES=/tmp/convert-modelbase-init-cases.json $(NELISP) -L lisp --load test/convert-modelbase-init-test.el
	python3 test/convert-modelbase-filter-generate.py /tmp/convert-modelbase-filter-cases.json
	CONVERT_MODELBASE_FILTER_CASES=/tmp/convert-modelbase-filter-cases.json $(NELISP) -L lisp --load test/convert-modelbase-filter-test.el
	python3 test/convert-textmodel-init-generate.py /tmp/convert-textmodel-init-cases.json
	CONVERT_TEXTMODEL_INIT_CASES=/tmp/convert-textmodel-init-cases.json $(NELISP) -L lisp --load test/convert-textmodel-init-test.el
	python3 test/convert-model-registry-generate.py /tmp/convert-model-registry-cases.json
	CONVERT_MODEL_REGISTRY_CASES=/tmp/convert-model-registry-cases.json $(NELISP) -L lisp --load test/convert-model-registry-test.el
	python3 test/convert-hparams-loader-generate.py /tmp/convert-hparams-loader-cases.json
	CONVERT_HPARAMS_LOADER_CASES=/tmp/convert-hparams-loader-cases.json $(NELISP) -L lisp --load test/convert-hparams-loader-test.el
	python3 test/convert-model-subclass-generate.py /tmp/convert-model-subclass-cases.json
	CONVERT_MODEL_SUBCLASS_CASES=/tmp/convert-model-subclass-cases.json $(NELISP) -L lisp --load test/convert-model-subclass-test.el
	python3 test/convert-hparams-guess-generate.py /tmp/convert-hparams-guess-cases.json
	CONVERT_HPARAMS_GUESS_CASES=/tmp/convert-hparams-guess-cases.json $(NELISP) -L lisp --load test/convert-hparams-guess-test.el
	python3 test/convert-qkv-fusion-generate.py /tmp/convert-qkv-fusion-cases.json
	CONVERT_QKV_FUSION_CASES=/tmp/convert-qkv-fusion-cases.json $(NELISP) -L lisp --load test/convert-qkv-fusion-test.el
	python3 test/convert-gate-up-fusion-generate.py /tmp/convert-gate-up-fusion-cases.json
	CONVERT_GATE_UP_FUSION_CASES=/tmp/convert-gate-up-fusion-cases.json $(NELISP) -L lisp --load test/convert-gate-up-fusion-test.el
	python3 test/convert-hadamard-folded-names-generate.py /tmp/convert-hadamard-folded-names-cases.json
	CONVERT_HADAMARD_FOLDED_NAMES_CASES=/tmp/convert-hadamard-folded-names-cases.json $(NELISP) -L lisp --load test/convert-hadamard-folded-names-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-hadamard-metadata-generate.py /tmp/convert-hadamard-metadata-cases.json
	CONVERT_HADAMARD_METADATA_CASES=/tmp/convert-hadamard-metadata-cases.json $(NELISP) -L lisp --load test/convert-hadamard-metadata-test.el
	python3 test/convert-base-filter-generate.py /tmp/convert-base-filter-cases.json
	CONVERT_BASE_FILTER_CASES=/tmp/convert-base-filter-cases.json $(NELISP) -L lisp --load test/convert-base-filter-test.el
	python3 test/convert-codeshell-generate.py /tmp/convert-codeshell-cases.json
	CONVERT_CODESHELL_CASES=/tmp/convert-codeshell-cases.json $(NELISP) -L lisp --load test/convert-codeshell-test.el
	python3 test/convert-maincoder-generate.py /tmp/convert-maincoder-cases.json
	CONVERT_MAINCODER_CASES=/tmp/convert-maincoder-cases.json $(NELISP) -L lisp --load test/convert-maincoder-test.el
	python3 test/convert-nanbeige-generate.py /tmp/convert-nanbeige-cases.json
	CONVERT_NANBEIGE_CASES=/tmp/convert-nanbeige-cases.json $(NELISP) -L lisp --load test/convert-nanbeige-test.el
	python3 test/convert-starcoder-generate.py /tmp/convert-starcoder-cases.json
	CONVERT_STARCODER_CASES=/tmp/convert-starcoder-cases.json $(NELISP) -L lisp --load test/convert-starcoder-test.el
	python3 test/convert-orion-generate.py /tmp/convert-orion-cases.json
	CONVERT_ORION_CASES=/tmp/convert-orion-cases.json $(NELISP) -L lisp --load test/convert-orion-test.el
	python3 test/convert-flint-generate.py /tmp/convert-flint-cases.json
	CONVERT_FLINT_CASES=/tmp/convert-flint-cases.json $(NELISP) -L lisp --load test/convert-flint-test.el
	python3 test/convert-gptneox-generate.py /tmp/convert-gptneox-cases.json
	CONVERT_GPTNEOX_CASES=/tmp/convert-gptneox-cases.json $(NELISP) -L lisp --load test/convert-gptneox-test.el
	python3 test/convert-gptneox-modify-generate.py /tmp/convert-gptneox-modify-cases.json
	CONVERT_GPTNEOX_MODIFY_CASES=/tmp/convert-gptneox-modify-cases.json $(NELISP) -L lisp --load test/convert-gptneox-modify-test.el
	python3 test/convert-granite-filter-generate.py /tmp/convert-granite-filter-cases.json
	CONVERT_GRANITE_FILTER_CASES=/tmp/convert-granite-filter-cases.json $(NELISP) -L lisp --load test/convert-granite-filter-test.el
	python3 test/convert-granite4-projector-map-generate.py /tmp/convert-granite4-projector-map-cases.json
	CONVERT_GRANITE4_PROJECTOR_MAP_CASES=/tmp/convert-granite4-projector-map-cases.json $(NELISP) -L lisp --load test/convert-granite4-projector-map-test.el
	python3 test/convert-granite4-gguf-generate.py /tmp/convert-granite4-gguf-cases.json
	CONVERT_GRANITE4_GGUF_CASES=/tmp/convert-granite4-gguf-cases.json $(NELISP) -L lisp --load test/convert-granite4-gguf-test.el
	python3 test/convert-granite4-modify-generate.py /tmp/convert-granite4-modify-cases.json
	CONVERT_GRANITE4_MODIFY_CASES=/tmp/convert-granite4-modify-cases.json $(NELISP) -L lisp --load test/convert-granite4-modify-test.el
	python3 test/convert-stablelm-generate.py /tmp/convert-stablelm-cases.json
	CONVERT_STABLELM_CASES=/tmp/convert-stablelm-cases.json $(NELISP) -L lisp --load test/convert-stablelm-test.el
	python3 test/convert-mpt-generate.py /tmp/convert-mpt-cases.json
	CONVERT_MPT_CASES=/tmp/convert-mpt-cases.json $(NELISP) -L lisp --load test/convert-mpt-test.el
	python3 test/convert-falcon-generate.py /tmp/convert-falcon-cases.json
	CONVERT_FALCON_CASES=/tmp/convert-falcon-cases.json $(NELISP) -L lisp --load test/convert-falcon-test.el
	python3 test/convert-bloom-generate.py /tmp/convert-bloom-cases.json
	CONVERT_BLOOM_CASES=/tmp/convert-bloom-cases.json $(NELISP) -L lisp --load test/convert-bloom-test.el
	python3 test/convert-gpt2-generate.py /tmp/convert-gpt2-cases.json
	CONVERT_GPT2_CASES=/tmp/convert-gpt2-cases.json $(NELISP) -L lisp --load test/convert-gpt2-test.el
	python3 test/convert-gpt2-modify-generate.py /tmp/convert-gpt2-modify-cases.json
	CONVERT_GPT2_MODIFY_CASES=/tmp/convert-gpt2-modify-cases.json $(NELISP) -L lisp --load test/convert-gpt2-modify-test.el
	python3 test/convert-rugpt3xl-generate.py /tmp/convert-rugpt3xl-cases.json
	CONVERT_RUGPT3XL_CASES=/tmp/convert-rugpt3xl-cases.json $(NELISP) -L lisp --load test/convert-rugpt3xl-test.el
	python3 test/convert-t5-generate.py /tmp/convert-t5-cases.json
	CONVERT_T5_CASES=/tmp/convert-t5-cases.json $(NELISP) -L lisp --load test/convert-t5-test.el
	python3 test/convert-refact-generate.py /tmp/convert-refact-cases.json
	CONVERT_REFACT_CASES=/tmp/convert-refact-cases.json $(NELISP) -L lisp --load test/convert-refact-test.el
	python3 test/convert-openelm-generate.py /tmp/convert-openelm-cases.json
	CONVERT_OPENELM_CASES=/tmp/convert-openelm-cases.json $(NELISP) -L lisp --load test/convert-openelm-test.el
	python3 test/convert-arwkv7-generate.py /tmp/convert-arwkv7-cases.json
	CONVERT_ARWKV7_CASES=/tmp/convert-arwkv7-cases.json $(NELISP) -L lisp --load test/convert-arwkv7-test.el
	python3 test/convert-jais-generate.py /tmp/convert-jais-cases.json
	CONVERT_JAIS_CASES=/tmp/convert-jais-cases.json $(NELISP) -L lisp --load test/convert-jais-test.el
	python3 test/convert-jais-vocab-generate.py /tmp/convert-jais-vocab-cases.json
	CONVERT_JAIS_VOCAB_CASES=/tmp/convert-jais-vocab-cases.json $(NELISP) -L lisp --load test/convert-jais-vocab-test.el
	python3 test/convert-jais-init-generate.py /tmp/convert-jais-init-cases.json
	CONVERT_JAIS_INIT_CASES=/tmp/convert-jais-init-cases.json $(NELISP) -L lisp --load test/convert-jais-init-test.el
	python3 test/convert-jais-prepare-generate.py /tmp/convert-jais-prepare-cases.json
	CONVERT_JAIS_PREPARE_CASES=/tmp/convert-jais-prepare-cases.json $(NELISP) -L lisp --load test/convert-jais-prepare-test.el
	python3 test/convert-jais-alibi-generate.py /tmp/convert-jais-alibi-cases.json
	CONVERT_JAIS_ALIBI_CASES=/tmp/convert-jais-alibi-cases.json $(NELISP) -L lisp --load test/convert-jais-alibi-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-jais-modify-generate.py /tmp/convert-jais-modify-cases.json
	CONVERT_JAIS_MODIFY_CASES=/tmp/convert-jais-modify-cases.json $(NELISP) -L lisp --load test/convert-jais-modify-test.el
	python3 test/convert-jais-filter-generate.py /tmp/convert-jais-filter-cases.json
	CONVERT_JAIS_FILTER_CASES=/tmp/convert-jais-filter-cases.json $(NELISP) -L lisp --load test/convert-jais-filter-test.el
	python3 test/convert-jais2-generate.py /tmp/convert-jais2-cases.json
	CONVERT_JAIS2_CASES=/tmp/convert-jais2-cases.json $(NELISP) -L lisp --load test/convert-jais2-test.el
	python3 test/convert-jamba-generate.py /tmp/convert-jamba-cases.json
	CONVERT_JAMBA_CASES=/tmp/convert-jamba-cases.json $(NELISP) -L lisp --load test/convert-jamba-test.el
	python3 test/convert-jamba-vocab-generate.py /tmp/convert-jamba-vocab-cases.json
	CONVERT_JAMBA_VOCAB_CASES=/tmp/convert-jamba-vocab-cases.json $(NELISP) -L lisp --load test/convert-jamba-vocab-test.el
	python3 test/convert-jamba-prepare-generate.py /tmp/convert-jamba-prepare-cases.json
	CONVERT_JAMBA_PREPARE_CASES=/tmp/convert-jamba-prepare-cases.json $(NELISP) -L lisp --load test/convert-jamba-prepare-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-jamba-modify-generate.py /tmp/convert-jamba-modify-cases.json
	CONVERT_JAMBA_MODIFY_CASES=/tmp/convert-jamba-modify-cases.json $(NELISP) -L lisp --load test/convert-jamba-modify-test.el
	python3 test/convert-januspro-vision-generate.py /tmp/convert-januspro-vision-cases.json
	CONVERT_JANUSPRO_VISION_CASES=/tmp/convert-januspro-vision-cases.json $(NELISP) -L lisp --load test/convert-januspro-vision-test.el
	python3 test/convert-januspro-filter-generate.py /tmp/convert-januspro-filter-cases.json
	CONVERT_JANUSPRO_FILTER_CASES=/tmp/convert-januspro-filter-cases.json $(NELISP) -L lisp --load test/convert-januspro-filter-test.el
	python3 test/convert-januspro-init-generate.py /tmp/convert-januspro-init-cases.json
	CONVERT_JANUSPRO_INIT_CASES=/tmp/convert-januspro-init-cases.json $(NELISP) -L lisp --load test/convert-januspro-init-test.el
	python3 test/convert-januspro-aligner-generate.py /tmp/convert-januspro-aligner-cases.json
	CONVERT_JANUSPRO_ALIGNER_CASES=/tmp/convert-januspro-aligner-cases.json $(NELISP) -L lisp --load test/convert-januspro-aligner-test.el
	python3 test/convert-januspro-vision-filter-generate.py /tmp/convert-januspro-vision-filter-cases.json
	CONVERT_JANUSPRO_VISION_FILTER_CASES=/tmp/convert-januspro-vision-filter-cases.json $(NELISP) -L lisp --load test/convert-januspro-vision-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-januspro-modify-generate.py /tmp/convert-januspro-modify-cases.json
	CONVERT_JANUSPRO_MODIFY_CASES=/tmp/convert-januspro-modify-cases.json $(NELISP) -L lisp --load test/convert-januspro-modify-test.el
	python3 test/convert-gemma-generate.py /tmp/convert-gemma-cases.json
	CONVERT_GEMMA_CASES=/tmp/convert-gemma-cases.json $(NELISP) -L lisp --load test/convert-gemma-test.el
	python3 test/convert-gemma-filter-generate.py /tmp/convert-gemma-filter-cases.json
	CONVERT_GEMMA_FILTER_CASES=/tmp/convert-gemma-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma-filter-test.el
	python3 test/convert-gemma-vocab-generate.py /tmp/convert-gemma-vocab-cases.json
	CONVERT_GEMMA_VOCAB_CASES=/tmp/convert-gemma-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma-modify-generate.py /tmp/convert-gemma-modify-cases.json
	CONVERT_GEMMA_MODIFY_CASES=/tmp/convert-gemma-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma-modify-test.el
	python3 test/convert-gemma2-generate.py /tmp/convert-gemma2-cases.json
	CONVERT_GEMMA2_CASES=/tmp/convert-gemma2-cases.json $(NELISP) -L lisp --load test/convert-gemma2-test.el
	python3 test/convert-gemma2-vocab-generate.py /tmp/convert-gemma2-vocab-cases.json
	CONVERT_GEMMA2_VOCAB_CASES=/tmp/convert-gemma2-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma2-vocab-test.el
	python3 test/convert-gemma3-vocab-generate.py /tmp/convert-gemma3-vocab-cases.json
	CONVERT_GEMMA3_VOCAB_CASES=/tmp/convert-gemma3-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma3-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-modify-generate.py /tmp/convert-gemma3-modify-cases.json
	CONVERT_GEMMA3_MODIFY_CASES=/tmp/convert-gemma3-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma3-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-parameters-generate.py /tmp/convert-gemma3-parameters-cases.json
	CONVERT_GEMMA3_PARAMETERS_CASES=/tmp/convert-gemma3-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma3-parameters-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-generate.py /tmp/convert-embedding-gemma-cases.json
	CONVERT_EMBEDDING_GEMMA_CASES=/tmp/convert-embedding-gemma-cases.json $(NELISP) -L lisp --load test/convert-embedding-gemma-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-prefix-generate.py /tmp/convert-embedding-gemma-prefix-cases.json
	CONVERT_EMBEDDING_GEMMA_PREFIX_CASES=/tmp/convert-embedding-gemma-prefix-cases.json $(NELISP) -L lisp --load test/convert-embedding-gemma-prefix-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-tensors-generate.py /tmp/convert-embedding-gemma-tensors-cases.json
	CONVERT_EMBEDDING_GEMMA_TENSORS_CASES=/tmp/convert-embedding-gemma-tensors-cases.json $(NELISP) -L lisp --load test/convert-embedding-gemma-tensors-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-embedding-gemma-init-generate.py /tmp/convert-embedding-gemma-init-cases.json
	CONVERT_EMBEDDING_GEMMA_INIT_CASES=/tmp/convert-embedding-gemma-init-cases.json $(NELISP) -L lisp --load test/convert-embedding-gemma-init-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-filter-generate.py /tmp/convert-gemma3-vision-filter-cases.json
	CONVERT_GEMMA3_VISION_FILTER_CASES=/tmp/convert-gemma3-vision-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma3-vision-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-force-generate.py /tmp/convert-gemma3-vision-force-cases.json
	CONVERT_GEMMA3_VISION_FORCE_CASES=/tmp/convert-gemma3-vision-force-cases.json $(NELISP) -L lisp --load test/convert-gemma3-vision-force-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-gguf-generate.py /tmp/convert-gemma3-vision-gguf-cases.json
	CONVERT_GEMMA3_VISION_GGUF_CASES=/tmp/convert-gemma3-vision-gguf-cases.json $(NELISP) -L lisp --load test/convert-gemma3-vision-gguf-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3-vision-modify-generate.py /tmp/convert-gemma3-vision-modify-cases.json
	CONVERT_GEMMA3_VISION_MODIFY_CASES=/tmp/convert-gemma3-vision-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma3-vision-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-filter-generate.py /tmp/convert-gemma3n-filter-cases.json
	CONVERT_GEMMA3N_FILTER_CASES=/tmp/convert-gemma3n-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-norm-generate.py /tmp/convert-gemma3n-norm-cases.json
	CONVERT_GEMMA3N_NORM_CASES=/tmp/convert-gemma3n-norm-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-norm-test.el
	python3 test/convert-gemma3n-vocab-generate.py /tmp/convert-gemma3n-vocab-cases.json
	CONVERT_GEMMA3N_VOCAB_CASES=/tmp/convert-gemma3n-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma3n-parameters-generate.py /tmp/convert-gemma3n-parameters-cases.json
	CONVERT_GEMMA3N_PARAMETERS_CASES=/tmp/convert-gemma3n-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-parameters-test.el
	python3 test/convert-gemma3n-stack-generate.py /tmp/convert-gemma3n-stack-cases.json
	CONVERT_GEMMA3N_STACK_CASES=/tmp/convert-gemma3n-stack-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-stack-test.el
	python3 test/convert-gemma3n-modify-generate.py /tmp/convert-gemma3n-modify-cases.json
	CONVERT_GEMMA3N_MODIFY_CASES=/tmp/convert-gemma3n-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-modify-test.el
	python3 test/convert-gemma3n-init-generate.py /tmp/convert-gemma3n-init-cases.json
	CONVERT_GEMMA3N_INIT_CASES=/tmp/convert-gemma3n-init-cases.json $(NELISP) -L lisp --load test/convert-gemma3n-init-test.el
	python3 test/convert-gemma4-norm-generate.py /tmp/convert-gemma4-norm-cases.json
	CONVERT_GEMMA4_NORM_CASES=/tmp/convert-gemma4-norm-cases.json $(NELISP) -L lisp --load test/convert-gemma4-norm-test.el
	python3 test/convert-gemma4-vocab-generate.py /tmp/convert-gemma4-vocab-cases.json
	CONVERT_GEMMA4_VOCAB_CASES=/tmp/convert-gemma4-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma4-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-gemma4-parameters-generate.py /tmp/convert-gemma4-parameters-cases.json
	CONVERT_GEMMA4_PARAMETERS_CASES=/tmp/convert-gemma4-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma4-parameters-test.el
	python3 test/convert-gemma4-extra-generate.py /tmp/convert-gemma4-extra-cases.json
	CONVERT_GEMMA4_EXTRA_CASES=/tmp/convert-gemma4-extra-cases.json $(NELISP) -L lisp --load test/convert-gemma4-extra-test.el
	python3 test/convert-gemma4-filter-generate.py /tmp/convert-gemma4-filter-cases.json
	CONVERT_GEMMA4_FILTER_CASES=/tmp/convert-gemma4-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma4-filter-test.el
	python3 test/convert-gemma4-modify-generate.py /tmp/convert-gemma4-modify-cases.json
	CONVERT_GEMMA4_MODIFY_CASES=/tmp/convert-gemma4-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma4-modify-test.el
	python3 test/convert-gemma4-nvfp4-generate.py /tmp/convert-gemma4-nvfp4-cases.json
	python3 test/convert-gemma4-dspark-filter-generate.py /tmp/convert-gemma4-dspark-filter-cases.json
	python3 test/convert-gemma4-dspark-init-generate.py /tmp/convert-gemma4-dspark-init-cases.json
	python3 test/convert-gemma4-dspark-parameters-generate.py /tmp/convert-gemma4-dspark-parameters-cases.json
	python3 test/convert-gemma4-dspark-extra-generate.py /tmp/convert-gemma4-dspark-extra-cases.json
	python3 test/convert-gemma4-dspark-vocab-generate.py /tmp/convert-gemma4-dspark-vocab-cases.json
	python3 test/convert-gemma4-dspark-modify-generate.py /tmp/convert-gemma4-dspark-modify-cases.json
	python3 test/convert-gemma4-unified-suppress-generate.py /tmp/convert-gemma4-unified-suppress-cases.json
	python3 test/convert-gemma4-assistant-filter-generate.py /tmp/convert-gemma4-assistant-filter-cases.json
	python3 test/convert-gemma4-assistant-parameters-generate.py /tmp/convert-gemma4-assistant-parameters-cases.json
	python3 test/convert-gemma4-vision-force-generate.py /tmp/convert-gemma4-vision-force-cases.json
	python3 test/convert-gemma4-mmproj-parameters-generate.py /tmp/convert-gemma4-mmproj-parameters-cases.json
	python3 test/convert-gemma4-mmproj-modify-generate.py /tmp/convert-gemma4-mmproj-modify-cases.json
	python3 test/convert-gemma4-mmproj-init-generate.py /tmp/convert-gemma4-mmproj-init-cases.json
	python3 test/convert-gemma4-unified-mmproj-init-generate.py /tmp/convert-gemma4-unified-mmproj-init-cases.json
	python3 test/convert-gemma4-unified-mmproj-parameters-generate.py /tmp/convert-gemma4-unified-mmproj-parameters-cases.json
	python3 test/convert-gemma4-unified-mmproj-modify-generate.py /tmp/convert-gemma4-unified-mmproj-modify-cases.json
	python3 test/convert-embedding-gemma2-generate.py /tmp/convert-embedding-gemma2-cases.json
	CONVERT_GEMMA4_NVFP4_CASES=/tmp/convert-gemma4-nvfp4-cases.json $(NELISP) -L lisp --load test/convert-gemma4-nvfp4-test.el
	CONVERT_GEMMA4_DSPARK_FILTER_CASES=/tmp/convert-gemma4-dspark-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-filter-test.el
	CONVERT_GEMMA4_DSPARK_INIT_CASES=/tmp/convert-gemma4-dspark-init-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-init-test.el
	CONVERT_GEMMA4_DSPARK_PARAMETERS_CASES=/tmp/convert-gemma4-dspark-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-parameters-test.el
	CONVERT_GEMMA4_DSPARK_EXTRA_CASES=/tmp/convert-gemma4-dspark-extra-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-extra-test.el
	CONVERT_GEMMA4_DSPARK_VOCAB_CASES=/tmp/convert-gemma4-dspark-vocab-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-vocab-test.el
	CONVERT_GEMMA4_DSPARK_MODIFY_CASES=/tmp/convert-gemma4-dspark-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma4-dspark-modify-test.el
	CONVERT_GEMMA4_UNIFIED_SUPPRESS_CASES=/tmp/convert-gemma4-unified-suppress-cases.json $(NELISP) -L lisp --load test/convert-gemma4-unified-suppress-test.el
	CONVERT_GEMMA4_ASSISTANT_FILTER_CASES=/tmp/convert-gemma4-assistant-filter-cases.json $(NELISP) -L lisp --load test/convert-gemma4-assistant-filter-test.el
	CONVERT_GEMMA4_ASSISTANT_PARAMETERS_CASES=/tmp/convert-gemma4-assistant-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma4-assistant-parameters-test.el
	CONVERT_GEMMA4_VISION_FORCE_CASES=/tmp/convert-gemma4-vision-force-cases.json $(NELISP) -L lisp --load test/convert-gemma4-vision-force-test.el
	CONVERT_GEMMA4_MMPROJ_PARAMETERS_CASES=/tmp/convert-gemma4-mmproj-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma4-mmproj-parameters-test.el
	CONVERT_GEMMA4_MMPROJ_MODIFY_CASES=/tmp/convert-gemma4-mmproj-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma4-mmproj-modify-test.el
	CONVERT_GEMMA4_MMPROJ_INIT_CASES=/tmp/convert-gemma4-mmproj-init-cases.json $(NELISP) -L lisp --load test/convert-gemma4-mmproj-init-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_INIT_CASES=/tmp/convert-gemma4-unified-mmproj-init-cases.json $(NELISP) -L lisp --load test/convert-gemma4-unified-mmproj-init-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_PARAMETERS_CASES=/tmp/convert-gemma4-unified-mmproj-parameters-cases.json $(NELISP) -L lisp --load test/convert-gemma4-unified-mmproj-parameters-test.el
	CONVERT_GEMMA4_UNIFIED_MMPROJ_MODIFY_CASES=/tmp/convert-gemma4-unified-mmproj-modify-cases.json $(NELISP) -L lisp --load test/convert-gemma4-unified-mmproj-modify-test.el
	CONVERT_EMBEDDING_GEMMA2_CASES=/tmp/convert-embedding-gemma2-cases.json $(NELISP) -L lisp --load test/convert-embedding-gemma2-test.el
	python3 test/convert-phi2-generate.py /tmp/convert-phi2-cases.json
	CONVERT_PHI2_CASES=/tmp/convert-phi2-cases.json $(NELISP) -L lisp --load test/convert-phi2-test.el
	python3 test/convert-mamba-generate.py /tmp/convert-mamba-cases.json
	CONVERT_MAMBA_CASES=/tmp/convert-mamba-cases.json $(NELISP) -L lisp --load test/convert-mamba-test.el
	python3 test/convert-plamo-generate.py /tmp/convert-plamo-cases.json
	CONVERT_PLAMO_CASES=/tmp/convert-plamo-cases.json $(NELISP) -L lisp --load test/convert-plamo-test.el
	python3 test/convert-minicpm3-generate.py /tmp/convert-minicpm3-cases.json
	CONVERT_MINICPM3_CASES=/tmp/convert-minicpm3-cases.json $(NELISP) -L lisp --load test/convert-minicpm3-test.el
	python3 test/convert-mamba2-generate.py /tmp/convert-mamba2-cases.json
	CONVERT_MAMBA2_CASES=/tmp/convert-mamba2-cases.json $(NELISP) -L lisp --load test/convert-mamba2-test.el
	python3 test/convert-nvfp4-detection-generate.py /tmp/convert-nvfp4-detection-cases.json
	CONVERT_NVFP4_DETECTION_CASES=/tmp/convert-nvfp4-detection-cases.json $(NELISP) -L lisp --load test/convert-nvfp4-detection-test.el
	python3 test/convert-prepare-quantization-generate.py /tmp/convert-prepare-quantization-cases.json
	CONVERT_PREPARE_QUANTIZATION_CASES=/tmp/convert-prepare-quantization-cases.json $(NELISP) -L lisp --load test/convert-prepare-quantization-test.el
	python3 test/convert-scale-trivial-generate.py /tmp/convert-scale-trivial-cases.json
	CONVERT_SCALE_TRIVIAL_CASES=/tmp/convert-scale-trivial-cases.json $(NELISP) -L lisp --load test/convert-scale-trivial-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-kv-scale-generate.py /tmp/convert-kv-scale-cases.json
	CONVERT_KV_SCALE_CASES=/tmp/convert-kv-scale-cases.json $(NELISP) -L lisp --load test/convert-kv-scale-test.el
	python3 test/convert-scale-write-generate.py /tmp/convert-scale-write-cases.json
	CONVERT_SCALE_WRITE_CASES=/tmp/convert-scale-write-cases.json $(NELISP) -L lisp --load test/convert-scale-write-test.el
	python3 test/convert-scales-write-generate.py /tmp/convert-scales-write-cases.json
	CONVERT_SCALES_WRITE_CASES=/tmp/convert-scales-write-cases.json $(NELISP) -L lisp --load test/convert-scales-write-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-ple-filter-generate.py /tmp/convert-ple-filter-cases.json
	CONVERT_PLE_FILTER_CASES=/tmp/convert-ple-filter-cases.json $(NELISP) -L lisp --load test/convert-ple-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-map-names-generate.py /tmp/convert-fp8-map-names-cases.json
	CONVERT_FP8_MAP_NAMES_CASES=/tmp/convert-fp8-map-names-cases.json $(NELISP) -L lisp --load test/convert-fp8-map-names-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-scale-transform-generate.py /tmp/convert-fp8-scale-transform-cases.json
	CONVERT_FP8_SCALE_TRANSFORM_CASES=/tmp/convert-fp8-scale-transform-cases.json $(NELISP) -L lisp --load test/convert-fp8-scale-transform-test.el
	python3 test/convert-prec-a4-generate.py /tmp/convert-prec-a4-cases.json
	CONVERT_PREC_A4_CASES=/tmp/convert-prec-a4-cases.json $(NELISP) -L lisp --load test/convert-prec-a4-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-f32-required-generate.py /tmp/convert-f32-required-cases.json
	CONVERT_F32_REQUIRED_CASES=/tmp/convert-f32-required-cases.json $(NELISP) -L lisp --load test/convert-f32-required-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-force-quant-generate.py /tmp/convert-force-quant-cases.json
	CONVERT_FORCE_QUANT_CASES=/tmp/convert-force-quant-cases.json $(NELISP) -L lisp --load test/convert-force-quant-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-name-format-generate.py /tmp/convert-tensor-name-format-cases.json
	CONVERT_TENSOR_NAME_FORMAT_CASES=/tmp/convert-tensor-name-format-cases.json $(NELISP) -L lisp --load test/convert-tensor-name-format-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-map-tensor-name-generate.py /tmp/convert-map-tensor-name-cases.json
	CONVERT_MAP_TENSOR_NAME_CASES=/tmp/convert-map-tensor-name-cases.json $(NELISP) -L lisp --load test/convert-map-tensor-name-test.el
	python3 test/convert-fp8-layout-generate.py /tmp/convert-fp8-layout-cases.json
	CONVERT_FP8_LAYOUT_CASES=/tmp/convert-fp8-layout-cases.json $(NELISP) -L lisp --load test/convert-fp8-layout-test.el
	python3 test/convert-fp8-scale-weight-generate.py /tmp/convert-fp8-scale-weight-cases.json
	CONVERT_FP8_SCALE_WEIGHT_CASES=/tmp/convert-fp8-scale-weight-cases.json $(NELISP) -L lisp --load test/convert-fp8-scale-weight-test.el
	python3 test/convert-fp8-channel-scale-generate.py /tmp/convert-fp8-channel-scale-cases.json
	CONVERT_FP8_CHANNEL_SCALE_CASES=/tmp/convert-fp8-channel-scale-cases.json $(NELISP) -L lisp --load test/convert-fp8-channel-scale-test.el
	python3 test/convert-fp8-layout-action-generate.py /tmp/convert-fp8-layout-action-cases.json
	CONVERT_FP8_LAYOUT_ACTION_CASES=/tmp/convert-fp8-layout-action-cases.json $(NELISP) -L lisp --load test/convert-fp8-layout-action-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-fp8-preserve-generate.py /tmp/convert-fp8-preserve-cases.json
	CONVERT_FP8_PRESERVE_CASES=/tmp/convert-fp8-preserve-cases.json $(NELISP) -L lisp --load test/convert-fp8-preserve-test.el
	python3 test/convert-bailingmoe3vl-index-generate.py /tmp/convert-bailingmoe3vl-index-cases.json
	CONVERT_BAILINGMOE3VL_INDEX_CASES=/tmp/convert-bailingmoe3vl-index-cases.json $(NELISP) -L lisp --load test/convert-bailingmoe3vl-index-test.el
	python3 test/convert-pooling-generate.py /tmp/convert-pooling-cases.json
	CONVERT_POOLING_CASES=/tmp/convert-pooling-cases.json $(NELISP) -L lisp --load test/convert-pooling-test.el
	python3 test/convert-bert-init-generate.py /tmp/convert-bert-init-cases.json
	CONVERT_BERT_INIT_CASES=/tmp/convert-bert-init-cases.json $(NELISP) -L lisp --load test/convert-bert-init-test.el
	python3 test/convert-bert-gguf-generate.py /tmp/convert-bert-gguf-cases.json
	CONVERT_BERT_GGUF_CASES=/tmp/convert-bert-gguf-cases.json $(NELISP) -L lisp --load test/convert-bert-gguf-test.el
	python3 test/convert-bert-filter-generate.py /tmp/convert-bert-filter-cases.json
	CONVERT_BERT_FILTER_CASES=/tmp/convert-bert-filter-cases.json $(NELISP) -L lisp --load test/convert-bert-filter-test.el
	python3 test/convert-bert-extra-dense-generate.py /tmp/convert-bert-extra-dense-cases.json
	CONVERT_BERT_EXTRA_DENSE_CASES=/tmp/convert-bert-extra-dense-cases.json $(NELISP) -L lisp --load test/convert-bert-extra-dense-test.el
	python3 test/convert-bert-modify-generate.py /tmp/convert-bert-modify-cases.json
	CONVERT_BERT_MODIFY_CASES=/tmp/convert-bert-modify-cases.json $(NELISP) -L lisp --load test/convert-bert-modify-test.el
	python3 test/convert-bert-vocab-generate.py /tmp/convert-bert-vocab-cases.json
	CONVERT_BERT_VOCAB_CASES=/tmp/convert-bert-vocab-cases.json $(NELISP) -L lisp --load test/convert-bert-vocab-test.el
	python3 test/convert-bert-xlmr-generate.py /tmp/convert-bert-xlmr-cases.json
	CONVERT_BERT_XLMR_CASES=/tmp/convert-bert-xlmr-cases.json $(NELISP) -L lisp --load test/convert-bert-xlmr-test.el
	python3 test/convert-bert-seq-filter-generate.py /tmp/convert-bert-seq-filter-cases.json
	CONVERT_BERT_SEQ_FILTER_CASES=/tmp/convert-bert-seq-filter-cases.json $(NELISP) -L lisp --load test/convert-bert-seq-filter-test.el
	python3 test/convert-bert-seq-gguf-generate.py /tmp/convert-bert-seq-gguf-cases.json
	CONVERT_BERT_SEQ_GGUF_CASES=/tmp/convert-bert-seq-gguf-cases.json $(NELISP) -L lisp --load test/convert-bert-seq-gguf-test.el
	python3 test/convert-distilbert-filter-generate.py /tmp/convert-distilbert-filter-cases.json
	CONVERT_DISTILBERT_FILTER_CASES=/tmp/convert-distilbert-filter-cases.json $(NELISP) -L lisp --load test/convert-distilbert-filter-test.el
	python3 test/convert-distilbert-gguf-generate.py /tmp/convert-distilbert-gguf-cases.json
	CONVERT_DISTILBERT_GGUF_CASES=/tmp/convert-distilbert-gguf-cases.json $(NELISP) -L lisp --load test/convert-distilbert-gguf-test.el
	python3 test/convert-roberta-vocab-generate.py /tmp/convert-roberta-vocab-cases.json
	CONVERT_ROBERTA_VOCAB_CASES=/tmp/convert-roberta-vocab-cases.json $(NELISP) -L lisp --load test/convert-roberta-vocab-test.el
	python3 test/convert-roberta-modify-generate.py /tmp/convert-roberta-modify-cases.json
	CONVERT_ROBERTA_MODIFY_CASES=/tmp/convert-roberta-modify-cases.json $(NELISP) -L lisp --load test/convert-roberta-modify-test.el
	python3 test/convert-roberta-filter-generate.py /tmp/convert-roberta-filter-cases.json
	CONVERT_ROBERTA_FILTER_CASES=/tmp/convert-roberta-filter-cases.json $(NELISP) -L lisp --load test/convert-roberta-filter-test.el
	python3 test/convert-roberta-init-generate.py /tmp/convert-roberta-init-cases.json
	CONVERT_ROBERTA_INIT_CASES=/tmp/convert-roberta-init-cases.json $(NELISP) -L lisp --load test/convert-roberta-init-test.el
	python3 test/convert-nomicbert-filter-generate.py /tmp/convert-nomicbert-filter-cases.json
	CONVERT_NOMICBERT_FILTER_CASES=/tmp/convert-nomicbert-filter-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-filter-test.el
	python3 test/convert-nomicbert-gguf-generate.py /tmp/convert-nomicbert-gguf-cases.json
	CONVERT_NOMICBERT_GGUF_CASES=/tmp/convert-nomicbert-gguf-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-gguf-test.el
	python3 test/convert-nomicbert-tokenizer-generate.py /tmp/convert-nomicbert-tokenizer-cases.json
	CONVERT_NOMICBERT_TOKENIZER_CASES=/tmp/convert-nomicbert-tokenizer-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-tokenizer-test.el
	python3 test/convert-nomicbert-vocab-generate.py /tmp/convert-nomicbert-vocab-cases.json
	CONVERT_NOMICBERT_VOCAB_CASES=/tmp/convert-nomicbert-vocab-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-vocab-test.el
	python3 test/convert-nomicbert-modify-generate.py /tmp/convert-nomicbert-modify-cases.json
	CONVERT_NOMICBERT_MODIFY_CASES=/tmp/convert-nomicbert-modify-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-modify-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-nomicbert-init-generate.py /tmp/convert-nomicbert-init-cases.json
	CONVERT_NOMICBERT_INIT_CASES=/tmp/convert-nomicbert-init-cases.json $(NELISP) -L lisp --load test/convert-nomicbert-init-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-neobert-gguf-generate.py /tmp/convert-neobert-gguf-cases.json
	CONVERT_NEOBERT_GGUF_CASES=/tmp/convert-neobert-gguf-cases.json $(NELISP) -L lisp --load test/convert-neobert-gguf-test.el
	python3 test/convert-neobert-filter-generate.py /tmp/convert-neobert-filter-cases.json
	CONVERT_NEOBERT_FILTER_CASES=/tmp/convert-neobert-filter-cases.json $(NELISP) -L lisp --load test/convert-neobert-filter-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-eurobert-generate.py /tmp/convert-eurobert-cases.json
	CONVERT_EUROBERT_CASES=/tmp/convert-eurobert-cases.json $(NELISP) -L lisp --load test/convert-eurobert-test.el
	python3 test/convert-xlmr-filter-generate.py /tmp/convert-xlmr-filter-cases.json
	CONVERT_XLMR_FILTER_CASES=/tmp/convert-xlmr-filter-cases.json $(NELISP) -L lisp --load test/convert-xlmr-filter-test.el
	python3 test/convert-xlmr-init-generate.py /tmp/convert-xlmr-init-cases.json
	CONVERT_XLMR_INIT_CASES=/tmp/convert-xlmr-init-cases.json $(NELISP) -L lisp --load test/convert-xlmr-init-test.el
	python3 test/convert-xlmr-vocab-generate.py /tmp/convert-xlmr-vocab-cases.json
	CONVERT_XLMR_VOCAB_CASES=/tmp/convert-xlmr-vocab-cases.json $(NELISP) -L lisp --load test/convert-xlmr-vocab-test.el
	python3 test/convert-xlmr-set-type-generate.py /tmp/convert-xlmr-set-type-cases.json
	CONVERT_XLMR_SET_TYPE_CASES=/tmp/convert-xlmr-set-type-cases.json $(NELISP) -L lisp --load test/convert-xlmr-set-type-test.el
	python3 test/convert-xlmr-write-generate.py /tmp/convert-xlmr-write-cases.json
	CONVERT_XLMR_WRITE_CASES=/tmp/convert-xlmr-write-cases.json $(NELISP) -L lisp --load test/convert-xlmr-write-test.el
	python3 test/convert-xlmr-lora-parameters-generate.py /tmp/convert-xlmr-lora-parameters-cases.json
	CONVERT_XLMR_LORA_PARAMETERS_CASES=/tmp/convert-xlmr-lora-parameters-cases.json $(NELISP) -L lisp --load test/convert-xlmr-lora-parameters-test.el
	python3 test/convert-xlmr-extra-writers-generate.py /tmp/convert-xlmr-extra-writers-cases.json
	CONVERT_XLMR_EXTRA_WRITERS_CASES=/tmp/convert-xlmr-extra-writers-cases.json $(NELISP) -L lisp --load test/convert-xlmr-extra-writers-test.el
	python3 test/convert-xlmr-modify-generate.py /tmp/convert-xlmr-modify-cases.json
	CONVERT_XLMR_MODIFY_CASES=/tmp/convert-xlmr-modify-cases.json $(NELISP) -L lisp --load test/convert-xlmr-modify-test.el
	python3 test/convert-jina-bert-v2-vocab-generate.py /tmp/convert-jina-bert-v2-vocab-cases.json
	CONVERT_JINA_BERT_V2_VOCAB_CASES=/tmp/convert-jina-bert-v2-vocab-cases.json $(NELISP) -L lisp --load test/convert-jina-bert-v2-vocab-test.el
	python3 test/convert-modernbert-basic-generate.py /tmp/convert-modernbert-basic-cases.json
	CONVERT_MODERNBERT_BASIC_CASES=/tmp/convert-modernbert-basic-cases.json $(NELISP) -L lisp --load test/convert-modernbert-basic-test.el
	python3 test/convert-modernbert-vocab-base-generate.py /tmp/convert-modernbert-vocab-base-cases.json
	CONVERT_MODERNBERT_VOCAB_BASE_CASES=/tmp/convert-modernbert-vocab-base-cases.json $(NELISP) -L lisp --load test/convert-modernbert-vocab-base-test.el
	python3 test/convert-modernbert-gguf-generate.py /tmp/convert-modernbert-gguf-cases.json
	CONVERT_MODERNBERT_GGUF_CASES=/tmp/convert-modernbert-gguf-cases.json $(NELISP) -L lisp --load test/convert-modernbert-gguf-test.el
	python3 test/convert-modernbert-modify-generate.py /tmp/convert-modernbert-modify-cases.json
	CONVERT_MODERNBERT_MODIFY_CASES=/tmp/convert-modernbert-modify-cases.json $(NELISP) -L lisp --load test/convert-modernbert-modify-test.el
	python3 test/convert-modernbert-decision-gguf-generate.py /tmp/convert-modernbert-decision-gguf-cases.json
	CONVERT_MODERNBERT_DECISION_GGUF_CASES=/tmp/convert-modernbert-decision-gguf-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-gguf-test.el
	python3 test/convert-modernbert-decision-filter-generate.py /tmp/convert-modernbert-decision-filter-cases.json
	CONVERT_MODERNBERT_DECISION_FILTER_CASES=/tmp/convert-modernbert-decision-filter-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-filter-test.el
	python3 test/convert-modernbert-decision-modify-generate.py /tmp/convert-modernbert-decision-modify-cases.json
	CONVERT_MODERNBERT_DECISION_MODIFY_CASES=/tmp/convert-modernbert-decision-modify-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-modify-test.el
	python3 test/convert-modernbert-decision-hparams-generate.py /tmp/convert-modernbert-decision-hparams-cases.json
	CONVERT_MODERNBERT_DECISION_HPARAMS_CASES=/tmp/convert-modernbert-decision-hparams-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-hparams-test.el
	python3 test/convert-modernbert-decision-checkpoint-generate.py /tmp/convert-modernbert-decision-checkpoint-cases.json
	CONVERT_MODERNBERT_DECISION_CHECKPOINT_CASES=/tmp/convert-modernbert-decision-checkpoint-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-checkpoint-test.el
	python3 test/convert-modernbert-decision-template-generate.py /tmp/convert-modernbert-decision-template-cases.json
	CONVERT_MODERNBERT_DECISION_TEMPLATE_CASES=/tmp/convert-modernbert-decision-template-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-template-test.el
	python3 test/convert-modernbert-decision-vocab-generate.py /tmp/convert-modernbert-decision-vocab-cases.json
	CONVERT_MODERNBERT_DECISION_VOCAB_CASES=/tmp/convert-modernbert-decision-vocab-cases.json $(NELISP) -L lisp --load test/convert-modernbert-decision-vocab-test.el
	CONVERT_SPM_WRITER_CASE=/tmp/convert-spm-model-cases.writer.json $(NELISP) -L lisp --load test/convert-spm-writer-test.el
	python3 test/convert-afmoe-generate.py /tmp/convert-afmoe-cases.json
	CONVERT_AFMOE_CASES=/tmp/convert-afmoe-cases.json $(NELISP) -L lisp --load test/convert-afmoe-test.el
	python3 test/convert-afmoe-filter-generate.py /tmp/convert-afmoe-filter-cases.json
	CONVERT_AFMOE_FILTER_CASES=/tmp/convert-afmoe-filter-cases.json $(NELISP) -L lisp --load test/convert-afmoe-filter-test.el
	python3 test/convert-afmoe-modify-generate.py /tmp/convert-afmoe-modify-cases.json
	CONVERT_AFMOE_MODIFY_CASES=/tmp/convert-afmoe-modify-cases.json $(NELISP) -L lisp --load test/convert-afmoe-modify-test.el
	python3 test/convert-aion-generate.py /tmp/convert-aion-cases.json
	CONVERT_AION_CASES=/tmp/convert-aion-cases.json $(NELISP) -L lisp --load test/convert-aion-test.el
	python3 test/convert-apertus-generate.py /tmp/convert-apertus-cases.json
	CONVERT_APERTUS_CASES=/tmp/convert-apertus-cases.json $(NELISP) -L lisp --load test/convert-apertus-test.el
	python3 test/convert-apertus1p5-generate.py /tmp/convert-apertus1p5-cases.json
	CONVERT_APERTUS1P5_CASES=/tmp/convert-apertus1p5-cases.json $(NELISP) -L lisp --load test/convert-apertus1p5-test.el
	python3 test/convert-apertus1p5-vocab-generate.py /tmp/convert-apertus1p5-vocab-cases.json
	CONVERT_APERTUS1P5_VOCAB_CASES=/tmp/convert-apertus1p5-vocab-cases.json $(NELISP) -L lisp --load test/convert-apertus1p5-vocab-test.el
	python3 test/convert-arctic-generate.py /tmp/convert-arctic-cases.json
	CONVERT_ARCTIC_CASES=/tmp/convert-arctic-cases.json $(NELISP) -L lisp --load test/convert-arctic-test.el
	python3 test/convert-arctic-vocab-generate.py /tmp/convert-arctic-vocab-cases.json
	CONVERT_ARCTIC_VOCAB_CASES=/tmp/convert-arctic-vocab-cases.json $(NELISP) -L lisp --load test/convert-arctic-vocab-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-data-generate.py --check
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-tensor-map-generate.py /tmp/convert-tensor-map-cases.json
	CONVERT_TENSOR_MAP_CASES=/tmp/convert-tensor-map-cases.json $(NELISP) -L lisp --load test/convert-tensor-map-test.el
	python3 test/convert-architecture-generate.py /tmp/convert-architecture-cases/architecture-cases.json
	CONVERT_ARCH_CASE_DIR=/tmp/convert-architecture-cases $(NELISP) -L lisp --load test/convert-architecture-test.el
	python3 test/convert-hparam-generate.py /tmp/convert-hparam-cases/hparam-cases.json
	CONVERT_HPARAM_CASE_DIR=/tmp/convert-hparam-cases $(NELISP) -L lisp --load test/convert-hparam-test.el
	python3 test/convert-hparams-generate.py /tmp/convert-hparams-cases
	CONVERT_HPARAMS_CASE_DIR=/tmp/convert-hparams-cases $(NELISP) -L lisp --load test/convert-hparams-test.el
	python3 test/convert-parts-generate.py /tmp/convert-parts-cases
	CONVERT_PARTS_CASE_DIR=/tmp/convert-parts-cases $(NELISP) -L lisp --load test/convert-parts-test.el
	PYTHONPATH=/tmp/llama-ref/src/gguf-py python3 test/convert-index-generate.py /tmp/convert-index-cases
	CONVERT_INDEX_CASE_DIR=/tmp/convert-index-cases $(NELISP) -L lisp --load test/convert-index-test.el
	python3 test/convert-hand-cases-generate.py /tmp/convert-index-cases/index-cases.json docs/convert-reference-hand-cases.md
	python3 test/convert-models-generate.py --check

test-gguf-lora-f32: test/gguf-lora-f32-generate.py test/gguf-lora-f32-test.el lisp/nl-llm-gguf.elc lisp/nl-llm-gguf-write.elc
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-lora-f32-generate.py /tmp/gguf-lora-cases
	GGUF_LORA_CASE_DIR=/tmp/gguf-lora-cases $(EMACS) -Q --batch -L lisp -L tools -l test/gguf-lora-f32-test.el

test-gguf-lora-f32-nelisp: test/gguf-lora-f32-generate.py test/gguf-lora-f32-test.el
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-lora-f32-generate.py /tmp/gguf-lora-cases
	GGUF_LORA_CASE_DIR=/tmp/gguf-lora-cases $(NELISP) -L lisp -L tools --load test/gguf-lora-f32-test.el

test-gguf-lora-f8: test/gguf-lora-f8-generate.py test/gguf-lora-f8-test.el tools/gguf.elc
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-lora-f8-generate.py /tmp/gguf-lora-f8-cases
	GGUF_LORA_F8_CASE_DIR=/tmp/gguf-lora-f8-cases $(EMACS) -Q --batch -L lisp -L tools -l test/gguf-lora-f8-test.el

test-gguf-lora-f8-nelisp: test/gguf-lora-f8-generate.py test/gguf-lora-f8-test.el
	PYTHONPATH=/tmp/llm/python-deps:/tmp/llama-ref/src/gguf-py python3 test/gguf-lora-f8-generate.py /tmp/gguf-lora-f8-cases
	GGUF_LORA_F8_CASE_DIR=/tmp/gguf-lora-f8-cases $(NELISP) -L lisp -L tools --load test/gguf-lora-f8-test.el

test-gguf-invalid-tensor: lisp/nl-llm-gguf.elc
	python3 test/gguf-invalid-tensor-test.py

.PHONY: test-convert test-convert-nelisp test-gguf-dump test-gguf-safetensors test-gguf-new-metadata test-gguf-set-metadata test-gguf-hash test-gguf-report test-gguf-new-writer test-gguf test-gguf-nelisp test-gguf-edge test-gguf-random test-gguf-write test-gguf-split test-gguf-override test-gguf-hf-metadata test-gguf-hf-metadata-nelisp test-gguf-lora-f32 test-gguf-lora-f32-nelisp test-gguf-lora-f8 test-gguf-lora-f8-nelisp

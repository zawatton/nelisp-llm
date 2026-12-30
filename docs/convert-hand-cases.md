# Hand-case parity sample

These hand inputs are taken from the Gemma3n and Gemma4 method fixtures. Expected results were executed from the b13726 source by the paired generators; the corresponding Elisp parity tests compare each case on Emacs and NeLisp.

| # | Method case | Input summary | b13726 reference result | Port comparison |
|--:|---|---|---|---|
| 1 | Gemma3n filter: hand-1 | `"layer_scale"` | `"layer_scale.weight"` | match |
| 2 | Gemma3n filter: hand-2 | `"layer_scale.weight"` | `"layer_scale.weight"` | match |
| 3 | Gemma3n filter: hand-3 | `"layer.weight"` | `"layer.weight"` | match |
| 4 | Gemma3n filter: hand-4 | `"model.layer_scale"` | `"model.layer_scale.weight"` | match |
| 5 | Gemma3n filter: hand-5 | `"model.vision_model.patch_scale"` | `null` | match |
| 6 | Gemma3n filter: hand-6 | `"language_model.layer_scale"` | `"layer_scale.weight"` | match |
| 7 | Gemma3n filter: hand-7 | `"vision_model.head_scale"` | `null` | match |
| 8 | Gemma3n filter: hand-8 | `"mlp_layer_scale"` | `null` | match |
| 9 | Gemma3n filter: hand-9 | `"foo_scale_extra"` | `"foo_scale_extra"` | match |
| 10 | Gemma3n filter: hand-10 | `"e_score_correction_bias_scale"` | `"e_score_correction_bias_scale.weight"` | match |
| 11 | Gemma3n filter: hand-11 | `"audio_scale"` | `null` | match |
| 12 | Gemma3n filter: hand-12 | `"model.language_model.x_scale"` | `"model.x_scale.weight"` | match |
| 13 | Gemma3n norm shift: hand-1 | `""` | `0.0` | match |
| 14 | Gemma3n norm shift: hand-2 | `"norm.weight"` | `0.0` | match |
| 15 | Gemma3n norm shift: hand-3 | `"soft_emb_norm.weight"` | `0.0` | match |
| 16 | Gemma3n norm shift: hand-4 | `"model.layers.0.norm.weight"` | `0.0` | match |
| 17 | Gemma3n norm shift: hand-5 | `"model.embed_tokens.weight"` | `0.0` | match |
| 18 | Gemma3n norm shift: hand-6 | `null` | `0.0` | match |
| 19 | Gemma3n norm shift: hand-7 | `0` | `0.0` | match |
| 20 | Gemma3n norm shift: hand-8 | `"arbitrary"` | `0.0` | match |
| 21 | Gemma3n vocab: hand-1 | `{"block_count":null,"hparams":{"vocab_size":262400},"rope":null}` | `null` | match |
| 22 | Gemma3n vocab: hand-2 | `{"block_count":null,"hparams":{"vocab_size":262400},"rope":null}` | `null` | match |
| 23 | Gemma3n vocab: hand-3 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":null},"...` | `null` | match |
| 24 | Gemma3n vocab: hand-4 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":null},"...` | `null` | match |
| 25 | Gemma3n vocab: hand-5 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":0},"rop...` | `null` | match |
| 26 | Gemma3n vocab: hand-6 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":0},"rop...` | `null` | match |
| 27 | Gemma3n vocab: hand-7 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":1},"rop...` | `null` | match |
| 28 | Gemma3n vocab: hand-8 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":1},"rop...` | `null` | match |
| 29 | Gemma3n vocab: hand-9 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":262144}...` | `null` | match |
| 30 | Gemma3n vocab: hand-10 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":262144}...` | `null` | match |
| 31 | Gemma3n vocab: hand-11 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":-1},"ro...` | `null` | match |
| 32 | Gemma3n vocab: hand-12 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":-1},"ro...` | `null` | match |
| 33 | Gemma3n vocab: hand-13 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":false},...` | `null` | match |
| 34 | Gemma3n vocab: hand-14 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":false},...` | `null` | match |
| 35 | Gemma3n vocab: hand-15 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":true},"...` | `null` | match |
| 36 | Gemma3n vocab: hand-16 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":true},"...` | `null` | match |
| 37 | Gemma3n vocab: hand-17 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":"layer-...` | `null` | match |
| 38 | Gemma3n vocab: hand-18 | `{"block_count":null,"hparams":{"vocab_size":262400,"vocab_size_per_layer_input":"layer-...` | `null` | match |
| 39 | Gemma3n initialization: supported | `{"block_count":null,"hparams":{"altup_num_inputs":4},"rope":null}` | `{"altup_proj_numel":[0,0,0],"altup_unembd_numel":[0,0,0]}` | match |
| 40 | Gemma3n initialization: missing | `{"block_count":null,"hparams":{},"rope":null}` | `error: "KeyError: 'altup_num_inputs'"` | match |
| 41 | Gemma3n initialization: unsupported-3 | `{"block_count":null,"hparams":{"altup_num_inputs":3},"rope":null}` | `error: "AssertionError: Current conversion only supports 4 altup inputs"` | match |
| 42 | Gemma3n initialization: bool-false | `{"block_count":null,"hparams":{"altup_num_inputs":false},"rope":null}` | `error: "AssertionError: Current conversion only supports 4 altup inputs"` | match |
| 43 | Gemma3n initialization: float-four | `{"block_count":null,"hparams":{"altup_num_inputs":4.0},"rope":null}` | `{"altup_proj_numel":[0,0,0],"altup_unembd_numel":[0,0,0]}` | match |
| 44 | Gemma3n stack: empty-list | `[]` | `error: "RuntimeError: stack expects a non-empty TensorList"` | match |
| 45 | Gemma3n stack: zero-first | `[[0,2],[3]]` | `None` | match |
| 46 | Gemma3n stack: zero-later | `[[2],[2,0]]` | `None` | match |
| 47 | Gemma3n stack: scalar | `[[]]` | `{"data":[7],"shape":[1]}` | match |
| 48 | Gemma3n stack: shape-mismatch | `[[2],[3]]` | `error: "RuntimeError: stack expects each tensor to be equal size, but got [2] at entry 0 and [...` | match |
| 49 | Gemma3n tensor modification: pad-short-token-embeddings | `[{"name":"model.embed_tokens.weight","shape":[2,2]}]` | `[[["model.embed_tokens.weight",[4,2],[[1,2],[3,4],[0,0],[0,0]]]]]` | match |
| 50 | Gemma3n tensor modification: pad-per-layer | `[{"name":"model.embed_tokens_per_layer.weight","shape":[1,3]}]` | `[[["model.embed_tokens_per_layer.weight",[5,3],[[6,7,8],[0,0,0],[0,0,0],[0,0,0],[0,0,0]...` | match |
| 51 | Gemma3n tensor modification: no-pad-larger | `[{"name":"model.embed_tokens.weight","shape":[3,1]}]` | `[[["model.embed_tokens.weight",[3,1],[[1],[2],[3]]]]]` | match |
| 52 | Gemma3n tensor modification: altup_projections-[0, 1, 2] | `[{"name":"model.altup_projections.0.weight","shape":[2,2]},{"name":"model.altup_project...` | `[[],[],[["model.altup_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],[[2,1],[...` | match |
| 53 | Gemma3n tensor modification: altup_projections-[2, 0, 1] | `[{"name":"model.altup_projections.2.weight","shape":[2,2]},{"name":"model.altup_project...` | `[[],[],[["model.altup_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],[[2,1],[...` | match |
| 54 | Gemma3n tensor modification: altup_projections-[1, 2, 0] | `[{"name":"model.altup_projections.1.weight","shape":[2,2]},{"name":"model.altup_project...` | `[[],[],[["model.altup_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],[[2,1],[...` | match |
| 55 | Gemma3n tensor modification: altup_unembed_projections-[0, 1, 2] | `[{"name":"model.altup_unembed_projections.0.weight","shape":[2,2]},{"name":"model.altup...` | `[[],[],[["model.altup_unembed_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],...` | match |
| 56 | Gemma3n tensor modification: altup_unembed_projections-[2, 0, 1] | `[{"name":"model.altup_unembed_projections.2.weight","shape":[2,2]},{"name":"model.altup...` | `[[],[],[["model.altup_unembed_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],...` | match |
| 57 | Gemma3n tensor modification: altup_unembed_projections-[1, 2, 0] | `[{"name":"model.altup_unembed_projections.1.weight","shape":[2,2]},{"name":"model.altup...` | `[[],[],[["model.altup_unembed_projections.weight",[3,2,2],[[[0,1],[2,0]],[[1,1],[2,1]],...` | match |
| 58 | Gemma3n tensor modification: zero-altup-delays-output | `[{"name":"model.altup_projections.0.weight","shape":[2,2]},{"name":"model.altup_project...` | `[[],[],[]]` | match |
| 59 | Gemma3n tensor modification: altup-unequal-shapes | `[{"name":"model.altup_projections.0.weight","shape":[2,2]},{"name":"model.altup_project...` | `error: "RuntimeError: stack expects each tensor to be equal size, but got [2, 2] at entry 0 an...` | match |
| 60 | Gemma3n tensor modification: unknown-altup-index | `[{"name":"model.altup_projections.3.weight","shape":[1,1]}]` | `error: "ValueError: Unknown name: model.altup_projections.3.weight"` | match |
| 61 | Gemma4 norm shift: hand-1 | `""` | `0.0` | match |
| 62 | Gemma4 norm shift: hand-2 | `"norm.weight"` | `0.0` | match |
| 63 | Gemma4 norm shift: hand-3 | `"soft_emb_norm.weight"` | `0.0` | match |
| 64 | Gemma4 norm shift: hand-4 | `null` | `0.0` | match |
| 65 | Gemma4 norm shift: hand-5 | `0` | `0.0` | match |
| 66 | Gemma4 norm shift: hand-6 | `"model.layers.3.norm.weight"` | `0.0` | match |
| 67 | Gemma4 vocab: visible-token-types | `{"rows":7,"tokens":["<\|channel>","<channel\|>","<\|tool_call>","<tool_call\|>","<\|tool_res...` | `["add_tokenizer_model","add_token_list","add_token_scores","add_token_types","add_add_s...` | match |
| 68 | Gemma4 vocab: ordinary-token-types | `{"rows":2,"tokens":["plain","<\|channel>"]}` | `["add_tokenizer_model","add_token_list","add_token_scores","add_token_types","add_add_s...` | match |
| 69 | Gemma4 vocab: vocab-size-mismatch | `{"rows":1,"tokens":["plain"]}` | `error: "AssertionError: "` | match |
| 70 | Gemma4 parameters: explicit-global-dim | `{"block_count":2,"hparams":{"global_head_dim":128,"head_dim":128,"hidden_size":256,"int...` | `["add_block_count","add_context_length","add_embedding_length","add_feed_forward_length...` | match |
| 71 | Gemma4 parameters: per-layer-global-dim | `{"block_count":9,"hparams":{"head_dim":128,"hidden_size":256,"intermediate_size":512,"l...` | `error: "AssertionError: "` | match |
| 72 | Gemma4 parameters: no-global-dim | `{"block_count":6,"hparams":{"head_dim":32,"hidden_size":256,"intermediate_size":1024,"l...` | `error: "AssertionError: "` | match |
| 73 | Gemma4 parameters: double-wide-mlp | `{"block_count":3,"hparams":{"global_head_dim":128,"head_dim":64,"hidden_size":128,"inte...` | `["add_block_count","add_context_length","add_embedding_length","add_feed_forward_length...` | match |
| 74 | Gemma4 parameters: expert-size-alias | `{"block_count":7,"hparams":{"global_head_dim":128,"head_dim":32,"hidden_size":512,"inte...` | `["add_block_count","add_context_length","add_embedding_length","add_feed_forward_length...` | match |
| 75 | Gemma4 extra tensor: explicit-dim | `{"block_count":null,"hparams":{"global_head_dim":128,"rope_parameters":{"full_attention...` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1e+30,1...` | match |
| 76 | Gemma4 extra tensor: per-layer-dim | `{"block_count":null,"hparams":{"layer_types":["sliding_attention","full_attention"],"pe...` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1e+30,1...` | match |
| 77 | Gemma4 extra tensor: no-full-dim | `{"block_count":null,"hparams":{"rope_parameters":{"full_attention":{"partial_rotary_fac...` | `error: "AssertionError: "` | match |
| 78 | Gemma4 extra tensor: wrong-rope-type | `{"block_count":null,"hparams":{"global_head_dim":128,"rope_parameters":{"full_attention...` | `error: "AssertionError: "` | match |
| 79 | Gemma4 filter: hand-1 | `"a.per_dim_scale"` | `"a.per_dim_scale.weight"` | match |
| 80 | Gemma4 filter: hand-2 | `"a.layer_scalar"` | `"a.layer_scalar.weight"` | match |
| 81 | Gemma4 filter: hand-3 | `"a.per_dim_scale.weight"` | `"a.per_dim_scale.weight"` | match |
| 82 | Gemma4 filter: hand-4 | `"a.experts.0.gate_proj"` | `"a.experts.0.gate_proj.weight"` | match |
| 83 | Gemma4 filter: hand-5 | `"a.experts.0.gate_proj.weight"` | `"a.experts.0.gate_proj.weight"` | match |
| 84 | Gemma4 filter: hand-6 | `"a.experts.0.gate_proj.weight_scale"` | `"a.experts.0.gate_proj.weight_scale"` | match |
| 85 | Gemma4 filter: hand-7 | `"a.experts.0.gate_proj.weight_scale_2"` | `"a.experts.0.gate_proj.weight_scale_2"` | match |
| 86 | Gemma4 filter: hand-8 | `"a.experts.0.gate_proj.input_scale"` | `"a.experts.0.gate_proj.input_scale"` | match |
| 87 | Gemma4 filter: hand-9 | `"language_model.x.experts.0.proj"` | `"x.experts.0.proj.weight"` | match |
| 88 | Gemma4 filter: hand-10 | `"language_model.x.per_dim_scale"` | `"x.per_dim_scale.weight"` | match |
| 89 | Gemma4 filter: hand-11 | `"x.e_score_correction_bias"` | `"x.e_score_correction.bias"` | match |
| 90 | Gemma4 tensor modification: router-scale | `"model.layers.3.router.scale"` | `[["blk.3.ffn_gate_inp.scale",[1.0,2.0]]]` | match |
| 91 | Gemma4 tensor modification: expert-scale | `"model.layers.4.experts.0.per_expert_scale"` | `[["blk.4.ffn_down_exps.scale",[2.0]]]` | match |
| 92 | Gemma4 tensor modification: ordinary | `"model.layers.1.input_layernorm.weight"` | `[["model.layers.1.input_layernorm.weight",[1,2]]]` | match |
| 93 | Gemma4 tensor modification: router-no-bid | `"model.layers.3.router.scale"` | `error: "AssertionError: "` | match |
| 94 | Gemma4 tensor modification: expert-no-bid | `"model.layers.4.per_expert_scale"` | `error: "AssertionError: "` | match |
| 95 | Gemma4 NVFP4: all-scale-pairs | `{"block_count":null,"hparams":{"num_experts":3},"rope":null}` | `[["model.layers.2.experts.0.down_proj.weight_scale_2",3.0],["model.layers.2.experts.1.d...` | match |
| 96 | Gemma4 NVFP4: no-scale-pairs | `{"block_count":null,"hparams":{"num_experts":2},"rope":null}` | `[["model.layers.1.router.per_expert_scale",[2.0,3.0]]]` | match |
| 97 | Gemma4 NVFP4: partial-scale-pairs | `{"block_count":null,"hparams":{"num_experts":3},"rope":null}` | `error: "AssertionError: layer 4: partial NVFP4 quantization across experts"` | match |
| 98 | Gemma4 NVFP4: no-layer-index | `{"block_count":null,"hparams":{"num_experts":2},"rope":null}` | `[["router.per_expert_scale",[2.0,3.0]]]` | match |
| 99 | Gemma4 DSpark filter: hand-1 | `"layers.0.self_attn.q_proj.weight"` | `"model.layers.0.self_attn.q_proj.weight"` | match |
| 100 | Gemma4 DSpark filter: hand-2 | `"model.layers.0.self_attn.q_proj.weight"` | `"model.layers.0.self_attn.q_proj.weight"` | match |
| 101 | Gemma4 DSpark filter: hand-3 | `"model.layers.0.self_attn.sink"` | `"model.layers.0.self_attn.sink.weight"` | match |
| 102 | Gemma4 DSpark filter: hand-4 | `"model.layers.0.self_attn.sink.weight"` | `"model.layers.0.self_attn.sink.weight"` | match |
| 103 | Gemma4 DSpark filter: hand-5 | `"layers.0.mlp.layer_scalar"` | `"model.layers.0.mlp.layer_scalar.weight"` | match |
| 104 | Gemma4 DSpark filter: hand-6 | `"model.layers.0.mlp.layer_scalar.weight"` | `"model.layers.0.mlp.layer_scalar.weight"` | match |
| 105 | Gemma4 DSpark initialization: valid-default | `{"block_count":2,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `{"state":{"dflash_config":{},"rope_parameters":{"rope_type":"proportional"}}}` | match |
| 106 | Gemma4 DSpark initialization: reject-attention_k_eq_v | `{"block_count":6,"hparams":{"attention_k_eq_v":false,"dflash_config":{},"hidden_activat...` | `error: "ValueError: Gemma4 DSpark currently requires attention_k_eq_v"` | match |
| 107 | Gemma4 DSpark initialization: reject-layer_types | `{"block_count":1,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "ValueError: Gemma4 DSpark currently requires uniform full_attention layer types"` | match |
| 108 | Gemma4 DSpark initialization: reject-hidden_activation | `{"block_count":2,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "ValueError: Gemma4 DSpark currently requires hidden_activation=gelu_pytorch_tanh"` | match |
| 109 | Gemma4 DSpark initialization: reject-attention_bias | `{"block_count":9,"hparams":{"attention_bias":true,"attention_k_eq_v":true,"dflash_confi...` | `error: "ValueError: Gemma4 DSpark attention bias and MoE are not supported"` | match |
| 110 | Gemma4 DSpark initialization: reject-enable_moe_block | `{"block_count":8,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"enable_moe_bloc...` | `error: "ValueError: Gemma4 DSpark attention bias and MoE are not supported"` | match |
| 111 | Gemma4 DSpark initialization: reject-draft_vocab_size | `{"block_count":9,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"draft_vocab_siz...` | `error: "ValueError: Gemma4 DSpark currently requires a full draft vocabulary"` | match |
| 112 | Gemma4 DSpark initialization: reject-rope_parameters | `{"block_count":5,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "ValueError: Gemma4 DSpark requires default or proportional RoPE"` | match |
| 113 | Gemma4 DSpark initialization: reject-markov_head_type | `{"block_count":5,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "ValueError: Gemma4 DSpark currently requires a vanilla Markov head"` | match |
| 114 | Gemma4 DSpark initialization: missing-lm-head | `{"block_count":9,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "ValueError: Gemma4 DSpark requires lm_head.weight"` | match |
| 115 | Gemma4 DSpark initialization: empty-rope-defaults | `{"block_count":6,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `{"state":{"dflash_config":{},"rope_parameters":{"partial_rotary_factor":0.25,"rope_thet...` | match |
| 116 | Gemma4 DSpark initialization: config-markov-vanilla-overrides-hparam | `{"block_count":9,"hparams":{"attention_k_eq_v":true,"dflash_config":{"markov_head_type"...` | `{"state":{"dflash_config":{"markov_head_type":"vanilla"},"rope_parameters":{"rope_type"...` | match |
| 117 | Gemma4 DSpark initialization: truthy-attention-k-eq-v | `{"block_count":3,"hparams":{"attention_k_eq_v":1,"dflash_config":{},"hidden_activation"...` | `{"state":{"dflash_config":{},"rope_parameters":{"rope_type":"default"}}}` | match |
| 118 | Gemma4 DSpark initialization: missing-vocab-size | `{"block_count":9,"hparams":{"attention_k_eq_v":true,"dflash_config":{},"hidden_activati...` | `error: "KeyError: 'vocab_size'"` | match |
| 119 | Gemma4 DSpark initialization: null-dflash-config | `{"block_count":5,"hparams":{"attention_k_eq_v":true,"dflash_config":null,"hidden_activa...` | `error: "AttributeError: 'NoneType' object has no attribute 'get'"` | match |
| 120 | Gemma4 DSpark initialization: list-dflash-config | `{"block_count":1,"hparams":{"attention_k_eq_v":true,"dflash_config":[0],"hidden_activat...` | `error: "AttributeError: 'list' object has no attribute 'get'"` | match |
| 121 | Gemma4 DSpark parameters: base-defaults | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `["add_head_count_kv","add_key_length","add_value_length","add_rope_dimension_count","ad...` | match |
| 122 | Gemma4 DSpark parameters: confidence-head | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `["add_head_count_kv","add_key_length","add_value_length","add_rope_dimension_count","ad...` | match |
| 123 | Gemma4 DSpark parameters: hparam-target-layer-fallback | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `["add_head_count_kv","add_key_length","add_value_length","add_rope_dimension_count","ad...` | match |
| 124 | Gemma4 DSpark parameters: missing-target-layers | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "ValueError: Gemma4 DSpark requires target_layer_ids"` | match |
| 125 | Gemma4 DSpark parameters: null-target-layers | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "ValueError: Gemma4 DSpark requires target_layer_ids"` | match |
| 126 | Gemma4 DSpark parameters: empty-target-layers | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "ValueError: Gemma4 DSpark requires target_layer_ids"` | match |
| 127 | Gemma4 DSpark parameters: reject-logit-softcap | `{"block_count":null,"hparams":{"final_logit_softcapping":1.0,"global_head_dim":128,"hid...` | `error: "ValueError: Gemma4 DSpark logit softcapping is not supported"` | match |
| 128 | Gemma4 DSpark parameters: swa-positive | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `["add_head_count_kv","add_key_length","add_value_length","add_rope_dimension_count","ad...` | match |
| 129 | Gemma4 DSpark parameters: swa-zero | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "ValueError: Gemma4 DSpark swa_window_size must be positive"` | match |
| 130 | Gemma4 DSpark parameters: swa-negative | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "ValueError: Gemma4 DSpark swa_window_size must be positive"` | match |
| 131 | Gemma4 DSpark parameters: swa-missing-window | `{"block_count":null,"hparams":{"global_head_dim":128,"hidden_size":256,"num_global_key_...` | `error: "KeyError: 'swa_window_size'"` | match |
| 132 | Gemma4 DSpark parameters: random-0-0 | `{"block_count":null,"hparams":{"global_head_dim":32,"hidden_size":128,"num_global_key_v...` | `error: "ValueError: Gemma4 DSpark swa_window_size must be positive"` | match |
| 133 | Gemma4 DSpark extra tensor: default-quarter | `{"block_count":null,"hparams":{"global_head_dim":128},"rope":{"rope_type":"proportional"}}` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1e+30,1...` | match |
| 134 | Gemma4 DSpark extra tensor: half-rotation | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":0....` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1e+30,1...` | match |
| 135 | Gemma4 DSpark extra tensor: full-rotation | `{"block_count":null,"hparams":{"global_head_dim":32},"rope":{"partial_rotary_factor":1....` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]]]` | match |
| 136 | Gemma4 DSpark extra tensor: inert-default-rope | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"rope_type":"default"}}` | `[]` | match |
| 137 | Gemma4 DSpark extra tensor: inert-other-rope | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"rope_type":"linear"}}` | `[]` | match |
| 138 | Gemma4 DSpark extra tensor: invalid-zero | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":0....` | `error: "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"` | match |
| 139 | Gemma4 DSpark extra tensor: invalid-negative | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":-0...` | `error: "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"` | match |
| 140 | Gemma4 DSpark extra tensor: invalid-over-one | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":1....` | `error: "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"` | match |
| 141 | Gemma4 DSpark extra tensor: invalid-odd-rotary-count | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":0....` | `error: "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"` | match |
| 142 | Gemma4 DSpark extra tensor: invalid-string-factor | `{"block_count":null,"hparams":{"global_head_dim":64},"rope":{"partial_rotary_factor":"0...` | `error: "ValueError: Gemma4 DSpark partial_rotary_factor must be numeric"` | match |
| 143 | Gemma4 DSpark extra tensor: boolean-factor-true | `{"block_count":null,"hparams":{"global_head_dim":32},"rope":{"partial_rotary_factor":tr...` | `[["rope_freqs",[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]]]` | match |
| 144 | Gemma4 DSpark extra tensor: boolean-factor-false | `{"block_count":null,"hparams":{"global_head_dim":32},"rope":{"partial_rotary_factor":fa...` | `error: "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"` | match |
| 145 | Gemma4 DSpark vocabulary: target-config-mask-id | `{"block_count":null,"hparams":{"mask_token_id":3},"rope":null}` | `[]` | match |
| 146 | Gemma4 DSpark vocabulary: hparam-mask-fallback | `{"block_count":null,"hparams":{"mask_token_id":23},"rope":null}` | `["add_mask_token_id"]` | match |
| 147 | Gemma4 DSpark vocabulary: missing-mask-id | `{"block_count":null,"hparams":{},"rope":null}` | `error: "ValueError: Gemma4 DSpark requires mask_token_id"` | match |
| 148 | Gemma4 DSpark vocabulary: explicit-null-overrides-hparam | `{"block_count":null,"hparams":{"mask_token_id":12},"rope":null}` | `error: "ValueError: Gemma4 DSpark requires mask_token_id"` | match |
| 149 | Gemma4 DSpark vocabulary: zero-config-id | `{"block_count":null,"hparams":{},"rope":null}` | `[]` | match |
| 150 | Gemma4 DSpark vocabulary: false-config-id | `{"block_count":null,"hparams":{},"rope":null}` | `[]` | match |
| 151 | Gemma4 DSpark vocabulary: string-config-id | `{"block_count":null,"hparams":{},"rope":null}` | `[]` | match |
| 152 | Gemma4 DSpark vocabulary: random-0-0 | `{"block_count":null,"hparams":{"mask_token_id":false},"rope":null}` | `["add_mask_token_id"]` | match |
| 153 | Gemma4 DSpark vocabulary: random-0-1 | `{"block_count":null,"hparams":{"mask_token_id":0},"rope":null}` | `[]` | match |
| 154 | Gemma4 DSpark vocabulary: random-0-2 | `{"block_count":null,"hparams":{"mask_token_id":false},"rope":null}` | `["add_mask_token_id"]` | match |
| 155 | Gemma4 DSpark vocabulary: random-0-3 | `{"block_count":null,"hparams":{"mask_token_id":false},"rope":null}` | `["add_mask_token_id"]` | match |
| 156 | Gemma4 DSpark vocabulary: random-0-4 | `{"block_count":null,"hparams":{"mask_token_id":false},"rope":null}` | `[]` | match |
| 157 | Gemma4 DSpark tensor modification: hand-0 | `"model.layers.0.post_attention_layernorm.weight"` | `[["blk.0.post_attention_norm.weight",[[0.25,-0.5],[0,1]]]]` | match |
| 158 | Gemma4 DSpark tensor modification: hand-1 | `"model.layers.0.pre_feedforward_layernorm.weight"` | `[["blk.0.ffn_norm.weight",[[1.25,-1.5],[0,1]]]]` | match |
| 159 | Gemma4 DSpark tensor modification: hand-2 | `"model.layers.4.self_attn.q_proj.weight"` | `[["model.layers.4.self_attn.q_proj.weight",[[2.25,-2.5],[0,1]]]]` | match |
| 160 | Gemma4 DSpark tensor modification: hand-3 | `"model.layers.2.mlp.down_proj.weight"` | `[["model.layers.2.mlp.down_proj.weight",[[3.25,-3.5],[0,1]]]]` | match |
| 161 | Gemma4 DSpark tensor modification: missing-bid-post-attention | `"model.layers.0.post_attention_layernorm.weight"` | `error: "AssertionError: "` | match |
| 162 | Gemma4 DSpark tensor modification: missing-bid-pre-feedforward | `"model.layers.0.pre_feedforward_layernorm.weight"` | `error: "AssertionError: "` | match |
| 163 | Gemma4 DSpark tensor modification: random-0-0 | `"model.layers.0.post_attention_layernorm.weight"` | `[["blk.0.post_attention_norm.weight",[[[-1.25,0.0],[-1.25,-2.0]]]]]` | match |
| 164 | Gemma4 DSpark tensor modification: random-0-1 | `"model.layers.1.pre_feedforward_layernorm.weight"` | `[["blk.1.ffn_norm.weight",[-1.5]]]` | match |
| 165 | Gemma4 DSpark tensor modification: random-0-2 | `"model.layers.2.post_attention_layernorm.weight"` | `[["blk.2.post_attention_norm.weight",[[1.25,1.75,1.0],[-1.75,-2.0,1.25],[-1.75,2.0,2.0]...` | match |
| 166 | Gemma4 DSpark tensor modification: random-0-3 | `"model.layers.3.post_attention_layernorm.weight"` | `error: "AssertionError: "` | match |
| 167 | Gemma4 DSpark tensor modification: random-0-4 | `"model.layers.4.post_attention_layernorm.weight"` | `[["blk.4.post_attention_norm.weight",[[0.75,-0.5,1.25],[-1.0,1.5,-1.0],[1.25,-1.25,1.75...` | match |
| 168 | Gemma4 DSpark tensor modification: random-0-5 | `"model.layers.5.post_attention_layernorm.weight"` | `[["blk.5.post_attention_norm.weight",[[-2.25,0.25],[-1.0,0.0]]]]` | match |
| 169 | Gemma4 Unified suppress tokens: config-absent | `{"expected":{"null":true},"has_config":false,"label":"config-absent"}` | `{"null":true}` | match |
| 170 | Gemma4 Unified suppress tokens: suppress-key-absent | `{"config":{},"expected":{"null":true},"has_config":true,"label":"suppress-key-absent"}` | `{"null":true}` | match |
| 171 | Gemma4 Unified suppress tokens: suppress-null | `{"config":{"suppress_tokens":null},"expected":{"null":true},"has_config":true,"label":"...` | `{"null":true}` | match |
| 172 | Gemma4 Unified suppress tokens: suppress-empty | `{"config":{"suppress_tokens":[]},"expected":[],"has_config":true,"label":"suppress-empty"}` | `[]` | match |
| 173 | Gemma4 Unified suppress tokens: suppress-single | `{"config":{"suppress_tokens":[0]},"expected":[0],"has_config":true,"label":"suppress-si...` | `[0]` | match |
| 174 | Gemma4 Unified suppress tokens: suppress-many | `{"config":{"suppress_tokens":[1,17,255]},"expected":[1,17,255],"has_config":true,"label...` | `[1,17,255]` | match |
| 175 | Gemma4 Unified suppress tokens: random-0-0 | `{"config":{},"expected":{"null":true},"has_config":true,"label":"random-0-0"}` | `{"null":true}` | match |
| 176 | Gemma4 Unified suppress tokens: random-0-1 | `{"config":{},"expected":{"null":true},"has_config":true,"label":"random-0-1"}` | `{"null":true}` | match |
| 177 | Gemma4 Unified suppress tokens: random-0-2 | `{"config":{"suppress_tokens":[]},"expected":[],"has_config":true,"label":"random-0-2"}` | `[]` | match |
| 178 | Gemma4 Unified suppress tokens: random-0-3 | `{"expected":{"null":true},"has_config":false,"label":"random-0-3"}` | `{"null":true}` | match |
| 179 | Gemma4 Unified suppress tokens: random-0-4 | `{"expected":{"null":true},"has_config":false,"label":"random-0-4"}` | `{"null":true}` | match |
| 180 | Gemma4 Unified suppress tokens: random-0-5 | `{"config":{"suppress_tokens":[]},"expected":[],"has_config":true,"label":"random-0-5"}` | `[]` | match |
| 181 | Gemma4 Assistant filter: hand-0 | `"masked_embedding.weight"` | `null` | match |
| 182 | Gemma4 Assistant filter: hand-1 | `"model.masked_embedding"` | `null` | match |
| 183 | Gemma4 Assistant filter: hand-2 | `"model.language_model.experts.0.gate_proj"` | `"model.experts.0.gate_proj.weight"` | match |
| 184 | Gemma4 Assistant filter: hand-3 | `"x.experts.0.weight"` | `"x.experts.0.weight"` | match |
| 185 | Gemma4 Assistant filter: hand-4 | `"x.experts.1.layer_scalar"` | `"x.experts.1.layer_scalar.weight"` | match |
| 186 | Gemma4 Assistant filter: hand-5 | `"model.layers.0.attn.per_dim_scale"` | `"model.layers.0.attn.per_dim_scale.weight"` | match |
| 187 | Gemma4 Assistant filter: hand-6 | `"model.visual.masked_embedding"` | `null` | match |
| 188 | Gemma4 Assistant filter: hand-7 | `"ordinary.weight"` | `"ordinary.weight"` | match |
| 189 | Gemma4 Assistant filter: random-0-0 | `"layers.0.experts.0.gate_proj.weight_scale"` | `"layers.0.experts.0.gate_proj.weight_scale"` | match |
| 190 | Gemma4 Assistant filter: random-0-1 | `"language_model.layers.2.per_dim_scale.weight_scale"` | `"layers.2.per_dim_scale.weight_scale"` | match |
| 191 | Gemma4 Assistant filter: random-0-2 | `"layers.1.router"` | `"layers.1.router"` | match |
| 192 | Gemma4 Assistant filter: random-0-3 | `"masked_embedding.weight_scale"` | `null` | match |
| 193 | Gemma4 Assistant parameters: small | `{"block_count":1,"hparams":{"backbone_hidden_size":64},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 194 | Gemma4 Assistant parameters: large | `{"block_count":32,"hparams":{"backbone_hidden_size":4096},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 195 | Gemma4 Assistant parameters: missing-backbone-size | `{"block_count":8,"hparams":{},"rope":null}` | `error: "KeyError: 'backbone_hidden_size'"` | match |
| 196 | Gemma4 Assistant parameters: random-0-0 | `{"block_count":40,"hparams":{"backbone_hidden_size":128},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 197 | Gemma4 Assistant parameters: random-0-1 | `{"block_count":86,"hparams":{"backbone_hidden_size":32},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 198 | Gemma4 Assistant parameters: random-0-2 | `{"block_count":39,"hparams":{"backbone_hidden_size":32},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 199 | Gemma4 Assistant parameters: random-0-3 | `{"block_count":54,"hparams":{"backbone_hidden_size":256},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 200 | Gemma4 Assistant parameters: random-0-4 | `{"block_count":87,"hparams":{"backbone_hidden_size":32},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 201 | Gemma4 Assistant parameters: random-0-5 | `{"block_count":35,"hparams":{"backbone_hidden_size":256},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 202 | Gemma4 Assistant parameters: random-0-6 | `{"block_count":37,"hparams":{"backbone_hidden_size":32},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 203 | Gemma4 Assistant parameters: random-0-7 | `{"block_count":17,"hparams":{},"rope":null}` | `error: "KeyError: 'backbone_hidden_size'"` | match |
| 204 | Gemma4 Assistant parameters: random-0-8 | `{"block_count":70,"hparams":{"backbone_hidden_size":32},"rope":null}` | `["add_embedding_length_out","add_nextn_predict_layers"]` | match |
| 205 | Gemma4 vision/audio force quant: hand-0 | `"model.audio_tower.encoder.conv.weight"` | `{"force_quant":"F32","is_audio":true}` | match |
| 206 | Gemma4 vision/audio force quant: hand-1 | `"audio_tower.proj.bias"` | `{"force_quant":"PARENT","is_audio":true}` | match |
| 207 | Gemma4 vision/audio force quant: hand-2 | `"model.embed_audio.input.weight"` | `{"force_quant":"PARENT","is_audio":true}` | match |
| 208 | Gemma4 vision/audio force quant: hand-3 | `"model.audio_tower.block._conv.weight"` | `{"force_quant":"F32","is_audio":true}` | match |
| 209 | Gemma4 vision/audio force quant: hand-4 | `"model.vision_tower.encoder.position_embedding_table"` | `{"force_quant":"F32","is_audio":false}` | match |
| 210 | Gemma4 vision/audio force quant: hand-5 | `"model.text.position_embedding_table"` | `{"force_quant":"F32","is_audio":false}` | match |
| 211 | Gemma4 vision/audio force quant: hand-6 | `"model.audio_tower.block._conv.bias"` | `{"force_quant":"PARENT","is_audio":true}` | match |
| 212 | Gemma4 vision/audio force quant: hand-7 | `"model.audio_tower.block.linear.weight"` | `{"force_quant":"PARENT","is_audio":true}` | match |
| 213 | Gemma4 vision/audio force quant: hand-8 | `"ordinary.weight"` | `{"force_quant":"PARENT","is_audio":false}` | match |
| 214 | Gemma4 vision/audio force quant: random-0-0 | `"block._conv.weight"` | `{"force_quant":"PARENT","is_audio":false}` | match |
| 215 | Gemma4 vision/audio force quant: random-0-1 | `"model.audio_tower.block._conv.bias"` | `{"force_quant":"PARENT","is_audio":true}` | match |
| 216 | Gemma4 vision/audio force quant: random-0-2 | `"encoder.conv.weight"` | `{"force_quant":"PARENT","is_audio":false}` | match |
| 217 | Gemma4 mmproj parameters: vision-default-audio-disabled | `{"audio_hparams":null,"expected":{"calls":[["add_clip_vision_projector_type","gemma4v"]...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 218 | Gemma4 mmproj parameters: vision-eps-audio-enabled | `{"audio_hparams":{"feat_in":80,"layer_norm_eps":0.0001},"expected":{"calls":[["add_clip...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 219 | Gemma4 mmproj parameters: vision-null | `{"audio_hparams":null,"expected":{"error":"AssertionError: "},"has_audio_encoder":false...` | `error: "AssertionError: "` | match |
| 220 | Gemma4 mmproj parameters: audio-hparams-null | `{"audio_hparams":null,"expected":{"error":"AssertionError: "},"has_audio_encoder":true,...` | `error: "AssertionError: "` | match |
| 221 | Gemma4 mmproj parameters: audio-mel-missing | `{"audio_hparams":{},"expected":{"error":"KeyError: 'feat_in'"},"has_audio_encoder":true...` | `error: "KeyError: 'feat_in'"` | match |
| 222 | Gemma4 mmproj parameters: bad-activation | `{"audio_hparams":null,"expected":{"error":"AssertionError: "},"has_audio_encoder":false...` | `error: "AssertionError: "` | match |
| 223 | Gemma4 mmproj parameters: random-0-0 | `{"audio_hparams":{"feat_in":64,"layer_norm_eps":0.0001},"expected":{"calls":[["add_clip...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 224 | Gemma4 mmproj parameters: random-0-1 | `{"audio_hparams":{"feat_in":64},"expected":{"calls":[["add_clip_vision_projector_type",...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 225 | Gemma4 mmproj parameters: random-0-2 | `{"audio_hparams":{"feat_in":64,"layer_norm_eps":1e-06},"expected":{"calls":[["add_clip_...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 226 | Gemma4 mmproj parameters: random-0-3 | `{"audio_hparams":{"feat_in":96,"layer_norm_eps":1e-06},"expected":{"calls":[["add_clip_...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 227 | Gemma4 mmproj parameters: random-0-4 | `{"audio_hparams":{"feat_in":96},"expected":{"calls":[["add_clip_vision_projector_type",...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 228 | Gemma4 mmproj parameters: random-0-5 | `{"audio_hparams":{"feat_in":128,"layer_norm_eps":0.0001},"expected":{"calls":[["add_cli...` | `["add_clip_vision_projector_type","add_vision_attention_layernorm_eps","add_vision_use_...` | match |
| 229 | Gemma4 mmproj tensor modification: scalar-audio-mix | `"model.audio_tower.input_mix"` | `[["conformer.input_mix",[0.25],[1]]]` | match |
| 230 | Gemma4 mmproj tensor modification: audio-scale-softplus | `"model.audio_tower.encoder.per_dim_scale"` | `[["conformer.encoder.per_dim_scale.weight",[2.06115369216775e-09,0.12692801654338837,0....` | match |
| 231 | Gemma4 mmproj tensor modification: audio-key-scale-softplus | `"model.audio_tower.encoder.per_dim_key_scale"` | `[["conformer.encoder.per_dim_key_scale.weight",[[0.3132616877555847,0.6931471824645996]...` | match |
| 232 | Gemma4 mmproj tensor modification: audio-depthwise-conv | `"model.audio_tower.encoder.lconv1d.depthwise_conv1d.weight"` | `[["conformer.encoder.lconv1d.depthwise_conv1d.weight",[[1.0,2.0,3.0],[4.0,5.0,6.0]],[2,...` | match |
| 233 | Gemma4 mmproj tensor modification: audio-linear-name | `"model.audio_tower.encoder.audio.linear.weight"` | `[["conformer.encoder.audio.weight",[[1.0,2.0],[3.0,4.0]],[2,2]]]` | match |
| 234 | Gemma4 mmproj tensor modification: vision-prefix-linear | `"model.vision_tower.encoder.blocks.0.linear.weight"` | `[["vision_model.model.blocks.0.weight",[[1.0,2.0],[3.0,4.0]],[2,2]]]` | match |
| 235 | Gemma4 mmproj tensor modification: vision-layer-scalar | `"model.vision_tower.encoder.blocks.0.layer_scalar"` | `[["vision_model.model.blocks.0.layer_scalar.weight",[1.0],[1]]]` | match |
| 236 | Gemma4 mmproj tensor modification: vision-position-embedding | `"model.vision_tower.encoder.position_embedding_table"` | `[["vision_model.model.position_embedding_table.weight",[[0.0,1.0],[2.0,3.0]],[2,2]]]` | match |
| 237 | Gemma4 mmproj tensor modification: vision-patch-permute | `"model.vision_tower.encoder.patch_embedder.input_proj.weight"` | `[["vision_model.model.patch_embedder.input_proj.weight",[[[[0.0,3.0],[6.0,9.0]],[[1.0,4...` | match |
| 238 | Gemma4 mmproj tensor modification: random-0-0 | `"model.audio_tower.x.per_dim_scale"` | `[["conformer.x.per_dim_scale.weight",[[1.31326162815094,25.0,0.9740769863128662],[2.061...` | match |
| 239 | Gemma4 mmproj tensor modification: random-0-1 | `"model.audio_tower.x.linear.weight"` | `[["conformer.x.weight",[[25.0,20.0],[25.0,-2.0]],[2,2]]]` | match |
| 240 | Gemma4 mmproj tensor modification: random-0-2 | `"model.vision_tower.encoder.x.patch_embedder.input_proj.weight"` | `[["vision_model.model.x.patch_embedder.input_proj.weight",[[[[25.0,-2.0,25.0],[-0.25,-2...` | match |
| 241 | Gemma4 mmproj initialization: audio-config | `{"audio_hparams":{"feat_in":80,"hidden_size":256,"input_feat_size":80,"intermediate_siz...` | `{"audio_hparams":{"feat_in":80,"hidden_size":256,"input_feat_size":80,"intermediate_siz...` | match |
| 242 | Gemma4 mmproj initialization: audio-default-input | `{"audio_hparams":{"feat_in":128,"hidden_size":64,"intermediate_size":256},"expected":{"...` | `{"audio_hparams":{"feat_in":128,"hidden_size":64,"intermediate_size":256},"has_audio_en...` | match |
| 243 | Gemma4 mmproj initialization: audio-empty-disables | `{"audio_hparams":{},"expected":{"audio_hparams":{},"has_audio_encoder":false,"vision_hp...` | `{"audio_hparams":{},"has_audio_encoder":false,"vision_hparams":{"image_size":224}}` | match |
| 244 | Gemma4 mmproj initialization: audio-null-disables | `{"audio_hparams":null,"expected":{"audio_hparams":null,"has_audio_encoder":false,"visio...` | `{"audio_hparams":null,"has_audio_encoder":false,"vision_hparams":{"image_size":224}}` | match |
| 245 | Gemma4 mmproj initialization: vision-null | `{"audio_hparams":{},"expected":{"error":"AssertionError: "},"label":"vision-null","visi...` | `error: "AssertionError: "` | match |
| 246 | Gemma4 mmproj initialization: random-0-0 | `{"audio_hparams":null,"expected":{"audio_hparams":null,"has_audio_encoder":false,"visio...` | `{"audio_hparams":null,"has_audio_encoder":false,"vision_hparams":{"hidden_size":256,"im...` | match |
| 247 | Gemma4 mmproj initialization: random-0-1 | `{"audio_hparams":{"feat_in":64,"hidden_size":128,"input_feat_size":64,"intermediate_siz...` | `{"audio_hparams":{"feat_in":64,"hidden_size":128,"input_feat_size":64,"intermediate_siz...` | match |
| 248 | Gemma4 mmproj initialization: random-0-2 | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"expected":{"audio_hparams":{"feat...` | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"has_audio_encoder":true,"vision_h...` | match |
| 249 | Gemma4 mmproj initialization: random-0-3 | `{"audio_hparams":{"feat_in":96,"input_feat_size":96},"expected":{"audio_hparams":{"feat...` | `{"audio_hparams":{"feat_in":96,"input_feat_size":96},"has_audio_encoder":true,"vision_h...` | match |
| 250 | Gemma4 mmproj initialization: random-0-4 | `{"audio_hparams":{"feat_in":128,"hidden_size":512,"intermediate_size":2048},"expected":...` | `{"audio_hparams":{"feat_in":128,"hidden_size":512,"intermediate_size":2048},"has_audio_...` | match |
| 251 | Gemma4 mmproj initialization: random-0-5 | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"expected":{"audio_hparams":{"feat...` | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"has_audio_encoder":true,"vision_h...` | match |
| 252 | Gemma4 mmproj initialization: random-0-6 | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"expected":{"audio_hparams":{"feat...` | `{"audio_hparams":{"feat_in":64,"input_feat_size":64},"has_audio_encoder":true,"vision_h...` | match |
| 253 | EmbeddingGemma2: ordinary | `{"block_count":null,"hparams":{"embedding_dim":256,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 254 | EmbeddingGemma2: missing-sliding | `{"block_count":null,"hparams":{"embedding_dim":128,"num_kv_shared_layers":0},"rope":null}` | `error: "KeyError: 'sliding_window'"` | match |
| 255 | EmbeddingGemma2: missing-embedding | `{"block_count":null,"hparams":{"num_kv_shared_layers":0,"sliding_window":32},"rope":null}` | `error: "KeyError: 'embedding_dim'"` | match |
| 256 | EmbeddingGemma2: random-0-0 | `{"block_count":null,"hparams":{"embedding_dim":128,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 257 | EmbeddingGemma2: random-0-1 | `{"block_count":null,"hparams":{"embedding_dim":64,"num_kv_shared_layers":0,"sliding_win...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 258 | EmbeddingGemma2: random-0-2 | `{"block_count":null,"hparams":{"embedding_dim":64,"num_kv_shared_layers":0,"sliding_win...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 259 | EmbeddingGemma2: random-0-3 | `{"block_count":null,"hparams":{"embedding_dim":512,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 260 | EmbeddingGemma2: random-0-4 | `{"block_count":null,"hparams":{"embedding_dim":512,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 261 | EmbeddingGemma2: random-0-5 | `{"block_count":null,"hparams":{"embedding_dim":256,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 262 | EmbeddingGemma2: random-0-6 | `{"block_count":null,"hparams":{"embedding_dim":768,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 263 | EmbeddingGemma2: random-0-7 | `{"block_count":null,"hparams":{"embedding_dim":768,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 264 | EmbeddingGemma2: random-0-8 | `{"block_count":null,"hparams":{"embedding_dim":256,"num_kv_shared_layers":0,"sliding_wi...` | `["add_sliding_window","add_embedding_length_out","add_causal_attention"]` | match |
| 265 | Gemma4 Unified mmproj initialization: base | `{"audio_hparams":{"audio_embed_dim":768,"hidden_size":768,"input_feat_size":80,"interme...` | `{"audio_hparams":{"audio_embed_dim":768,"hidden_size":768,"input_feat_size":80,"interme...` | match |
| 266 | Gemma4 Unified mmproj initialization: vision-null | `{"audio_hparams":{},"expected":{"error":"AssertionError: "},"label":"vision-null","visi...` | `error: "AssertionError: "` | match |
| 267 | Gemma4 Unified mmproj initialization: audio-null | `{"audio_hparams":null,"expected":{"error":"AssertionError: "},"label":"audio-null","vis...` | `error: "AssertionError: "` | match |
| 268 | Gemma4 Unified mmproj initialization: missing-mm-embed | `{"audio_hparams":{"audio_embed_dim":64},"expected":{"error":"KeyError: 'mm_embed_dim'"}...` | `error: "KeyError: 'mm_embed_dim'"` | match |
| 269 | Gemma4 Unified mmproj initialization: missing-audio-embed | `{"audio_hparams":{},"expected":{"error":"KeyError: 'audio_embed_dim'"},"label":"missing...` | `error: "KeyError: 'audio_embed_dim'"` | match |
| 270 | Gemma4 Unified mmproj initialization: random-0-0 | `{"audio_hparams":{"audio_embed_dim":256,"hidden_size":256,"input_feat_size":96,"interme...` | `{"audio_hparams":{"audio_embed_dim":256,"hidden_size":256,"input_feat_size":96,"interme...` | match |
| 271 | Gemma4 Unified mmproj initialization: random-0-1 | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":96,"intermedi...` | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":96,"intermedi...` | match |
| 272 | Gemma4 Unified mmproj initialization: random-0-2 | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":64,"intermedi...` | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":64,"intermedi...` | match |
| 273 | Gemma4 Unified mmproj initialization: random-0-3 | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":64,"intermedi...` | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":64,"intermedi...` | match |
| 274 | Gemma4 Unified mmproj initialization: random-0-4 | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":80,"intermedi...` | `{"audio_hparams":{"audio_embed_dim":64,"hidden_size":64,"input_feat_size":80,"intermedi...` | match |
| 275 | Gemma4 Unified mmproj initialization: random-0-5 | `{"audio_hparams":{"audio_embed_dim":768,"hidden_size":768,"input_feat_size":128,"interm...` | `{"audio_hparams":{"audio_embed_dim":768,"hidden_size":768,"input_feat_size":128,"interm...` | match |
| 276 | Gemma4 Unified mmproj initialization: random-0-6 | `{"audio_hparams":{"audio_embed_dim":128,"hidden_size":128,"input_feat_size":96,"interme...` | `{"audio_hparams":{"audio_embed_dim":128,"hidden_size":128,"input_feat_size":96,"interme...` | match |
| 277 | Gemma4 Unified mmproj parameters: projector-override | `{"expected":[["add_clip_vision_projector_type","gemma4uv"],["add_clip_audio_projector_t...` | `[["add_clip_vision_projector_type","gemma4uv"],["add_clip_audio_projector_type","gemma4...` | match |
| 278 | Gemma4 Unified mmproj tensor modification: pos-embedding | `"tower.pos_embedding"` | `[["tower.pos_embedding.weight",[[[0.0,100.0,200.0,300.0],[1.0,101.0,201.0,301.0]],[[10....` | match |
| 279 | Gemma4 Unified mmproj tensor modification: pos-norm | `"model.vision_tower.encoder.blocks.0.pos_norm.weight"` | `[["vision_model.model.blocks.0.patch_ln3.weight",[[1.0,2.0]],[1,2]]]` | match |
| 280 | Gemma4 Unified mmproj tensor modification: patch-dense-p2 | `"model.vision_tower.encoder.patch_dense.weight"` | `[["vision_model.model.patch_dense.weight",[[0.0,3.0,6.0,9.0,1.0,4.0,7.0,10.0,2.0,5.0,8....` | match |
| 281 | Gemma4 Unified mmproj tensor modification: patch-dense-fallback | `"model.vision_tower.encoder.patch_dense.weight"` | `[["vision_model.model.patch_dense.weight",[[0.0,3.0,6.0,9.0,1.0,4.0,7.0,10.0,2.0,5.0,8....` | match |
| 282 | Gemma4 Unified mmproj tensor modification: patch-ln1-weight | `"model.vision_tower.encoder.patch_ln1.weight"` | `[["vision_model.model.patch_ln1.weight",[[0.0,1.0],[3.0,4.0],[6.0,7.0],[9.0,10.0],[1.0,...` | match |
| 283 | Gemma4 Unified mmproj tensor modification: patch-ln1-bias | `"model.vision_tower.encoder.patch_ln1.bias"` | `[["vision_model.model.patch_ln1.bias",[0.0,3.0,6.0,9.0,1.0,4.0,7.0,10.0,2.0,5.0,8.0,11....` | match |
| 284 | Gemma4 Unified mmproj tensor modification: parent-vision-linear | `"model.vision_tower.encoder.x.linear.weight"` | `[["vision_model.model.x.weight",[[1.0,2.0],[3.0,4.0]],[2,2]]]` | match |
| 285 | Gemma4 Unified mmproj tensor modification: random-0-0 | `"tower.pos_embedding"` | `[["tower.pos_embedding.weight",[[[2.0,-0.25,-4.5,-3.25],[-3.5,3.25,2.5,-0.75]],[[-3.75,...` | match |
| 286 | Gemma4 Unified mmproj tensor modification: random-0-1 | `"tower.pos_embedding"` | `[["tower.pos_embedding.weight",[[[0.25,0.5],[-3.0,3.0]],[[4.75,-4.25],[-3.5,3.75]],[[3....` | match |
| 287 | Gemma4 Unified mmproj tensor modification: random-0-2 | `"model.vision_tower.encoder.patch_ln1.bias"` | `[["vision_model.model.patch_ln1.bias",[[4.75],[4.0],[-3.75]],[3,1]]]` | match |
| 288 | Gemma4 Unified mmproj tensor modification: random-0-3 | `"model.vision_tower.encoder.block.pos_norm.bias"` | `[["vision_model.model.block.patch_ln3.bias",[[0.25,3.5,2.25],[-1.5,-4.0,-3.25]],[2,3]]]` | match |
| 289 | Gemma4 Unified mmproj tensor modification: random-0-4 | `"tower.pos_embedding"` | `[["tower.pos_embedding.weight",[[[2.0,3.75],[-4.25,0.75]],[[5.0,4.25],[-1.0,3.75]],[[2....` | match |

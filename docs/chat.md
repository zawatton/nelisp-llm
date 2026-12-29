# Chat template support

## Decision

Implement a compiled template representation in `nl-llm-jinja.el`, with each
feature checked against llama.cpp tag b13726. Keep the engine in plain Elisp
and `cl-lib`; chat formatting delegates its rendering to the compiled engine.

The first completed case is literal template text. Its expected output is
written by `test/gen-chat-fixtures.sh` using the b13726
`test-chat-template --no-common` executable. This direct-engine program omits
the terminal newline when it writes `--output`, so the fixture compares the
program's output bytes rather than the terminal display.

## Implemented and open

| Area | State | Next failing cases |
| --- | --- | --- |
| Literal text | Implemented and tested against b13726 | Empty segments between expressions |
| Expressions | Partial | Variables, paths, positive/negative indexes, literals, `range`, boolean operators, unary `+`/`-`, Jinja `\xHH` string escapes, comparisons, arithmetic, `in`/`not in`, `~` concatenation, `is` and `is not` tests including `defined`/`undefined`/`none`/`number`/`integer`/`float`/`string`/`mapping`/`sequence`/`true`/`false`/`odd`/`even`/`divisibleby` and argument tests `equalto`/`sameas` work; string member calls for `length`, `split`, `rsplit`, `startswith`, `endswith`, `isalnum`, `format`, casing, trimming, and replacement, plus sequence member calls for `length`, `list`, `first`, `last`, `reverse`, `sort`, `min`, `max`, `unique`, `sum`, `join`, `map`, `select`, and `reject`, plus mutating array `append`/`pop` and the three-argument `slice` method, plus mapping member calls for `get`, `keys`, `list`, `values`, `items`, `length`, `string`, and `dictsort`, work; other call forms and remaining Jinja tests remain open; tuple expression literals, list literals, mapping literals with string and numeric keys, and stepped sequence/string slices work |
| Statements and control flow | Partial | Nested `if`/`elif`/`else`, `for` loops with `else`, per-item filters and tuple target unpacking, and loop metadata `index`, `index0`, `first`, `last`, `length`, `revindex`, `revindex0`, `previtem`, and `nextitem` work; remaining loop helpers and macro caller blocks remain open. Simple assignments, `namespace(...)` construction, and dotted namespace assignment work. |
| Filters, tests, functions, errors | Partial | `abs`, integer conversion with base and defaults, float conversion with defaults and exponent strings, sequence `min`/`max` with `attribute` and `case_sensitive`, sequence `sort` with `reverse`, `case_sensitive`, and `attribute`, `unique` with `case_sensitive` and `attribute`, `list` and `items` on mappings, `map` with attribute extraction or a named filter, `select`/`reject` and `selectattr`/`rejectattr` with truthiness or the implemented named tests, and `sum` with `attribute` and `start`, `string`/`safe`, `upper`, `lower`, `capitalize`, `title`, `trim` with character arguments, `length`/`count` (including undefined values), undefined `wordcount`, `default` with positional or keyword `boolean`, `join` with `d` and `attribute`, `first`, `last`, sequence `reverse`, `replace` with count, the string `indent` filter with width/first/blank options, and `tojson` with `ensure_ascii`, `sort_keys`, `indent`, and positional or keyword `separators` work; remaining filters/tests/functions remain open; general function calls for `dict`, `namespace`, `raise_exception`, and `strftime_now` are implemented, along with macros with positional and keyword arguments, default values, and `*`/`**` argument expansion, plus single-filter blocks with arguments. Macro `{% call %}` caller blocks remain open. A reference probe of `macro f(a, b=a + 1)` aborts with an undefined-value error, so parameter-dependent defaults use the reference error behavior; global defaults are supported. The direct `raise_exception` CLI probe aborts, so its fixture generator captures the final reference diagnostic line. A b13726 direct CLI probe of `join(attribute="user.name")` aborts, so no fixture is available for nested join attributes. |
| Chat API and built-in templates | Partial | `nl-llm-chat-apply` accepts plist/alist messages, tools, kwargs, BOS/EOS, and generation-prompt options; the 54 built-in names match, but built-in rendering and tool-call normalization remain open. Assistant prefill is passed through for continuation. |
| Whitespace and JSON | Partial | Final newline normalization, `{{-`/`-}}` and `{%-`/`-%}` whitespace trimming, and `tojson` separators, key sorting, ASCII escaping, and indentation match; remaining whitespace options remain open. The direct b13726 CLI aborts with `Unexpected token: }}` for the tested `{{+ name +}}` form, so it cannot produce a fixture for `+` expression controls. |
| Runtime parity and performance | Partial | 62 hand cases, 1,000 seeded arithmetic cases, and 384 broad cases across 16 seeds pass on both runtimes; 63 of 89 model templates still fail local compilation |

The reference strips one final newline from a source template. The compiler
normalizes CRLF and CR to LF and applies that rule before compiling.
The b13726 `generation`/`endgeneration` wrapper is ignored while its body is
compiled and rendered; this made two additional model templates compile.
Negated Jinja tests cover both bare tests and parameterized `divisibleby`,
`equalto`, and `sameas`; `is not in` is normalized to the reference's
membership operator form.
Variable lookup accepts alist, plist, or hash table contexts; paths support
dotted object keys and numeric or quoted string bracket keys.

The open entries name the next cases to implement. No claim is made that the
engine currently covers the full Jinja or chat-template specification.

## Reference edge-case comparison

These hand-selected cases cover forms exercised in llama.cpp b13726's Jinja
tests and direct chat-template options. The generator writes each expected
result with `test-chat-template --no-common`; the test compares the complete
output string byte for byte.

| Case | Result |
| --- | --- |
| Empty source | PASS |
| Plain literal | PASS |
| Leading spaces | PASS |
| Literal newline | PASS |
| Literal tab | PASS |
| UTF-8 literal | PASS |
| String variable | PASS |
| Positive integer | PASS |
| Zero integer | PASS |
| Negative literal | PASS |
| True literal | PASS |
| False literal | PASS |
| Missing variable | PASS |
| Dotted member | PASS |
| Missing dotted member | PASS |
| Index zero | PASS |
| Index one | PASS |
| Index out of range | PASS |
| Quoted key | PASS |
| Nested index member | PASS |
| Addition | PASS |
| Multiplication precedence | PASS |
| Parenthesized arithmetic | PASS |
| Subtraction | PASS |
| Negative operand | PASS |
| Multiplication | PASS |
| Division | PASS |
| Floor division | PASS |
| Modulo | PASS |
| String concatenation | PASS |
| Equal true | PASS |
| Equal false | PASS |
| Not equal | PASS |
| Greater than | PASS |
| Less than | PASS |
| Greater or equal | PASS |
| Less or equal | PASS |
| String membership true | PASS |
| String membership false | PASS |
| Sequence membership | PASS |
| And true | PASS |
| And false | PASS |
| Or fallback | PASS |
| Not false | PASS |
| Upper filter | PASS |
| Lower filter | PASS |
| Trim filter | PASS |
| Strip alias | PASS |
| String length | PASS |
| Array length | PASS |
| Count alias | PASS |
| Tojson mapping | PASS |
| Tojson sequence | PASS |
| String filter | PASS |
| If true | PASS |
| If false else | PASS |
| Nested if | PASS |
| Sequence loop | PASS |
| Empty loop | PASS |
| String loop | PASS |
| Truthy string | PASS |
| Falsey zero | PASS |

The seeded arithmetic check uses seed `20260608` and compares 1,000 random
integer additions against b13726. A second differential corpus covers 384 inputs
across 16 printed seeds and eight shapes: numeric scalars, Unicode and whitespace
text (including split, casing, format, and prefix/suffix methods), sequences, mappings (including object member access and `dictsort`), records, and stepped slices. Its expected output is
rendered by b13726 and compared byte for byte on Emacs and NeLisp.

## Render timing

A compiled loop template rendering 50 messages measured 0.264 ms per render on
GNU Emacs 31.1 and 0.285 ms on NeLisp. Each timing is the average of 1,000
renders in the selected cloud environment.

## Shipped model template gap

The b13726 reference direct-engine test ran 89 model templates with the default
conversation and reported 6 failures. The Lisp compiler currently rejects
63 at compile time. The table records each source file and its first
local compile error. These are the concrete open cases for full model-template
parity; templates not listed here compiled during this scan.

| b13726 template | First local compile failure |
| --- | --- |
| `Apriel-1.6-15b-Thinker-fixed.jinja` | Invalid Jinja set statement: set reasoning_prompt |
| `Bielik-11B-v3.0-Instruct.jinja` | Unsupported Jinja expression: ']\n<\|function_list\|>\n\nAby wywołać narzędzie, użyj formatu <tool_call>{"name": "nazwa_narzędzia", "arguments": {"argument": "wartość" |
| `ByteDance-Seed-OSS.jinja` | Invalid Jinja set statement: set budget_reflections_v05 = {      0:      0,      512:    128,      1024:   256,      2048:   512,      4096:   512,      8192:   1024,      16384:  1024 } |
| `Cohere2MoE.jinja` | Invalid Jinja set statement: set platform_instruction_override |
| `CohereForAI-c4ai-command-r-plus-tool_use.jinja` | Invalid Jinja set statement: set basic_type_map = {     "string": "str",     "number": "float",     "integer": "int",     "boolean": "bool" } |
| `CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja` | Unsupported Jinja statement: break |
| `GLM-4.6.jinja` | Invalid Jinja expression: tr.output if tr.output is defined else tr |
| `GLM-4.7-Flash.jinja` | Invalid Jinja expression: tr.output if tr.output is defined else tr |
| `GigaChat3-10B-A1.8B.jinja` | Unsupported Jinja expression: '' if key |
| `GigaChat3.1-10B-A1.8B.jinja` | Unsupported Jinja expression: '' if key |
| `HuggingFaceTB-SmolLM3-3B.jinja` | Invalid Jinja expression: message.content if message.content is string else "" |
| `IFM-K2-Horizon.jinja` | Invalid Jinja expression: spec is sameas false |
| `KRAFTON-Raon-1-mini-preview.jinja` | Invalid Jinja expression: truncate_history_thinking if truncate_history_thinking is defined else false |
| `Kimi-K3.jinja` | Invalid Jinja expression: render_content(message |
| `LFM3.jinja` | Invalid Jinja expression: raise_exception("Tool call arguments must be a mapping, got a JSON-encoded string: parse arguments with json |
| `MiMo-VL.jinja` | Invalid Jinja index: messages[loop.index0 - 1].role |
| `MiniMax-M2.jinja` | Invalid Jinja expression: tr.output if tr.output is defined else (tr.text if tr.type == 'text' and tr.text is defined else tr) |
| `MiniMax-M3.jinja` | Invalid Jinja expression: tr.output if tr.output is defined else (tr.text if tr.type == 'text' and tr.text is defined else tr) |
| `MiniMaxAI-MiniMax-Music3-tts.jinja` | Invalid Jinja expression: tts_norm_sub(s.groups |
| `Mistral-Small-3.2-24B-Instruct-2506.jinja` | Invalid Jinja set statement: set default_system_message = "You are Mistral Small 3, a Large Language Model (LLM) created by Mistral AI, a French startup headquartered in Paris.\nYour knowledge base was last updated on 2023-10-01. The current date is " + today + ".\n\nWhen you're not sure about some information or when the user's request requires up-to-date or specific data, you must use the available tools to fetch the information. Do not hesitate to use tools whenever they can provide a more accurate or complete response. If no relevant tools are available, then clearly state that you don't have the information and avoid making up anything. If the user's question is not clear, ambiguous, or does not provide enough context for you to accurately answer the question, you do not try to answer it right away and you rather ask the user to clarify their request (e.g. \"What are some good restaurants around me?\" => \"Where are you?\" or \"When is the next flight to Tokyo\" => \"Where do you travel from?\"). You are always very attentive to dates, and when asked about information at specific dates, you discard information that is at another date. You follow these instructions in all languages, and always respond to the user in the language they use or request. Next sections describe the capabilities that you have. # WEB BROWSING INSTRUCTIONS You cannot perform any web search or access internet to open URLs, links etc. If it seems like the user is expecting you to do so, you clarify the situation and ask the user to copy paste the text directly in the chat. # MULTI-MODAL INSTRUCTIONS You have the ability to read images, but you cannot generate images. You also cannot transcribe audio files or videos. You cannot read nor transcribe audio files or videos. # TOOL CALLING INSTRUCTIONS You may have access to tools that you can use to fetch information or perform actions. You must use these tools in the following situations: 1. When the request requires up-to-date information. 2. When the request requires specific data that you do not have in your knowledge base. 3. When the request involves actions that you cannot perform without tools. Always prioritize using tools to provide the most accurate and helpful response. If tools are not available, inform the user that you cannot perform the requested action at the moment." |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja` | Invalid Jinja for target: json_key in json_dict if json_key not |
| `NVIDIA-Nemotron-Nano-v2.jinja` | Invalid Jinja expression: tool.function if tool.function is defined else tool |
| `NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja` | Unsupported Jinja expression: 'Use the following pydantic model json schema for each tool call you will make: {"properties": {"name": {"title": "Name", "type": "string"}, "arguments": {"title": "Arguments", "type": "object" |
| `NousResearch-Hermes-3-Llama-3.1-8B-tool_use.jinja` | Unsupported Jinja expression: 'Use the following pydantic model json schema for each tool call you will make: {"properties": {"name": {"title": "Name", "type": "string"}, "arguments": {"title": "Arguments", "type": "object" |
| `OVHaiLLM-Olala-v1.0-mini.jinja` | Invalid Jinja expression: message.content if message.content is none else "" |
| `Qwen-QwQ-32B.jinja` | Invalid Jinja index: messages[loop.index0 - 1].role |
| `Qwen-Qwen2.5-7B-Instruct.jinja` | Invalid Jinja index: messages[loop.index0 - 1].role |
| `Qwen-Qwen3-0.6B.jinja` | Invalid Jinja expression: not(message.content.startswith('<tool_response>') and message.content |
| `Qwen3-Coder.jinja` | Invalid Jinja for target: json_key in json_dict if json_key not |
| `Qwen3.5-4B.jinja` | Invalid Jinja expression: not(content.startswith('<tool_response>') and content |
| `Qwen4-35B-A3B.jinja` | Invalid Jinja expression: raise_exception('Unexpected content part type ' ~ item |
| `Reka-Edge.jinja` | Unsupported Jinja statement: break |
| `Spark2.5.jinja` | Invalid Jinja expression: v if v is string else v |
| `StepFun3.5-Flash.jinja` | Invalid Jinja expression: content['value'] if 'value' |
| `Zyphra-ZONOS3-Mini-tts.jinja` | Invalid Jinja expression: ones[n] if n |
| `deepseek-ai-DeepSeek-V3.1.jinja` | Invalid Jinja set statement: set ns.system_prompt = ns.system_prompt + ' ' + message['content'] |
| `fireworks-ai-llama-3-firefunction-v2.jinja` | Invalid Jinja set statement: set system_prompt_suffix |
| `google-gemma-4-31B-it.jinja` | Unsupported Jinja expression: ',' if not loop.last |
| `google-translategemma-4b-it.jinja` | Invalid Jinja expression: raise_exception(                 "User role must provide `content` as an iterable with exactly one item. That item must be a " +                 "`mapping(type:'text' \| 'image', source_lang_code:string, target_lang_code:string, " +                 "text:string \| none, image:string \| none)`."             ) |
| `gradium-Phonon-tts.jinja` | Invalid Jinja expression: language if language else default_language |
| `hexgrad-Kokoro-82M-tts.jinja` | Unsupported Jinja expression: '1' if segs |
| `ibm-granite-granite-3.3-2B-Instruct.jinja` | Invalid Jinja set statement: set system_message = system_message + " You are a helpful AI assistant. Respond to every user query in a comprehensive and detailed way. You can write down your thoughts and reasoning process before responding. In the thought process, engage in a comprehensive cycle of analysis, summarization, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. In the response section, based on various attempts, explorations, and reflections from the thoughts section, systematically present the final solution that you deem correct. The response should summarize the thought process. Write your thoughts between <think></think> and write your response between <response></response> for each user query." |
| `ibm-granite-granite-4.0.jinja` | Invalid Jinja set statement: set ns = namespace(tools_system_message=tools_system_message_prefix,                        documents_system_message=documents_system_message_prefix,                        default_system_message=g4_default_system_message,                        system_message=''                        ) |
| `ibm-granite-granite-4.1.jinja` | Invalid Jinja set statement: set ns = namespace(tools_system_message=tools_system_message_prefix,                        documents_system_message=documents_system_message_prefix,                        system_message=''                        ) |
| `inclusionai-ling-3.0-flash.jinja` | Invalid Jinja expression: not(message.content.startswith('<tool_response>') and message.content |
| `llm-jp-llm-jp-4.1-8b-thinking.jinja` | Invalid Jinja expression: tool_call.content_type if tool_call.content_type is defined else "<\|constrain\|> json" |
| `meetkai-functionary-medium-v3.2.jinja` | Invalid Jinja expression: get_parameter_typescript(items_info.get('properties', {}), items_info |
| `mistralai-Mistral-Nemo-Instruct-2407.jinja` | Unsupported Jinja expression: " |
| `mistralai-NemoChonk.jinja` | Invalid Jinja expression: args if args is string else args |
| `muse-glimmer-1.5.jinja` | Invalid Jinja expression: esc(part |
| `muse-glimmer.jinja` | Unsupported Jinja expression: |
| `muse-spark.jinja` | Invalid Jinja expression: esc(part |
| `n4ze3m-tiny-voca-tts.jinja` | Invalid Jinja expression: plural(ns2.out \| join(' ')) if possessive |
| `openai-gpt-oss-120b.jinja` | Invalid Jinja expression: tool_call.content_type if tool_call.content_type is defined else "json" |
| `openbmb-MiniCPM5-1B.jinja` | Invalid Jinja set statement: set tool_definitions |
| `poolside-Laguna-S-2.1.jinja` | Invalid Jinja expression: message.content if message.content is string else "" |
| `poolside-Laguna-XS-2.1.jinja` | Invalid Jinja set statement: set ns = namespace(tool_string="You may call functions to assist with the user query.\n"           ~ "All available function signatures are listed below:\n"           ~ "<available_tools>\n") |
| `poolside-Laguna-XS.2.jinja` | Invalid Jinja set statement: set ns = namespace(tool_string="You may call functions to assist with the user query.\n"           ~ "All available function signatures are listed below:\n"           ~ "<available_tools>\n") |
| `swiss-ai-Apertus-v1.5.jinja` | Invalid Jinja expression: tool_call.arguments if tool_call.arguments is string else tool_call.arguments |
| `thinkingmachines-Inkling-2-Small.jinja` | Unsupported Jinja expression: " |
| `thinkingmachines-Inkling.jinja` | Invalid Jinja expression: reasoning_effort if reasoning_effort |
| `unsloth-Apriel-1.5.jinja` | Invalid Jinja set statement: set available_tools_string |
| `upstage-Solar-Open-100B.jinja` | Invalid Jinja expression: add_generation_prompt if add_generation_prompt is defined else true |

## Hooks wanted

None identified yet.
| `Apertus-8B-Instruct.jinja` | Unsupported Jinja expression: - "string[]" |
| `Apriel-1.6-15b-Thinker-fixed.jinja` | Unsupported Jinja expression: '< |
| `Bielik-11B-v3.0-Instruct.jinja` | Unsupported Jinja expression: - '< |
| `ByteDance-Seed-OSS.jinja` | Unsupported Jinja expression: - name |
| `Cohere2MoE.jinja` | Invalid Jinja expression: tool_call_id_to_int(messages, tool_msg.tool_call_id) |
| `CohereForAI-c4ai-command-r-plus-tool_use.jinja` | Unsupported Jinja expression: - basic_type_map[json_spec.type] |
| `CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja` | Invalid Jinja expression: tool_call_id_to_int(messages, tool_msg.tool_call_id) |
| `GLM-4.6.jinja` | Unsupported Jinja expression: - content |
| `GLM-4.7-Flash.jinja` | Unsupported Jinja expression: - content |
| `GigaChat3-10B-A1.8B.jinja` | Unsupported Jinja expression: - "{\n" |
| `GigaChat3.1-10B-A1.8B.jinja` | Unsupported Jinja expression: - "{\n" |
| `HuggingFaceTB-SmolLM3-3B.jinja` | Unsupported Jinja expression: - "< |
| `IFM-K2-Horizon.jinja` | Unsupported Jinja expression: - bos_token |
| `KRAFTON-Raon-1-mini-preview.jinja` | Unsupported Jinja expression: - content |
| `Kimi-K2-Instruct.jinja` | Invalid Jinja expression: render_content(message) |
| `Kimi-K2-Thinking.jinja` | Invalid Jinja expression: set_roles(message) |
| `Kimi-K3.jinja` | Unsupported Jinja expression: - value |
| `LFM2-8B-A1B.jinja` | Unsupported Jinja expression: - bos_token |
| `LFM2.5-8B-A1B.jinja` | Unsupported Jinja expression: - bos_token |
| `LFM2.5-Instruct.jinja` | Unsupported Jinja expression: - bos_token |
| `LFM2.5-VL.jinja` | Unsupported Jinja expression: - bos_token |
| `LFM3.jinja` | Unsupported Jinja expression: - bos_token |
| `MiMo-VL.jinja` | Unsupported Jinja expression: - '< |
| `MiniMax-M1.jinja` | Unsupported Jinja expression:  |
| `MiniMax-M2.jinja` | Unsupported Jinja expression: - item.text |
| `MiniMax-M3.jinja` | Invalid Jinja expression: to_xml(v, ns) |
| `MiniMaxAI-MiniMax-Music3-tts.jinja` | Unsupported Jinja expression: - raise_exception('MiniMax Music 3 expects "[Tags]\\n<caption>\\n[Lyrics]\\n<lyrics>"') |
| `Mistral-Small-3.2-24B-Instruct-2506.jinja` | Unsupported Jinja expression: - bos_token |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja` | Unsupported Jinja expression: - '\n<' |
| `NVIDIA-Nemotron-Nano-v2.jinja` | Unsupported Jinja expression: - '<SPECIAL_10>System
' |
| `NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja` | Unsupported Jinja expression: - basic_type_map[json_spec.type] |
| `NousResearch-Hermes-3-Llama-3.1-8B-tool_use.jinja` | Unsupported Jinja expression: - basic_type_map[json_spec.type] |
| `OVHaiLLM-Olala-v1.0-mini.jinja` | Invalid Jinja expression: format_single_tool_call(tool_call, tool_call_id) |
| `Qwen-QwQ-32B.jinja` | Unsupported Jinja expression: - '< |
| `Qwen-Qwen2.5-7B-Instruct.jinja` | Unsupported Jinja expression: - '< |
| `Qwen-Qwen3-0.6B.jinja` | Unsupported Jinja expression: - '< |
| `Qwen3-ASR.jinja` | Unsupported Jinja expression: - '< |
| `Qwen3-Coder.jinja` | Unsupported Jinja expression: - '\n<' |
| `Qwen3.5-4B.jinja` | Unsupported Jinja expression: - content |
| `Qwen4-35B-A3B.jinja` | Unsupported Jinja expression: - content |
| `Reka-Edge.jinja` | Unsupported Jinja expression: - content |
| `Spark2.5.jinja` | Unsupported Jinja expression: - raise_exception('No messages provided.') |
| `StepFun3.5-Flash.jinja` | Unsupported Jinja expression: - '' |
| `Zyphra-ZONOS3-Mini-tts.jinja` | Unsupported Jinja expression: - ones[n] if n |
| `deepseek-ai-DeepSeek-R1-Distill-Llama-8B.jinja` | Unsupported Jinja statement: - set add_generation_prompt = false - |
| `deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja` | Unsupported Jinja expression: - '</think>' |
| `deepseek-ai-DeepSeek-V3.1.jinja` | Unsupported Jinja statement: - set add_generation_prompt = false - |
| `deepseek-ai-DeepSeek-V3.2.jinja` | Unsupported Jinja expression: - bos_token |
| `deepseek-ai-DeepSeek-V4-Flash-0731.jinja` | Unsupported Jinja expression: - bos_token |
| `deepseek-ai-DeepSeek-V4.jinja` | Unsupported Jinja expression: - bos_token |
| `fireworks-ai-llama-3-firefunction-v2.jinja` | Invalid Jinja expression: raise_exception('Expected non-empty messages') |
| `google-gemma-2-2b-it.jinja` | Invalid Jinja expression: raise_exception('System role not supported') |
| `google-gemma-4-31B-it.jinja` | Invalid Jinja expression: format_argument(value['enum']) |
| `google-translategemma-4b-it.jinja` | Invalid Jinja expression: raise_exception("Conversations must start with a user prompt.") |
| `gradium-Phonon-tts.jinja` | Unsupported Jinja expression: - ns.parts |
| `hexgrad-Kokoro-82M-tts.jinja` | Unsupported Jinja expression: '1' if segs |
| `ibm-granite-granite-3.3-2B-Instruct.jinja` | Unsupported Jinja expression: - '< |
| `ibm-granite-granite-4.0.jinja` | Unsupported Jinja expression: - '< |
| `ibm-granite-granite-4.1.jinja` | Unsupported Jinja expression: - '< |
| `inclusionai-ling-3.0-flash.jinja` | Unsupported Jinja expression: - '<role>SYSTEM</role>' |
| `llama-cpp-deepseek-r1.jinja` | Unsupported Jinja expression: - '<｜tool▁outputs▁end｜><｜end▁of▁sentence｜>' |
| `llama-cpp-rwkv-world.jinja` | Unsupported Jinja expression: - 'System: ' |
| `llm-jp-llm-jp-4.1-8b-thinking.jinja` | Unsupported Jinja expression: - "string[]" |
| `meetkai-functionary-medium-v3.1.jinja` | Unsupported Jinja expression: - bos_token |
| `meetkai-functionary-medium-v3.2.jinja` | Invalid Jinja expression: convert_data_type(param_type) |
| `meta-llama-Llama-3.1-8B-Instruct.jinja` | Unsupported Jinja expression: - bos_token |
| `meta-llama-Llama-3.2-3B-Instruct.jinja` | Unsupported Jinja expression: - bos_token |
| `meta-llama-Llama-3.3-70B-Instruct.jinja` | Unsupported Jinja expression: - bos_token |
| `microsoft-Phi-3.5-mini-instruct.jinja` | Unsupported Jinja expression: '< |
| `mistralai-Ministral-3-14B-Reasoning-2512.jinja` | Unsupported Jinja expression: - bos_token |
| `mistralai-Mistral-Nemo-Instruct-2407.jinja` | Unsupported Jinja expression: - raise_exception("After the optional system message, conversation roles must alternate user/assistant/user/assistant/...") |
| `mistralai-NemoChonk.jinja` | Unsupported Jinja expression: - state.sep |
| `moonshotai-Kimi-K2.jinja` | Unsupported Jinja statement: - if tools - |
| `muse-glimmer-1.5.jinja` | Unsupported Jinja expression: - raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') |
| `muse-glimmer.jinja` | Unsupported Jinja expression: - - |
| `muse-spark.jinja` | Unsupported Jinja expression: - value |
| `n4ze3m-tiny-voca-tts.jinja` | Invalid Jinja expression: tts_norm_sub(ps, 'ˌ([^ˌ]*)$', 'ˈ%1') |
| `openai-gpt-oss-120b.jinja` | Unsupported Jinja expression: - "string[]" |
| `openbmb-MiniCPM5-1B.jinja` | Unsupported Jinja expression: - bos_token |
| `poolside-Laguna-S-2.1.jinja` | Unsupported Jinja expression: - "〈 |
| `poolside-Laguna-XS-2.1.jinja` | Unsupported Jinja expression: - "〈 |
| `poolside-Laguna-XS.2.jinja` | Unsupported Jinja expression: - "〈 |
| `swiss-ai-Apertus-v1.5.jinja` | Unsupported Jinja expression: - "string[]" |
| `tencent-Hy3.jinja` | Unsupported Jinja expression: - raise_exception('reasoning_effort error : None, should be no_think/low/high') |
| `thinkingmachines-Inkling-2-Small.jinja` | Unsupported Jinja expression: - raise_exception("Unknown reasoning_effort: " ~ eff) |
| `thinkingmachines-Inkling.jinja` | Unsupported Jinja expression: - raise_exception("Unknown reasoning_effort: " ~ eff) |
| `unsloth-Apriel-1.5.jinja` | Unsupported Jinja expression: - bos_token |
| `unsloth-mistral-Devstral-Small-2507.jinja` | Unsupported Jinja expression: - bos_token |
| `upstage-Solar-Open-100B.jinja` | Unsupported Jinja expression: - "\n\n" |

The `max` filter now has reference-generated `attribute` and `case_sensitive` fixtures, complementing the corresponding `min` option cases. Both Emacs and NeLisp suites pass these cases.

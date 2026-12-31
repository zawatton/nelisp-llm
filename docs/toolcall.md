# Tool-call parser port

This work targets llama.cpp b13726. New Lisp files carry the requested MIT
port notice. The public entry points are `nl-llm-toolcall-parser`,
`nl-llm-toolcall-parse`, `nl-llm-toolcall-trigger-words`,
`nl-llm-toolcall-grammar`, and `nl-llm-toolcall-delta`; PEG primitives live in
`nl-llm-peg.el`. For `continue_final_message`, the parser plist can provide
`:continue-final-message` (`:content` or `:reasoning`),
`:continuation-content`, and `:continuation-reasoning` to reconstruct the
prefilled assistant state before parsing the generated suffix.

## Current implementation

The PEG core has literal/token, sequence, ordered choice, repetition,
optional, positive/negative lookahead, any character, character classes,
space, until/through delimiters, start/end, tags, atomic parsing, named rule
references, token text sets, quoted strings and JSON values. Results distinguish `success`,
`fail`, and `need-more`, and tagged
nodes carry source offsets, text and child nodes. It does not yet port the full
reference builder/arena API. It exposes direct parser values rather than C++
arena IDs. The schema wrapper delegates parsing and supports `const`, `enum`,
and several primitive type grammars; broader schema grammar generation is still incomplete.
Token ID lookup is provided by the caller's `nl-llm-peg-token-id-map`.

Tool parsing currently recognizes ordinary JSON calls, OpenAI `tool_calls`,
function-name keys in JSON, Command7 action arrays, Cohere `Action:` JSON code
blocks, `<tool_call>` / `<function=name>` wrappers with
`<parameter=...>` arguments, Harmony `to=...` headers, `[TOOL_CALLS]` markers,
DeepSeek DSML `function_calls`/`invoke` blocks, LFM2 bracketed Python-style calls,
Kimi K2 `tool_calls_section` wrappers with `functions.name:index` identities,
Functionary v3.2 `>>>recipient` calls, Harmony XML constrained recipient calls,
Python keyword calls, and
common think/channel wrappers, Inkling 1/2 block and JSON tool-call markers, Ministral 3 alternate reasoning terminators, and K2 Horizon XML/JSON sections. JSON arguments are
decoded when complete. Incomplete marker suffixes are withheld from partial
content; the test checks every character prefix of a tagged call and verifies
that concatenated content, reasoning and argument deltas reproduce the final
parse.
CoHere2 MoE is detected from its `<|START_TEXT|>` and `<|START_ACTION|>` template
markers; its forced-think content and JSON action paths use the b13726 marker
boundaries and action-array call identities.
Muse Glimmer/Spark recipient turns now distinguish `self` reasoning from
`commentary` and `user` content using `<|eom|>` boundaries.

`nl-llm-toolcall-grammar` emits call-forcing GBNF for Command7, tagged, Harmony, Python,
JSON, `[TOOL_CALLS]`, Qwen3 JSON wrapper, Qwen3 coder parameter-tag,
DeepSeek DSML invoke, LFM2 list, Kimi K2 section/call, and Inkling JSON block formats. With `:tools`,
its name rule is limited to declared names; Qwen3 coder
also limits parameter names from `properties`. The b13726 GBNF validator
accepted valid samples for these formats and rejected ordinary assistant prose
for the original five. Parameter schemas are not fully embedded in grammar.

This is a first slice, not complete parity with common/chat. The table below
records the reference outcome and the current local outcome. `Match` means the
named behavior is exercised locally. `Open` names a concrete remaining
difference. The reference status comes from the generated b13726 test outputs
in `test/fixtures/`; the fixture generator runs the reference binaries rather
than writing expected output by hand.

| # | Hand-chosen case from b13726 tests/options/headers | Reference | Local |
|---:|---|---|---|
| 01 | Plain assistant content, no markers (`test-chat-peg-parser`, native) | Pass | Match |
| 02 | `<think>...</think>` reasoning and following content | Pass | Match; 5,000 repeated reasoning tags check linear segment collection |
| 03 | Reasoning format disabled preserves tags | Pass | Match |
| 04 | Empty closed reasoning block | Pass | Match |
| 05 | Content after an open reasoning block | Pass | Match |
| 06 | JSON `{name, arguments}` function call | Pass | Match |
| 07 | OpenAI `tool_calls` array with call id | Pass | Match |
| 08 | JSON function-name-as-key object | Pass | Match |
| 09 | `<tool_call>name {JSON}</tool_call>` | Pass | Match |
| 10 | Nested `<function=name>` inside `<tool_call>` | Pass | Match |
| 11 | `<parameter=key>value</parameter>` values | Pass | Match |
| 12 | Harmony `assistant to=python` plus `<|call|>` | Pass | Match |
| 13 | `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` and Mistral `[TOOL_CALLS][{name,arguments,id}]` | Pass | Both marker forms parse with the reference field mappings |
| 14 | MiniCPM5 `<function name="…"><param name="…">…</param></function>` | Pass | Empty args, typed JSON parameters and CDATA string values match the b13726 PEG output; a generated 10,000-parameter call checks argument order and scale |
| 15 | GigaChat v3 message header plus `function call` JSON block | Pass | Call identity, arguments, leading content and no-call output match b13726 |
| 16 | Apertus 1.5 `<|tools_prefix|>` array, reasoning block and optional suffix | Pass | Parallel and single calls, missing suffix, content and reasoning match b13726 |
| 17 | Python `name(query='cats', page=2)` arguments | Pass | Match; a generated 5,000-keyword call checks order after linear collection |
| 18 | Every prefix of a tagged call, streamed deltas | Pass | Match |
| 19 | PEG literal prefix ending before the full literal | Pass | Match |
| 20 | PEG choice backtracking after a partial first branch | Pass | Match: first non-failing branch retains `need-more` |
| 21 | PEG `until` with multiple delimiters | Pass | Match |
| 22 | PEG `through(content, branches, optional)` | Pass | Match for ordered delimiter/rest branches and optional end-of-input |
| 23 | PEG `permute` parser fields in any order | Pass | Match for up to six fields; larger inputs follow the reference sequence fallback |
| 24 | PEG named recursive rule reference | Pass | Match for caller-defined recursive references and rule AST nodes |
| 25 | PEG trigger rule and lazy grammar generation | Pass | Literal, token, and mixed starts use the generated Aho-Corasick scanner. Duplicate scanning starts and mixing scanning with plain trigger rules are rejected, matching b13726 `peg-parser.cpp` errors |
| 26 | PEG token ID registered in the builder | Pass | Match: host alist/hash table resolves special token strings; unmatched text stays literal |
| 27 | PEG negated token set | Pass | Character sets and explicit token-ID negation; grammar matches b13726 |
| 28 | PEG JSON string escaping and Unicode | Pass | Match for JSON library-supported strings |
| 29 | PEG JSON array with nested object | Pass | Match for complete JSON values |
| 30 | PEG incomplete JSON object prefix | Pass | Match for nested JSON rule nodes, repaired root value and reference AST counts across all 17 generated complete/partial JSON cases |
| 31 | PEG partial number at end of stream | Pass | Match: 17 generated JSON cases pin ambiguous number prefixes to `need-more` |
| 32 | PEG single-quoted Python string | Pass | Match for Python keyword-call argument values |
| 33 | PEG Python `True`, `False`, and `None` | Pass | Recursive Python dict/list/string/number/bool/None rules match 528 b13726 cases: 16 fixed cases and 512 broad random values over 16 printed seeds, including nested shapes, truncation, and invalid input |
| 34 | PEG schema-required object property | Pass | Match for declared JSON tool schemas |
| 35 | PEG schema enum and numeric bounds | Pass | Match for declared JSON tool schemas |
| 36 | PEG invalid UTF-8 consumed and recorded | Pass | Match: unibyte byte runs become replacements and propagate to tagged AST nodes |
| 37 | Qwen3 coder tool call with declared parameters | Pass | Match for parameter tags, declared parameter-name grammar, and supported schema checks |
| 38 | Qwen3 non-coder tool call | Pass | Match for the JSON call wrapper and call-forcing grammar |
| 39 | Command7 parser output comparison | Pass | Action arrays preserve each call ID, name and parameter object; reasoning and response markers are mapped, including parallel calls |
| 40 | Prefix-colliding tool names | Pass | Match: names are bounded by wrapper delimiters and compared exactly |
| 41 | Tagged arguments containing a quote and 5,000-parameter scale | Pass | Quoted and unquoted values retain their source text; generated parameter tags check key/value ordering after single-pass collection |
| 42 | Tagged argument containing embedded `</think>` text | Pass | Match inside quoted JSON arguments |
| 43 | Tagged argument containing embedded `<tool_call>` text | Pass | Match inside quoted JSON arguments with nested close tags |
| 44 | Multiple tool calls in one `<tool_call>` block | Pass | Match for repeated nested `<function=...>` blocks |
| 45 | Calls with required/optional parameters | Pass | Match for required and optional JSON object properties |
| 46 | Empty-argument call | Pass | Match for JSON/tagged wrappers with empty body |
| 47 | Unknown tool name | Pass | Match when `:tools` declares the allowed names |
| 48 | Required tool choice | Pass | Match in generated call-forcing grammar; parse results do not require a call |
| 49 | No tool choice | Pass | Match: calls are parsed by default |
| 50 | Parallel tool calls disabled | Pass | Match: only the first call is returned when `:parallel-tool-calls` is nil |
| 51 | Parallel JSON calls in an array | Pass | Match for a JSON array of named call objects |
| 52 | Parallel `[TOOL_CALLS]` markers | Pass | Match for repeated marker sections |
| 53 | `<arg_key>...</arg_key><arg_value>...</arg_value>` | Pass | Match |
| 54 | XML `<invoke name=...>` tool syntax | Pass | Match for child-tag arguments |
| 55 | XML typed arguments and arrays | Pass | Match for JSON scalar and array values inside parameter tags |
| 56 | MiniMax `</mm:think>` reasoning close | Pass | Match for paired `<mm:think>` tags |
| 57 | `<|START_THINKING|>...<|END_THINKING|>` | Pass | Match |
| 58 | `<|START_TEXT|>...<|END_TEXT|>` | Pass | Match |
| 59 | `<|channel|>analysis<|message|>...<|end|>` | Pass | Match |
| 60 | Content channel followed by final channel | Pass | Match for final channel wrapper |
| 61 | Mistral `[TOOL_CALLS][{...}]` array wrapper | Pass | Match through JSON array scanning |
| 62 | Mistral call ID with leading zeroes | Pass | Match: explicit ID text is preserved |
| 63 | Partial Python call and arguments streamed token by token | Pass | Match |
| 64 | DeepSeek DSML invoke with typed parameters and `<think>` reasoning, including two parallel invokes in one block | Pass | Match; reference PEG fixture checks both names and input end offset |
| 65 | `<think>reason</think>` followed by a newline and content | Pass | Match; reference PEG fixture checks consumed whitespace and both output fields |
| 66 | DSML single and parallel call prefixes streamed character by character | Pass | Match; concatenated local deltas equal the fixture-checked final parse |
| 67 | LFM2 `<|tool_call_start|>[name(args)]` | Pass | Match; b13726 `python_style_tool_calls` fixture checks status, end, name, and JSON arguments |
| 68 | LFM2 parallel bracket list with integer and string arguments | Pass | Match; b13726 fixture checks both calls, arguments, status, and end offset |
| 69 | LFM2 single and parallel calls streamed at every character prefix | Pass | Match; concatenated deltas reproduce fixture-checked names and argument JSON |
| 70 | LFM2 nested Python booleans/nulls in dict/list arguments | Pass | Match: Python `True`/`False`/`None` tokens are normalized outside quoted strings before parsing nested JSON values |
| 71 | Kimi K2 section with one `functions.name:index` call and JSON object arguments | Pass | Match: reference `common_chat_peg_builder` fixture checks end offset, call name, ID, and exact raw argument text |
| 72 | Kimi K2 section with two calls and distinct numeric suffixes | Pass | Match: reference fixture checks both calls, IDs, and raw argument text in order |
| 73 | Kimi K2 output streamed at every character prefix | Pass | Match: section content is withheld until complete; accumulated content and raw argument deltas equal the reference fixture parse |
| 74 | Kimi K2 partial unclosed reasoning with `{"arg1": ` arguments (`test-chat.cpp`, partial tool call) | Pass | Match: call ID and raw JSON prefix are returned while reasoning is extracted and marker text is withheld |
| 75 | Token-ID then literal-character lazy trigger scanner (`test-gbnf-generation.cpp`, “scanning grammar lets other named tokens through”) | Pass | Match: generated `trigger`, `trigger-01`, and `tool-rest` rules are compared with a b13726 GBNF fixture |
| 76 | Token-only lazy trigger scanner | Pass | Match: generated `trigger` and `tool-rest` rules are compared with a b13726 library experiment fixture |
| 77 | Token-ID plus two-character lazy trigger start | Pass | Match: generated scanner states and fallback rules are compared with a b13726 library experiment fixture |
| 78 | Two token-prefixed trigger rules in one lazy grammar | Pass | Match: both rest branches, trie state numbers, and fallback rules are compared with a b13726 library experiment fixture |
| 79 | Two-token trigger start and token-only fallback | Pass | Match: the token set is serialized with the reference negative-token grammar and compared with a b13726 fixture |
| 80 | Multi-symbol token prefix falls back to a second trigger prefix | Pass | Match: token sequence failure links and resulting rest branches are compared with b13726 |
| 81 | Trigger words preserve registered token spelling | Pass | Match: token text resolved through the caller vocabulary remains available on the PEG node |
| 82 | Malformed JSON array child (`[nullx]`, randomized shape 3) | Pass | Both parsers return `fail`, end 0, and no reachable AST nodes |
| 83 | Mismatched nested JSON delimiters (`[[-217,-165}]]`, randomized shape 5) | Pass | Both parsers return `fail`, end 0, and no reachable AST nodes |
| 84 | Malformed JSON object value (`{\"kp0\":x457}`, randomized shape 4) | Pass | Both parsers return `fail`, end 0, and no reachable AST nodes |
| 85 | Incomplete nested JSON object (`{\"kl2\":{},\"kr1\":{\"kz0\":false},`, randomized shape 2) | Pass | Both parsers return `need-more`, end 30, and 12 reachable nodes, including the empty partial key |
| 86 | Python quote conversion fixtures (escaped apostrophes, embedded double quotes, backslashes, newlines, mixed quotes) | Pass | A character-by-character port matches all seven outputs from `test-chat-auto-parser.cpp` |
| 87 | Python quote conversion randomized inputs (16 seeds × 64 cases, eight shapes) | Pass | 1,024 output strings from the reference test helper match byte for byte |
| 88 | Cohere `Action:` JSON code block (single `tool_name`/`parameters` call, `test-chat.cpp`) | Pass | Content, empty ID, tool name, and argument object match a fixture generated through b13726 `standard_json_tools` |
| 89 | Every character prefix of a Cohere markdown action block | Pass | Accumulated content, reasoning, and argument deltas equal the final parse |
| 90 | Mistral `[TOOL_CALLS]` JSON array (reference ID, name, and arguments) | Pass | Fields match a fixture generated with b13726 `standard_json_tools`; every prefix reconstructs the final parse |
| 91 | GPT-OSS recipient in role and channel headers (`test-chat.cpp`) | Pass | `functions.` is removed from the tool name, both header forms keep deltas append-only at every prefix, and declared names with spaces remain intact. Stress cases check the last name in 150,000-tool tables for the direct Harmony and GPT-OSS recipient forms |
| 92 | Inkling 1/2 header, thinking/text blocks, JSON calls, and parallel call blocks (`test-chat.cpp`) | Pass | Five outputs from a b13726 PEG builder compare content, reasoning, names and arguments; required/none choices and every-prefix deltas are also checked |
| 93 | Ministral 3 `[THINK]` ending at `[/THINK]` or `[TOOL_CALLS]` (`test-chat.cpp`) | Pass | Four outputs from a b13726 PEG builder compare open/closed reasoning and marked calls; every-prefix deltas match the final result |
| 94 | K2 Horizon `<ifm|tool_calls>` XML/JSON and thinking blocks (`test-chat.cpp`) | Pass | Four outputs from a b13726 PEG builder compare content, reasoning, names and arguments; every-prefix deltas match; a generated 5,000-parameter XML call checks order |
| 95 | Kimi K3 XTML response, implicit think body, typed argument and partial think (`test-chat.cpp`) | Pass | Three outputs from a b13726 PEG builder compare response content, reasoning and integer arguments; a generated 5,000-parameter call checks order |
| 96 | Ling 3 open thinking, close marker, tagged calls, parallel calls and stop marker (`test-chat.cpp`) | Pass | Five outputs from a b13726 PEG builder compare content, reasoning, and argument objects |
| 97 | DeepSeek V3.2 forced-open thinking, content and DSML blocks (`test-chat.cpp`) | Pass | Five outputs from a b13726 PEG builder compare content, reasoning and typed arguments; every-prefix deltas match |
| 98 | DeepSeek V4 DSML `tool_calls`, content, reasoning and parallel invokes (`test-chat.cpp`) | Pass | Five outputs from a b13726 PEG builder plus the non-thinking content path compare content, reasoning and typed arguments |
| 99 | DeepSeek V4.1 leading-space `calls`/`invoke`/`parameter` tags (`test-chat.cpp`) | Pass | Five outputs from a b13726 PEG builder compare content, reasoning and typed arguments |
| 100 | Gemma 4 `<|channel>thought` and `<|tool_call>` dictionary syntax (`common/parsers/gemma4.cpp`) | Pass | Stress cases check lookup of the last declared name in a 150,000-tool table and order in a generated 5,000-property object after linear map conversion. 1,085 b13726 PEG-builder cases, including fixed cases from the Gemma block in `test-chat.cpp`, compare content, reasoning, and arguments for simple, parallel, scalar, nested, empty-container, schema-shaped, and empty-channel calls, including declared tool names with spaces, slashes, and Unicode, and rejecting whitespace between a tool name and its argument object. Other cases cover unquoted keys containing whitespace and commas, duplicate keys, empty and unterminated quoted keys falling through to the reference's unquoted key alternative, bare non-JSON strings rejected as tool arguments, malformed or incomplete tool-call wrappers that fail the reference parser, and valid/invalid JSON-number boundary forms. The 1,024 generated calls span 16 printed seeds and 12 shapes. Content, reasoning and nested argument JSON deltas pass every-prefix comparison. Required/none choices are tested. Required and optional object fields, arrays with and without item schemas, additional properties, source key spellings, shaped `anyOf`/`oneOf` alternatives, `type` arrays, single-child and merged-object `allOf`, plus integer range intersections, fixed-length tuple `items`/`prefixItems`, and local recursive `$ref` through object and array pointer paths shape the call grammar; `items` takes precedence over `prefixItems`. Other multi-child `allOf` uses the empty-object fallback; supported string lengths, formats, and patterns produce their b13726 grammar. Schema properties take precedence over `oneOf`/`anyOf` and `allOf`, matching the b13726 schema builder. Both content and reasoning continuation prefixes and their deltas match the b13726 prefill output |
| 101 | Functionary v3.2 `>>>recipient` content and JSON tool output (`common/parsers/functionary-v3-2.cpp`, `test-chat.cpp`) | Pass | A separate stress case parses a partial recipient prefix against 150,000 declarations without constructing a vocabulary-sized regexp. 1,024 broad deterministic b13726 PEG-builder cases plus thirteen fixed cases compare content, call counts, every call name, and nested argument values across six declared tools, including names with spaces and Unicode; seeds: 833697574, 270544960, 1592594996, 2130750037, 195936478, 324508639, 610839776, 3735928559, 826366246, 655894552, 2882400001, 1985229328, 4207869677, 3221344269, 2416832525, 1806154430. Fixed cases include invalid recipient failure, names with spaces and Unicode, trailing space rejected before the argument newline, unknown and malformed recipient lines rejected, content with JSON-shaped text, and nonparallel content followed by two calls, which the reference rejects. Tool-only output retains the reference's one-or-more calls even with `parallel_tool_calls=false`; the call-forcing grammar emits the repeated recipient/object form. Required, none, named-tool, and trigger-string checks pass. The generated grammar starts after the reference `>>>` generation prefix; content continuation and every-prefix deltas match the b13726 prefill case. A stream test also compares all prefixes of a direct call and concatenated mixed-content calls with their final parse, including partial `all` and `>>>` headers. Trigger matching belongs to its separate matcher task |
| 102 | Muse analysis/commentary/final channels and ATEM tool calls (`common/parsers/muse.cpp`) | Pass | Eight fixed b13726 PEG fixtures plus 192 generated calls across twelve printed seeds compare reasoning, final content, call IDs, argument values, parallel calls, and tool-like markup retained as content. Generated shapes vary one to three calls, four preambles, zero to four uniquely named parameters in shuffled order, and numeric, boolean, null, string, array, and object JSON values; names include spaces and Unicode. A generated 10,000-parameter call checks preserved argument order after single-pass accumulation. Parallel stream deltas reconstruct calls at every prefix; grammar checks cover declared and selected tool names, `none`, and one-call versus repeated-call bounds for nonparallel and parallel settings. A separate stress case checks the last declared name in a 150,000-tool table. Content and reasoning continuation prefixes and deltas match b13726 prefill output |
| 103 | LLM-jp Harmony spaces after special tokens and recipient calls (`common/parsers/llm-jp-harmony.cpp`, `test-chat.cpp`) | Pass | 664 b13726 PEG-builder outputs compare analysis/final content, role-header calls, channel-header calls, names with spaces and Unicode, `<|end|>`-separated parallel calls, and incomplete analysis messages. Another 512 generated calls across sixteen printed seeds and twelve shapes vary recipient order, declared and unknown names, constraints, valid integer and nested JSON arguments, analysis/final continuations, final-body literal call-like text, and a call followed by a final message (which b13726 rejects). Fourteen fixed reference inputs cover unfinished JSON objects, a dangling `<|end|>`, wrong property types, missing required properties, non-object JSON roots, empty objects, and default extra-key behavior. The 128 generated incomplete bodies span eight shapes, including empty, whitespace/newlines, JSON-like text, embedded header markers, a tool header, and unfinished containers; seeds: 833697574, 270544960, 1592594996, 2130750037. The additional content case confirms that the one optional space after `<|message|>` is consumed while a second leading space survives. The grammar includes both spaced recipient routes and parallel message boundaries; output prefixes reconstruct arguments. Required single-call grammar, `none` producing no grammar, and named-tool filtering are checked. Content and reasoning continuation prefixes and deltas match the b13726 prefill output. LLM-jp tool-call deltas are deferred until a complete parse: the reference rejects a call followed by a final message, so emitting a partial call earlier would make append-only deltas unable to reconstruct the final parse |
| 104 | TranslateGemma model-turn content (`common/parsers/translate-gemma.cpp`) | Pass | Two b13726 PEG-builder outputs compare the model-turn text; the dialect has no reasoning or tool-call format |
| 105 | MiniMax M3 namespaced XML calls and `<mm:think>` (`common/parsers/minimax-m3.cpp`, `test-chat.cpp`) | Pass | Generated 5,000-parameter and nested 5,000-property calls check ordering and linear collection. Twenty-two b13726 PEG-builder fixtures cover every stateless M3 case in `test-chat.cpp`, including content, reasoning, scalar and mixed required/optional arguments, empty calls, negative and decimal numbers, booleans, nested objects and arrays, all union branches, empty reasoning, and parallel calls. Another 1,000 seeded calls across ten input shapes cover values, unions, arrays, nested objects, string-looking numbers and empty arrays. Twelve further fixtures compare string eligibility for type, const, enum, union, `allOf`, and local `$ref` schemas directly with b13726 `common_chat_schema::may_be_string()`. Local tests cover trigger/recursive XML grammar rules and every-prefix parallel stream deltas. Content and reasoning continuation prefixes and deltas match b13726 prefill output. Required nonparallel grammar now forces exactly one invoke, matching `tool_calls` in the b13726 builder |
| 106 | CoHere2 MoE thinking, text and action wrappers (`common/parsers/cohere2moe.cpp`, `test-chat.cpp`) | Pass | Four b13726 PEG-builder cases compare content, reasoning, empty thinking, single and parallel action calls; every-prefix deltas reconstruct the parallel result |
| 107 | Muse Glimmer/Spark recipient content, reasoning, ATEM calls, and constrained grammar (`common/parsers/muse.cpp`, `test-chat.cpp`) | Pass | Six b13726 PEG-builder outputs compare user content, reasoning, commentary/final content, single and parallel ATEM invokes, and quoted ATEM-looking reasoning text; recipient plus ATEM call grammar uses the reference generation prefix, and every-prefix content/reasoning/argument deltas reconstruct a call |
| 108 | PEG schema wrapper parse delegation (`common/peg-parser.cpp`, `test-chat-peg-parser.cpp`) | Pass | `nl-llm-peg-schema` stores name/schema/raw metadata and delegates parse results to its child, matching all six b13726 schema-wrapper fixture inputs, including schema-invalid JSON |
| 109 | PEG schema constants, enums, primitive types, unions, strings, objects, arrays, refs, and patterns (`common/json-schema-to-grammar.cpp`) | Partial | One hundred thirty-seven hand-chosen b13726 grammar and error fixtures plus 320 seeded grammar cases across all 75 schema shapes match constants, boolean `true`, non-empty enums and anyOf/oneOf alternatives, exact primitive dependencies, bounded integer ranges, string lengths/formats/patterns, integer and structural `type` arrays, required and optional object properties, repeated, nested, and tuple arrays, `allOf` intersections and fallbacks, `additionalProperties` true/false/schema forms, and local `$ref` targets including recursive objects, array indices, and empty pointer segments. Integer bounds fold fractional and exclusive limits with b13726 floor/ceiling rules. `anyOf` and `oneOf` precede `type` arrays when `properties` is absent, as in b13726; invalid empty type arrays, non-string union members, scalar and unrecognized string types, empty enums, empty alternatives, non-object `properties`, invalid `additionalProperties`, invalid array counts, invalid string pattern/format types, invalid string length counts, invalid integer bound types, and malformed, unsupported, missing, scalar-traversal, and out-of-range `$ref` targets match reference-generated errors. `const` and `enum` retain precedence over unrecognized type names, and shadowed exclusive bounds are ignored when the corresponding inclusive bound is present. Counts use the reference's signed 32-bit conversion before validation. `required` is used only when an array, non-string entries are ignored, and unknown names do not make properties required. Nested property, type-array, and allOf/anyOf descendant errors retain their JSON pointer paths, including false-schema siblings in object intersections. Empty numeric ranges from `allOf` match the b13726 error. Untyped object and array schemas take precedence over malformed string-format keywords, matching the reference node selection. Array pointer selectors match `std::stoull` prefix, whitespace, sign, and unsigned-wrap behavior. Anchored regex patterns translate literals, classes, groups, alternation, escapes, and repetitions; positive/negative lookahead and lookbehind, word boundaries, inline flags, named captures, backreferences, and lazy/possessive repeats match the reference generic-string fallback. Unknown `email`, `uri`, `ipv4`, and `dateTime` formats also match the generic-string fallback. The reference rejects boolean `false` schemas in `common/json-schema.cpp` before grammar conversion. The 49 seeded shapes add nested array-item unions, object branches, refs, allOf, and schema-valued additionalProperties; remaining differences are deeper recursive array-item combinations and arbitrary cross-keyword interactions |
| 110 | Random PEG schema grammar differential (`common/json-schema-to-grammar.cpp`) | Pass | 512 inputs from sixteen printed seeds exercise 49 schema shapes across constants, enums, primitive types, unions, bounded strings/integers, objects, repeated/tuple arrays, overlapping type/anyOf/oneOf, allOf, string formats and varied anchored patterns, `additionalProperties`, local refs, nested array/object item unions, and malformed type, pattern, array-count, properties, ref inputs, constrained type unions, structured object/array unions, and invalid allOf descendants. Random local array pointers include `std::stoull` prefix, sign, whitespace, and wrap forms; successful grammar and exact error strings match b13726 |
| 111 | PEG schema `additionalProperties` grammar (`common/json-schema-to-grammar.cpp`) | Pass | Declared fields remain distinct from extra fields; b13726 `additionalProperties: true` emits generic `value`, schema-valued extras visit their schema, false disallows extra fields, and an empty open object uses the reference's generic object production. Hand and seeded fixture expectations are generated by the b13726 library |
| 112 | PEG schema local reference grammar (`common/json-schema.cpp`, `common/json-schema-to-grammar.cpp`) | Pass | Resolves same-document JSON pointers through objects and arrays, emits stable `ref…` rules, and handles recursive object references. Fifty hand fixtures and the 448 seeded schema cases include reference definitions produced by the b13726 grammar builder |
| 113 | PEG schema primitive dependency rules (`common/json-schema-to-grammar.cpp`) | Pass | Exact b13726 `space`, `value`, `object`, `array`, `boolean`, `null`, `string`, `char`, `number`, `integer`, and numeric-part rules are checked in generated hand fixtures for primitive schemas, unconstrained values, object/array schemas, and unions |
| 114 | PEG schema multi-child `allOf` merge and fallback (`common/json-schema-to-grammar.cpp`) | Pass | Numeric-only children reuse the first number grammar, integer intersections keep their bounded range, disjoint enum intersections fall back to an empty object grammar, and other multi-child non-structural intersections use the same empty-object fallback. Four generated hand fixtures and seeded allOf cases compare with b13726 |
| 115 | Harmony XML constrained calls and channel content (`common/parsers/harmony-xml.cpp`) | Partial | 274 b13726 PEG-builder fixtures compare analysis reasoning, final content, scalar and nested JSON parameters, parallel calls, unknown recipients, tool names containing spaces and Unicode, rejection of spacing between recipient names and channel headers, plain assistant text, and missing closing tags before another parameter and before each of `<|end|>`, `<|call|>`, `<|return|>`, `<|endoftext|>`, `<|im_end|>`, `<|fim_pad|>`, `<|repo_name|>`, and `<|file_sep|>`; 256 cases span 16 deterministic seeds and scalar, string, array, object, boolean, and null values. A separate nonparallel fixture confirms that only the first call is returned and trailing output is ignored. Thirteen schema-parse fixtures confirm that recognized parameter prefixes are emitted, unknown parameters stop argument collection whether they precede or follow a recognized parameter, and declared string parameters preserve numeric-, boolean-, null-shaped, empty, and ordinary text as strings; invalid JSON stops that parameter and later arguments, valid JSON scalar types are accepted even when they differ from the declared schema type, and repeated keys remain in the returned argument list. Trigger words and a call-forcing grammar are emitted. Every-prefix argument/content/reasoning deltas reconstruct a direct recipient call. Integer, number, boolean, unbounded and length-bounded string, UUID and date/time/date-time formatted strings, anchored literal runs, character classes, dots, one-level grouped literal or character-class alternatives plus grouped alternatives followed by `.*`, `*`, `+`, or `?`, and `*`, `+`, `?`, or fixed numeric repeat bounds, escaped regex punctuation, escaped character classes, and nested groups with alternatives. A schema pattern takes precedence over its format, as in b13726. Null, string and mixed JSON enums, flat and nested `anyOf`/`oneOf` unions, recursive objects with required and optional primitive descendants (three nested object levels compared with the b13726 builder), and integer arrays with empty, optional, bounded, and exact item counts plus primitive and array-item type arrays match rules emitted directly by b13726 `p.schema`. Twenty generated schema-error fixtures confirm that empty enums, non-string `format` and `pattern` keywords, negative `minLength` and `maxLength` on string parameters, negative `minItems` and `maxItems` on an array parameter, a nested negative `minItems`, direct and nested `false` schemas, and bad formats in nested, type-array, `anyOf`, and `oneOf` string branches fail with the reference JSON pointer paths and messages. A 773-case pattern grammar differential across sixteen seeds varies class, literal, dot, direct and bounded repeat, grouped-alternative suffix shapes (`.*`, `*`, `+`, `?`, no suffix, and numeric bounds), nested repeated groups, and all supported GBNF escapes in and outside character classes. Positive and negative lookahead and lookbehind, word boundaries, inline flags, named captures, backreferences, unsupported character-class escapes, and lazy/possessive repeats match b13726's generic-string fallback. Generated unknown-format cases cover `email`, `hostname`, `ipv4`, `ipv6`, `uri`, `uri-reference`, and `json-pointer`, all with the reference generic-string fallback. The seeded schema generator also covers array items that are objects with constrained `additionalProperties`, both with and without required named properties. The stored differential has 128 unique recursively generated schemas selected from 224 b13726-generated draws across sixteen seeds, plus twenty exact schema-error fixtures. Cases vary scalar, enum/const, string format/pattern/length, type arrays, bounded nested arrays, object properties and required names, all additionalProperties modes, nested anyOf/oneOf shapes to depth three, tuple/union arrays, allOf numeric and object intersections, duplicate property names, and cross-keyword combinations; generated rule text is compared after deduplicating identical inputs. The added shapes cover recursive and tuple array items, nested union branches, item-level allOf, ref targets, and exact, open-ended, zero-count, and grouped regex repetitions. Remaining schema work is deeper recursive array-item compositions and untested cross-keyword combinations |
| 116 | Harmony XML pattern `^(?:ab|cd).*$` (`common/json-schema-to-grammar.cpp`) | Pass | Reference grammar is `(("ab" | "cd") dot*)`; the local converter emits the same non-newline wildcard rule and was checked against the b13726 grammar generator |
| 117 | Seeded grouped alternations with `.*`, `*`, `+`, `?`, or no suffix (`common/json-schema-to-grammar.cpp`) | Pass | 384 patterns over eight seeds vary branch count, literals, character classes, dots, and branch quantifiers; all generated grammar rules match b13726 in Emacs and NeLisp |
| 118 | Harmony XML escaped regex punctuation `^id\.json$` (`common/json-schema-to-grammar.cpp`) | Pass | Reference emits the literal string rule `"id.json"`; the local scanner handles escaped punctuation and matches the direct b13726 fixture plus seeded escaped dot, plus, and parenthesis patterns |
| 119 | Harmony XML escaped character classes (`common/json-schema-to-grammar.cpp`) | Pass | Direct b13726 fixtures and seeded patterns cover escaped hyphen, closing bracket, control characters, quote, backslash, bracket, and hexadecimal class escapes; class escapes also appear with repeat operators |
| 120 | Harmony XML nested alternatives `^(?:ab|(?:cd|ef))$` (`common/json-schema-to-grammar.cpp`) | Pass | Direct b13726 grammar fixture matches the nested expression; 38 seeded nested patterns across eight seeds, reaching six group levels, also match the reference |
| 121 | Harmony XML bounded group repeat `^(?:ab|cd){2,3}$` (`common/json-schema-to-grammar.cpp`) | Pass | Direct reference fixture matches the extracted helper rule and `{2,3}` repetition; seeded inputs also compare `{2}`, `{1,3}`, and `{,3}` group bounds |
| 122 | Harmony XML non punctuation pattern escapes (`common/json-schema-to-grammar.cpp`) | Pass | The pattern scanner preserves the b13726 GBNF spellings for `\t`, `\r`, `\n`, `\\`, `\"`, and fixed width `\x`, `\u`, and `\U` escapes. A regenerated 768 case, 16 seed differential varies these with the existing literal, class, group, alternation, and repetition shapes; all outputs match b13726 |
| 123 | Harmony XML bounded repeats on nested alternative groups (`common/json-schema-to-grammar.cpp`) | Pass | The recursive converter shares b13726's pattern-level extracted-rule table across nested branches, assigning repeat rule identifiers in parse order and reusing identical subrules. The same 768 case, 16 seed reference differential includes one and two bounded groups per alternative; all generated grammar lines match b13726 |
| 124 | Harmony XML GBNF escapes inside regex character classes (`common/json-schema-to-grammar.cpp`) | Pass | Seeded reference cases include class escapes `\t`, `\r`, `\n`, `\\`, `\"`, `\[`, `\]`, `\-`, and fixed width `\x`, `\u`, and `\U`; all 768 generated grammars match b13726 |
| 125 | Harmony XML arrays of object parameters (`common/json-schema-to-grammar.cpp`) | Pass | A reference-generated array grammar with bounded counts and required/optional object fields matches through a tool schema; nested object rules use the b13726 `-item` name path |
| 126 | Harmony XML empty object parameter schema (`common/json-schema-to-grammar.cpp`) | Pass | The reference emits the named schema rule as `object` for an object with no properties; the local parameter grammar now matches that primitive rule |
| 127 | Harmony XML arrays with patterned string items (`common/json-schema-to-grammar.cpp`) | Pass | A reference-generated bounded array of strings with `^[A-Z]{2}$` items matches the local item rule and its bounded character helper |
| 128 | Harmony XML arrays with formatted and length-bounded string items (`common/json-schema-to-grammar.cpp`) | Pass | Reference generated arrays with date, UUID, and length-bounded string items match the corresponding shared or named item rules |
| 129 | Harmony XML arrays with enum and flat union items (`common/json-schema-to-grammar.cpp`) | Pass | Reference generated string enums and `anyOf` string/integer item schemas match their named array item rules |
| 130 | Harmony XML arrays with constant items (`common/json-schema-to-grammar.cpp`) | Pass | The reference array and its named string-constant item rule match the local grammar |
| 131 | Harmony XML objects with schema-valued `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | A required declared string property plus arbitrary non-colliding integer-valued keys matches the reference's negative-string key grammar and repeated additional key/value rule |
| 132 | Harmony XML arrays of objects with schema-valued `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | A bounded array of objects with a required string field and arbitrary integer-valued extra fields matches the reference's nested item and additional-key rules |
| 133 | Harmony XML objects with enum-valued `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra keys use the reference's key exclusion rule and their values use the generated string enum production |
| 134 | Harmony XML objects with primitive-union `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra fields match b13726's generated `string | integer` production after excluding the declared field name |
| 135 | Harmony XML objects with object-valued `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | An extra field's nested object grammar, including its required integer property, matches the reference production tree |
| 136 | Harmony XML empty objects with `additionalProperties: true` (`common/json-schema-to-grammar.cpp`) | Pass | The schema root delegates to b13726's generic `object` production and emits its shared `object` and `value` rules |
| 137 | Harmony XML empty objects with schema-valued `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Arbitrary string keys and integer values use the reference's repeated additional key/value production without a declared-key exclusion rule |
| 138 | Harmony XML string-pattern `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra keys exclude the declared name, and their values follow the reference's bounded `^x{2,3}$` string production |
| 139 | Harmony XML date-formatted `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | The extra value refers to the shared date string grammar emitted by the reference |
| 140 | Harmony XML time, date-time, and UUID `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra value productions and their shared time/date-time/UUID rules match the reference output |
| 141 | Harmony XML bounded integer-array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra array values reproduce b13726's item list and bounded comma repetition production |
| 142 | Harmony XML enum-item array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra array values use a named enum item production and the reference's optional repeated item list |
| 143 | Harmony XML constant-item array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | The extra array's item production matches the b13726 string constant and list rule |
| 144 | Harmony XML primitive-union item array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra array values use the reference's item union and repeated list production |
| 145 | Harmony XML patterned string-item array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Extra array item and its repeated character class match the reference pattern translation |
| 146 | Harmony XML object-item array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Array elements recurse into the required integer-property object rule emitted by b13726 |
| 147 | Harmony XML date-string array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | The nested item aliases the shared `date-string` rule, with the reference's date production |
| 148 | Harmony XML generic array `additionalProperties` (`common/json-schema-to-grammar.cpp`) | Pass | Unconstrained arrays route through the reference's recursive generic `value`, `object`, and `array` productions |
| 149 | Harmony XML object properties containing integer arrays (`common/json-schema-to-grammar.cpp`) | Pass | A nested optional object property contains the required bounded integer-array rule and matches the reference tree |
| 150 | Harmony XML object properties containing enum arrays (`common/json-schema-to-grammar.cpp`) | Pass | Nested object fields recurse into the array's named enum item production exactly as emitted by the reference |
| 151 | Harmony XML object properties containing constant arrays (`common/json-schema-to-grammar.cpp`) | Pass | A nested object field's array item is the reference constant production, with optional array contents and exact rule names |
| 152 | Harmony XML type-array items (`common/json-schema-to-grammar.cpp`) | Pass | Item `type: [string, integer]` expands to the reference's ordered `string | integer` production in nested objects, direct array parameters, and schema-valued `additionalProperties`; list and vector forms are covered |
| 153 | Harmony XML arrays of object-valued nested properties (`common/json-schema-to-grammar.cpp`) | Pass | Nested object arrays recurse into required object item properties and match the reference's named item and key/value rules |
| 154 | Harmony XML nested arrays in object properties (`common/json-schema-to-grammar.cpp`) | Pass | The inner integer array keeps its reference item rule and bounded comma repetition inside the outer optional item list |
| 155 | Harmony XML patterned string items in nested object arrays (`common/json-schema-to-grammar.cpp`) | Pass | `^[A-Z]{2}$` emits the reference's named repeated-character item rule under the nested array production |
| 156 | Harmony XML formatted and length-bounded string items in nested arrays (`common/json-schema-to-grammar.cpp`) | Pass | Date and UUID items use the reference's shared rules, while string length bounds emit the exact `{2,4}` character repetition |
| 157 | Harmony XML pattern, format, and length constraints in nested object properties (`common/json-schema-to-grammar.cpp`) | Pass | Nested fields retain their named pattern and bounded-string rules and share the reference date production |
| 158 | Harmony XML array-item union containing an object (`common/json-schema-to-grammar.cpp`) | Pass | An object branch in `anyOf` emits the indexed object and property rules from the b13726 grammar builder; the sibling integer branch retains the primitive rule |
| 159 | Harmony XML parameter array-item union containing an object (`common/json-schema-to-grammar.cpp`) | Pass | The public parameter grammar matches the reference array, indexed object, required field, and primitive alternative rule sequence exactly |
| 160 | Bounded regex quantifier inside an array-item union (`common/json-schema-to-grammar.cpp`) | Pass | The `^[A-Z]{2}[0-9]+$` branch emits b13726’s named `[A-Z]{2,2}` production; a seeded schema differential exposed and fixed the single-count quantifier path, and both runtimes match the generated rule text |
| 161 | Bounded, exact, open-ended, and zero-count regex repetitions (`common/json-schema-to-grammar.cpp`) | Pass | Reference-generated schema cases compare `{0}`, `{2}`, `{2,}`, `{,3}`, `{0,1}`, `{1,}`, `{2,4}`, `{0,0}`, escaped braces, and grouped repetitions against b13726 on both runtimes |
| 160 | Harmony XML root parameter union containing an object (`common/json-schema-to-grammar.cpp`) | Pass | A root `anyOf` object branch is emitted under its indexed rule name with the required property production and primitive sibling |
| 161 | Harmony XML object property union containing an object (`common/json-schema-to-grammar.cpp`) | Pass | The property's `anyOf` branch gets indexed object and required-field productions, and the parent object points to the union rule |
| 162 | Harmony XML `additionalProperties` union containing an object (`common/json-schema-to-grammar.cpp`) | Pass | The additional-value rule points to the indexed object production and integer alternative, with its exact b13726 key and object ordering |
| 163 | Harmony XML structural schema differential (`common/json-schema-to-grammar.cpp`) | Pass | 288 generated cases across seven seeds cover forty-two schema shapes, including const and enum item unions, positive, negative-only, signed bounded integers, fractional exclusive integer bounds, large `minItems`/`maxItems` values exercising `get<int>()` wraparound and explicit `INT_MAX` max-items sentinel behavior, and array item unions of date-time, recognized `uuid4`, and unknown `uuid6` formats; direct and nested object properties, array items, nested array items, bounded unions inside nested array items, bounded additional-property values and array items, an additional-properties object union, a `oneOf` with two object branches, two- and three-child object `allOf` merges plus a four-child required-key and three-child optional-key merges with duplicate property rules and an additional-property rule-name collision, single-child `allOf`, integer range intersections with numeric siblings in properties, array items, and additional properties, local `$defs` references in properties, array items, and additional properties, including recursive object references, and array and object unions, nested arrays, patterns, string bounds, and additional properties |
| 164 | PEG sequence and repeat with 5,000 tagged nodes (`common/peg-parser.cpp`) | Pass | Both combinators preserve node order while collecting node lists in linear time |
| 165 | TranslateGemma content-only output (`common/parsers/translate-gemma.cpp`) | Pass | The b13726 dialect explicitly has no tool or reasoning support; translated content is preserved with no trigger words or call-forcing grammar |
| 166 | Nested bounded array items (`common/json-schema-to-grammar.cpp`) | Pass | A two-level array of integers bounded to 1–3 matches b13726 production names, rules, and primitive dependencies in the regenerated grammar fixture |
| 167 | `allOf` array fallback (`common/json-schema-to-grammar.cpp`) | Pass | Two distinct array children follow b13726’s empty-object fallback and match its emitted grammar exactly |
| 168 | MiniMax M3 randomized XML values (`common/parsers/minimax-m3.cpp`) | Pass | 1,000 seeded calls across ten scalar, union, array, and nested-object shapes compare parsed content, reasoning, names, and arguments to the b13726 PEG builder |
| 169 | LLM-jp all-prefix call deltas with late whole-message rejection (`common/parsers/llm-jp-harmony.cpp`) | Pass | A valid analysis-channel tool call and the same call followed by a final message are parsed at every prefix. Delaying call deltas until `partial` is false preserves the valid final call and prevents the rejected sequence from emitting a call that cannot be retracted |
| 75 | LFM2 nested Python and JSON literals (`test-chat.cpp`, `Nested Python literal` and `JSON literals are accepted too`) | Pass | Match: fixture is emitted by `python_style_tool_calls` and both nested argument objects match after JSON decoding |

Tool selection accepts `:tools` as OpenAI-style plist declarations,
`:tool-choice` as `:none`, a tool name, or a function-choice plist, and
`:parallel-tool-calls` as a boolean. It filters parsed calls and preserves
their text when rejected. JSON parameters check `type`, `required`, `enum`,
`minimum`, `maximum`, and nested `properties`. The PEG schema wrapper delegates
parsing like b13726. The generic parser fallback emits the same JSON call
shape's trigger words and call-forcing grammar while retaining automatic JSON
and tagged-call parsing. Grammar generation now covers constants, enums,
primitive types, unions, bounded string lengths, objects with required and
optional declared properties, arrays with one repeated item schema and count
integer bounds, fixed tuple arrays, UUID/date/time/date-time formats, anchored literal runs, character classes, dots, and one-level grouped literal or character-class alternatives and grouped alternatives followed by `.*` in string patterns, generic and schema-valued additional object properties, same-document `$ref` pointers, single-child `allOf`, `allOf` that combines
multiple object property sets and required keys, and `allOf` enum intersections. Unsupported pattern forms and unrecognized string formats use the reference generic-string
fallback; external references and additional schema combinations remain open. Gemma 4 has a separate constrained grammar
path for required properties and supported schema shapes.

The b13726 `test-chat-peg-parser` run passed 42 tests and 215 assertions;
`test-chat-auto-parser` passed 113 tests and 531 assertions; `test-chat` and
`test-chat-template` also passed. These are reference-suite results, not a claim
that all 100 rows match locally. Rows marked `Open` are the known current
differences. `test-chat-analysis` is a CLI analyzer rather than a fixture test;
its default sweep includes templates that report analyzer failures and is not
used as a passing oracle.

## Tests and fixture generation

Run `make test-toolcall` under Emacs and `make test-toolcall-nelisp` under
NeLisp. Run `test/generate-toolcall-reference-fixture.sh` to regenerate the
b13726 PEG/chat parser outputs and differential fixtures. The randomized probe uses sixteen
printed seeds with 188 cases each and 27 parser shapes spanning literals, sequences, choices,
repetition, character classes, lookahead, `until`, `through`, tags, atomic
parsers, nested sequence/choice/repetition/tag trees, named and recursive rules,
single/double quoted strings,
valid and invalid escapes, incomplete
Unicode escapes, and JSON. For every case the Lisp test compares status,
end offset, top-level nodes and recursive reachable AST node count with the
reference library. A second fixture contains 17 complete and partial JSON cases
generated directly from the b13726 PEG library, including malformed `{x` and
ambiguous numeric prefixes. A separately generated differential fixture adds
1,024 cases over 16 fixed seeds and six shapes: valid nested values, all
prefixes, truncated containers, extra punctuation, byte mutations, and nested
prefixes. The 1,024-case run matches status, end offset, top-level result count,
and recursive reachable AST node count. On parse failure the reference arena
may retain unreachable nodes; the fixture counts nodes reachable through the
public parse result, which is the data returned by this Lisp API. Token-ID
negation has a separate differential fixture: 1,600 b13726 cases over 16 seeds
vary token boundaries, exclusion sets, empty input, and partial mode, and match
both status and consumed end offset.
GigaChat v3 uses its exact message-separator function-call header and supports one declared JSON call. Python-style argument quote normalization is ported as a stateful character
scan. Its seven source test cases plus 1,024 deterministic randomized inputs
across eight quote and escape shapes match the b13726 test helper byte for byte.
The test binary output was generated from the tag b13726 source archive. The
initial CMake build needed `LLAMA_BUILD_SERVER=ON` for `test-chat`, which also
built its `mtmd` dependency.

## Timing

On the provided GNU Emacs 31.1 runtime, 20 parses of 150,000 plain characters
took 0.089 seconds (about 4.47 ms per parse, 33.5 MB/s). This measures the
generic non-partial parser path. A Functionary parser with 150,000 declared
tool names completed 1,000 calls to the last name in 0.138 seconds (0.138 ms
per parse), excluding parser construction. The name membership table is built
once with the parser and reused; parse-time recipient checks are linear in the
number of calls. A Harmony XML parser with 150,000 declared tools built and
parsed one call to the last tool in 0.65 seconds total; the parse itself took
0.0004 seconds after construction. It uses one delimiter scan and hash lookup
instead of rescanning the text once per declared name. This does not measure
grammar construction.

A Muse parser with 150,000 declared tools built in 0.47 seconds and parsed
one call to the last tool in 0.070 seconds; the combined run took 0.54 seconds. A
499,009-character Muse call with 10,000 parameters parsed in 0.667 seconds
and returned all 20,000 plist entries; parameters are accumulated with constant-
time prepends and one final reverse.
The declared-name table is shared by Muse and Harmony XML, and the recipient
scanner advances across recipient delimiters instead of building a regexp with
every tool name. These measurements exclude grammar construction. A Functionary
parser with 150,000 declared tools built in 0.56 seconds and scanned a partial
call to the last tool in 0.003 seconds; the combined run took 0.57 seconds. A
standard Harmony parser with 150,000 tools built in 0.644 seconds and parsed a
call to the last name in 0.000375 seconds; the combined run took 0.645 seconds. The
partial-recipient check uses the parser's sorted name vector and binary search,
not a regexp expanded from the vocabulary. A Gemma 4 parser with 150,000
declared tools built in 0.481 seconds and parsed one call to the last tool in
0.000716 seconds; the combined run took 0.481 seconds. Gemma 4 now extracts the
name once and checks the declaration table instead of walking every name per
call.
A MiniCPM5 call with 1,000 parameters and 30,923 characters parsed in
0.036 seconds and returned 2,000 plist entries. It uses constant-time pair
prepending, one final reverse, and a fixed-length CDATA prefix check.

A repeated PEG character-class parser over 150,000 characters completed 20
parses in 3.757 seconds (187.8 ms per parse) on the same Emacs runtime. The
character-class regexp is created once when its parser node is built instead
of concatenated again at each character; this case is linear in the input size.

A 248,971-character Harmony XML call with 5,000 parameters parsed in 0.364
seconds and returned 10,000 plist entries. A 223,994-character MiniMax M3
call with 5,000 parameters parsed in 0.411 seconds and returned 10,000 plist
entries. Both collectors prepend parameter pairs and reverse once; Harmony XML
also stops at the next close, open tag, or end token, so long calls do not
rescan their remaining text once per parameter.
A generated 173,903-character tagged XML call with 5,000 parameters parsed
three times in 0.822 seconds total in Emacs, returning 10,000 plist entries
per call; tagged parameter pairs are also prepended and reversed once.

The NeLisp test runner can prefer Emacs-generated `lisp/*.elc` files over the
source files. After strict byte compilation, remove those generated files
before running `make test-toolcall-nelisp`. For static reference summaries,
NeLisp's `string-match-p` can miss a plain substring after earlier regex calls;
the test helper uses `string-search` on the fixture text. The source run passes
all 286 checks.

NeLisp `string-match-p` rejected an empty substring in the Muse recipient-to-call
whitespace check, so a 10,000-parameter call produced no calls although its
recipient and 499,009-character input were present. The check now trims that
short substring and tests for emptiness; literal ATEM delimiters use
`string-search` for the enclosing call delimiters. The 10,000-parameter test returns all 20,000 plist entries in
NeLisp and Emacs.

NeLisp regex matching leaked match data from the Harmony XML pattern helper into
later parser tests. The helper now uses prefixed functions and `save-match-data`;
pattern fixtures and downstream every-prefix checks pass on both runtimes. On a
large generated grammar fixture, `cl-every` around `string-match-p` also produced
a false negative after earlier regex calls. The minimal form is
`(cl-every (lambda (line) (string-match-p (regexp-quote line) grammar)) lines)`;
the test compares exact lines with `member` over `(split-string grammar "\n" t)`.
The workaround passes in Emacs and NeLisp. The
grammar generation also handles grouped alternatives followed by `.*`, `*`, `+`, `?`, or numeric bounds, escaped regex punctuation and class escapes, and nested alternatives, following the reference `dot*` and grouping rules.

NeLisp failed to find MiniMax M3's fixed start and close sentinels with
`string-match` on a 223,994-character, 5,000-parameter input unless those
patterns had already been matched. A literal search works without that prior
match and returns the same spans:
`(string-search marker text start)`. MiniMax M3 now uses literal searches for
the call, invoke, argument, and close delimiters, then parses the invoke name
and XML tag name from bounded string ranges. Its seeded b13726 fixture adds
1,000 calls across ten value shapes, including empty arrays and string values
that look numeric; the 1,022 expected rows are split into two fixtures below
300 KB each.
The Muse recipient lookup uses `(string-search " to=" text start)` and
`(string-search "<|message|>" text name-start)` for its fixed boundaries. Its
search offset advances past end of input when no next recipient exists.

## Hooks wanted

Automatic tokenizer lookup for `nl-llm-peg-token` needs a caller-provided
host vocabulary map, supplied through `nl-llm-peg-token-id-map`;
`nl-llm-peg-token-id` accepts explicit IDs and the parse call accepts a
per-character token stream. Invalid byte ranges are available on parse results
and tagged nodes. The PEG GBNF serializer drops positive and negative lookahead,
matching b13726's serializer. GBNF character-class escaping covers delimiter
metacharacters, including a closing bracket. `nl-llm-peg-token-not` ports
b13726's token-ID exclusion parser and `!<[...]>` grammar form. Multi-character
negated text sets remain outside the serializer because their matcher is not a
token-ID set. Duplicate scanning starts with different rest rules are rejected
as in b13726; multiple token-bearing rules, token sequences, and token-plus-
literal suffixes are checked against b13726 fixtures.
Continuation state now comes from the optional parser plist keys documented
above. Gemma 4, Olala, LLM-jp Harmony, and MiniMax M3 content and reasoning
continuations, plus Functionary v3.2 content continuation, match b13726 prefill
cases. The full 288-check suite passes in Emacs and NeLisp. It includes the 3,008-case PEG differential, 1,024-case JSON differential, 320 generated PEG schema grammars across sixteen seeds and all 75 shapes, 128 unique Harmony XML schemas plus twenty reference-generated schema-error cases (224 selected schema draws across sixteen seeds before duplicate-input removal), the 773-case pattern grammar differential, 512 generated LLM-jp calls across sixteen seeds, 192 generated Muse calls across twelve seeds, and 1,000 MiniMax M3 calls across ten generated shapes with seed 2025. The schema grammar fixture is 234,020 bytes, the Harmony XML schema fixture is 157,814 bytes, the LLM-jp fixture is 207,274 bytes, and the Muse fixture is 228,071 bytes; each MiniMax fixture is below 300 KB.

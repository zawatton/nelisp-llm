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
| Statements and control flow | Partial | Nested `if`/`elif`/`else`, `for` loops with `else`, per-item filters and tuple target unpacking, and loop metadata `index`, `index0`, `first`, `last`, `length`, `revindex`, `revindex0`, `previtem`, and `nextitem` work; remaining loop helpers and macro caller blocks remain open. Simple assignments, comma target unpacking, `namespace(...)` construction, and dotted namespace assignment work. |
| Filters, tests, functions, errors | Partial | `abs`, integer conversion with base and defaults, float conversion with defaults and exponent strings, sequence `min`/`max` with `attribute` and `case_sensitive`, sequence `sort` with `reverse`, `case_sensitive`, and `attribute`, `unique` with `case_sensitive` and `attribute`, `list` and `items` on mappings, `map` with attribute extraction or a named filter, `select`/`reject` and `selectattr`/`rejectattr` with truthiness or the implemented named tests, and `sum` with `attribute` and `start`, `string`/`safe`, `upper`, `lower`, `capitalize`, `title`, `trim` with character arguments, `length`/`count` (including undefined values), undefined `wordcount`, `default` with positional or keyword `boolean`, `join` with `d` and `attribute`, `first`, `last`, sequence `reverse`, `replace` with count, the string `indent` filter with width/first/blank options, and `tojson` with `ensure_ascii`, `sort_keys`, `indent`, and positional or keyword `separators` work; remaining filters/tests/functions remain open; general function calls for `dict`, `namespace`, `raise_exception`, and `strftime_now` are implemented, along with macros with positional and keyword arguments, default values, and `*`/`**` argument expansion, plus single-filter blocks with arguments. Macro `{% call %}` caller blocks remain open. A reference probe of `macro f(a, b=a + 1)` aborts with an undefined-value error, so parameter-dependent defaults use the reference error behavior; global defaults are supported. The direct `raise_exception` CLI probe aborts, so its fixture generator captures the final reference diagnostic line. A b13726 direct CLI probe of `join(attribute="user.name")` aborts, so no fixture is available for nested join attributes. |
| Chat API and built-in templates | Partial | `nl-llm-chat-apply` accepts plist/alist messages, tools, kwargs, BOS/EOS, and generation-prompt options; the 54 built-in names match, but built-in rendering and tool-call normalization remain open. Assistant prefill is passed through for continuation. |
| Whitespace and JSON | Partial | Final newline normalization, `{{-`/`-}}` and `{%-`/`-%}` whitespace trimming, and `tojson` separators, key sorting, ASCII escaping, and indentation match; remaining whitespace options remain open. The direct b13726 CLI aborts with `Unexpected token: }}` for the tested `{{+ name +}}` form, so it cannot produce a fixture for `+` expression controls. |
| Runtime parity and performance | Partial | 62 reference hand cases, 1,000 seeded arithmetic cases, and 384 broad cases across 16 seeds pass on both runtimes; all 89 model templates compile locally, and a default conversation byte sweep matches 74 of 83 templates |

The reference strips one final newline from a source template. The compiler
normalizes CRLF and CR to LF and applies that rule before compiling.
The b13726 `generation`/`endgeneration` wrapper is ignored while its body is
compiled and rendered. Inline `value if condition else fallback` and select-only expressions,
including nested alternatives, follow the b13726 conditional-expression form. Computed indexes can be followed by a chain of dotted members, including loop-derived indexes. Loop `break` and `continue` match the b13726 behavior of discarding the active nested control body while preserving earlier loop-body output. Loop filters that use `not in` also work with tuple targets. Block `set` captures rendered content until `endset`. Assignment values can span multiple source lines. Function, method, and keyword argument values can span source lines. Top-level method calls are split at top-level dots, so nested member dots in their object arguments stay attached. Outer function calls are parsed before nested method calls in their arguments. Function calls, mappings, lists, and tuples accept trailing commas. Tests include `boolean` and bare arguments such as `sameas false`.
Slice bounds support nested computed indexes, and computed indexes can contain nested slices. Parenthesized conditionals can be followed by chained member access. Template close delimiters inside quoted strings remain part of the expression. Negated tests are parsed at test precedence, before surrounding logical operators. Parenthesized method chains are distinct from tuple expressions unless the parens enclose the entire expression.
Jinja comments, including `{{` and `{%` text inside comments and both whitespace trim markers, are ignored by the lexer. All 89 b13726 model templates compile locally.
Jinja's default `trim_blocks` and `lstrip_blocks` behavior is enabled as in
b13726.
The `+` operator follows b13726 string concatenation and array concatenation
behavior, and `dictsort` is available as both a mapping method and a filter.
Macro calls now keep keyword arguments distinct from positional mapping values,
including `*` and `**` expansions. Macros share the active template context,
so assignments made after a macro declaration remain visible inside the macro.
Assignments made inside nested `if` blocks remain visible afterward, while
loop variables stay scoped and namespace fields persist across loop iterations.
`in` and `not in` inspect mapping keys as well as sequence values.
Mapping `get` and membership match string keys against alists whose keys are
symbols, as produced by Emacs JSON parsing.
Compound `is not` tests now retain test precedence when joined by `and`/`or`.
Parenthesized `not(...)` expressions retain their grouping around compound
conditions and method calls.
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

## Shipped model template compile scan

All 89 templates in the b13726 source tree compile with the Lisp engine. A
direct byte comparison of a default two-message conversation has 74 exact
matches among 83 templates that render successfully in the reference. The
remaining nine differences are seven leading or internal whitespace cases
(`Apriel-1.6-15b-Thinker-fixed`, `HuggingFaceTB-SmolLM3-3B`, `MiniMax-M1`,
`OVHaiLLM-Olala-v1.0-mini`, plus the three `muse-*` templates), four
`strftime_now` date outputs (`meta-llama-Llama-3.2-3B-Instruct` and the three
`muse-*` templates), and `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` where the
reference emits a newline after `<think>`. The four `muse-*` entries are
counted in both categories. Six additional templates raise the same input
exceptions in both engines because their required structured input is absent.
This sweep does not establish byte parity for tools, images, reasoning
variants, or prefill inputs across all templates.

## Hooks wanted

The `not value is defined` precedence fix matches the reference and restores
the generation prompt in five DeepSeek templates. The remaining template
differences listed above still need reference probes for whitespace control,
clock behavior, and the Nemotron thinking suffix.

The `max` filter now has reference-generated `attribute` and `case_sensitive` fixtures, complementing the corresponding `min` option cases. Both Emacs and NeLisp suites pass these cases.

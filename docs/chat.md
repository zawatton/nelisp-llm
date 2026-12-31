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
| Literal text and whitespace | Implemented | Empty and adjacent segments, explicit trim markers, comment delimiters and missing-comment-end diagnostics, `\\b`/`\\f`/`\\v` string escapes, unknown escape errors, valid/invalid/incomplete hexadecimal escape handling, and default comment/block trimming match reference cases |
| Expressions and operators | Partial | Variables, paths, indexes, literals (including uppercase Python spellings), integer arithmetic with b13726 int64 conversion and Python-style remainder, floating point arithmetic including modulo and `inf`/`nan` division outputs, string repetition, membership, boolean operators, conditional expressions, slices, numeric and string comparisons, and chained comparisons with short circuiting have reference cases; undefined/null operator diagnostics, EOF errors for empty expressions, missing `}}`, and missing operands after `+` or `not`, the unclosed parenthesis diagnostic for `(1 + 2`, the trailing operand diagnostic for `1 + 2 3`, invalid top-level operator diagnostics for `1 ** 2`, unclosed list `[1, 2` and mapping `{'a': 1` diagnostics, and the unterminated string diagnostic for `'abc` match |
| Object member lookup | Partial | Static dot access resolves b13726 object methods (`get`, `keys`, `list`, `values`, `items`, `tojson`, `string`, `length`, `dictsort`, and `join`) before stored dictionary keys; bracket lookup continues to read the stored key. `namespace()` objects retain their no-method behavior. A reference fixture checks shadowing, defined/callable tests, bracket values, bound method calls, and namespace fields. |
| Statements and control flow | Partial | `if`/`elif`/`else`, `for`/`else`, unpacking, filters, assignments, block `set`, macros, namespaces, loop metadata, caller blocks with caller arguments, saved caller closures, keyword caller arguments, and ignored extra caller arguments have reference fixtures; missing block terminators, `if`/`for` headers missing `%}`, empty `if`/`set`/`call`/`filter`/`macro` headers, missing `for` `in` separators/targets, empty `for` source and `set` value, macro and call headers missing `(`, extra tokens after `else`/`filter`/`if`/`for`/`set`/`call`, incomplete statement expressions, empty macro arguments, invalid binary assignment targets, and unknown `endif`, `else`, `elif`, `endfor`, and `while` statement diagnostics match b13726 |
| Filters, tests, functions, errors | Partial | The implemented filter, test, function, and error cases have reference fixtures listed below; `default` preserves b13726's argument-slot behavior with keywords; `lower`/`upper` tests inspect ASCII bytes only, and their filter forms change ASCII bytes while preserving non-ASCII UTF-8 bytes; undefined values return an empty string for `safe`, `trim`, and `strip` after the applicable b13726 argument checks, and raise the named-filter error for `tojson`; `range` checks its first argument's type and converts later numeric/Boolean arguments through `as_int`; `dict` and `namespace` report reference-specific errors for non-mapping positional values and malformed pair entries, preserve numeric and tuple keys, collapse equal Boolean/numeric keys, and reject unhashable array keys and type-check undefined keys; tuple and array equality stays type-sensitive, including empty tuples, and `reverse`, `sort`, `map`, and `slice` preserve tuple identity, tuple mutations fail as immutable, direct, object-held, nested-array, deeper non-empty, and independent empty-array aliases observe `append` and `pop`, and `unique` returns an array; `sum` treats an explicitly undefined `start` the same as its omitted default; `select` and `selectattr` match comparison-test arity errors; string methods match split/rsplit coercions, keyword-slot/count/type errors, strip/lstrip/rstrip argument limits and `chars` keyword validation, error order, Unicode strip characters, slicing, alphanumeric and prefix/suffix checks, and formatting; `strftime_now` matches empty-argument, non-string, keyword-only, formatting, empty-output, 100-byte buffer errors, and glibc-literal `%N`/colon-zone directives, a render-wide timestamp snapshot, and the 99-byte success boundary beside the 100-byte buffer error; `int` radix parsing, float fallback, Boolean/Float `as_int` coercion, and invalid base/default type errors are covered; float string parsing matches `std::stod` prefixes and range errors, and float defaults use the reference's Boolean/Integer coercions and type errors; float formatting, `replace` count semantics, `tojson` exponent, shortest-digit, nonfinite spellings, keyword/position slots, argument count, indent narrowing, receiver-type errors, and negative-width allocation error, boolean coercions, separator string conversions, undefined separator errors, and the 128-level recursion limit; macro calls match the 128-level recursion error; string rejection diagnostics match for first/last, `safe` on arrays, and 16 sequence/mapping filters; remaining option combinations and errors in `common/jinja/value.cpp` need differential coverage |
| Chat API and built-in templates | Partial | Message plist/alist forms, JSON array indexing/slicing, tools, kwargs, BOS/EOS, thinking, prefill, and continuation are tested; kwargs override messages/tools/BOS/EOS with exact case-sensitive names, while a true `:add-generation-prompt` flag has b13726's final precedence over a same-named false kwarg; Boolean `preserve_reasoning` supplies four thinking flags when absent, and nonempty `reasoning_effort` supplies `reasoning_strength` when absent, preserving explicit values; `:add-generation-prompt` defaults to b13726's `true` and explicit nil disables it; all 54 built-in names match; all-template sweeps include `image_url`, `image` blocks, reasoning, empty content, and prefill; a reference-generated variant sweep checks image URL strings, `input_image` objects, image and video placeholders, and separate reasoning fields on every template that inspects image or reasoning data |
| Model template rendering | Partial | All 89 compile; the default two-message sweep matches 83 successful outputs; direct-Jinja sweeps match 82 multi-turn, 80 tool-cycle, 78 multimodal/reasoning/prefill, 78 image-block, 32 alternate image/reasoning, 22 representative empty-chat, and 20 enable-thinking outputs byte for byte, plus exact diagnostics for all 54 reference errors |
| Runtime parity and performance | Partial | 186 reference hand outputs, 1,000 seeded arithmetic cases, 2,176 Jinja cases across 64 seeds and 45 random shapes, and 768 random chat messages across 64 seeds and sixteen message shapes pass on both runtimes; the named runtime diagnostics, including `indent` receiver types, are compared byte for byte; numeric and text random shapes exercise comparison chains, mixed numeric/boolean array and object equality gets a dedicated random shape, int64 arithmetic and float formatting have boundary-focused shapes, and the tojson shape generates nested JSON values, non-boolean option coercions, int narrowing, and scalar/container separator conversions plus null, control, and Unicode separator characters; string and array method shapes cover numeric/string/JSON/indent/slice operations, mapping methods vary `dictsort` and `get` options, and scalar/empty receiver shapes exercise the full source method table; int-string and float-string shapes generate radix prefixes, stod prefixes, fallback and range cases and Python-compatible Unicode whitespace; UTF-8 string shapes compare byte length and indexing, slicing, reverse slices, iteration, byte-oriented search, membership, and replacement, including raw malformed-byte JSON output; object shapes cover hash-table membership and lookup with Boolean/numeric equivalence and unhashable membership errors; sum-start shapes exercise undefined, integer, float, and Boolean starts; tuple shapes compare empty and nonempty tuple/array identity and tuple-preserving `reverse`, `sort`, `map`, and `slice` results with array-returning `unique`; builtin-alias cases vary saved `range`, `tojson`, `dict`, `namespace`, and test functions through callable/defined checks, parenthesized dynamic calls, and identity comparison; spread cases cover valid function, macro, and method expansion of positional and keyword arguments; `test/bench-chat-speed.el` measures 1.862 ms per compiled 50-message render in Emacs and 1.874 ms in NeLisp over 100 calls |

The reference strips one final newline from a source template. The compiler
normalizes CRLF and CR to LF and applies that rule before compiling.
The b13726 `generation`/`endgeneration` wrapper is ignored while its body is
compiled and rendered. Inline `value if condition else fallback` and select-only expressions,
including nested alternatives, follow the b13726 conditional-expression form. Computed indexes can be followed by a chain of dotted members, including loop-derived indexes. Loop `break` and `continue` match the b13726 behavior of discarding the active nested control body while preserving earlier loop-body output. Loop filters that use `not in` also work with tuple targets. Block `set` captures rendered content until `endset`. Assignment values can span multiple source lines. Function, method, and keyword argument values can span source lines. Top-level method calls are split at top-level dots, so nested member dots in their object arguments stay attached. Outer function calls are parsed before nested method calls in their arguments. Function calls, mappings, lists, and tuples accept trailing commas. Tests include `boolean` and bare arguments such as `sameas false`.
Slice bounds support nested computed indexes, and computed indexes can contain nested slices. Parenthesized conditionals can be followed by chained member access. Template close delimiters inside quoted strings remain part of the expression. Negated tests are parsed at test precedence, before surrounding logical operators. Parenthesized method chains are distinct from tuple expressions unless the parens enclose the entire expression.
Chained comparisons evaluate each middle operand once and stop after the first false comparison, matching the b13726 chained comparison tests.
Jinja comments, including `{{` and `{%` text inside comments and both whitespace trim markers, are ignored by the lexer. All 89 b13726 model templates compile locally.
Jinja's default `trim_blocks` and `lstrip_blocks` behavior is enabled as in
b13726.
The `+` operator follows b13726 string concatenation and array concatenation
behavior, and `dictsort` is available as both a mapping method and a filter.
Macro calls preserve b13726 out-of-order keyword and `*`/`**` unpacking
semantics; the first matching keyword wins, a keyword takes precedence over a
positional slot, extra arguments are ignored, and missing required parameters
name the macro in the reference error. `caller()` uses the same argument-slot
binding rules. Filter argument unpacking has a separate reference case. Macros share
the active template context,
so assignments made after a macro declaration remain visible inside the macro.
`call` blocks bind their caller closure into macros and preserve that closure
when it is saved in a namespace and invoked after the enclosing macro returns.
`dict` and `namespace` construct mappings from a positional mapping or iterable
of pairs as well as keyword fields, with later duplicate keys replacing prior
values as in the b13726 global builtins. Their argument validation preserves
source order: a keyword before the positional mapping and a second positional
mapping produce the same reference diagnostic.
The `callable` and `test` tests, including b13726's exact `filter` and `escaped`
not-implemented diagnostics, recognition of those two registered test names,
and the typed error for a non-string test name, have reference fixtures. The
seeded builtin-call cases draw test names across the registered b13726 tests and
an unknown name. The `e` filter alias is normalized to `escape` before b13726's receiver lookup,
so its unsupported-filter diagnostics name `escape` and preserve undefined
hints; string and undefined alias cases are generated by the reference. Unknown
filter names and string filters applied to non-string receivers now use
b13726's receiver-specific error text across array, object, Boolean, integer,
float, None, String, and undefined receivers, including undefined hints.
Integer and string test type errors and
`divisibleby` zero and type errors also match reference fixtures.
The b13726 `sequence` test treats objects and undefined values as sequences;
the reference fixture covers those type edges. `range` argument-count and
type errors and its zero-step error match reference diagnostics.
`raise_exception` argument-count and type failures also use reference
diagnostics. `raise_exception` and `strftime_now` type-check their first raw
argument slot, so a keyword in slot zero reports b13726's `KwArg` type even if
a later positional value is present. The `default` filter's missing-fallback
argument error matches the reference too. Its fallback also reads the first raw
argument slot; a keyword object can become the fallback and errors with
`KwArg has no builtins` when a following filter receives it.
Assignments made inside nested `if` blocks remain visible afterward, while
loop variables stay scoped and namespace fields persist across loop iterations.
`in` and `not in` inspect mapping keys as well as sequence values.
Equality follows b13726's numeric equivalence for booleans and integers, including nested arrays and object keys; object literals replace an earlier key when Jinja considers a later key equivalent.
The `sameas` test follows b13726 identity rules for undefined values, booleans, cached small integers, and shared object references.
The `eq`, `ne`, `ge`, `gt`, `greaterthan`, `lt`, and `lessthan` parameterized
test aliases use b13726's type-aware comparison rules and have reference cases.
Their equality aliases compare mixed numeric and string values through
b13726's string conversion, while numeric pairs retain numeric comparison.
Mapping `get` and membership match string keys against alists whose keys are
symbols, as produced by Emacs JSON parsing. Global `test_is_in` uses b13726
array, string, mapping, and undefined cases plus the reference diagnostics for
invalid haystacks and non-string needles; global test calls preserve explicit
`none` arguments in their positional slots and include the global function name
in source type diagnostics. Keyword arguments passed to these functions remain
`KwArg` values in their positional slots, with the reference type label.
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

| Fixture | Hand case | Reference comparison |
| --- | --- | --- |
| `chat-hand-1` | empty source | Byte-identical |
| `chat-hand-2` | plain literal | Byte-identical |
| `chat-hand-3` | leading spaces | Byte-identical |
| `chat-hand-4` | literal newline | Byte-identical |
| `chat-hand-5` | literal tab | Byte-identical |
| `chat-hand-6` | UTF-8 literal | Byte-identical |
| `chat-hand-7` | string variable | Byte-identical |
| `chat-hand-8` | positive integer | Byte-identical |
| `chat-hand-9` | zero integer | Byte-identical |
| `chat-hand-10` | negative literal | Byte-identical |
| `chat-hand-11` | true literal | Byte-identical |
| `chat-hand-12` | false literal | Byte-identical |
| `chat-hand-13` | missing variable | Byte-identical |
| `chat-hand-14` | dotted member | Byte-identical |
| `chat-hand-15` | missing dotted member | Byte-identical |
| `chat-hand-16` | index zero | Byte-identical |
| `chat-hand-17` | index one | Byte-identical |
| `chat-hand-18` | index out of range | Byte-identical |
| `chat-hand-19` | quoted key | Byte-identical |
| `chat-hand-20` | nested index member | Byte-identical |
| `chat-hand-21` | addition | Byte-identical |
| `chat-hand-22` | multiplication precedence | Byte-identical |
| `chat-hand-23` | parenthesized arithmetic | Byte-identical |
| `chat-hand-24` | subtraction | Byte-identical |
| `chat-hand-25` | negative operand | Byte-identical |
| `chat-hand-26` | multiplication | Byte-identical |
| `chat-hand-27` | division | Byte-identical |
| `chat-hand-28` | floor division | Byte-identical |
| `chat-hand-29` | modulo | Byte-identical |
| `chat-hand-30` | float modulo | Byte-identical |
| `chat-hand-31` | division infinities and nan | Byte-identical |
| `chat-hand-32` | float floor division infinities and nan | Byte-identical |
| `chat-hand-33` | large integer multiplication | Byte-identical |
| `chat-hand-34` | large integer subtraction | Byte-identical |
| `chat-hand-35` | string concatenation | Byte-identical |
| `chat-hand-36` | equal true | Byte-identical |
| `chat-hand-37` | equal false | Byte-identical |
| `chat-hand-38` | not equal | Byte-identical |
| `chat-hand-39` | greater than | Byte-identical |
| `chat-hand-40` | less than | Byte-identical |
| `chat-hand-41` | greater or equal | Byte-identical |
| `chat-hand-42` | less or equal | Byte-identical |
| `chat-hand-43` | string comparisons | Byte-identical |
| `chat-hand-44` | string repetition | Byte-identical |
| `chat-hand-45` | chained comparison | Byte-identical |
| `chat-hand-46` | chained comparison short circuit | Byte-identical |
| `chat-hand-47` | string membership true | Byte-identical |
| `chat-hand-48` | string membership false | Byte-identical |
| `chat-hand-49` | sequence membership | Byte-identical |
| `chat-hand-50` | object key membership | Byte-identical |
| `chat-hand-51` | numeric boolean array equality | Byte-identical |
| `chat-hand-52` | numeric boolean object equality | Byte-identical |
| `chat-hand-53` | string and array are distinct | Byte-identical |
| `chat-hand-54` | sameas boolean | Byte-identical |
| `chat-hand-55` | sameas integer | Byte-identical |
| `chat-hand-56` | sameas outside small integer cache | Byte-identical |
| `chat-hand-57` | sameas object | Byte-identical |
| `chat-hand-58` | sameas undefined | Byte-identical |
| `chat-hand-59` | is ne on none | Byte-identical |
| `chat-hand-60` | is ne on undefined | Byte-identical |
| `chat-hand-61` | is eq on array | Byte-identical |
| `chat-hand-62` | is ne on object | Byte-identical |
| `chat-hand-63` | is ne on boolean | Byte-identical |
| `chat-hand-64` | is lt and gt | Byte-identical |
| `chat-hand-65` | undefined membership | Byte-identical |
| `chat-hand-66` | and true | Byte-identical |
| `chat-hand-67` | and false | Byte-identical |
| `chat-hand-68` | or fallback | Byte-identical |
| `chat-hand-69` | not false | Byte-identical |
| `chat-hand-70` | upper filter | Byte-identical |
| `chat-hand-71` | lower filter | Byte-identical |
| `chat-hand-72` | trim filter | Byte-identical |
| `chat-hand-73` | strip alias | Byte-identical |
| `chat-hand-74` | string length | Byte-identical |
| `chat-hand-75` | array length | Byte-identical |
| `chat-hand-76` | count alias | Byte-identical |
| `chat-hand-77` | tojson mapping | Byte-identical |
| `chat-hand-78` | tojson sequence | Byte-identical |
| `chat-hand-79` | tojson keyword positional ordering | Byte-identical |
| `chat-hand-80` | tojson floats | Byte-identical |
| `chat-hand-81` | tojson float exponent formatting | Byte-identical |
| `chat-hand-82` | string filter | Byte-identical |
| `chat-hand-83` | if true | Byte-identical |
| `chat-hand-84` | if false else | Byte-identical |
| `chat-hand-85` | nested if | Byte-identical |
| `chat-hand-86` | sequence loop | Byte-identical |
| `chat-hand-87` | empty loop | Byte-identical |
| `chat-hand-88` | string loop | Byte-identical |
| `chat-hand-89` | truthy string | Byte-identical |
| `chat-hand-90` | falsey zero | Byte-identical |
| `chat-hand-91` | array string coercion representation | Byte-identical |
| `chat-hand-92` | mapping string coercion representation | Byte-identical |
| `chat-hand-93` | mapping key iteration | Byte-identical |
| `chat-hand-94` | parenthesized conditional expression | Byte-identical |
| `chat-hand-95` | default keyword positional ordering | Byte-identical |
| `chat-hand-96` | string methods used as filters | Byte-identical |
| `chat-hand-97` | none string and safe filters | Byte-identical |
| `chat-hand-98` | array string filter | Byte-identical |
| `chat-hand-99` | string slice filter arities | Byte-identical |
| `chat-hand-100` | strip keyword chars | Byte-identical |
| `chat-hand-101` | attribute sort option keywords | Byte-identical |
| `chat-hand-102` | join delimiter and attribute keywords | Byte-identical |
| `chat-hand-103` | tojson all option keywords | Byte-identical |
| `chat-hand-104` | tojson empty object | Byte-identical |
| `chat-hand-105` | int radix prefixes and float fallback | Byte-identical |
| `chat-hand-106` | float stod string prefixes | Byte-identical |
| `chat-hand-107` | int nonfinite as_int default | Byte-identical |
| `chat-hand-108` | sum integer start and mixed numbers | Byte-identical |
| `chat-hand-109` | sum mapping attribute positional and keyword | Byte-identical |
| `chat-hand-110` | sum empty and zero start types | Byte-identical |
| `chat-hand-111` | sort mixed scalar comparison and ignored keyword | Byte-identical |
| `chat-hand-112` | sort explicit none attribute is missing on records | Byte-identical |
| `chat-hand-113` | min max mixed number strings and ignored keyword | Byte-identical |
| `chat-hand-114` | min max explicit none and named attributes | Byte-identical |
| `chat-hand-115` | unique numeric string boolean equality classes | Byte-identical |
| `chat-hand-116` | unique missing attribute and case sensitivity | Byte-identical |
| `chat-hand-117` | unique none receiver uses the empty array builtin | Byte-identical |
| `chat-hand-118` | map filter arguments attributes and defaults | Byte-identical |
| `chat-hand-119` | select reject tests and attribute comparisons | Byte-identical |
| `chat-hand-120` | select type and missing attribute tests | Byte-identical |
| `chat-hand-121` | select numeric and boolean compare plus sameas | Byte-identical |
| `chat-hand-122` | reverse ignores extra arguments | Byte-identical |
| `chat-hand-123` | first last ignore extras on arrays | Byte-identical |
| `chat-hand-124` | length counts UTF-8 bytes and object keys | Byte-identical |
| `chat-hand-125` | list array copy | Byte-identical |
| `chat-hand-126` | list mapping keys | Byte-identical |
| `chat-hand-127` | list undefined | Byte-identical |
| `chat-hand-128` | keys values items mapping | Byte-identical |
| `chat-hand-129` | items none and undefined | Byte-identical |
| `chat-hand-130` | empty mapping filters | Byte-identical |
| `chat-hand-131` | join numeric and string arrays | Byte-identical |
| `chat-hand-132` | append ignores extra arguments | Byte-identical |
| `chat-hand-133` | mapping get method and filter | Byte-identical |
| `chat-hand-134` | abs signed int64 minimum | Byte-identical |
| `chat-hand-135` | abs preserves negative float zero | Byte-identical |
| `chat-hand-136` | tojson converts numeric separators | Byte-identical |
| `chat-hand-137` | tojson separator as_string conversions | Byte-identical |
| `chat-hand-138` | tojson indent narrows to C int | Byte-identical |
| `chat-hand-139` | tojson boolean options use as_bool | Byte-identical |
| `chat-hand-140` | tojson string options use as_bool | Byte-identical |
| `chat-hand-141` | replace coerces count and ignores extra arguments | Byte-identical |
| `chat-hand-142` | split converts delimiter and maxsplit via value methods | Byte-identical |
| `chat-hand-143` | title treats vertical tab and form feed as whitespace | Byte-identical |
| `chat-hand-144` | startswith endswith ignore extra arguments | Byte-identical |
| `chat-hand-145` | strip uses b13726 unicode whitespace | Byte-identical |
| `chat-hand-146` | macro keyword arguments accept out-of-order input | Byte-identical |
| `chat-hand-147` | macro and filter arguments accept unpacking | Byte-identical |
| `chat-hand-148` | macro binding ignores extras and honors first keyword | Byte-identical |
| `chat-hand-149` | caller accepts keyword arguments | Byte-identical |
| `chat-hand-150` | caller ignores extra arguments | Byte-identical |
| `chat-hand-151` | caller argument slots match macro binding | Byte-identical |
| `chat-hand-152` | indent standard subsequent lines | Byte-identical |
| `chat-hand-153` | indent first and subsequent lines | Byte-identical |
| `chat-hand-154` | indent blank and first lines | Byte-identical |
| `chat-hand-155` | indent default width | Byte-identical |
| `chat-hand-156` | indent single line | Byte-identical |
| `chat-hand-157` | indent trailing newline blank | Byte-identical |
| `chat-hand-158` | indent leading newline | Byte-identical |
| `chat-hand-159` | indent leading blank lines | Byte-identical |
| `chat-hand-160` | indent blank with leading blank lines | Byte-identical |
| `chat-hand-161` | indent first with leading newline | Byte-identical |
| `chat-hand-162` | indent first and blank with leading lines | Byte-identical |
| `chat-hand-163` | indent only newlines | Byte-identical |
| `chat-hand-164` | indent blank only newlines | Byte-identical |
| `chat-hand-165` | indent first only newlines | Byte-identical |
| `chat-hand-166` | indent custom string width | Byte-identical |
| `chat-hand-167` | reference backspace formfeed vertical-tab escapes | Byte-identical |
| `chat-hand-168` | reference hexadecimal escape consumes two digits | Byte-identical |
| `chat-hand-169` | safe filter on undefined | Byte-identical |
| `chat-hand-170` | trim filter on undefined | Byte-identical |
| `chat-hand-171` | range converts later numeric and Boolean arguments | Byte-identical |
| `chat-hand-172` | dict preserves numeric keys and numeric key equality | Byte-identical |
| `chat-hand-173` | tuple keys preserve tuple identity and representation | Byte-identical |
| `chat-hand-174` | sum explicit undefined start defaults to zero | Byte-identical |
| `chat-hand-175` | tuple and array identity across sequence filters | Byte-identical |
| `chat-hand-176` | empty tuple distinct from empty array | Byte-identical |
| `chat-hand-177` | integer parser Unicode whitespace | Byte-identical |
| `chat-hand-178` | string indexing slicing and iteration use UTF-8 bytes | Byte-identical |
| `chat-hand-179` | string builtins search and replace UTF-8 bytes | Byte-identical |
| `chat-hand-180` | string membership searches UTF-8 bytes | Byte-identical |
| `chat-hand-181` | hash membership and lookup use numeric and Boolean key equality | Byte-identical |
| `chat-hand-182` | append keeps a keyword in the first raw argument slot | Byte-identical |
| `chat-hand-183` | sequence options use raw positional slots after keywords | Byte-identical |
| `chat-hand-184` | string numeric filters retain raw keyword slots | Byte-identical |
| `chat-hand-185` | map attribute reads its original argument slot | Byte-identical |

The seeded arithmetic check uses seed `20260608` and compares 1,000 random
integer additions against b13726. A second differential corpus covers 2,176 inputs
across 64 printed seeds and 44 shapes: numeric scalars; Unicode and
whitespace text; string-filter arguments for split, casing, replace counts,
slicing, format, `chars`, and prefix/suffix methods; sequences; mappings with
member access, `list`, `keys`, `items`, `values`, and `dictsort` with mixed-case
keys, key/value ordering, and reverse options in method and filter forms;
mapping `get` also exercises present and absent keys in method and filter
forms, plus the method's ignored keyword default and unknown keyword behavior;
records with attribute sort/min/max and join options; stepped slices; macros;
caller closures; mixed-type equality; float boundaries; int64 arithmetic;
undefined values; range argument arity and Boolean/float coercions; and
dict/namespace construction from mappings and pair arrays with keyword
overrides, numeric and tuple key lookup, and Boolean/numeric key collisions.
Global `test_is_*` calls cover their source predicates, argument slots,
comparisons, membership, JSON options, and `none`/undefined argument slots.
Builtin-alias cases assign functions to variables and exercise dynamic and
parenthesized calls for `range`, `tojson`, `dict`, `namespace`, and test
functions. A reference error fixture covers calling an aliased
`raise_exception` function. Spread cases vary positional and keyword expansion
in function, macro, and method calls, including duplicate keyword precedence.
Their invalid operand and key types use the reference's exact diagnostics,
including undefined hints.
The int-string shape also includes Python-compatible Unicode whitespace;
tuple shapes test empty and nonempty tuple identity against arrays and the
sequence filters that preserve or discard that identity.
The UTF-8 byte shape compares string indexing, slicing, iteration, replace,
split, rsplit, startswith, and endswith against b13726's byte-based string
behavior, including malformed one-byte fragments and raw malformed bytes in
JSON output.
Its expected output is rendered by b13726 and compared byte for byte on Emacs
and NeLisp.

The reference CLI aborts with `basic_string::_M_replace_aux` when `indent` is
given a negative integer width; the Lisp runtimes signal that same diagnostic.
Its maximum argument count, including keyword arguments, also matches the
reference.

## Render timing

The compiled loop template rendering 50 messages measured 1.862 ms per render
on GNU Emacs 31.1 and 1.874 ms on NeLisp. Each timing is the average of 100
renders in the selected cloud environment.

## Shipped model template compile scan

All 89 templates in the b13726 source tree compile with the Lisp engine. The
default two-message sweep matches all 83 templates that render successfully in
the reference. Direct-Jinja sweeps match 82 successful multi-turn outputs, 80
tool-cycle outputs, 78 multimodal/reasoning/prefill outputs, and 78 image-block
outputs byte for byte; all 38 reference errors across these scenarios also
match the local diagnostic exactly. Expected outputs are stored in a raw
252,601-byte corpus with explicit offsets so test comparisons remain byte
exact. Separate direct engine API fixtures also compare a 768-message, 32-seed randomized corpus
containing reasoning text, tool calls and results, image placeholders, empty
and non-string content, missing fields, and assistant prefill against b13726's
JSON input.

## Hooks wanted

The `True`, `False`, and `None` literal spellings are accepted alongside the
lowercase literals, matching the reference template engine. The per-template
sweep includes `image_url` and `image` user placeholders, reasoning content,
empty user content, and assistant prefill. `nl-llm-chat-apply` preserves all
three tools states: omitted is undefined, explicit nil is null, and an explicit
empty vector is an empty array. Empty-chat sweeps cover both prompt settings on
12 representative model families, with exact outputs and errors generated by
the reference. Thinking-aware sweeps cover ten model families with both
`enable_thinking` values; b13726 receives that field at the top level, while
the API test passes it through `:kwargs`. The named reference errors and local diagnostic parity are
recorded in `chat-model-sweep-data.el`. The 298,738-byte sweep output and the
multi-seed shape data are generated by `test/gen-chat-fixtures.sh` instead of
being stored as large checked-in artifacts; combinations outside those input
shapes remain open.

Array mutation alias propagation now walks nested mutable arrays and mappings
with an identity visited set. The reference fixture for
`tree.branch[0].payload` (`tree = {"branch": [{"payload": [1, 2]}]}`) verifies
both `append(3)` and `pop(0)` update the nested payload in the root mapping.
The broad 2,176-case random corpus passes with this traversal and now includes
computed namespace calls with positional and keyword macro arguments across 64
printed seeds. Empty vectors
need a boundary: Emacs gives separate `[]` literals the same `eq` identity, so
a deep identity walk would replace unrelated empty arrays. A targeted nested
empty payload is stored by its `var`/`member`/`index` path and has a passing
reference fixture. Empty list literals use per-render identity markers because
Emacs represents separate empty vectors with the same `eq` identity. The
reference fixture checks that mutating an alias updates the original while a
separately created empty array stays empty; it also checks empty-array length
and identity. The marker is recognized by array tests, equality, truthiness,
`dict`, membership, concatenation, serialization, and array mutation.

The `max` filter now has reference-generated `attribute` and `case_sensitive` fixtures, complementing the corresponding `min` option cases. Both Emacs and NeLisp suites pass these cases.

The `sum` filter follows b13726's argument order and validation: `attribute`
may be positional or named, `start` is converted through `as_float`, array
members must be Integer or Float values, and mixed numeric inputs return a
Float. Coverage includes integer and float starts, record attributes, empty
arrays, invalid starts, missing attributes, unexpected keywords, and Boolean
members. The 64-seed shape generator also varies numeric arrays, record arrays,
and integer or float starts; all outputs come from the b13726 reference. The sequence
mutations also exercise direct aliases and mapping-held aliases across the generated values.

The `sort` filter enforces b13726's receiver and argument-count checks, ignores
unrecognized keywords as the source does, keeps stable order for incomparable
keys, compares numeric and string keys using the reference's string conversion,
and handles explicit missing attributes. Reference fixtures cover mixed
number/string keys, unknown keywords, explicit `None` attributes, `None`
receivers, and excess arguments. Random shapes include scalar and record arrays
with positional and keyword options.

`min` and `max` now use the same reference comparison rules as `sort`, including
numeric/string coercion, stable behavior for undefined attribute keys, and the
reference Boolean ordering error. Receiver and argument-count checks, positional
and named `case_sensitive`/`attribute`, empty arrays, and error paths are covered
by reference fixtures and randomized scalar and record shapes.

The `unique` filter validates the same receiver and argument count, supports
both option forms and explicit missing attributes, and hashes equivalence
classes for numeric, string, Boolean, and nested values so it does not scan all
previous items for every token. Fixtures include integer/float and number/string
equivalence, Boolean separation, nested arrays, attribute cases, and errors;
the seeded corpus varies heterogeneous scalar and record arrays.

`select`, `reject`, `selectattr`, and `rejectattr` now use the b13726 test
registry, argument positions, attribute types, equality semantics, and error
paths. Covered tests include type predicates, odd/even, divisibility, comparison,
membership, `sameas`, and registered-test lookup. A 64-seed corpus varies scalar
and record inputs, test names, and both inclusion and rejection paths.

The `map` filter distinguishes a filter name from keyword-driven attribute
lookup, forwards trailing filter arguments, applies `default` to missing
attributes, and matches the reference's empty `None` result and type/count
errors. Hand fixtures and randomized cases cover filter mapping, attribute
mapping, missing keys, explicit `None`, and defaults.

`reverse` rejects unsupported receiver types using the reference diagnostic
and ignores extra positional arguments as b13726 does. Hand fixtures and the
seeded sequence shapes cover its ordering and receiver cases.

`first` and `last` return the undefined sentinel for empty arrays, ignore extra
arguments, and reject receivers that are not arrays. Reference fixtures cover
both non-empty and empty arrays plus `None` and numeric receiver errors.
String iteration follows b13726's UTF-8 byte behavior. Reference-generated cases
cover loop metadata on ASCII strings, an empty-string `else`, a multibyte
string whose loop length is two bytes, filtered-loop length recomputation, and
nested string loops; the Emacs and NeLisp outputs match byte for byte.
A seeded string-loop shape adds varied text values, including Unicode,
whitespace, and empty strings, while checking every loop metadata field and
filtered length; it contributes 41 cases to the 64-seed corpus.

`length` and its `count` alias now count UTF-8 string bytes and object keys,
accept arrays, and use b13726's unknown-filter diagnostic for `None` and numeric
receivers. Reference cases cover non-ASCII strings, mappings, empty arrays, and
invalid receiver types.

The `list` filter copies arrays and returns mapping keys for object receivers;
undefined produces an empty array, while `None`, strings, numbers, and booleans
use the reference's unknown-filter error. These return and error cases are
generated directly from b13726 fixtures and pass on both runtimes.

The `keys`, `values`, and `items` filters are restricted to object mappings.
`items` also returns an empty array for `None` and undefined, following the
reference's per-type built-ins. Arrays and other invalid receivers use the
reference error, including undefined hints for `keys` and `values`.
Object method `join` reports b13726's `NotImplemented: object join not implemented`
diagnostic; its fixture generator also captures the reference's exception-form
diagnostics for this method.
Array `join` accepts only string and numeric values, validates its `d` and
`attribute` options, and preserves b13726's receiver, argument-count, and
unexpected-keyword errors. String and object method forms report their separate
reference `NotImplemented` diagnostics.
Array `append` uses the first raw argument slot and ignores later arguments as
the reference does, including retaining a keyword argument object (serialized
as JSON null). `pop` converts its first raw argument with b13726's `as_int`
behavior and reports the normalized failing index and array size; missing
arguments, excess arguments, keyword slots, string indexes, and empty-array
bounds errors have direct fixtures.
Sequence option fallbacks for `sort`, `min`, `max`, `unique`, `sum`, `join`,
`dictsort`, and `get` read the original positional slots after keyword arguments, matching
`func_args::get_kwarg_or_pos` in b13726. `join` also counts raw keyword objects
when validating its maximum argument count.
The `int` and `float` string filters follow the same raw-slot behavior for
`default` and `base` arguments.
In attribute mode, `map` uses the first raw optional slot as its attribute
name, so a keyword occupying that slot leaves the attribute undefined. Array
`slice` filters and methods type-check keyword objects in positional slots
before reporting missing arguments.
Object `get` works as a method and a filter, accepts string keys with an
optional positional fallback, and matches the reference count and key-type
diagnostics.
The `dictsort` filter now rejects non-object receivers with b13726's typed
unknown-filter diagnostic, including the undefined variable hint.
The `abs` filter likewise uses the source's Integer and Float receiver table;
other types report the typed unknown-filter error instead of a generic numeric
conversion error. Seeded float and int64 shapes exercise `abs` on negative
zero and signed minimum values.
Jinja methods on Integer, Float, Boolean, `None`, and undefined receivers now
follow the per-type built-in tables in b13726 `value.cpp`. Numeric `abs`,
`int`, `float`, `safe`, `string`, and `tojson`, Boolean conversions, `None`'s
empty sequence methods (including `items` and `rejectattr`), undefined methods,
and array/string `default` methods have reference fixtures.
The method tables also cover `string` and `tojson` on arrays and objects, and
`int`, `float`, `string`, `safe`, `tojson`, `indent`, `slice`, and the
`NotImplemented` string `join` method. Method slice arity is checked against
the b13726 receiver-inclusive argument count.
Unknown method calls on string, numeric, Boolean, `None`, object, array, and
undefined receivers compare their exact b13726 callee diagnostics.

### Computed call expressions

The Jinja parser accepts a computed expression as a call target, including an
indexed namespace value. For example, `ns["f"]("Ada")` and
`(ns["f"])(name="Ada")` call a macro stored in the namespace, covering both
positional and keyword binding. A saved `caller` closure stored on a namespace
and invoked by index also matches the reference. Calling undefined properties and indexes preserves the property hint
(`m.missing_key()` and `m["missing_key"]()` report `Callee is not a function: got
Undefined (hint: 'missing_key')` for object, array, string, and integer
receivers). Calling other non-callable values reports their reference
runtime type (Integer, String, None, Boolean, or Array). A bare undefined
function name keeps its identifier hint. Undefined `first`, `length`, `wordcount`,
`items`, `map`, `replace`, and `max` use the reference empty-value handlers
(which ignore arguments); `capitalize` instead checks its no-argument signature. These cases are
covered by `call-computed` and the `callee-*-error` fixtures, generated from the
b13726 test-chat-template executable. Global `tojson` calls and the registered
`test_is_*` builtins (including `callable`, `defined`, membership and typed
comparison) now dispatch through the same reference implementations; their
identifier `defined`/`callable` checks use the full b13726 registry. Registered
global functions also behave as first-class values: a function can be assigned,
called through a variable or parenthesized target, compared to itself, passed to
`callable`, and rendered as an empty string, matching the reference.

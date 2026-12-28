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
| Expressions | Partial | Variables, paths, indexes, literals, boolean operators, comparisons, arithmetic, and `~` concatenation work; calls, tuples, list/dict literals, slices, and Jinja tests remain open |
| Statements and control flow | Partial | Nested `if`/`else` and simple `for` loops work; `elif`, loop `else`, loop metadata, assignments, blocks, macros, and namespaces remain open |
| Filters, tests, functions, errors | Partial | `upper`, `lower`, `trim`, `length`, and default `tojson` work; filter arguments and options, other built-ins, exception text, `raise_exception`, and `strftime_now` remain open |
| Chat API and built-in templates | Partial | `nl-llm-chat-apply` accepts plist/alist messages, `:tools`, `:kwargs`, `:bos`, `:eos`, and `:add-generation-prompt`; built-in names, tool-call normalization, and continuation/prefill policy remain open |
| Whitespace and JSON | Open | Trim markers, whitespace options, `tojson` byte parity |
| Runtime parity and performance | Open | NeLisp compatibility, randomized/reference cases, 50-message timing |

The reference strips one final newline from a source template. The compiler
normalizes CRLF and CR to LF and applies that rule before compiling.
Variable lookup accepts alist, plist, or hash table contexts; paths support
dotted object keys and numeric or quoted string bracket keys.

The open entries name the next cases to implement. No claim is made that the
engine currently covers the full Jinja or chat-template specification.

## Hooks wanted

None identified yet.

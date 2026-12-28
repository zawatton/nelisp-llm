# Grammar task status

## Decision

I am deriving parser and matcher behavior from llama.cpp b13726 and its
reference tests. The first implemented case is a single quoted literal,
`root ::= "a"`: only the matching token continuation is allowed, completion
is exact, and malformed UTF-8 is rejected. Escaped Unicode and pieces ending inside a
valid UTF-8 character are also covered. The implementation is in
`lisp/nl-llm-grammar.el`; its initial test is `test/grammar-test.el`.

## Reference setup

The first LLM bootstrap attempt failed while cloning a sibling and llama.cpp.
A later retry after refreshing `cloud/llm-probe` completed successfully. The
reference source is llama.cpp tag b13726 (MIT), and the local CPU build has the
parser, matcher, and JSON Schema reference test binaries. The upstream grammar
parser test and matcher test both pass in this build.

## Remaining work

- Expand the GBNF parser and matcher to cover the full b13726 parser and
  matcher tests, including classes, any-character, recursion, repetition,
  token references, lazy trigger patterns, and partial UTF-8.
- Implement the JSON Schema converter and match the full reference test file,
  including its regex subset, formats, references, and schema combinators.
- Add reference-generated fixtures, at least 1,000 randomized differential
  cases, and a table of at least 60 reference-derived hand cases.
- Test both runtimes and report measurements for a 150,000-piece vocabulary.

These items remain open and will be completed from reference behavior.

## Hooks wanted

The existing `Makefile` needs `test-grammar` and `test-grammar-nelisp`
targets. The task's file rule permits changes only in the three named Lisp
files, tests, fixtures, and this page, so I have not edited the existing
Makefile. Add these targets when the allowed-file rule is expanded or a
build-file hook is provided.

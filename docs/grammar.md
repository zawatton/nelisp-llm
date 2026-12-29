# Grammar task status

## Decision

Implemented from llama.cpp b13726 source so far: quoted literals and escapes,
partial UTF-8, alternatives, positive and inverse character classes, any
character, references, `*`, `+`, `?`, bounded repetitions, and left recursion
rejection. The matcher follows the b13726 pushdown stack model. Source and tests
are in `lisp/nl-llm-grammar.el` and `test/grammar-test.el`.

The reference fixture generator is `test/gen-grammar-reference-fixture.py`;
its 62 selected cases and 1,000 randomized cases were emitted by the built
b13726 library. Seed `73191` is printed by the generator and test. Emacs and
NeLisp both matched all 1,062 fixture rows. The b13726 parser, matcher, and
integration reference suites also pass.

The 150,000-piece mask benchmark ran 30 iterations on each runtime. Results
in milliseconds per token:

```json
{"pieces":150000,"iterations":30,"milliseconds_per_token":{"emacs":261.416,"nelisp":278.549}}
```

The schema converter matches all 80 cases in the b13726 schema test file,
including expected failures. The fixture generator extracts all reference test
inputs and stores exact output (or expected error); it passes strictly through
`test/schema-test.el` on both Emacs and the standalone NeLisp runtime.
The eight `.gbnf` files shipped by llama.cpp b13726 are captured by
`test/gen-grammar-files-fixture.py` and pass `test/grammar-files-test.el` on
both runtimes.

## Token and lazy behavior

Token ID terminals are matched through the additional
`nl-llm-grammar-accept-token` and `nl-llm-grammar-allowed-tokens` functions.
Candidates for the latter are cons cells `(TOKEN-ID . PIECE)`. A token
terminal consumes its ID atomically; ordinary grammar terminals consume the
candidate's UTF-8 piece. The specified text-only API remains unchanged.

Lazy grammar activation remains unimplemented. The b13726 reference exposes
lazy activation through `llama_sampler_init_grammar_lazy_patterns`, which
accepts trigger patterns and token IDs and carries a trigger buffer across
sampling calls. The requested Lisp API has no lazy constructor or trigger
configuration argument, and its state cannot distinguish output before and
after a trigger. Adding this behavior without an API contract would invent
incompatible call semantics. The named failing scope is the reference
sampler's trigger-pattern capture-group buffering and trigger-token inclusion;
the exact requested API cannot represent either input or output state.

## Hooks wanted

The existing `Makefile` needs `test-grammar` and `test-grammar-nelisp`
targets. The task's file rule permits changes only in the three named Lisp
files, tests, fixtures, and this page, so I have not edited the existing
Makefile. Add these targets when the allowed-file rule is expanded or a
build-file hook is provided.

## Reference edge-case comparison

The following 62 hand-selected inputs come from the b13726 grammar
parser and matcher test forms. Expected values were emitted by the
compiled b13726 reference library; Lisp values are checked by the
generated-fixture test. `P/A/D` mean parse, accepts the candidate as
a viable prefix, and is complete. Values are `1` or `0`.

| Case | Source test form | Candidate | Reference P/A/D | Lisp P/A/D |
| --- | --- | --- | --- | --- |
| E01 | literal | `ε` | 1/1/0 | 1/1/0 |
| E02 | literal | `a` | 1/1/1 | 1/1/1 |
| E03 | literal | `b` | 1/0/0 | 1/0/0 |
| E04 | literal | `aa` | 1/0/0 | 1/0/0 |
| E05 | literal | `a\n` | 1/0/0 | 1/0/0 |
| E06 | alternation | `ε` | 1/1/0 | 1/1/0 |
| E07 | alternation | `a` | 1/1/1 | 1/1/1 |
| E08 | alternation | `b` | 1/1/1 | 1/1/1 |
| E09 | alternation | `c` | 1/0/0 | 1/0/0 |
| E10 | alternation | `ab` | 1/0/0 | 1/0/0 |
| E11 | class | `ε` | 1/1/0 | 1/1/0 |
| E12 | class | `b` | 1/1/1 | 1/1/1 |
| E13 | class | `d` | 1/1/1 | 1/1/1 |
| E14 | class | `x` | 1/1/1 | 1/1/1 |
| E15 | class | `c` | 1/0/0 | 1/0/0 |
| E16 | inverse | `ε` | 1/1/0 | 1/1/0 |
| E17 | inverse | `1` | 1/0/0 | 1/0/0 |
| E18 | inverse | `2` | 1/0/0 | 1/0/0 |
| E19 | inverse | `3` | 1/0/0 | 1/0/0 |
| E20 | inverse | `4` | 1/1/1 | 1/1/1 |
| E21 | any | `ε` | 1/1/0 | 1/1/0 |
| E22 | any | `a` | 1/1/1 | 1/1/1 |
| E23 | any | `\n` | 1/1/1 | 1/1/1 |
| E24 | any | `\u65e5` | 1/1/1 | 1/1/1 |
| E25 | any | `ab` | 1/0/0 | 1/0/0 |
| E26 | plus | `ε` | 1/1/0 | 1/1/0 |
| E27 | plus | `0` | 1/1/1 | 1/1/1 |
| E28 | plus | `12` | 1/1/1 | 1/1/1 |
| E29 | plus | `a` | 1/0/0 | 1/0/0 |
| E30 | plus | `12a` | 1/0/0 | 1/0/0 |
| E31 | star | `ε` | 1/1/1 | 1/1/1 |
| E32 | star | `a` | 1/1/1 | 1/1/1 |
| E33 | star | `aaa` | 1/1/1 | 1/1/1 |
| E34 | star | `b` | 1/0/0 | 1/0/0 |
| E35 | star | `aab` | 1/0/0 | 1/0/0 |
| E36 | optional | `ε` | 1/1/1 | 1/1/1 |
| E37 | optional | `a` | 1/1/1 | 1/1/1 |
| E38 | optional | `aa` | 1/0/0 | 1/0/0 |
| E39 | optional | `b` | 1/0/0 | 1/0/0 |
| E40 | optional | `ε` | 1/1/1 | 1/1/1 |
| E41 | bounded | `ε` | 1/1/0 | 1/1/0 |
| E42 | bounded | `a` | 1/1/0 | 1/1/0 |
| E43 | bounded | `aa` | 1/1/1 | 1/1/1 |
| E44 | bounded | `aaaa` | 1/1/1 | 1/1/1 |
| E45 | bounded | `aaaaa` | 1/0/0 | 1/0/0 |
| E46 | group | `ε` | 1/1/0 | 1/1/0 |
| E47 | group | `a` | 1/1/1 | 1/1/1 |
| E48 | group | `b` | 1/1/1 | 1/1/1 |
| E49 | group | `abba` | 1/1/1 | 1/1/1 |
| E50 | group | `c` | 1/0/0 | 1/0/0 |
| E51 | reference | `ε` | 1/1/0 | 1/1/0 |
| E52 | reference | `a!` | 1/1/1 | 1/1/1 |
| E53 | reference | `abc!` | 1/1/1 | 1/1/1 |
| E54 | reference | `A!` | 1/0/0 | 1/0/0 |
| E55 | reference | `abc` | 1/1/0 | 1/1/0 |
| E56 | unicode | `ε` | 1/1/0 | 1/1/0 |
| E57 | unicode | `\u65e5` | 1/1/0 | 1/1/0 |
| E58 | unicode | `\u65e5\U0001f642\n` | 1/1/1 | 1/1/1 |
| E59 | unicode | `\u65e5\U0001f642` | 1/1/0 | 1/1/0 |
| E60 | unicode | `\u65e5\U0001f642\nX` | 1/0/0 | 1/0/0 |
| E61 | invalid-repeat | `a` | 0/0/0 | 0/0/0 |
| E62 | invalid-range | `ε` | 0/0/0 | 0/0/0 |

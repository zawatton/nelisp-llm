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

The schema converter matches 41 of the 80 cases in the b13726 schema test file
exactly so far. Covered cases include primitive types, integer bounds, typed
arrays and tuples, item bounds, type unions, and `const`/`enum`. The fixture
generator extracts all reference test inputs and stores the exact output (or
expected error); it is checked strictly by `test/schema-test.el`.

## Remaining work

- Token ID grammar terms parse, but cannot be matched through the specified
  API: `PIECES` carries only UTF-8 bytes and has no token ID or vocabulary
  parameter. Add a token ID hook to `nl-llm-grammar-allowed` and
  `nl-llm-grammar-accept` to complete token matching.
- Lazy grammars need trigger words, trigger patterns, and token IDs, but the
  requested `parse`, `start`, and `accept` APIs expose no lazy configuration.
  Add an optional lazy configuration hook to complete this item.
- The strict 80-case schema test reports these 39 mismatches: `array with empty
  items and prefixItems`; `min + max items with min + max values across zero`;
  `min + max items with min + max values`; `simple regexp`; `regexp escapes`;
  `regexp quote`; `regexp with top-level alternation`; `regexp`; `required
  props in original order`; `1 optional prop`; `N optional props`; `required +
  optional props each in original order`; `additional props`; `additional
  props (true)`; `additional props (implicit)`; `empty w/o additional props`;
  `required + additional props`; `optional + additional props`; `required +
  optional + additional props`; `optional props with empty name`; `optional
  props with nested names`; `optional props with common prefix`; `top-level
  $ref`; `anyOf`; `anyOf $ref`; `mix of allOf, anyOf and $ref`; `allOf with
  enum schema`; `allOf with multiple enum schemas`; `allOf with a single
  integer schema`; `allOf with bounded integer and number schemas`; `conflicting
  names`; `description only (no type) treated as unconstrained`; `literal
  string with escapes`; `regexp with non-capturing group`; `regexp with nested
  non-capturing groups`; `unanchored regexp`; `regexp with unsupported
  shorthand`; `regexp with escaped hyphen in a character class`; `regexp with
  escaped hyphen outside a character class`.
- `lisp/nl-llm-regex.el` is still missing; patterns fail the named strict
  cases above. String formats are also not implemented.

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

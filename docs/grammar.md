# Grammar task status

## Decision

This task is source- and reference-driven. No parser, schema converter, or
matcher implementation is added until the specified llama.cpp b13726 source
and reference executables are available. Implementing from memory would violate
the task's source requirement and could silently produce incompatible grammar
acceptance behavior.

## Blocked deliverables

The cloud bootstrap could not retrieve the required upstream sources. The
provided `nelisp` tool-source checkout completed at `lane/cloud-base-r192`, and
the `nelisp-llm` repository was cloned at `cloud/llm-probe`. The task checkout
was created from the locally available `origin/feat/lora` ref as
`cloud/llm-grammar`. The LLM bootstrap then failed while cloning the Photon
sibling because GitHub requested credentials. A temporary bootstrap copy
skipped sibling re-fetches and Photon, but it then failed while cloning
llama.cpp b13726 for the same reason. There is no local llama.cpp source or
build tree in this environment.

Consequently the following items are impossible to implement and verify under
the stated requirements in this environment:

1. The complete GBNF parser and matcher, including exact errors, token
   references, repetition behavior, and left-recursion checks, because
   `src/llama-grammar.*` at b13726 is unavailable.
2. Partial UTF-8 matching behavior, because the reference implementation and
   tests are unavailable.
3. Lazy grammars and trigger matching, because the specified implementation
   source is unavailable.
4. JSON Schema conversion, exact output text, regex subset, formats, reference
   handling, and combinator behavior, because
   `common/json-schema-to-grammar.*` and its test file are unavailable.
5. Reference-generated fixtures, the 1,000-case randomized differential test,
   and the 60-case edge table. Producing expected results by hand is expressly
   disallowed.
6. Validation against every grammar and grammar/schema test in the reference
   tree, and honest per-token timing for a 150,000-piece vocabulary.
7. Emacs and NeLisp test targets and runtime validation. No task code or tests
   were added, so such targets would be misleading. The existing Makefile is
   also outside the permitted file list.

The required upstream source and reference build must be supplied or made
fetchable before these items can be completed. No substitute implementation
or fixtures are claimed here.

## Hooks wanted

- The existing `Makefile` needs `test-grammar` and `test-grammar-nelisp`
  targets, but the task's file rule forbids editing existing Lisp files and
  permits new code only in the three named Lisp files, tests, fixtures, and
  this page. Add those Makefile targets when the allowed-file rule is expanded
  or a build-file hook is provided.

## Branch publication

The required branch commit was created locally, but pushing
`cloud/llm-grammar` to `origin` is currently impossible: the Git HTTPS
transport in this environment cannot read a GitHub username and exits with
`fatal: could not read Username for 'https://github.com': No such device or
address`. The commit remains local on the requested branch.

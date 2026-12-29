#!/usr/bin/env python3
"""Generate Jinja recursion error fixtures from llama.cpp b13726."""

import os
import re
import resource
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path(os.environ.get("LLAMA_REF", "../llama-ref")).resolve()
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for name, message in (("tojson-depth", "value is nested more than 128 levels deep"),
                      ("tojson-separator-undefined",
                       "Undefined (hint: 'absent') is not a string value"),
                      ("split-too-many",
                       "Function 'split' expected between 1 and 3 arguments, got 4"),
                      ("rsplit-too-many",
                       "Function 'rsplit' expected between 1 and 3 arguments, got 4"),
                      ("split-empty", "empty separator"),
                      ("split-empty-before-maxsplit", "empty separator"),
                      ("split-maxsplit-none", "None is not an int value"),
                      ("split-delimiter-kwarg", "KwArg is not a string value"),
                      ("split-maxsplit-kwarg", "KwArg is not an int value"),
                      ("replace-too-few",
                       "Function 'replace' expected between 3 and 999 arguments, got 2"),
                      ("replace-old-type",
                       "Function 'replace' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got Integer"),
                      ("replace-new-type",
                       "Function 'replace' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got Integer"),
                      ("replace-count-type", "String is not an int value"),
                      ("macro-depth", "macro calls are nested more than 128 levels deep"),
                      ("strftime-empty", "strftime_now: failed to format time"),
                      ("strftime-buffer", "strftime_now: failed to format time"),
                      ("int-base-range", "int() base must be 0 or between 2 and 36"),
                      ("int-base-type", "String is not an int value"),
                      ("int-default-type", "String is not an int value"),
                      ("float-default-type", "String is not a float value"),
                      ("float-default-none", "None is not a float value"),
                      ("sum-start-none", "None is not a float value"),
                      ("sum-array-type", "Unknown (built-in) filter 'sum' for type None"),
                      ("sum-too-many", "Function 'sum' expected between 1 and 3 arguments, got 4"),
                      ("sum-none-attribute", "sum: Integer has no attribute 'None'"),
                      ("sum-unknown-keyword", "Function 'sum' got an unexpected keyword argument 'unexpected'"),
                      ("sum-missing-attribute", "sum: Object has no attribute 'price'"),
                      ("sum-boolean", "sum: unsupported operand type Boolean"),
                      ("sort-none", "Unknown (built-in) filter 'sort' for type None"),
                      ("sort-too-many", "Function 'sort' expected between 1 and 4 arguments, got 5"),
                      ("sort-boolean", "Unsupported comparison operator for bool type"),
                      ("min-none", "Unknown (built-in) filter 'min' for type None"),
                      ("min-too-many", "Function 'min' expected between 1 and 4 arguments, got 5"),
                      ("min-boolean", "Unsupported comparison operator for bool type"),
                      ("unique-too-many", "Function 'unique' expected between 1 and 3 arguments, got 4"),
                      ("map-no-arg", "Function 'map' expected between 2 and 999 arguments, got 1"),
                      ("map-bad-filter", "map: filter name must be a string"),
                      ("map-type", "Unknown (built-in) filter 'map' for type Boolean"),
                      ("select-unknown", "select: unknown test 'not-a-test'"),
                      ("selectattr-missing", "Function 'selectattr' expected between 2 and 999 arguments, got 1"),
                      ("select-odd-type", "Function '' expected value of type St10shared_ptrIN5jinja11value_int_tEE, got String"),
                      ("select-div-zero", "divisibleby: division by zero"),
                      ("select-div-missing", "Function '' expected between 2 and 999 arguments, got 1"),
                      ("select-eq-missing", "Function '' expected between 2 and 2 arguments, got 1"),
                      ("select-lower-type", "Function '' expected value of type St10shared_ptrIN5jinja14value_string_tEE, got Integer"),
                      ("reverse-type", "Unknown (built-in) filter 'reverse' for type Integer"),
                      ("reverse-none", "Unknown (built-in) filter 'reverse' for type None"),
                      ("first-none", "Unknown (built-in) filter 'first' for type None"),
                      ("last-number", "Unknown (built-in) filter 'last' for type Integer"),
                      ("length-none", "Unknown (built-in) filter 'length' for type None"),
                      ("length-number", "Unknown (built-in) filter 'length' for type Integer"),
                      ("list-none", "Unknown (built-in) filter 'list' for type None"),
                      ("list-number", "Unknown (built-in) filter 'list' for type Integer"),
                      ("list-boolean", "Unknown (built-in) filter 'list' for type Boolean"),
                      ("list-string", "Unknown (built-in) filter 'list' for type String"),
                      ("keys-array", "Unknown (built-in) filter 'keys' for type Array"),
                      ("keys-none", "Unknown (built-in) filter 'keys' for type None"),
                      ("keys-undefined", "Unknown (built-in) filter 'keys' for type Undefined (hint: 'absent')"),
                      ("values-array", "Unknown (built-in) filter 'values' for type Array"),
                      ("values-none", "Unknown (built-in) filter 'values' for type None"),
                      ("values-undefined", "Unknown (built-in) filter 'values' for type Undefined (hint: 'absent')"),
                      ("items-array", "Unknown (built-in) filter 'items' for type Array"),
                      ("object-join", "NotImplemented: object join not implemented"),
                      ("join-string", "NotImplemented: String join builtin not implemented"),
                      ("join-none", "Unknown (built-in) filter 'join' for type None"),
                      ("join-number", "Unknown (built-in) filter 'join' for type Integer"),
                      ("join-bad-item", "join() can only join arrays of strings or numerics"),
                      ("join-too-many", "Function 'join' expected between 1 and 3 arguments, got 4"),
                      ("join-unknown-keyword", "Function 'join' got an unexpected keyword argument 'unexpected'"),
                      ("join-undefined-keyword", "Function 'join' got an unexpected keyword argument 'unexpected'"),
                      ("join-undefined-too-many", "Function 'join' expected between 1 and 3 arguments, got 4"),
                      ("join-object-filter", "NotImplemented: object join not implemented"),
                      ("append-missing", "Function 'append' expected between 2 and 999 arguments, got 1"),
                      ("pop-too-many", "Function 'pop' expected between 1 and 2 arguments, got 3"),
                      ("pop-type", "String is not an int value"),
                      ("pop-oob", "Index 2 out of bounds for array of size 1"),
                      ("pop-negative-oob", "Index -1 out of bounds for array of size 1"),
                      ("pop-empty-oob", "Index -1 out of bounds for array of size 0"),
                      ("get-missing", "Function 'get' expected between 2 and 3 arguments, got 1"),
                      ("get-key-type", "get: second argument must be a string (key)"),
                      ("get-too-many", "Function 'get' expected between 2 and 3 arguments, got 4"),
                      ("get-filter-missing", "Function 'get' expected between 2 and 3 arguments, got 1"),
                      ("get-filter-unknown-type", "Unknown (built-in) filter 'get' for type String"),
                      ("dictsort-array", "Unknown (built-in) filter 'dictsort' for type Array"),
                      ("dictsort-none", "Unknown (built-in) filter 'dictsort' for type None"),
                      ("dictsort-number", "Unknown (built-in) filter 'dictsort' for type Integer"),
                      ("dictsort-undefined", "Unknown (built-in) filter 'dictsort' for type Undefined (hint: 'absent')"),
                      ("abs-string", "Unknown (built-in) filter 'abs' for type String"),
                      ("abs-array", "Unknown (built-in) filter 'abs' for type Array"),
                      ("abs-boolean", "Unknown (built-in) filter 'abs' for type Boolean"),
                      ("abs-none", "Unknown (built-in) filter 'abs' for type None"),
                      ("abs-undefined", "Unknown (built-in) filter 'abs' for type Undefined (hint: 'absent')")):
    result = subprocess.run(
        [str(REF / "build/bin/test-chat-template"), "--no-common",
         "--output", "/dev/null", str(ROOT / f"chat-test-{name}-error.jinja")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    diagnostic = result.stdout + result.stderr
    match = re.search(r"^Error: (.+)$", diagnostic, re.MULTILINE)
    if not match:
        match = re.search(r"Exception during execution: (.+)$", diagnostic,
                          re.MULTILINE)
    if result.returncode == 0 or not match or match.group(1) != message:
        raise SystemExit(f"reference did not report the expected {name} error")
    (ROOT / f"fixtures/chat-test-{name}-error.expected").write_text(
        match.group(1) + "\n", encoding="utf-8")
print("reference runtime error fixtures generated")

#!/bin/sh
set -eu
ulimit -c 0
REF=${LLAMA_REF:-../llama-ref}
export LLAMA_REF=$REF
mkdir -p test/fixtures
reference_kwargs_harness=$(mktemp)
"${CXX:-c++}" -O2 \
  -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED -DLLAMA_SUBPROCESS \
  -I"$REF/src/common" -I"$REF/src/vendor/nlohmann/.." \
  -I"$REF/src/vendor/sheredom/.." -I"$REF/src/include" \
  -I"$REF/src/ggml/include" test/gen-chat-kwargs-reference.cpp \
  -o "$reference_kwargs_harness" -Wl,-rpath,"$REF/build/bin" \
  "$REF/build/bin/libllama-common.so.1.2.0" \
  "$REF/build/common/libllama-common-base.a" \
  "$REF/build/bin/libllama.so.1.2.0" \
  "$REF/build/bin/libggml.so.1.3.0" \
  "$REF/build/bin/libggml-cpu.so.1.3.0" \
  "$REF/build/bin/libggml-base.so.1.3.0"
"$reference_kwargs_harness" false '"high"' explicit \
  > test/fixtures/chat-kwargs-preserve-false.expected
"$reference_kwargs_harness" true '"low"' implicit \
  > test/fixtures/chat-kwargs-preserve-true.expected
"$reference_kwargs_harness" null '""' implicit \
  > test/fixtures/chat-kwargs-preserve-none.expected
rm -f "$reference_kwargs_harness"
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-literal.json \
  --output test/fixtures/chat-literal.expected test/chat-literal.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-name.json \
  --output test/fixtures/chat-name.expected test/chat-name.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-missing.json \
  --output test/fixtures/chat-missing.expected test/chat-missing.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-path.json \
  --output test/fixtures/chat-path.expected test/chat-path.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-index.json \
  --output test/fixtures/chat-index.expected test/chat-index.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-upper.json \
  --output test/fixtures/chat-upper.expected test/chat-upper.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-length.json \
  --output test/fixtures/chat-length.expected test/chat-length.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-if.json \
  --output test/fixtures/chat-if.expected test/chat-if.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-for.json \
  --output test/fixtures/chat-for.expected test/chat-for.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-api.json \
  --output test/fixtures/chat-api.expected test/chat-api.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" \
  --json test/chat-api-generation-default.json \
  --output test/fixtures/chat-api-generation-default.expected \
  test/chat-api-generation-default.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-api-generation-disabled.json \
  --output test/fixtures/chat-api-generation-disabled.expected \
  test/chat-api-generation-default.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-kwargs.json \
  --output test/fixtures/chat-kwargs.expected test/chat-kwargs.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-kwargs-reserved.json \
  --output test/fixtures/chat-kwargs-reserved.expected \
  test/chat-kwargs-reserved.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-kwargs-case.json \
  --output test/fixtures/chat-kwargs-case.expected \
  test/chat-kwargs-case.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-ascii-case.json \
  --output test/fixtures/chat-ascii-case.expected \
  test/chat-ascii-case.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-utf8-length.json \
  --output test/fixtures/chat-utf8-length.expected \
  test/chat-utf8-length.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-thinking.json \
  --output test/fixtures/chat-thinking.expected test/chat-thinking.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-prefill.json \
  --output test/fixtures/chat-prefill.expected test/chat-prefill.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-multishape.json \
  --output test/fixtures/chat-multishape.expected test/chat-multishape.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-messages-array.json \
  --output test/fixtures/chat-messages-array.expected test/chat-messages-array.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tools.json \
  --output test/fixtures/chat-tools.expected test/chat-tools.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tools-undefined.json \
  --output test/fixtures/chat-tools-undefined.expected \
  test/chat-tools-optional.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tools-empty.json \
  --output test/fixtures/chat-tools-empty.expected \
  test/chat-tools-optional.jinja >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tools-null.json \
  --output test/fixtures/chat-tools-null.expected \
  test/chat-tools-optional.jinja >/dev/null 2>&1
for case in array-alias-mutation array-nested-alias-mutation array-vector-alias-mutation array-deep-alias-mutation array-deep-empty-alias-mutation array-independent-empty-mutation method-get-keywords object-method-defined strftime-extensions strftime-snapshot strftime-boundary default join undefined-filters pipe-literal is-not negative-index generation conditional not-call conditional-member computed-member loop-control for-filter-not-in set-block set-multiline test-bare-args multiline-calls trailing-comma nested-slice delimiter-literal comment-whitespace global-defined global-function-values argument-spread python-literals call-block test-tests test-registry for-else-empty for-else-values for-filter for-unpack; do
  "$REF/build/bin/test-chat-template" --no-common \
    --json "test/chat-$case.json" \
    --output "test/fixtures/chat-$case.expected" "test/chat-$case.jinja" \
    >/dev/null 2>&1
done
for case in filter escaped test odd lower divisibleby bad-divisor range-zero range-count range-type range-bound raise-count raise-type raise-object raise-alias spread-string spread-object spread-none spread-undefined spread-keywords-array spread-keywords-none spread-keywords-string spread-keywords-key spread-keywords-undefined spread-macro-string spread-macro-keywords-array spread-macro-keywords-key default-no-arg default-count undefined-comparison null-arithmetic mixed-comparison array-subtraction integer-div-zero integer-mod-zero strftime-zero strftime-nonstring strftime-keyword wordcount tojson-count first-string last-string string-reverse string-sort string-min string-max string-unique string-select string-reject string-selectattr string-rejectattr string-sum string-items string-keys string-values string-list string-map string-dictsort safe-array string-slice-empty string-slice-one string-slice-two string-slice-type string-slice-many bool-slice none-int none-float undefined-int undefined-float array-int array-float object-int object-float string-strip-type strip-too-many lstrip-too-many rstrip-unknown-keyword filter-strip-too-many filter-strip-unknown-keyword format-unsupported format-missing format-keyword undefined-upper-too-many undefined-upper-unknown-keyword undefined-strip-too-many undefined-strip-unknown-keyword select-eq-too-many selectattr-eq-too-many select-escaped select-filter tuple-append tuple-pop tuple-pop-oob e-alias e-alias-undefined unknown-filter-string unknown-filter-integer-method unknown-filter-none unknown-filter-undefined unknown-filter-array unknown-filter-object unknown-filter-boolean unknown-filter-float unknown-method-string unknown-method-integer unknown-method-none unknown-method-undefined unknown-method-array unknown-method-object unknown-method-boolean unknown-method-float callee-index-missing callee-member-object callee-member-array callee-member-string callee-member-integer callee-integer callee-string callee-none callee-boolean callee-array callee-undefined undefined-capitalize-extra global-tojson-empty global-test-odd-empty global-test-eq-one global-test-in-integer-haystack global-test-in-string-needle global-test-in-none-haystack global-test-odd-string global-test-lower-integer global-test-divisibleby-string global-test-test-integer global-test-odd-keyword global-test-in-keyword undefined-method-join-keyword undefined-method-join-count string-join-method array-slice-method-empty string-slice-method-empty; do
  test_case="test-$case-error"
  error_log=$(mktemp)
  if "$REF/build/bin/test-chat-template" --no-common \
    --json test/chat-test-errors.json \
    --output /tmp/nelisp-test-error.out "test/chat-$test_case.jinja" \
    >"$error_log" 2>&1; then
    rm -f "$error_log"
    echo "reference unexpectedly accepted Jinja $case test" >&2
    exit 1
  else
    if [ "$case" = filter ] || [ "$case" = escaped ] || [ "$case" = format-unsupported ] || [ "$case" = select-escaped ] || [ "$case" = select-filter ] || [ "$case" = string-join-method ]; then
      sed -n 's/.*NotImplemented: /NotImplemented: /p' "$error_log" | tail -n 1 \
        > "test/fixtures/chat-$test_case.expected"
    else
      sed -n 's/^Error: //p' "$error_log" | tail -n 1 \
        > "test/fixtures/chat-$test_case.expected"
    fi
    rm -f "$error_log"
  fi
done
raise_log=$(mktemp)
ulimit -c 0
if "$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-raise-exception.json \
  --output /tmp/nelisp-raise-exception.out test/chat-raise-exception.jinja \
  >"$raise_log" 2>&1; then
  rm -f "$raise_log"
  echo "reference unexpectedly accepted raise_exception" >&2
  exit 1
else
  sed -n 's/^Error: //p' "$raise_log" | tail -n 1 \
    > test/fixtures/chat-raise-exception.expected
  rm -f "$raise_log"
fi
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-strftime-now.json \
  --output test/fixtures/chat-strftime-now.expected test/chat-strftime-now.jinja \
  >/dev/null 2>&1
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-tojson.json \
  --output test/fixtures/chat-tojson.expected test/chat-tojson.jinja \
  >/dev/null 2>&1
for case in arithmetic compare concat chain boolean tojson-ascii tojson-sort tojson-indent tojson-separators tojson-positional trim-markers trim-chars replace capitalize title abs int int-default int-base float float-default number-exponents safe indent sum sort sort-options unique unique-case map-attribute map-filter selectattr rejectattr select-odd reject-odd method-split method-rsplit method-prefix method-alnum method-format method-array method-array-mutate method-mapping scalar-methods undefined-methods method-string-builtins macro-calls macro-unpack filter-block unary hex-escapes dict-call namespace-call namespace-set mapping-items mapping-list mapping-numeric-key slice set list-literal mapping-literal tuple-literal mapping-conditional set-unpack for-multiline comment-delimiter add-coercion dictsort-filter macro-mapping macro-late-binding scope-assignments mapping-membership whitespace-defaults min max min-attribute min-case max-attribute max-case reverse first last first-empty last-empty defined not-defined tests string-tests parity divisibleby equality-tests type-tests membership range count default-bool join-attribute elif call-computed call-computed-kwargs call-computed-caller undefined-filter-arity global-functions; do
  "$REF/build/bin/test-chat-template" --no-common \
    --json "test/chat-$case.json" \
    --output "test/fixtures/chat-$case.expected" "test/chat-$case.jinja" \
    >/dev/null 2>&1
done
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-loop.json \
  --output test/fixtures/chat-loop.expected test/chat-loop.jinja \
  >/dev/null 2>&1
python3 test/gen-chat-random.py
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-random.json \
  --output test/fixtures/chat-random.expected test/chat-random.jinja \
  >/dev/null 2>&1
python3 test/gen-chat-random-shapes.py
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-random-shapes.json \
  --output test/fixtures/chat-random-shapes.expected test/chat-random-shapes.jinja \
  >/dev/null 2>&1
python3 test/gen-chat-random-messages.py
"$REF/build/bin/test-chat-template" --no-common \
  --json test/chat-random-messages.json \
  --output test/fixtures/chat-random-messages.expected test/chat-random-messages.jinja \
  >/dev/null 2>&1
python3 test/gen-chat-model-sweep.py
python3 test/gen-chat-hand-cases.py
python3 test/gen-chat-runtime-errors.py
python3 test/gen-chat-builtin-names.py

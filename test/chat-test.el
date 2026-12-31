;;; chat-test.el --- Jinja and chat tests -*- lexical-binding: t; -*-

(setq load-prefer-newer t)

(load (expand-file-name "../lisp/nl-llm-jinja.el"
                        (file-name-directory (or load-file-name buffer-file-name
                                                 default-directory))) nil t)
(require 'nl-llm-chat)

(defvar nl-llm-chat-test-failures 0)

(defun nl-llm-chat-test-bytes-equal-p (left right)
  "Compare rendered text and reference files as exact UTF-8 byte strings."
  (and (stringp left) (stringp right)
       (equal (string-as-unibyte left) (string-as-unibyte right))))

(defun nl-llm-chat-test-check (name result)
  (princ (format "%-52s %s\n" name (if result "PASS" "FAIL")))
  (unless result
    (setq nl-llm-chat-test-failures (1+ nl-llm-chat-test-failures))))

(defun nl-llm-chat-test-render-error (template)
  "Return the render error for TEMPLATE, or nil when it succeeds."
  (condition-case problem
      (nl-llm-jinja-render (nl-llm-jinja-compile template) nil)
    (error (error-message-string problem))))

(defun nl-llm-chat-test-sweep-apply (fields template)
  "Render a model sweep scenario FIELDS using TEMPLATE.
Preserve an omitted tools field as undefined, as the reference does."
  (let ((options (append (list :template template)
                         (when (assoc "tools" fields)
                           (list :tools (cdr (assoc "tools" fields))))
                         (list :bos (cdr (assoc "bos_token" fields))
                               :eos (cdr (assoc "eos_token" fields)))
                         (when (assoc "add_generation_prompt" fields)
                           (list :add-generation-prompt
                                 (not (eq (cdr (assoc "add_generation_prompt" fields))
                                          :false))))
                         (when (assoc "enable_thinking" fields)
                           (list :kwargs
                                 (list :enable_thinking
                                       (cdr (assoc "enable_thinking" fields))))))))
    (nl-llm-chat-apply (cdr (assoc "messages" fields)) options)))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory
                (or load-file-name buffer-file-name default-directory)))))
       (template (with-temp-buffer
                   (insert-file-contents (expand-file-name "test/chat-literal.jinja" root))
                   (buffer-string)))
       (expected (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name "test/fixtures/chat-literal.expected" root))
                   (buffer-string))))
  (nl-llm-chat-test-check
   "literal template matches llama.cpp b13726"
   (nl-llm-chat-test-bytes-equal-p
    (nl-llm-jinja-render (nl-llm-jinja-compile template) nil) expected))
  (nl-llm-chat-test-check
   "empty template renders empty string"
   (equal (nl-llm-jinja-render (nl-llm-jinja-compile "") nil) ""))
  (nl-llm-chat-test-check
   "non-string template is rejected"
   (condition-case nil (progn (nl-llm-jinja-compile nil) nil) (error t))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (expected (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name
                     "test/fixtures/chat-raise-exception.expected" root))
                   (string-trim (buffer-string)))))
  (nl-llm-chat-test-check
   "raise_exception matches b13726 diagnostic"
   (condition-case error-data
       (progn (nl-llm-jinja-render
               (nl-llm-jinja-compile "{{ raise_exception(\"halt\") }}") nil)
              nil)
     (error (equal (error-message-string error-data) expected)))))

(dolist (name '("filter" "escaped" "test" "odd" "lower"
                "divisibleby" "bad-divisor" "range-zero" "range-count"
                "range-type" "range-bound" "range-stop-none"
                "range-first-keyword" "range-stop-keyword" "range-stop-string"
                "dict-scalar" "dict-kw-before-iterable"
                "dict-second-iterable" "namespace-kw-before-iterable"
                "dict-array-member" "dict-short-pair"
                "dict-array-key" "dict-undefined-key"
                "object-membership-array-key"
                "dict-unhashable-tuple"
                "mapping-array-key" "mapping-undefined-key"
                "raise-count" "raise-type" "raise-keyword-first"
                "default-no-arg" "undefined-comparison" "null-arithmetic"
                "mixed-comparison" "array-subtraction" "integer-div-zero"
                "integer-mod-zero" "strftime-zero" "strftime-nonstring"
                "strftime-keyword" "strftime-keyword-first"
                "wordcount" "tojson-count" "raise-object" "raise-alias"
                "spread-string" "spread-object" "spread-none"
                "spread-undefined" "spread-keywords-array"
                "spread-keywords-none" "spread-keywords-string"
                "spread-keywords-key" "spread-keywords-undefined"
                "spread-macro-string" "spread-macro-keywords-array"
                "spread-macro-keywords-key"
                "default-count" "first-string" "last-string"
                "string-reverse" "string-sort" "string-min" "string-max"
                "string-unique" "string-select" "string-reject"
                "string-selectattr" "string-rejectattr" "string-sum"
                "string-items" "string-keys" "string-values" "string-list"
                "string-map" "string-dictsort" "safe-array"
                "string-slice-empty" "string-slice-one"
                "string-slice-two" "string-slice-type"
                "string-slice-many" "bool-slice" "none-int" "none-float"
                "undefined-int" "undefined-float" "array-int" "array-float"
                "object-int" "object-float" "string-strip-type"
                "strip-too-many" "lstrip-too-many"
                "rstrip-unknown-keyword" "filter-strip-too-many"
                "filter-strip-unknown-keyword" "format-unsupported"
                "format-missing" "format-keyword" "undefined-upper-too-many"
                "undefined-upper-unknown-keyword" "undefined-strip-too-many"
                "undefined-strip-unknown-keyword" "select-eq-too-many"
                "selectattr-eq-too-many" "select-escaped" "select-filter" "tuple-append"
                "tuple-pop" "tuple-pop-oob"
                "tojson-depth" "tojson-separator-undefined" "tojson-undefined"
                "split-too-many" "rsplit-too-many" "split-empty"
                "split-empty-before-maxsplit"
                "split-maxsplit-none" "split-delimiter-kwarg"
                "split-maxsplit-kwarg" "replace-too-few"
                "replace-old-type" "replace-new-type" "replace-count-type"
                "startswith-too-few" "startswith-type" "endswith-too-few"
                "endswith-type" "upper-extra" "lower-kwarg"
                "title-extra" "capitalize-extra" "isalnum-extra"
                "macro-depth" "strftime-empty"
                "macro-argument-missing"
                "strftime-buffer" "int-base-range" "int-base-type"
                "int-default-type" "float-default-type"
                "float-default-none" "sum-start-none" "caller-missing"
                "sum-array-type" "sum-too-many"
                "sum-none-attribute"
                "sum-unknown-keyword" "sum-missing-attribute"
                "sum-boolean" "sort-none" "sort-too-many"
                "sort-boolean" "min-none" "min-too-many" "min-boolean"
                "unique-too-many" "map-no-arg" "map-bad-filter" "map-type"
                "select-unknown" "selectattr-missing" "select-odd-type"
                "select-div-zero" "select-div-missing" "select-eq-missing"
                "select-lower-type" "reverse-type" "reverse-none"
                "indent-none" "indent-number" "indent-undefined"
                "indent-negative-width" "indent-too-many"
                "if-eof" "for-eof" "filter-eof" "call-eof"
                "macro-eof" "set-eof"
                "expr-empty-eof" "expr-value-eof" "if-tag-eof"
                "for-tag-eof"
                "expr-operator-eof" "expr-operator-closed"
                "expr-unclosed-group"
                "expr-trailing-operand"
                "expr-unsupported-operator"
                "expr-unclosed-list"
                "expr-unclosed-mapping"
                "expr-unterminated-string"
                "stmt-end-if" "stmt-else-top" "stmt-elif-top"
                "stmt-end-for" "stmt-unknown"
                "stmt-if-empty"
                "stmt-for-missing-in" "stmt-for-missing-target"
                "stmt-set-empty"
                "stmt-call-empty" "stmt-filter-empty" "stmt-macro-empty"
                "stmt-for-empty" "stmt-for-empty-source" "stmt-set-no-value"
                "stmt-macro-empty-name" "stmt-call-no-parens"
                "stmt-call-extra"
                "stmt-else-extra" "stmt-filter-extra"
                "stmt-if-missing-operand" "stmt-if-extra" "stmt-for-extra"
                "stmt-for-filter-empty" "stmt-macro-extra"
                "stmt-macro-empty-arg" "stmt-set-extra" "stmt-set-binary-lhs"
                "expr-empty-closed" "expr-not-closed"
                "expr-not-eof"
                "comment-empty-eof" "comment-body-eof" "comment-trim-eof"
                "escape-unknown" "escape-hex-short" "escape-hex-invalid"
                "escape-hex-incomplete" "escape-end"
                "first-none" "last-number" "length-none" "length-number"
                "list-none" "list-number" "list-boolean" "list-string"
                "keys-array" "keys-none" "keys-undefined"
                "values-array" "values-none" "values-undefined"
                "items-array" "object-join" "join-string" "join-none"
                "join-number" "join-bad-item" "join-too-many"
                "join-keyword-too-many"
                "join-unknown-keyword" "join-undefined-keyword"
                "join-undefined-too-many" "join-object-filter"
                "append-missing" "default-keyword-slot"
                "slice-filter-keyword-slot" "slice-method-keyword-slot"
                "pop-too-many"
                "pop-keyword-slot"
                "pop-keyword-and-positional" "pop-type" "pop-oob"
                "pop-negative-oob" "pop-empty-oob" "get-missing"
                "get-keyword-slot" "get-key-type" "get-too-many"
                "get-filter-missing"
                "get-filter-unknown-type" "dictsort-array" "dictsort-none"
                "dictsort-number" "dictsort-undefined" "abs-string"
                "abs-array" "abs-boolean" "abs-none" "abs-undefined" "e-alias" "e-alias-undefined" "unknown-filter-string" "unknown-filter-integer-method" "unknown-filter-none" "unknown-filter-undefined" "unknown-filter-array" "unknown-filter-object" "unknown-filter-boolean" "unknown-filter-float"
                "unknown-method-string" "unknown-method-integer" "unknown-method-none" "unknown-method-undefined" "unknown-method-array" "unknown-method-object" "unknown-method-boolean" "unknown-method-float"
                "callee-index-missing" "callee-member-object" "callee-member-array" "callee-member-string" "callee-member-integer" "callee-integer" "callee-string"
                "callee-none" "callee-boolean" "callee-array" "callee-undefined" "undefined-capitalize-extra" "global-tojson-empty" "global-test-odd-empty" "global-test-eq-one" "global-test-in-integer-haystack" "global-test-in-string-needle" "global-test-in-none-haystack" "global-test-odd-string" "global-test-lower-integer" "global-test-divisibleby-string" "global-test-test-integer" "global-test-odd-keyword" "global-test-in-keyword"
                "undefined-method-join-keyword" "undefined-method-join-count"
                "string-join-method" "array-slice-method-empty" "string-slice-method-empty"))
  (let ((template (with-temp-buffer
                    (insert-file-contents
                     (format "test/chat-test-%s-error.jinja" name))
                    (buffer-string)))
        (expected (with-temp-buffer
                    (insert-file-contents
                     (format "test/fixtures/chat-test-%s-error.expected" name))
                    (string-trim (buffer-string)))))
    (nl-llm-chat-test-check
     (format "is %s matches b13726 error" name)
     (equal (nl-llm-chat-test-render-error template) expected))))

(let ((root (file-name-directory
             (directory-file-name
              (file-name-directory (or load-file-name buffer-file-name
                                       default-directory))))))
  (dolist (case '("name" "missing" "path" "index" "upper" "length" "count"
                  "if" "elif" "for" "for-multiline" "range" "slice" "generation" "conditional" "conditional-member" "mapping-conditional" "not-call" "computed-member" "loop-control" "for-filter-not-in" "set-block" "set-multiline" "set-unpack" "test-bare-args" "multiline-calls" "trailing-comma" "nested-slice" "delimiter-literal" "comment-delimiter" "add-coercion" "dictsort-filter" "macro-mapping" "macro-late-binding" "scope-assignments" "mapping-membership" "whitespace-defaults" "for-else-empty" "for-else-values" "for-filter" "for-unpack" "set" "strftime-now" "method-split" "method-rsplit" "method-prefix" "method-alnum" "method-format" "method-array" "method-array-mutate" "array-alias-mutation" "array-nested-alias-mutation" "array-vector-alias-mutation" "array-deep-alias-mutation" "array-deep-empty-alias-mutation" "array-independent-empty-mutation" "strftime-extensions" "strftime-snapshot" "strftime-boundary" "method-mapping" "macro-calls" "macro-unpack" "filter-block" "unary" "hex-escapes" "undefined-filters" "pipe-literal" "is-not" "negative-index" "dict-call" "namespace-call" "namespace-set" "mapping-items" "mapping-list" "mapping-numeric-key" "list-literal" "mapping-literal" "tuple-literal" "defined" "tests" "string-tests" "parity" "divisibleby" "equality-tests" "type-tests" "membership" "tojson" "arithmetic" "compare" "concat"
                  "boolean" "default" "default-bool" "trim-chars" "join" "join-attribute" "tojson-ascii"
                  "tojson-sort" "tojson-indent" "tojson-separators" "tojson-positional" "trim-markers" "replace" "capitalize"
                  "title" "abs" "int" "int-default" "int-base" "float" "float-default" "number-exponents" "safe" "indent" "sum" "sort" "sort-options" "unique" "unique-case" "map-attribute" "map-filter" "selectattr" "rejectattr" "select-odd" "reject-odd" "min" "max" "min-attribute" "min-case" "max-attribute" "max-case"
                  "reverse" "first" "last" "scalar-methods" "undefined-methods"
                  "method-get-keywords" "object-method-defined"
                  "method-string-builtins"
                  "first-empty" "last-empty" "not-defined"
                  "comment-whitespace" "global-defined"
                  "global-function-values" "argument-spread" "python-literals"
                  "test-tests" "test-registry" "chain"
                  "call-block" "call-computed" "call-computed-kwargs" "call-computed-caller" "undefined-filter-arity" "global-functions"))
    (let* ((template-file (expand-file-name (concat "test/chat-" case ".jinja") root))
           (expected-file (expand-file-name
                           (concat "test/fixtures/chat-" case ".expected") root))
           (template (with-temp-buffer
                       (insert-file-contents template-file)
                       (buffer-string)))
           (vars (cond ((equal case "dict-call")
                        '(("data" . (("c" . 3) ("d" . 4)))))
                       ((equal case "not-defined") '(("flag" . t)))
                       ((equal case "name") '(("name" . "Ada")))
                       ((equal case "path")
                        '(("user" . (("name" . "Ada")))))
                       ((equal case "index")
                        '(("items" . ["first" "second"])))
                       ((equal case "upper") '(("value" . "hello")))
                       ((equal case "length") '(("values" . [1 2 3])))
                       ((equal case "count") '(("values" . ["a" "b" "c"])))
                       ((equal case "if") '(("enabled" . t)))
                       ((equal case "conditional")
                        '(("name" . "Ada") ("enabled" . :false)
                          ("number" . -4) ("fallback" . "Other")
                          ("use_fallback" . t) ("first" . :false)
                          ("second" . t)))
                       ((equal case "conditional-member")
                        '(("record" . (("name" . "Parent")
                                       ("primary" . (("name" . "Child")))))))
                       ((equal case "not-call")
                        '(("enabled" . :false) ("text" . "alpha")
                          ("number" . 3)))
                       ((equal case "computed-member")
                        '(("messages" . [( ("role" . "user"))
                                            (("role" . "assistant"))])
                          ("tool_calls" .
                           [(("function" . (("name" . "first"))))
                            (("function" . (("name" . "last"))))])))
                       ((equal case "loop-control")
                        '(("values" . [1 2 3]) ("empty" . [])))
                       ((equal case "for-filter-not-in")
                        '(("data" . (("a" . 1) ("b" . 2) ("c" . 3)))
                          ("excluded" . ["b"])))
                       ((equal case "method-get-keywords")
                        '(("messages" . [(("role" . "user")
                                          ("content" . (("x" . 1))))])))
                       ((equal case "object-method-defined")
                        '(("messages" . [(("role" . "user")
                                          ("content" . (("a" . "b")
                                                        ("keys" . 7))))])))
                       ((equal case "mapping-conditional")
                        '(("enabled" . t)))
                       ((equal case "set-unpack")
                        '(("value" . "12.34")))
                       ((equal case "add-coercion")
                        '(("left" . "a") ("right" . "b")))
                       ((equal case "dictsort-filter")
                        '(("data" . (("z" . 1) ("a" . 2)))))
                       ((equal case "macro-mapping")
                        '(("data" . (("name" . "Ada")))))
                       ((equal case "macro-late-binding") nil)
                       ((equal case "scope-assignments")
                        '(("items" . [1 2])))
                       ((equal case "mapping-membership")
                        '(("data" . ((role . "user")))))
                       ((equal case "set-block")
                        '(("value" . "chat") ("enabled" . t)))
                       ((equal case "test-bare-args")
                        '(("spec" . :false) ("enabled" . t)))
                       ((equal case "multiline-calls")
                        '(("follow" . (("name" . "Ada")))
                          ("value" . " a cat ")))
                       ((equal case "nested-slice")
                        '(("w" . (("word" . "abcdef") ("st" . [2 5])))
                          ("words" . ["zero" "one"]) ("values" . [1])))
                       ((equal case "elif") '(("value" . 2)))
                       ((equal case "defined") '(("name" . "x")))
                       ((equal case "tests")
                        '(("nil" . nil) ("amount" . 8) ("label" . "ok")
                          ("yes" . t) ("no" . :false)))
                       ((equal case "string-tests") nil)
                       ((equal case "parity") nil)
                       ((equal case "divisibleby") nil)
                       ((equal case "equality-tests") nil)
                       ((equal case "type-tests")
                        '(("whole" . 4) ("fraction" . 2.5)
                          ("object" . (("a" . 1))) ("array" . [1 2])
                          ("none" . nil)))
                       ((equal case "chain") '(("x" . 42) ("y" . 500)))
                       ((equal case "membership") '(("items" . ["a" "b"])))
                       ((equal case "compare") '(("role" . "user")))
                       ((equal case "boolean")
                        '(("enabled" . t) ("count" . 2)))
                       ((equal case "join") '(("items" . ["a" "b" "c"])))
                       ((equal case "join-attribute")
                        '(("users" . [( ("name" . "Ada")) (("name" . "Lin"))])))
                       ((equal case "tojson")
                        '(("data" . (("a" . 1) ("b" . "ok")))))
                       ((equal case "tojson-ascii")
                        '(("data" . "✓ 😀")))
                       ((equal case "tojson-sort")
                        '(("data" . (("z" . 0) ("a" . 1)))))
                       ((equal case "tojson-indent")
                        '(("data" . (("z" . [1 (("b" . "x"))])
                                     ("a" . [])))))
                       ((equal case "tojson-separators")
                        '(("data" . (("a" . 1) ("b" . 2)))))
                       ((equal case "tojson-positional")
                        '(("data" . (("z" . "✓") ("a" . 1)))))
                       ((equal case "trim-markers") '(("name" . "x")))
                       ((equal case "replace") '(("value" . "red blue red")))
                       ((equal case "capitalize") '(("value" . "hELLO WORLD")))
                       ((equal case "title")
                        '(("value" . "hELLO wORLD-test")))
                       ((equal case "abs") '(("value" . -3.14)))
                       ((equal case "int") '(("value" . "-2.6")))
                       ((equal case "int-default") nil)
                       ((equal case "int-base") nil)
                       ((equal case "float") '(("value" . "-2.625")))
                       ((equal case "float-default") nil)
                       ((equal case "number-exponents") nil)
                       ((equal case "safe") '(("value" . t)))
                       ((equal case "indent") '(("value" . "one\n\nthree\n")))
                       ((equal case "sum")
                        '(("rows" . [(("rank" . 5)) (("rank" . 2))])))
                       ((or (equal case "sort") (equal case "sort-options")) nil)
                       ((or (equal case "list-literal")
                            (equal case "mapping-literal")
                            (equal case "tuple-literal")) nil)
                       ((equal case "slice") nil)
                       ((equal case "method-split")
                        '(("text" . "alpha-beta-gamma")))
                       ((equal case "method-rsplit")
                        '(("text" . "alpha-beta-gamma")))
                       ((equal case "method-prefix")
                        '(("text" . "alpha-beta") ("prefix" . "alpha")
                          ("suffix" . "beta")))
                       ((equal case "method-alnum")
                        '(("text" . "Alpha42")))
                       ((equal case "method-format")
                        '(("text" . "{}:{}") ("name" . "Ada") ("count" . 3)))
                       ((equal case "method-array")
                        '(("items" . [3 1 2])))
                       ((equal case "method-mapping")
                        '(("data" . (("b" . 2) ("a" . 1)))))
                       ((equal case "macro-unpack")
                        '(("xs" . [1 2]) ("kw" . (("c" . 5)))))
                       ((equal case "filter-block")
                        '(("value" . "hello World") ("padded" . "  spaced _")))
                       ((equal case "unary") '(("n" . 3) ("x" . -1.5)))
                       ((equal case "undefined-filters") nil)
                       ((equal case "negative-index")
                        '(("items" . ["a" "b" "c"]) ("text" . "abc def")))
                       ((equal case "is-not")
                        '(("text" . "x") ("number" . 3)))
                       ((equal case "pipe-literal")
                        '(("value" . "object | object")))
                       ((equal case "hex-escapes")
                        '(("message" . (("content" . "\0a\0b\0")))))
                       ((equal case "set") nil)
                       ((or (equal case "unique") (equal case "unique-case")) nil)
                       ((or (equal case "map-attribute")
                            (equal case "map-filter")) nil)
                       ((or (equal case "selectattr")
                            (equal case "rejectattr")) nil)
                       ((or (equal case "select-odd")
                            (equal case "reject-odd")) nil)
                       ((or (equal case "min") (equal case "max"))
                        '(("values" . [5 2 8])))
                       ((equal case "min-attribute")
                        '(("rows" . [(("rank" . 5) ("name" . "five"))
                                     (("rank" . 2) ("name" . "two"))])))
                       ((equal case "min-case") '(("values" . ["a" "B"])))
                       ((equal case "max-attribute")
                        '(("rows" . [(("rank" . 5) ("name" . "five"))
                                     (("rank" . 2) ("name" . "two"))])))
                       ((equal case "max-case") '(("values" . ["a" "B"])))
                       ((equal case "reverse")
                        '(("items" . ["a" "b" "c"])))
                       ((or (equal case "first") (equal case "last"))
                        '(("items" . ["a" "b"])))
                       ((or (equal case "first-empty")
                            (equal case "last-empty"))
                        '(("items" . [])))
                       ((equal case "for") '(("items" . ["a" "b" "c"])))
                       ((equal case "for-else-empty") '(("items" . [])))
                       ((equal case "for-else-values") '(("items" . [1 2])))
                       ((equal case "for-filter") '(("items" . [1 2 3])))
                       ((equal case "for-unpack")
                        '(("data" . (("x" . 1) ("y" . 2)))))))
           (expected (with-temp-buffer
                       (insert-file-contents expected-file)
                       (buffer-string))))
      (nl-llm-chat-test-check
       (format "%s variable follows llama.cpp b13726" case)
       (nl-llm-chat-test-bytes-equal-p
        (nl-llm-jinja-render (nl-llm-jinja-compile template) vars)
        expected)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (expected (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name "test/fixtures/chat-api.expected" root))
                   (buffer-string))))
  (nl-llm-chat-test-check
   "chat API renders OpenAI plist messages against reference"
   (equal
    (nl-llm-chat-apply
     '((:role "user" :content "Hi")
       (("role" . "assistant") ("content" . "Hello")))
     '(:template "{% for message in messages %}{{ message.role }}:{{ message.content }}
{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
       :add-generation-prompt t))
    expected)))

(let ((expected-file "test/fixtures/chat-kwargs.expected"))
  (nl-llm-chat-test-check
   "chat API exposes kwargs and token overrides"
   (equal
    (nl-llm-chat-apply nil
                       '(:template "{{ bos_token }}{{ label }}{{ eos_token }}"
                         :bos "[B]" :eos "[E]" :kwargs (:label "ok")))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-kwargs-reserved.expected"))
  (nl-llm-chat-test-check
   "chat API kwargs override messages tools and tokens; true generation flag wins"
   (equal
    (nl-llm-chat-apply nil
                       '(:template "{{ bos_token }}|{{ eos_token }}|{{ messages[0].content }}|{{ tools[0] }}|{% if add_generation_prompt %}on{% else %}off{% endif %}|{{ label }}"
                         :tools ["base-tool"]
                         :bos "[base-bos]" :eos "[base-eos]"
                         :add-generation-prompt t
                         :kwargs (:messages [((role . "assistant") (content . "from-kwargs"))]
                                  :bos_token "[kw-bos]" :eos_token "[kw-eos]"
                                  :tools ["kw-tool"] :add_generation_prompt :false
                                  :label "kw-label")))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-kwargs-case.expected")
      (case-fold-search t))
  (nl-llm-chat-test-check
   "chat kwargs keep field names case-sensitive"
   (equal
    (nl-llm-chat-apply nil
                       '(:template "{{ bos_token }}|{{ BOS_TOKEN }}|{{ eos_token }}"
                         :bos "[base]" :eos "[end]"
                         :kwargs (:BOS_TOKEN "[upper]")))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((template (with-temp-buffer
                  (insert-file-contents "test/chat-kwargs-reasoning.jinja")
                  (buffer-string))))
  (nl-llm-chat-test-check
   "explicit reasoning capability kwargs keep their supplied values"
   (equal
    (nl-llm-chat-apply nil
                       (list :template template
                             :add-generation-prompt nil
                             :kwargs '(:preserve_reasoning :false
                                       :reasoning_effort "high"
                                       :preserve_thinking t
                                       :clear_thinking :false
                                       :truncate_history_thinking :false
                                       :drop_thinking :false
                                       :reasoning_strength "custom")))
    (with-temp-buffer
      (insert-file-contents
       "test/fixtures/chat-kwargs-preserve-false.expected")
      (buffer-string))))
  (nl-llm-chat-test-check
   "true preserve_reasoning derives true-preserving capability fields"
   (equal
    (nl-llm-chat-apply nil
                       (list :template template
                             :add-generation-prompt nil
                             :kwargs '(:preserve_reasoning t
                                       :reasoning_effort "low")))
    (with-temp-buffer
      (insert-file-contents
       "test/fixtures/chat-kwargs-preserve-true.expected")
      (buffer-string))))
  (nl-llm-chat-test-check
   "non-Boolean preserve_reasoning and empty effort derive no fields"
   (equal
    (nl-llm-chat-apply nil
                       (list :template template
                             :add-generation-prompt nil
                             :kwargs '(:preserve_reasoning nil
                                       :reasoning_effort "")))
    (with-temp-buffer
      (insert-file-contents
       "test/fixtures/chat-kwargs-preserve-none.expected")
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-ascii-case.expected"))
  (nl-llm-chat-test-check
   "case tests and filters, and string alnum, match ASCII rules"
   (equal
    (nl-llm-jinja-render
     (nl-llm-jinja-compile
      "{{ \"É\" is lower }}|{{ \"É\" is upper }}|{{ \"Aé\" is lower }}|{{ \"Aé\" is upper }}|{{ \"aÉ\" is lower }}|{{ \"aÉ\" is upper }}|{{ \"Éa\" | lower }}|{{ \"Éa\" | upper }}|{{ \"a1\".isalnum() }}|{{ \"é1\".isalnum() }}")
     nil)
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-utf8-length.expected"))
  (nl-llm-chat-test-check
   "UTF-8 string length matches reference byte counts"
   (equal
    (nl-llm-jinja-render
     (nl-llm-jinja-compile
      "{{ \"é\"|length }}|{{ \"😀\"|length }}|{{ \"é\".length() }}")
     nil)
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((template "{% if add_generation_prompt %}yes{% else %}no{% endif %}"))
  (nl-llm-chat-test-check
   "chat API defaults generation prompt on"
   (equal
    (nl-llm-chat-apply nil '(:template "{% if add_generation_prompt %}yes{% else %}no{% endif %}"))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/chat-api-generation-default.expected")
      (buffer-string))))
  (nl-llm-chat-test-check
   "chat API can disable generation prompt"
   (equal
    (nl-llm-chat-apply nil (list :template template :add-generation-prompt nil))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/chat-api-generation-disabled.expected")
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-tools.expected"))
  (nl-llm-chat-test-check
   "chat API exposes tools to the template"
   (equal
    (nl-llm-chat-apply nil
                       '(:template "{{ tools|length }}" :tools ["one" "two"]))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((template (with-temp-buffer
                  (insert-file-contents "test/chat-tools-optional.jinja")
                  (buffer-string))))
  (nl-llm-chat-test-check
   "chat API leaves omitted tools undefined"
   (equal
    (nl-llm-chat-apply nil (list :template template))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/chat-tools-undefined.expected")
      (buffer-string))))
  (nl-llm-chat-test-check
   "chat API preserves explicitly empty tools"
   (equal
    (nl-llm-chat-apply nil (list :template template :tools []))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/chat-tools-empty.expected")
      (buffer-string))))
  (nl-llm-chat-test-check
   "chat API preserves explicit null tools"
   (equal
    (nl-llm-chat-apply nil (list :template template :tools nil))
    (with-temp-buffer
      (insert-file-contents "test/fixtures/chat-tools-null.expected")
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-thinking.expected"))
  (nl-llm-chat-test-check
   "chat API passes enable_thinking through kwargs"
   (equal
    (nl-llm-chat-apply nil
                       '(:template "{{ enable_thinking }}"
                         :kwargs (:enable_thinking t)))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-prefill.expected"))
  (nl-llm-chat-test-check
   "chat API preserves assistant prefill for continuation"
   (equal
    (nl-llm-chat-apply
     '((:role "user" :content "Solve")
       (:role "assistant" :content "Let me think"))
     '(:template "{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}"))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-multishape.expected"))
  (nl-llm-chat-test-check
   "chat API preserves mixed conversation message shapes"
   (equal
    (nl-llm-chat-apply
     '((:role "system" :content "Rules")
       (("role" . "user")
        ("content" . [(("type" . "text") ("text" . "Look"))
                       (("type" . "image_url")
                        ("image_url" . (("url" . "<image-1>"))))]))
       (:role "assistant" :content "<think>reason</think>")
       (:role "assistant" :tool_calls
        [(("id" . "call-1") ("type" . "function")
          ("function" . (("name" . "lookup")
                         ("arguments" . (("q" . "x") ("n" . 2))))))]
        :content "")
       (("role" . "tool") ("tool_call_id" . "call-1")
        ("name" . "lookup") ("content" . "found"))
       (:role "assistant" :content "Prefill"))
     '(:template "{% for message in messages %}{{ message|tojson }}
{% endfor %}"))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let ((expected-file "test/fixtures/chat-messages-array.expected"))
  (nl-llm-chat-test-check
   "chat API keeps messages as a JSON array for index, slice, and tojson"
   (nl-llm-chat-test-bytes-equal-p
    (nl-llm-chat-apply
     '((("role" . "system") ("content" . "short"))
       (("role" . "user") ("content" . "question")))
     '(:template "{{ messages|tojson }}|{{ messages[0].content }}|{{ messages[1]['content'] }}|{{ messages[1:]|tojson }}
"))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (data-file (expand-file-name
                   "test/fixtures/chat-random-messages-data.el" root))
       (expected-file (expand-file-name
                       "test/fixtures/chat-random-messages.expected" root))
      (template "{% for message in messages %}{{ message|tojson }}
{% endfor %}"))
  (load data-file nil t)
  (nl-llm-chat-test-check
   "multi-seed random chat message shapes match b13726"
   (nl-llm-chat-test-bytes-equal-p
    (nl-llm-chat-apply
     nl-llm-chat-random-messages `(:template ,template))
    (with-temp-buffer
      (insert-file-contents-literally expected-file)
      (buffer-string)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (data-file (expand-file-name "test/fixtures/chat-random-data.el" root))
       (expected-file (expand-file-name
                       "test/fixtures/chat-random.expected" root)))
  (load data-file nil t)
  (let ((expected (with-temp-buffer
                    (insert-file-contents expected-file)
                    (buffer-string))))
    (nl-llm-chat-test-check
     "seeded 1000-case arithmetic corpus matches b13726"
     (equal
      (nl-llm-jinja-render
       (nl-llm-jinja-compile
        "{% for case in cases %}{{ case.a + case.b }},{% endfor %}")
       `(("cases" . ,nl-llm-chat-random-cases)))
      expected))))

(let ((expected-file "test/fixtures/chat-loop.expected"))
  (nl-llm-chat-test-check
   "loop metadata matches b13726"
   (equal
    (nl-llm-jinja-render
     (nl-llm-jinja-compile
      "{% for item in items %}{{ loop.index }}:{{ loop.index0 }}:{{ loop.first }}:{{ loop.last }}:{{ loop.length }}:{{ loop.revindex }}:{{ loop.revindex0 }}:{{ loop.previtem }}:{{ loop.nextitem }}={{ item }};{% endfor %}")
     '(("items" . ["a" "b"])))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (data-file (expand-file-name
                   "test/fixtures/chat-random-shapes-data.el" root))
       (expected-file (expand-file-name
                       "test/fixtures/chat-random-shapes.expected" root))
       (template (with-temp-buffer
                   (insert-file-contents
                    (expand-file-name "test/chat-random-shapes.jinja" root))
                   (buffer-string))))
  (load data-file nil t)
  (nl-llm-chat-test-check
   "multi-seed random shape corpus matches b13726"
   (nl-llm-chat-test-bytes-equal-p
    (nl-llm-jinja-render
     (nl-llm-jinja-compile template)
     `(("cases" . ,nl-llm-chat-random-shape-cases)))
    (with-temp-buffer
      (insert-file-contents expected-file)
      (buffer-string)))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (data-file (expand-file-name "test/fixtures/chat-hand-data.el" root))
       (pass 0)
       (failures nil))
  (load data-file nil t)
  (dotimes (index (length nl-llm-chat-hand-cases))
    (let* ((row (aref nl-llm-chat-hand-cases index))
           (name (aref row 0))
           (template (aref row 1))
           (vars (aref row 2))
           (expected-file (expand-file-name
                           (concat "test/fixtures/" (aref row 3)) root))
           (expected (with-temp-buffer
                       (insert-file-contents expected-file)
                       (buffer-string))))
      (condition-case problem
          (if (nl-llm-chat-test-bytes-equal-p
               (nl-llm-jinja-render (nl-llm-jinja-compile template) vars)
               expected)
              (setq pass (1+ pass))
            (push name failures))
        (error
         (push (format "%s: %s" name (error-message-string problem))
               failures)))))
  (nl-llm-chat-test-check
   (format "reference hand cases: %d/%d match"
           pass (length nl-llm-chat-hand-cases))
   (null failures))
  (when failures
    (princ (format "hand case differences: %s\n"
                   (mapconcat #'identity (nreverse failures) ", ")))))

(let ((root (file-name-directory
             (directory-file-name
              (file-name-directory (or load-file-name buffer-file-name
                                       default-directory)))))
      (expected-file "test/fixtures/chat-builtin-names.el"))
  (load (expand-file-name expected-file root) nil t)
  (nl-llm-chat-test-check
   "built-in template names match llama-chat.cpp b13726"
   (equal nl-llm-chat-template-names nl-llm-chat-reference-template-names)))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (reference (or (getenv "LLAMA_REF") "../llama-ref"))
       (template-directory
        (expand-file-name "src/models/templates"
                          (expand-file-name reference root)))
       (data-file (expand-file-name
                   "test/fixtures/chat-model-sweep-data.el" root))
       (output-file (expand-file-name
                     "test/fixtures/chat-model-sweep-outputs.bin" root))
       (expected-corpus
        (with-temp-buffer
          (insert-file-contents-literally output-file)
          (buffer-string)))
       (pass 0)
       (failures nil))
  (load data-file nil t)
  (dolist (row nl-llm-chat-model-sweep-results)
    (let* ((scenario (nth 0 row))
           (filename (nth 1 row))
           (offset (nth 2 row))
           (length (nth 3 row))
           (input (assoc scenario nl-llm-chat-model-sweep-inputs))
           (fields (cdr input))
           (template (with-temp-buffer
                       (insert-file-contents
                        (expand-file-name filename template-directory))
                       (buffer-string)))
           (actual
            (condition-case problem
                (nl-llm-chat-test-sweep-apply fields template)
              (error
               (push (format "%s/%s: %s" scenario filename
                             (error-message-string problem)) failures)
               nil))))
      (when actual
        (if (nl-llm-chat-test-bytes-equal-p
             actual (substring expected-corpus offset (+ offset length)))
            (setq pass (1+ pass))
          (push (format "%s/%s: output differs" scenario filename)
                failures)))))
  (nl-llm-chat-test-check
   (format "model template sweep: %d reference renders match" pass)
   (null failures))
  (when failures
    (princ (format "model template differences: %s\n"
                   (mapconcat #'identity (nreverse failures) ", ")))))

(let* ((root (file-name-directory
              (directory-file-name
               (file-name-directory (or load-file-name buffer-file-name
                                        default-directory)))))
       (reference (or (getenv "LLAMA_REF") "../llama-ref"))
       (template-directory
        (expand-file-name "src/models/templates"
                          (expand-file-name reference root)))
       (data-file (expand-file-name
                   "test/fixtures/chat-model-sweep-data.el" root))
       (pass 0)
       (failures nil))
  (load data-file nil t)
  (dolist (row nl-llm-chat-model-sweep-errors)
    (let* ((scenario (nth 0 row))
           (filename (nth 1 row))
           (expected (nth 2 row))
           (fields (cdr (assoc scenario nl-llm-chat-model-sweep-inputs)))
           (template (with-temp-buffer
                       (insert-file-contents
                        (expand-file-name filename template-directory))
                       (buffer-string)))
           (actual
            (condition-case problem
                (progn (nl-llm-chat-test-sweep-apply fields template) nil)
              (error (error-message-string problem)))))
      (if (equal actual expected)
          (setq pass (1+ pass))
        (push (format "%s/%s: expected reference error %S, got %S"
                      scenario filename expected actual)
              failures))))
  (nl-llm-chat-test-check
   (format "model template sweep: %d reference errors match" pass)
   (null failures))
  (when failures
    (princ (format "model template error differences: %s\n"
                   (mapconcat #'identity (nreverse failures) ", ")))))

(when (> nl-llm-chat-test-failures 0)
  (kill-emacs 1))

;;; chat-test.el ends here
